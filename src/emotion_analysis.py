"""Task 3 — Emotion Analysis con il modello DistilBERT GoEmotions del paper originale.

Usa direttamente i pesi pre-addestrati rilasciati dagli autori del paper su Zenodo
(DOI: 10.5281/zenodo.19229696, `go_emotions_trained_model`), mantenendo fedelmente
la logica di `paper_reference/emotion_analysis/27emotionsclassfification.py` e `test.py`:
- 28 etichette (27 emozioni GoEmotions in ordine alfabetico + `neutral` all'indice 27);
- probabilità multi-label tramite `torch.sigmoid(logits)`;
- estrazione delle top-3 emozioni con probabilità (formato del paper) + emozioni
  attive sopra soglia (multi-label vero per gli esperimenti 2, 5, 6 e 7) e mappatura
  nei gruppi ufficiali GoEmotions (`positive`, `negative`, `ambiguous`, `neutral`);
- inferenza batchata su GPU CUDA (`fp16` + ordinamento per lunghezza) con checkpointing
  incrementale su disco sia su intere recensioni IMDb sia su singole frasi.
"""

from __future__ import annotations

import argparse
import json
import shutil
import urllib.request
import zipfile
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    f1_score,
    precision_recall_fscore_support,
)
from sklearn.model_selection import train_test_split
from torch import nn
from tqdm.auto import tqdm
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from src.config import (
    CHECKPOINTS_DIR,
    EMOTION_MODEL_DIR,
    GO_EMOTIONS_LABELS,
    GO_EMOTIONS_NEGATIVE,
    GO_EMOTIONS_POSITIVE,
    PROCESSED_DATA_DIR,
    ZENODO_EMOTION_RECORD_ID,
    emotion_to_group,
)

ZENODO_API_URL = f"https://zenodo.org/api/records/{ZENODO_EMOTION_RECORD_ID}"
MODEL_WEIGHT_FILENAMES = ("model.safetensors", "pytorch_model.bin")


def _find_model_root(search_dir: Path) -> Path | None:
    """Trova la directory principale contenente `config.json` e i pesi del modello."""
    candidates: list[Path] = []
    for cfg_path in search_dir.rglob("config.json"):
        parent = cfg_path.parent
        # Ignora eventuali sottocartelle `checkpoint-*` intermedie se esiste la root del modello
        if any(part.startswith("checkpoint-") for part in parent.relative_to(search_dir).parts):
            continue
        if any((parent / w).exists() for w in MODEL_WEIGHT_FILENAMES):
            candidates.append(parent)

    if candidates:
        candidates.sort(key=lambda p: len(p.parts))
        return candidates[0]

    # Fallback: se nello zip ci fossero solo sottocartelle checkpoint-*, prendi l'ultima
    fallback = [
        cfg.parent
        for cfg in search_dir.rglob("config.json")
        if any((cfg.parent / w).exists() for w in MODEL_WEIGHT_FILENAMES)
    ]
    if fallback:
        fallback.sort(key=lambda p: p.name)
        return fallback[-1]
    return None


def _is_model_ready(model_dir: Path) -> bool:
    """Ritorna True se `model_dir` contiene già config e pesi del modello."""
    if not (model_dir / "config.json").exists():
        return False
    return any((model_dir / w).exists() for w in MODEL_WEIGHT_FILENAMES)


def extract_model_archives(
    zip_paths: list[Path],
    target_dir: Path = EMOTION_MODEL_DIR,
    keep_checkpoints: bool = False,
) -> Path:
    """Estrae uno o più archivi zip dei pesi e normalizza i file in `target_dir`."""
    staging_dir = target_dir.parent / f"_{target_dir.name}_extract_tmp"
    if staging_dir.exists():
        shutil.rmtree(staging_dir)
    staging_dir.mkdir(parents=True, exist_ok=True)

    try:
        for zpath in zip_paths:
            with zipfile.ZipFile(zpath, "r") as zf:
                members = zf.namelist()
                for member in tqdm(members, desc=f"Estrazione {zpath.name}", unit="file"):
                    if not keep_checkpoints and "/checkpoint-" in f"/{member}":
                        continue
                    zf.extract(member, staging_dir)

        model_root = _find_model_root(staging_dir)
        if model_root is None:
            raise FileNotFoundError(
                f"Nessun modello Transformers valido trovato negli archivi: {[p.name for p in zip_paths]}"
            )

        target_dir.mkdir(parents=True, exist_ok=True)
        for item in model_root.iterdir():
            if not keep_checkpoints and item.is_dir() and item.name.startswith("checkpoint-"):
                continue
            dest = target_dir / item.name
            if dest.exists():
                if dest.is_dir():
                    shutil.rmtree(dest)
                else:
                    dest.unlink()
            shutil.move(str(item), str(dest))
    finally:
        if staging_dir.exists():
            shutil.rmtree(staging_dir)

    if not _is_model_ready(target_dir):
        raise RuntimeError(f"Estrazione completata ma pesi mancanti in {target_dir}")
    return target_dir


def _download_file(url: str, dest: Path, expected_size: int | None = None) -> Path:
    """Scarica un file HTTP con barra di progresso tqdm e controllo dimensione."""
    if dest.exists() and expected_size is not None and dest.stat().st_size == expected_size:
        print(f"Archivio già presente (skip download): {dest.name}")
        return dest

    dest.parent.mkdir(parents=True, exist_ok=True)
    req = urllib.request.Request(url, headers={"User-Agent": "BeyondIMDbRatings/1.0"})
    with urllib.request.urlopen(req, timeout=60) as resp:
        total = int(resp.headers.get("Content-Length") or expected_size or 0)
        with open(dest, "wb") as out_f, tqdm(
            total=total if total > 0 else None,
            unit="B",
            unit_scale=True,
            unit_divisor=1024,
            desc=dest.name,
        ) as pbar:
            while True:
                chunk = resp.read(1024 * 1024)
                if not chunk:
                    break
                out_f.write(chunk)
                pbar.update(len(chunk))
    return dest


def download_paper_emotion_model(
    target_dir: Path = EMOTION_MODEL_DIR,
    record_id: str = ZENODO_EMOTION_RECORD_ID,
    keep_archives: bool = False,
    force: bool = False,
) -> Path:
    """Scarica i pesi ufficiali GoEmotions del paper da Zenodo e li installa in `target_dir`."""
    if _is_model_ready(target_dir) and not force:
        print(f"Modello GoEmotions del paper già presente in: {target_dir}")
        return target_dir

    api_url = f"https://zenodo.org/api/records/{record_id}"
    req = urllib.request.Request(api_url, headers={"User-Agent": "BeyondIMDbRatings/1.0"})
    with urllib.request.urlopen(req, timeout=30) as resp:
        record = json.loads(resp.read().decode("utf-8"))

    files = record.get("files", [])
    zip_entries = [f for f in files if str(f.get("key", "")).endswith(".zip")]
    if not zip_entries:
        raise RuntimeError(f"Nessun archivio .zip trovato nel record Zenodo {record_id}")

    archive_dir = target_dir.parent / "_zenodo_archives"
    archive_dir.mkdir(parents=True, exist_ok=True)
    downloaded_zips: list[Path] = []

    for entry in sorted(zip_entries, key=lambda x: x["key"]):
        fname = entry["key"]
        fsize = entry.get("size")
        furl = entry["links"]["self"]
        zpath = _download_file(furl, archive_dir / fname, expected_size=fsize)
        downloaded_zips.append(zpath)

    extract_model_archives(downloaded_zips, target_dir=target_dir, keep_checkpoints=False)

    if not keep_archives and archive_dir.exists():
        shutil.rmtree(archive_dir)

    return target_dir


def load_paper_emotion_model(
    model_dir: Path = EMOTION_MODEL_DIR,
    device: str | None = None,
) -> tuple[Any, nn.Module, torch.device]:
    """Carica il modello DistilBERT GoEmotions del paper da disco."""
    if not _is_model_ready(model_dir):
        raise FileNotFoundError(
            f"Pesi GoEmotions non trovati in {model_dir}. "
            "Esegui prima 'python -m src.emotion_analysis download-model'."
        )

    target_device = torch.device(
        device if device is not None else ("cuda" if torch.cuda.is_available() else "cpu")
    )
    tokenizer = AutoTokenizer.from_pretrained(str(model_dir))
    model = AutoModelForSequenceClassification.from_pretrained(str(model_dir))
    if model.config.num_labels != len(GO_EMOTIONS_LABELS):
        raise ValueError(
            f"Il modello in {model_dir} ha {model.config.num_labels} etichette, attese {len(GO_EMOTIONS_LABELS)}."
        )
    model.to(target_device)
    model.eval()
    return tokenizer, model, target_device


def predict_emotion_probabilities(
    texts: list[str],
    tokenizer: Any,
    model: nn.Module,
    device: torch.device,
    batch_size: int = 64,
    max_length: int = 512,
    show_progress: bool = False,
) -> np.ndarray:
    """Calcola la matrice `(N, 28)` delle probabilità sigmoid multi-label (ordinando per lunghezza)."""
    n = len(texts)
    num_labels = len(GO_EMOTIONS_LABELS)
    if n == 0:
        return np.zeros((0, num_labels), dtype=np.float32)

    order = sorted(range(n), key=lambda i: len(texts[i]))
    probs_out = np.zeros((n, num_labels), dtype=np.float32)
    use_fp16 = device.type == "cuda"

    iterator = range(0, n, batch_size)
    if show_progress:
        iterator = tqdm(iterator, desc="GoEmotions inference", unit="batch")

    model.eval()
    with torch.inference_mode():
        for start in iterator:
            batch_indices = order[start : start + batch_size]
            batch_texts = [texts[i] for i in batch_indices]
            encoded = tokenizer(
                batch_texts,
                truncation=True,
                padding=True,
                max_length=max_length,
                return_tensors="pt",
            )
            encoded = {k: v.to(device, non_blocking=True) for k, v in encoded.items()}

            if use_fp16:
                with torch.autocast(device_type="cuda", dtype=torch.float16):
                    logits = model(**encoded).logits
            else:
                logits = model(**encoded).logits

            batch_probs = torch.sigmoid(logits.float()).cpu().numpy()
            for local_i, orig_i in enumerate(batch_indices):
                probs_out[orig_i] = batch_probs[local_i]

    return probs_out


def format_emotion_predictions(
    probs: np.ndarray,
    threshold: float = 0.3,
) -> pd.DataFrame:
    """Converte la matrice `(N, 28)` di probabilità sigmoid in colonne compatte e ricche."""
    labels = GO_EMOTIONS_LABELS
    n = len(probs)
    if n == 0:
        return pd.DataFrame(
            columns=[
                "top1_emotion",
                "top1_prob",
                "top2_emotion",
                "top2_prob",
                "top3_emotion",
                "top3_prob",
                "top3_formatted",
                "active_emotions",
                "num_active_emotions",
                "sentiment_group",
                "has_positive_emotion",
                "has_negative_emotion",
            ]
        )

    # Top-3 indici per ogni riga in ordine decrescente di probabilità (come 27emotionsclassfification.py)
    top3_idx = np.argsort(-probs, axis=1)[:, :3]

    top1_e, top1_p = [], []
    top2_e, top2_p = [], []
    top3_e, top3_p = [], []
    top3_fmt = []
    active_col = []
    active_cnt = []
    groups = []
    has_pos = []
    has_neg = []

    for row_i in range(n):
        row_probs = probs[row_i]
        i1, i2, i3 = int(top3_idx[row_i, 0]), int(top3_idx[row_i, 1]), int(top3_idx[row_i, 2])
        l1, l2, l3 = labels[i1], labels[i2], labels[i3]
        p1, p2, p3 = float(row_probs[i1]), float(row_probs[i2]), float(row_probs[i3])

        top1_e.append(l1)
        top1_p.append(round(p1, 5))
        top2_e.append(l2)
        top2_p.append(round(p2, 5))
        top3_e.append(l3)
        top3_p.append(round(p3, 5))
        top3_fmt.append(
            f"{l1.capitalize()}({p1:.4f}), {l2.capitalize()}({p2:.4f}), {l3.capitalize()}({p3:.4f})"
        )

        # Emozioni attive sopra soglia ordinate per probabilità decrescente
        active_indices = np.where(row_probs >= threshold)[0]
        if len(active_indices) > 0:
            active_sorted = sorted(active_indices, key=lambda idx: float(row_probs[idx]), reverse=True)
            active_names = [labels[int(idx)] for idx in active_sorted]
        else:
            active_names = [l1]

        active_col.append("|".join(active_names))
        active_cnt.append(len(active_names))
        groups.append(emotion_to_group(l1))

        active_set = set(active_names)
        has_pos.append(bool(active_set & GO_EMOTIONS_POSITIVE))
        has_neg.append(bool(active_set & GO_EMOTIONS_NEGATIVE))

    return pd.DataFrame(
        {
            "top1_emotion": top1_e,
            "top1_prob": top1_p,
            "top2_emotion": top2_e,
            "top2_prob": top2_p,
            "top3_emotion": top3_e,
            "top3_prob": top3_p,
            "top3_formatted": top3_fmt,
            "active_emotions": active_col,
            "num_active_emotions": active_cnt,
            "sentiment_group": groups,
            "has_positive_emotion": has_pos,
            "has_negative_emotion": has_neg,
        }
    )


def predict_emotion_texts(
    texts: list[str],
    tokenizer: Any,
    model: nn.Module,
    device: torch.device,
    batch_size: int = 64,
    max_length: int = 512,
    threshold: float = 0.3,
    show_progress: bool = False,
) -> pd.DataFrame:
    """Predice le emozioni su una lista di testi restituendo un DataFrame formattato."""
    probs = predict_emotion_probabilities(
        texts=texts,
        tokenizer=tokenizer,
        model=model,
        device=device,
        batch_size=batch_size,
        max_length=max_length,
        show_progress=show_progress,
    )
    return format_emotion_predictions(probs, threshold=threshold)


def _labels_to_multihot(label_lists: Iterable[list[int]], num_classes: int = 28) -> np.ndarray:
    rows = list(label_lists)
    mat = np.zeros((len(rows), num_classes), dtype=np.int32)
    for i, lbls in enumerate(rows):
        for lbl in lbls:
            if 0 <= int(lbl) < num_classes:
                mat[i, int(lbl)] = 1
    return mat


def compute_multilabel_metrics(
    y_true_multihot: np.ndarray,
    probs: np.ndarray,
    threshold: float = 0.3,
) -> dict[str, Any]:
    """Calcola metriche multi-label (Micro/Macro/Samples F1 + report per tutte le 28 classi)."""
    y_pred = (probs >= threshold).astype(np.int32)
    # Garantisce almeno 1 etichetta (top-1) se nessuna supera la soglia
    empty_rows = y_pred.sum(axis=1) == 0
    if np.any(empty_rows):
        top1 = np.argmax(probs[empty_rows], axis=1)
        y_pred[empty_rows, top1] = 1

    micro_f1 = float(f1_score(y_true_multihot, y_pred, average="micro", zero_division=0))
    macro_f1 = float(f1_score(y_true_multihot, y_pred, average="macro", zero_division=0))
    samples_f1 = float(f1_score(y_true_multihot, y_pred, average="samples", zero_division=0))
    per_class = classification_report(
        y_true_multihot,
        y_pred,
        target_names=list(GO_EMOTIONS_LABELS),
        output_dict=True,
        zero_division=0,
    )

    return {
        "threshold": round(float(threshold), 3),
        "num_samples": int(len(y_true_multihot)),
        "micro_f1": round(micro_f1, 4),
        "macro_f1": round(macro_f1, 4),
        "samples_f1": round(samples_f1, 4),
        "per_class_report": per_class,
    }


def find_best_threshold(
    y_true_multihot: np.ndarray,
    probs: np.ndarray,
    candidates: Iterable[float] = (0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.5),
) -> tuple[float, float]:
    """Individua la soglia sigmoid che massimizza il Micro F1 multi-label."""
    best_thr = 0.3
    best_f1 = -1.0
    for thr in candidates:
        y_pred = (probs >= thr).astype(np.int32)
        empty = y_pred.sum(axis=1) == 0
        if np.any(empty):
            y_pred[empty, np.argmax(probs[empty], axis=1)] = 1
        score = float(f1_score(y_true_multihot, y_pred, average="micro", zero_division=0))
        if score > best_f1:
            best_f1 = score
            best_thr = float(thr)
    return best_thr, round(best_f1, 4)


def compute_paper_single_label_metrics(
    y_true_ids: list[int] | np.ndarray,
    probs: np.ndarray,
) -> dict[str, Any]:
    """Calcola la valutazione single-label identica a `paper_reference/emotion_analysis/test.py`."""
    y_pred = np.argmax(probs, axis=1)
    acc = float(accuracy_score(y_true_ids, y_pred))
    macro_p, macro_r, macro_f1, _ = precision_recall_fscore_support(
        y_true_ids, y_pred, average="macro", zero_division=0
    )
    weighted_f1 = precision_recall_fscore_support(
        y_true_ids, y_pred, average="weighted", zero_division=0
    )[2]
    report_text = classification_report(
        y_true_ids,
        y_pred,
        labels=list(range(len(GO_EMOTIONS_LABELS))),
        target_names=list(GO_EMOTIONS_LABELS),
        digits=4,
        zero_division=0,
    )
    return {
        "num_samples": int(len(y_true_ids)),
        "accuracy": round(acc, 4),
        "macro_precision": round(float(macro_p), 4),
        "macro_recall": round(float(macro_r), 4),
        "macro_f1": round(float(macro_f1), 4),
        "weighted_f1": round(float(weighted_f1), 4),
        "classification_report_text": report_text,
    }


def evaluate_paper_emotion_model(
    model_dir: Path = EMOTION_MODEL_DIR,
    batch_size: int = 64,
    max_length: int = 128,
    threshold: float = 0.3,
    tune_threshold: bool = True,
    sample_size: int | None = None,
) -> dict[str, Any]:
    """Valuta i pesi Zenodo su GoEmotions: stile `test.py` del paper + multi-label ufficiale."""
    from datasets import load_dataset

    try:
        dataset = load_dataset("google-research-datasets/go_emotions", "simplified")
    except Exception:
        dataset = load_dataset("go_emotions", "simplified")

    tokenizer, model, device = load_paper_emotion_model(model_dir)

    # 1. Valutazione single-label stile paper (`paper_reference/emotion_analysis/test.py`)
    train_split = dataset["train"]
    sl_texts = []
    sl_targets = []
    for txt, lbls in zip(train_split["text"], train_split["labels"]):
        if len(lbls) == 1:
            sl_texts.append(txt)
            sl_targets.append(int(lbls[0]))

    _, x_paper_test, _, y_paper_test = train_test_split(
        sl_texts,
        sl_targets,
        test_size=0.2,
        random_state=42,
        stratify=sl_targets,
    )
    if sample_size is not None and sample_size < len(x_paper_test):
        x_paper_test = x_paper_test[:sample_size]
        y_paper_test = y_paper_test[:sample_size]

    paper_probs = predict_emotion_probabilities(
        x_paper_test,
        tokenizer=tokenizer,
        model=model,
        device=device,
        batch_size=batch_size,
        max_length=max_length,
        show_progress=True,
    )
    paper_eval = compute_paper_single_label_metrics(y_paper_test, paper_probs)

    # 2. Valutazione multi-label sugli split ufficiali validation + test di GoEmotions
    val_texts = list(dataset["validation"]["text"])
    val_labels = list(dataset["validation"]["labels"])
    test_texts = list(dataset["test"]["text"])
    test_labels = list(dataset["test"]["labels"])

    if sample_size is not None:
        val_texts, val_labels = val_texts[:sample_size], val_labels[:sample_size]
        test_texts, test_labels = test_texts[:sample_size], test_labels[:sample_size]

    selected_thr = threshold
    val_best_micro_f1 = None
    if tune_threshold:
        val_probs = predict_emotion_probabilities(
            val_texts,
            tokenizer=tokenizer,
            model=model,
            device=device,
            batch_size=batch_size,
            max_length=max_length,
            show_progress=True,
        )
        val_multihot = _labels_to_multihot(val_labels)
        selected_thr, val_best_micro_f1 = find_best_threshold(val_multihot, val_probs)

    test_probs = predict_emotion_probabilities(
        test_texts,
        tokenizer=tokenizer,
        model=model,
        device=device,
        batch_size=batch_size,
        max_length=max_length,
        show_progress=True,
    )
    test_multihot = _labels_to_multihot(test_labels)
    multilabel_default = compute_multilabel_metrics(test_multihot, test_probs, threshold=threshold)
    multilabel_tuned = (
        compute_multilabel_metrics(test_multihot, test_probs, threshold=selected_thr)
        if selected_thr != threshold
        else multilabel_default
    )

    metrics = {
        "model_dir": str(model_dir),
        "zenodo_doi": f"10.5281/zenodo.{ZENODO_EMOTION_RECORD_ID}",
        "device": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
        "paper_single_label_eval": paper_eval,
        "official_test_multilabel_default": multilabel_default,
        "official_test_multilabel_tuned": multilabel_tuned,
        "tuned_threshold_on_val": selected_thr,
        "val_micro_f1_at_tuned_threshold": val_best_micro_f1,
    }

    out_file = model_dir / "eval_metrics.json"
    out_file.write_text(json.dumps(metrics, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return metrics


def predict_emotions_on_parquet(
    input_parquet: Path,
    output_parquet: Path,
    text_column: str,
    id_columns: list[str],
    model_dir: Path = EMOTION_MODEL_DIR,
    checkpoint_dir: Path | None = None,
    chunk_size: int = 50_000,
    batch_size: int = 64,
    max_length: int = 512,
    threshold: float = 0.3,
    sample_size: int | None = None,
    resume: bool = True,
    random_state: int = 42,
    tokenizer: Any | None = None,
    model: nn.Module | None = None,
    device: torch.device | None = None,
    show_progress: bool = True,
) -> pd.DataFrame:
    """Esegue inferenza GoEmotions su recensioni o frasi IMDb con checkpointing incrementale."""
    if not input_parquet.exists():
        raise FileNotFoundError(f"File di input non trovato: {input_parquet}")

    cols_to_read = list(dict.fromkeys([*id_columns, text_column]))
    df = pd.read_parquet(input_parquet, columns=cols_to_read)

    if sample_size is not None and sample_size < len(df):
        df = df.sample(n=sample_size, random_state=random_state).reset_index(drop=True)

    if tokenizer is None or model is None or device is None:
        tokenizer, model, device = load_paper_emotion_model(model_dir)

    ckpt_dir = checkpoint_dir or (CHECKPOINTS_DIR / output_parquet.stem)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    output_parquet.parent.mkdir(parents=True, exist_ok=True)

    chunk_frames: list[pd.DataFrame] = []
    total_rows = len(df)
    num_chunks = (total_rows + chunk_size - 1) // chunk_size

    for chunk_idx in range(num_chunks):
        start = chunk_idx * chunk_size
        end = min(start + chunk_size, total_rows)
        chunk_file = ckpt_dir / f"chunk_{chunk_idx:04d}.parquet"

        if resume and chunk_file.exists():
            cached = pd.read_parquet(chunk_file)
            if len(cached) == (end - start):
                chunk_frames.append(cached)
                continue

        chunk_slice = df.iloc[start:end].reset_index(drop=True)
        preds = predict_emotion_texts(
            chunk_slice[text_column].astype(str).tolist(),
            tokenizer=tokenizer,
            model=model,
            device=device,
            batch_size=batch_size,
            max_length=max_length,
            threshold=threshold,
            show_progress=show_progress,
        )
        merged = pd.concat([chunk_slice[id_columns], preds], axis=1)
        merged.to_parquet(chunk_file, index=False)
        chunk_frames.append(merged)

    result = pd.concat(chunk_frames, ignore_index=True) if chunk_frames else pd.DataFrame()
    result.to_parquet(output_parquet, index=False)
    return result


def summarize_emotion_predictions(
    reviews_pred_df: pd.DataFrame | None = None,
    sentences_pred_df: pd.DataFrame | None = None,
) -> dict[str, Any]:
    """Produce statistiche aggregate sulle emozioni (top-1, multi-label, gruppi e rating)."""

    def _summarize_df(df: pd.DataFrame) -> dict[str, Any]:
        total = len(df)
        if total == 0:
            return {"total": 0}

        top1_counts = {str(k): int(v) for k, v in df["top1_emotion"].value_counts().items()}
        top1_pct = {k: round(v / total * 100, 3) for k, v in top1_counts.items()}

        group_counts = {str(k): int(v) for k, v in df["sentiment_group"].value_counts().items()}
        group_pct = {k: round(v / total * 100, 3) for k, v in group_counts.items()}

        # Conteggio multi-label (quante righe attivano ciascuna delle 28 emozioni)
        active_counts: dict[str, int] = {}
        for entry in df["active_emotions"].astype(str):
            for emo in entry.split("|"):
                if emo:
                    active_counts[emo] = active_counts.get(emo, 0) + 1
        active_pct = {
            k: round(v / total * 100, 3)
            for k, v in sorted(active_counts.items(), key=lambda x: x[1], reverse=True)
        }

        by_band: dict[str, dict[str, Any]] = {}
        if "rating_band" in df.columns:
            for band, grp in df.groupby("rating_band"):
                n_grp = len(grp)
                top5 = {
                    str(k): round(int(v) / n_grp * 100, 3)
                    for k, v in grp["top1_emotion"].value_counts().head(5).items()
                }
                grp_groups = {
                    str(k): round(int(v) / n_grp * 100, 3)
                    for k, v in grp["sentiment_group"].value_counts().items()
                }
                by_band[str(band)] = {
                    "count": int(n_grp),
                    "top5_primary_emotions_pct": top5,
                    "sentiment_groups_pct": grp_groups,
                    "has_positive_emotion_pct": round(float(grp["has_positive_emotion"].mean() * 100), 3),
                    "has_negative_emotion_pct": round(float(grp["has_negative_emotion"].mean() * 100), 3),
                }

        by_rating: dict[str, dict[str, Any]] = {}
        if "rating" in df.columns:
            for rating, grp in df.groupby("rating"):
                n_grp = len(grp)
                top5 = {
                    str(k): round(int(v) / n_grp * 100, 3)
                    for k, v in grp["top1_emotion"].value_counts().head(5).items()
                }
                by_rating[str(int(rating))] = {
                    "count": int(n_grp),
                    "top5_primary_emotions_pct": top5,
                    "has_positive_emotion_pct": round(float(grp["has_positive_emotion"].mean() * 100), 3),
                    "has_negative_emotion_pct": round(float(grp["has_negative_emotion"].mean() * 100), 3),
                }

        return {
            "total": int(total),
            "avg_active_emotions": round(float(df["num_active_emotions"].mean()), 3),
            "top1_emotion_percentages": top1_pct,
            "active_emotion_percentages": active_pct,
            "sentiment_group_percentages": group_pct,
            "has_positive_emotion_pct": round(float(df["has_positive_emotion"].mean() * 100), 3),
            "has_negative_emotion_pct": round(float(df["has_negative_emotion"].mean() * 100), 3),
            "by_rating_band": by_band,
            "by_rating": by_rating,
        }

    summary: dict[str, Any] = {}
    if reviews_pred_df is not None:
        summary["reviews"] = _summarize_df(reviews_pred_df)
    if sentences_pred_df is not None:
        summary["sentences"] = _summarize_df(sentences_pred_df)
    return summary


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Task 3 — Emotion Analysis con i pesi DistilBERT GoEmotions ufficiali del paper (Zenodo)."
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_dl = sub.add_parser("download-model", help="Scarica i pesi ufficiali del paper da Zenodo.")
    p_dl.add_argument("--model-dir", type=Path, default=EMOTION_MODEL_DIR)
    p_dl.add_argument("--record-id", type=str, default=ZENODO_EMOTION_RECORD_ID)
    p_dl.add_argument("--keep-archives", action="store_true")
    p_dl.add_argument("--force", action="store_true")

    p_ev = sub.add_parser("evaluate", help="Valuta il modello su GoEmotions (stile paper + multi-label).")
    p_ev.add_argument("--model-dir", type=Path, default=EMOTION_MODEL_DIR)
    p_ev.add_argument("--batch-size", type=int, default=64)
    p_ev.add_argument("--max-length", type=int, default=128)
    p_ev.add_argument("--threshold", type=float, default=0.3)
    p_ev.add_argument("--no-tune-threshold", action="store_true")
    p_ev.add_argument("--sample-size", type=int, default=None)

    p_pr = sub.add_parser("predict-imdb", help="Inferenza emozioni su recensioni e/o frasi IMDb.")
    p_pr.add_argument("--model-dir", type=Path, default=EMOTION_MODEL_DIR)
    p_pr.add_argument("--processed-dir", type=Path, default=PROCESSED_DATA_DIR)
    p_pr.add_argument("--level", choices=("reviews", "sentences", "both"), default="both")
    p_pr.add_argument("--batch-size-reviews", type=int, default=64)
    p_pr.add_argument("--batch-size-sentences", type=int, default=128)
    p_pr.add_argument("--max-length-reviews", type=int, default=512)
    p_pr.add_argument("--max-length-sentences", type=int, default=128)
    p_pr.add_argument("--threshold", type=float, default=0.3)
    p_pr.add_argument("--chunk-size", type=int, default=50_000)
    p_pr.add_argument("--sample-reviews", type=int, default=None)
    p_pr.add_argument("--sample-sentences", type=int, default=None)
    p_pr.add_argument("--no-resume", action="store_true")

    p_tx = sub.add_parser("predict-text", help="Classifica emozioni su una o più frasi da terminale.")
    p_tx.add_argument("--model-dir", type=Path, default=EMOTION_MODEL_DIR)
    p_tx.add_argument("--text", action="append", required=True)
    p_tx.add_argument("--max-length", type=int, default=512)
    p_tx.add_argument("--threshold", type=float, default=0.3)

    return parser


def main(argv: Iterable[str] | None = None) -> None:
    parser = build_arg_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)

    if args.command == "download-model":
        model_dir = download_paper_emotion_model(
            target_dir=args.model_dir,
            record_id=args.record_id,
            keep_archives=args.keep_archives,
            force=args.force,
        )
        _, model, device = load_paper_emotion_model(model_dir)
        print(f"Pesi ufficiali del paper pronti in: {model_dir} (num_labels={model.config.num_labels}, device={device})")

    elif args.command == "evaluate":
        metrics = evaluate_paper_emotion_model(
            model_dir=args.model_dir,
            batch_size=args.batch_size,
            max_length=args.max_length,
            threshold=args.threshold,
            tune_threshold=not args.no_tune_threshold,
            sample_size=args.sample_size,
        )
        sl = metrics["paper_single_label_eval"]
        ml = metrics["official_test_multilabel_tuned"]
        print("=== Valutazione stile paper (single-label 20% train) ===")
        print(f"Accuracy: {sl['accuracy']:.4f} | Macro F1: {sl['macro_f1']:.4f} | Weighted F1: {sl['weighted_f1']:.4f}")
        print("\n=== Valutazione multi-label (GoEmotions test ufficiale) ===")
        print(
            f"Threshold={ml['threshold']} -> Micro F1: {ml['micro_f1']:.4f} | "
            f"Macro F1: {ml['macro_f1']:.4f} | Samples F1: {ml['samples_f1']:.4f}"
        )
        print(f"Metriche complete salvate in: {args.model_dir / 'eval_metrics.json'}")

    elif args.command == "predict-imdb":
        tokenizer, model, device = load_paper_emotion_model(args.model_dir)
        reviews_pred = None
        sentences_pred = None
        resume = not args.no_resume

        if args.level in ("reviews", "both"):
            reviews_pred = predict_emotions_on_parquet(
                input_parquet=args.processed_dir / "imdb_reviews_clean.parquet",
                output_parquet=args.processed_dir / "emotions_reviews.parquet",
                text_column="review_text",
                id_columns=["review_id", "movie_id", "rating", "rating_band"],
                model_dir=args.model_dir,
                chunk_size=args.chunk_size,
                batch_size=args.batch_size_reviews,
                max_length=args.max_length_reviews,
                threshold=args.threshold,
                sample_size=args.sample_reviews,
                resume=resume,
                tokenizer=tokenizer,
                model=model,
                device=device,
            )

        if args.level in ("sentences", "both"):
            sentences_pred = predict_emotions_on_parquet(
                input_parquet=args.processed_dir / "imdb_sentences.parquet",
                output_parquet=args.processed_dir / "emotions_sentences.parquet",
                text_column="sentence_text",
                id_columns=[
                    "sentence_id",
                    "review_id",
                    "movie_id",
                    "rating",
                    "rating_band",
                    "sentence_idx",
                ],
                model_dir=args.model_dir,
                chunk_size=args.chunk_size,
                batch_size=args.batch_size_sentences,
                max_length=args.max_length_sentences,
                threshold=args.threshold,
                sample_size=args.sample_sentences,
                resume=resume,
                tokenizer=tokenizer,
                model=model,
                device=device,
            )

        summary = summarize_emotion_predictions(reviews_pred, sentences_pred)
        summary_path = args.processed_dir / "emotions_summary.json"
        summary_path.write_text(
            json.dumps(summary, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        print(json.dumps(summary, indent=2, ensure_ascii=False))
        print(f"Riepilogo salvato in: {summary_path}")

    elif args.command == "predict-text":
        tokenizer, model, device = load_paper_emotion_model(args.model_dir)
        preds = predict_emotion_texts(
            args.text,
            tokenizer=tokenizer,
            model=model,
            device=device,
            batch_size=min(len(args.text), 16),
            max_length=args.max_length,
            threshold=args.threshold,
        )
        for text, row in zip(args.text, preds.itertuples(index=False)):
            print(f"\nTesto: {text}")
            print(f"  -> Top-3 (paper): {row.top3_formatted}")
            print(
                f"  -> Attive (>= {args.threshold}): {row.active_emotions} | "
                f"Gruppo primario: {row.sentiment_group}"
            )


if __name__ == "__main__":
    main()
