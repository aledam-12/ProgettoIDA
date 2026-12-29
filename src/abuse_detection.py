"""Task 2 — Abuse Detection (replica fedele dell'addestramento del paper originale).

Riproduce fedelmente `paper_reference/abuse_detection/hatespeechtraining.py`,
`abuse detection test.py` e `hatespeechpredictionforreviews.py`:
- `preprocess_text`: rimuove tutto tranne caratteri alfanumerici e spazi, minuscolo;
- split HSOL: `train_test_split(..., test_size=0.2, random_state=42, stratify=labels)`;
- tokenizzazione: `DistilBertTokenizerFast('distilbert-base-uncased')`,
  `padding='max_length'`, `max_length=256`, `truncation=True`;
- training: `num_train_epochs=5`, `per_device_train_batch_size=2`,
  `per_device_eval_batch_size=2`, `gradient_accumulation_steps=4`, `warmup_steps=500`,
  `learning_rate=3e-5`, `weight_decay=0.005`, `fp16=True` (su CUDA), loss standard
  non pesata, salvataggio dei pesi finali al termine dell'epoca 5.

Estensioni operative rispetto allo script grezzo del paper:
- download automatico di HSOL da Hugging Face (`tdavidson/hate_speech_offensive`)
  o Kaggle in `data/raw/hsol/labeled_data.csv`;
- usa `transformers.Trainer` identico al paper se `accelerate>=1.1.0` è installato,
  altrimenti esegue un loop PyTorch equivalente con gli stessi identici parametri;
- inferenza batchata (evita l'OOM dello script originale) sia su intere recensioni
  (`imdb_reviews_clean.parquet`) sia su singole frasi (`imdb_sentences.parquet`) con
  checkpointing incrementale su disco.
"""

from __future__ import annotations

import argparse
import importlib.util
import inspect
import json
import math
import os
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
)
from sklearn.model_selection import train_test_split
from torch import nn
from torch.optim import AdamW
from torch.utils.data import DataLoader, Dataset
from tqdm.auto import tqdm
from transformers import (
    DistilBertForSequenceClassification,
    DistilBertTokenizerFast,
    Trainer,
    TrainingArguments,
    get_linear_schedule_with_warmup,
)

from src.config import (
    ABUSE_LABEL2ID,
    ABUSE_LABELS,
    ABUSE_MODEL_DIR,
    CHECKPOINTS_DIR,
    DISTILBERT_BASE_MODEL,
    PROCESSED_DATA_DIR,
    RAW_HSOL_CSV,
)

HF_HSOL_DATASET = "tdavidson/hate_speech_offensive"


@dataclass
class PaperTrainConfig:
    """Iperparametri identici a `paper_reference/abuse_detection/hatespeechtraining.py`."""

    model_name_or_path: str = DISTILBERT_BASE_MODEL
    output_dir: str = str(ABUSE_MODEL_DIR)
    max_length: int = 256
    test_size: float = 0.2
    random_state: int = 42
    num_train_epochs: int = 5
    per_device_train_batch_size: int = 2
    per_device_eval_batch_size: int = 2
    gradient_accumulation_steps: int = 4
    warmup_steps: int = 500
    learning_rate: float = 3e-5
    weight_decay: float = 0.005
    fp16: bool = True
    sample_size: int | None = None


def preprocess_text(text: object) -> str:
    """Funzione di pulizia identica al paper originale (`hatespeechtraining.py`)."""
    if text is None or (isinstance(text, float) and pd.isna(text)):
        return ""
    text_str = str(text)
    text_str = re.sub(r"[^a-zA-Z0-9\s]", "", text_str)
    text_str = text_str.lower().strip()
    return re.sub(r"\s+", " ", text_str)


class AbuseDataset(Dataset):
    """Dataset PyTorch identico ad `AbuseDataset` di `hatespeechtraining.py`."""

    def __init__(
        self,
        texts: list[str],
        labels: list[int],
        tokenizer: Any,
        max_length: int = 256,
    ) -> None:
        self.texts = texts
        self.labels = labels
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self) -> int:
        return len(self.texts)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        encoding = self.tokenizer(
            self.texts[index],
            truncation=True,
            padding="max_length",
            max_length=self.max_length,
            return_tensors="pt",
        )
        item = {key: val.squeeze(0) for key, val in encoding.items()}
        item["labels"] = torch.tensor(int(self.labels[index]), dtype=torch.long)
        return item


def download_hsol_dataset(
    output_csv: Path = RAW_HSOL_CSV,
    source: str = "huggingface",
) -> Path:
    """Scarica il dataset HSOL in `data/raw/hsol/labeled_data.csv`."""
    output_csv.parent.mkdir(parents=True, exist_ok=True)

    if source == "huggingface":
        from datasets import load_dataset

        ds = load_dataset(HF_HSOL_DATASET, split="train")
        df = ds.to_pandas()
    elif source == "kaggle":
        import kagglehub

        downloaded_dir = Path(
            kagglehub.dataset_download("mrmorj/hate-speech-and-offensive-language-dataset")
        )
        csv_files = sorted(downloaded_dir.glob("*.csv"))
        if not csv_files:
            raise FileNotFoundError(f"Nessun CSV trovato in: {downloaded_dir}")
        df = pd.read_csv(csv_files[0])
    else:
        raise ValueError(f"Sorgente HSOL non supportata: {source}")

    if not {"tweet", "class"}.issubset(df.columns):
        raise ValueError(f"Colonne 'tweet' e 'class' mancanti in HSOL: {list(df.columns)}")

    df.to_csv(output_csv, index=False)
    return output_csv


def load_paper_hsol_split(
    hsol_csv: Path = RAW_HSOL_CSV,
    auto_download: bool = False,
    test_size: float = 0.2,
    random_state: int = 42,
    sample_size: int | None = None,
) -> tuple[list[str], list[str], list[int], list[int]]:
    """Carica `labeled_data.csv`, applica `preprocess_text` ed esegue lo split 80/20 del paper."""
    if not hsol_csv.exists():
        if auto_download:
            download_hsol_dataset(output_csv=hsol_csv, source="huggingface")
        else:
            raise FileNotFoundError(
                f"Dataset HSOL non trovato in {hsol_csv}. "
                "Esegui 'python -m src.abuse_detection download-hsol' oppure posiziona labeled_data.csv."
            )

    df = pd.read_csv(hsol_csv)
    if "tweet" not in df.columns or "class" not in df.columns:
        raise ValueError(f"Colonne richieste ('tweet', 'class') mancanti in {hsol_csv}")

    df["tweet"] = df["tweet"].apply(preprocess_text)
    texts = df["tweet"].tolist()
    labels = df["class"].astype(int).tolist()

    if sample_size is not None and sample_size < len(texts):
        texts, _, labels, _ = train_test_split(
            texts,
            labels,
            train_size=sample_size,
            random_state=random_state,
            stratify=labels,
        )

    train_texts, val_texts, train_labels, val_labels = train_test_split(
        texts,
        labels,
        test_size=test_size,
        random_state=random_state,
        stratify=labels,
    )
    return train_texts, val_texts, train_labels, val_labels


def _has_compatible_accelerate() -> bool:
    """Verifica se `accelerate>=1.1.0` è installato per usare `transformers.Trainer`."""
    if importlib.util.find_spec("accelerate") is None:
        return False
    try:
        import accelerate
        from packaging.version import Version

        return Version(accelerate.__version__) >= Version("1.1.0")
    except Exception:
        return False


def build_eval_report(
    y_true: list[int] | np.ndarray,
    y_pred: list[int] | np.ndarray,
) -> dict[str, Any]:
    """Calcola report di classificazione identico ad `abuse detection test.py` + metriche chiave."""
    label_ids = [0, 1, 2]
    target_names = [ABUSE_LABELS[i] for i in label_ids]

    acc = float(accuracy_score(y_true, y_pred))
    macro_p, macro_r, macro_f1, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=label_ids, average="macro", zero_division=0
    )
    weighted_f1 = precision_recall_fscore_support(
        y_true, y_pred, labels=label_ids, average="weighted", zero_division=0
    )[2]
    report_text = classification_report(
        y_true,
        y_pred,
        labels=label_ids,
        target_names=target_names,
        zero_division=0,
    )
    report_dict = classification_report(
        y_true,
        y_pred,
        labels=label_ids,
        target_names=target_names,
        output_dict=True,
        zero_division=0,
    )
    cm = confusion_matrix(y_true, y_pred, labels=label_ids)

    return {
        "num_samples": int(len(y_true)),
        "accuracy": round(acc, 4),
        "macro_precision": round(float(macro_p), 4),
        "macro_recall": round(float(macro_r), 4),
        "macro_f1": round(float(macro_f1), 4),
        "weighted_f1": round(float(weighted_f1), 4),
        "labels": target_names,
        "confusion_matrix": cm.tolist(),
        "classification_report_text": report_text,
        "per_class_report": report_dict,
    }


def _train_with_hf_trainer(
    model: nn.Module,
    tokenizer: Any,
    train_dataset: Dataset,
    val_dataset: Dataset,
    config: PaperTrainConfig,
    output_dir: Path,
    use_fp16: bool,
) -> list[dict[str, Any]]:
    """Esegue il training con `transformers.Trainer` identico a `hatespeechtraining.py`."""
    valid_ta = set(inspect.signature(TrainingArguments.__init__).parameters.keys())
    ta_kwargs: dict[str, Any] = {
        "fp16": use_fp16,
        "output_dir": str(output_dir / "results"),
        "num_train_epochs": config.num_train_epochs,
        "per_device_train_batch_size": config.per_device_train_batch_size,
        "per_device_eval_batch_size": config.per_device_eval_batch_size,
        "gradient_accumulation_steps": config.gradient_accumulation_steps,
        "warmup_steps": config.warmup_steps,
        "learning_rate": config.learning_rate,
        "weight_decay": config.weight_decay,
        "logging_dir": str(output_dir / "logs"),
        "report_to": "none",
    }
    if "eval_strategy" in valid_ta:
        ta_kwargs["eval_strategy"] = "epoch"
    else:
        ta_kwargs["evaluation_strategy"] = "epoch"

    training_args = TrainingArguments(**ta_kwargs)
    trainer_kwargs: dict[str, Any] = {
        "model": model,
        "args": training_args,
        "train_dataset": train_dataset,
        "eval_dataset": val_dataset,
    }
    trainer = Trainer(**trainer_kwargs)
    trainer.train()
    return list(trainer.state.log_history)


def _train_with_pytorch_equivalent(
    model: nn.Module,
    train_dataset: Dataset,
    val_dataset: Dataset,
    config: PaperTrainConfig,
    device: torch.device,
    use_fp16: bool,
    show_progress: bool = True,
) -> list[dict[str, Any]]:
    """Riproduzione PyTorch esatta del Trainer del paper quando `accelerate` non è installato."""
    train_loader = DataLoader(
        train_dataset,
        batch_size=config.per_device_train_batch_size,
        shuffle=True,
        pin_memory=(device.type == "cuda"),
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=config.per_device_eval_batch_size,
        shuffle=False,
        pin_memory=(device.type == "cuda"),
    )

    # Identico al default di Hugging Face Trainer (AdamW + weight_decay escluso su bias/LayerNorm)
    no_decay = ("bias", "LayerNorm.weight", "layer_norm.weight")
    grouped_params = [
        {
            "params": [p for n, p in model.named_parameters() if not any(nd in n for nd in no_decay)],
            "weight_decay": config.weight_decay,
        },
        {
            "params": [p for n, p in model.named_parameters() if any(nd in n for nd in no_decay)],
            "weight_decay": 0.0,
        },
    ]
    optimizer = AdamW(grouped_params, lr=config.learning_rate)

    grad_accum = max(1, config.gradient_accumulation_steps)
    steps_per_epoch = math.ceil(len(train_loader) / grad_accum)
    total_steps = max(1, steps_per_epoch * config.num_train_epochs)
    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=config.warmup_steps,
        num_training_steps=total_steps,
    )
    scaler = torch.amp.GradScaler("cuda", enabled=use_fp16)

    history: list[dict[str, Any]] = []
    for epoch in range(1, config.num_train_epochs + 1):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        train_loss_sum = 0.0
        train_items = 0

        iterator = (
            tqdm(train_loader, desc=f"Epoch {epoch}/{config.num_train_epochs}", unit="batch")
            if show_progress
            else train_loader
        )
        for step, batch in enumerate(iterator, start=1):
            batch = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
            if use_fp16:
                with torch.autocast(device_type="cuda", dtype=torch.float16):
                    outputs = model(**batch)
                    loss = outputs.loss
            else:
                outputs = model(**batch)
                loss = outputs.loss

            bs = batch["labels"].size(0)
            train_loss_sum += float(loss.item()) * bs
            train_items += bs

            scaled_loss = loss / grad_accum
            if use_fp16:
                scaler.scale(scaled_loss).backward()
            else:
                scaled_loss.backward()

            if step % grad_accum == 0 or step == len(train_loader):
                if use_fp16:
                    scaler.unscale_(optimizer)
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                if use_fp16:
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)

        # Eval a fine epoca (come eval_strategy="epoch" del paper)
        model.eval()
        val_loss_sum = 0.0
        val_items = 0
        with torch.inference_mode():
            for batch in val_loader:
                batch = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
                if use_fp16:
                    with torch.autocast(device_type="cuda", dtype=torch.float16):
                        loss = model(**batch).loss
                else:
                    loss = model(**batch).loss
                bs = batch["labels"].size(0)
                val_loss_sum += float(loss.item()) * bs
                val_items += bs

        history.append(
            {
                "epoch": epoch,
                "train_loss": round(train_loss_sum / max(train_items, 1), 4),
                "eval_loss": round(val_loss_sum / max(val_items, 1), 4),
            }
        )

    return history


def train_paper_abuse_model(
    train_texts: list[str],
    val_texts: list[str],
    train_labels: list[int],
    val_labels: list[int],
    config: PaperTrainConfig,
    tokenizer: Any | None = None,
    model: nn.Module | None = None,
    force_pytorch_loop: bool = False,
    show_progress: bool = True,
) -> dict[str, Any]:
    """Esegue il fine-tuning fedele al paper e salva pesi finali + valutazione su `val_texts`."""
    os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.cuda.empty_cache()

    torch.manual_seed(config.random_state)
    np.random.seed(config.random_state)

    output_dir = Path(config.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    if tokenizer is None:
        tokenizer = DistilBertTokenizerFast.from_pretrained(config.model_name_or_path)
    if model is None:
        model = DistilBertForSequenceClassification.from_pretrained(
            config.model_name_or_path,
            num_labels=3,
            id2label=ABUSE_LABELS,
            label2id=ABUSE_LABEL2ID,
        )
    model.to(device)

    train_dataset = AbuseDataset(train_texts, train_labels, tokenizer, max_length=config.max_length)
    val_dataset = AbuseDataset(val_texts, val_labels, tokenizer, max_length=config.max_length)

    use_fp16 = bool(config.fp16 and device.type == "cuda")
    use_hf_trainer = (not force_pytorch_loop) and _has_compatible_accelerate()

    if use_hf_trainer:
        backend = "hf_trainer_exact"
        history = _train_with_hf_trainer(
            model=model,
            tokenizer=tokenizer,
            train_dataset=train_dataset,
            val_dataset=val_dataset,
            config=config,
            output_dir=output_dir,
            use_fp16=use_fp16,
        )
    else:
        backend = "pytorch_paper_equivalent"
        history = _train_with_pytorch_equivalent(
            model=model,
            train_dataset=train_dataset,
            val_dataset=val_dataset,
            config=config,
            device=device,
            use_fp16=use_fp16,
            show_progress=show_progress,
        )

    # Salvataggio pesi finali (epoca 5), identico a hatespeechtraining.py
    model.save_pretrained(str(output_dir))
    tokenizer.save_pretrained(str(output_dir))

    # Valutazione sullo split 20% (come abuse detection test.py)
    preds_df = predict_texts(
        val_texts,
        tokenizer=tokenizer,
        model=model,
        device=device,
        batch_size=32,
        max_length=config.max_length,
        apply_paper_preprocess=False,  # val_texts è già passato da preprocess_text
        show_progress=show_progress,
    )
    eval_report = build_eval_report(val_labels, preds_df["abuse_label_id"].to_numpy())

    metrics = {
        "backend": backend,
        "device": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
        "fp16": use_fp16,
        "config": asdict(config),
        "split_sizes": {
            "train": len(train_texts),
            "val": len(val_texts),
        },
        "history": history,
        "eval_20pct": eval_report,
    }

    (output_dir / "training_config.json").write_text(
        json.dumps(asdict(config), indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    (output_dir / "eval_metrics.json").write_text(
        json.dumps(metrics, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return metrics


def load_trained_abuse_model(
    model_dir: Path = ABUSE_MODEL_DIR,
    device: str | None = None,
) -> tuple[Any, nn.Module, torch.device]:
    """Carica il modello DistilBERT salvato e il tokenizer dal percorso locale."""
    if not model_dir.exists():
        raise FileNotFoundError(
            f"Modello non trovato in {model_dir}. Esegui prima il training del Task 2."
        )

    target_device = torch.device(
        device if device is not None else ("cuda" if torch.cuda.is_available() else "cpu")
    )
    tokenizer = DistilBertTokenizerFast.from_pretrained(str(model_dir))
    model = DistilBertForSequenceClassification.from_pretrained(str(model_dir))
    model.to(target_device)
    model.eval()
    return tokenizer, model, target_device


def predict_texts(
    texts: list[str],
    tokenizer: Any,
    model: nn.Module,
    device: torch.device,
    batch_size: int = 64,
    max_length: int = 256,
    apply_paper_preprocess: bool = True,
    show_progress: bool = False,
) -> pd.DataFrame:
    """Esegue inferenza batchata usando la stessa pulizia/tokenizzazione del paper."""
    n = len(texts)
    if n == 0:
        return pd.DataFrame(
            columns=[
                "abuse_label_id",
                "abuse_label",
                "prob_hate_speech",
                "prob_offensive_language",
                "prob_neither",
                "abuse_confidence",
            ]
        )

    prepared = [preprocess_text(t) for t in texts] if apply_paper_preprocess else [str(t) for t in texts]
    probs_out = np.zeros((n, 3), dtype=np.float32)
    use_fp16 = device.type == "cuda"

    iterator = range(0, n, batch_size)
    if show_progress:
        iterator = tqdm(iterator, desc="Abuse inference", unit="batch")

    model.eval()
    with torch.inference_mode():
        for start in iterator:
            end = min(start + batch_size, n)
            batch_texts = prepared[start:end]
            encoded = tokenizer(
                batch_texts,
                truncation=True,
                padding="max_length",
                max_length=max_length,
                return_tensors="pt",
            )
            encoded = {k: v.to(device, non_blocking=True) for k, v in encoded.items()}

            if use_fp16:
                with torch.autocast(device_type="cuda", dtype=torch.float16):
                    logits = model(**encoded).logits
            else:
                logits = model(**encoded).logits

            probs_out[start:end] = torch.softmax(logits.float(), dim=-1).cpu().numpy()

    pred_ids = np.argmax(probs_out, axis=-1).astype(int)
    confidences = np.max(probs_out, axis=-1).astype(np.float32)

    return pd.DataFrame(
        {
            "abuse_label_id": pred_ids,
            "abuse_label": [ABUSE_LABELS[i] for i in pred_ids],
            "prob_hate_speech": np.round(probs_out[:, 0], 5),
            "prob_offensive_language": np.round(probs_out[:, 1], 5),
            "prob_neither": np.round(probs_out[:, 2], 5),
            "abuse_confidence": np.round(confidences, 5),
        }
    )


def evaluate_saved_model_on_hsol(
    model_dir: Path = ABUSE_MODEL_DIR,
    hsol_csv: Path = RAW_HSOL_CSV,
    batch_size: int = 32,
    max_length: int = 256,
    sample_size: int | None = None,
) -> dict[str, Any]:
    """Valuta il modello salvato sul 20% hold-out HSOL (come `abuse detection test.py`)."""
    _, val_texts, _, val_labels = load_paper_hsol_split(
        hsol_csv=hsol_csv,
        auto_download=False,
        sample_size=sample_size,
    )
    tokenizer, model, device = load_trained_abuse_model(model_dir)
    preds = predict_texts(
        val_texts,
        tokenizer=tokenizer,
        model=model,
        device=device,
        batch_size=batch_size,
        max_length=max_length,
        apply_paper_preprocess=False,
        show_progress=True,
    )
    return build_eval_report(val_labels, preds["abuse_label_id"].to_numpy())


def predict_abuse_on_parquet(
    input_parquet: Path,
    output_parquet: Path,
    text_column: str,
    id_columns: list[str],
    model_dir: Path = ABUSE_MODEL_DIR,
    checkpoint_dir: Path | None = None,
    chunk_size: int = 50_000,
    batch_size: int = 64,
    max_length: int = 256,
    sample_size: int | None = None,
    resume: bool = True,
    random_state: int = 42,
    tokenizer: Any | None = None,
    model: nn.Module | None = None,
    device: torch.device | None = None,
    show_progress: bool = True,
) -> pd.DataFrame:
    """Esegue inferenza su recensioni o frasi IMDb (Parquet) con checkpointing a blocchi."""
    if not input_parquet.exists():
        raise FileNotFoundError(f"File di input non trovato: {input_parquet}")

    cols_to_read = list(dict.fromkeys([*id_columns, text_column]))
    df = pd.read_parquet(input_parquet, columns=cols_to_read)

    if sample_size is not None and sample_size < len(df):
        df = df.sample(n=sample_size, random_state=random_state).reset_index(drop=True)

    if tokenizer is None or model is None or device is None:
        tokenizer, model, device = load_trained_abuse_model(model_dir)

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
        preds = predict_texts(
            chunk_slice[text_column].astype(str).tolist(),
            tokenizer=tokenizer,
            model=model,
            device=device,
            batch_size=batch_size,
            max_length=max_length,
            apply_paper_preprocess=True,
            show_progress=show_progress,
        )
        merged = pd.concat([chunk_slice[id_columns], preds], axis=1)
        merged.to_parquet(chunk_file, index=False)
        chunk_frames.append(merged)

    result = pd.concat(chunk_frames, ignore_index=True) if chunk_frames else pd.DataFrame()
    result.to_parquet(output_parquet, index=False)
    return result


def summarize_abuse_predictions(
    reviews_pred_df: pd.DataFrame | None = None,
    sentences_pred_df: pd.DataFrame | None = None,
) -> dict[str, Any]:
    """Produce un riepilogo percentuale per classe, rating 1..10 e fascia."""

    def _summarize_df(df: pd.DataFrame) -> dict[str, Any]:
        total = len(df)
        if total == 0:
            return {"total": 0}
        class_counts = {str(k): int(v) for k, v in df["abuse_label"].value_counts().items()}
        class_pct = {k: round(v / total * 100, 3) for k, v in class_counts.items()}

        by_rating: dict[str, dict[str, float]] = {}
        if "rating" in df.columns:
            for rating, grp in df.groupby("rating"):
                by_rating[str(int(rating))] = {
                    "count": int(len(grp)),
                    "hate_speech_pct": round(float((grp["abuse_label_id"] == 0).mean() * 100), 3),
                    "offensive_pct": round(float((grp["abuse_label_id"] == 1).mean() * 100), 3),
                    "neither_pct": round(float((grp["abuse_label_id"] == 2).mean() * 100), 3),
                }

        by_band: dict[str, dict[str, float]] = {}
        if "rating_band" in df.columns:
            for band, grp in df.groupby("rating_band"):
                by_band[str(band)] = {
                    "count": int(len(grp)),
                    "hate_speech_pct": round(float((grp["abuse_label_id"] == 0).mean() * 100), 3),
                    "offensive_pct": round(float((grp["abuse_label_id"] == 1).mean() * 100), 3),
                    "neither_pct": round(float((grp["abuse_label_id"] == 2).mean() * 100), 3),
                }

        return {
            "total": int(total),
            "class_counts": class_counts,
            "class_percentages": class_pct,
            "by_rating": by_rating,
            "by_rating_band": by_band,
        }

    summary: dict[str, Any] = {}
    if reviews_pred_df is not None:
        summary["reviews"] = _summarize_df(reviews_pred_df)
    if sentences_pred_df is not None:
        sent_summary = _summarize_df(sentences_pred_df)
        if len(sentences_pred_df) > 0 and "review_id" in sentences_pred_df.columns:
            per_review_any_abuse = (
                sentences_pred_df.assign(is_abusive=sentences_pred_df["abuse_label_id"].isin([0, 1]))
                .groupby("review_id")["is_abusive"]
                .any()
            )
            sent_summary["reviews_with_at_least_one_abusive_sentence_pct"] = round(
                float(per_review_any_abuse.mean() * 100), 3
            )
        summary["sentences"] = sent_summary
    return summary


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Task 2 — Abuse Detection (replica fedele dell'addestramento del paper)."
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_dl = sub.add_parser("download-hsol", help="Scarica HSOL in data/raw/hsol/labeled_data.csv.")
    p_dl.add_argument("--output-csv", type=Path, default=RAW_HSOL_CSV)
    p_dl.add_argument("--source", choices=("huggingface", "kaggle"), default="huggingface")

    p_tr = sub.add_parser("train", help="Addestra DistilBERT su HSOL con i parametri esatti del paper.")
    p_tr.add_argument("--hsol-csv", type=Path, default=RAW_HSOL_CSV)
    p_tr.add_argument("--auto-download", action="store_true")
    p_tr.add_argument("--model-name", type=str, default=DISTILBERT_BASE_MODEL)
    p_tr.add_argument("--output-dir", type=Path, default=ABUSE_MODEL_DIR)
    p_tr.add_argument("--epochs", type=int, default=5)
    p_tr.add_argument("--batch-size", type=int, default=2)
    p_tr.add_argument("--eval-batch-size", type=int, default=2)
    p_tr.add_argument("--grad-accum", type=int, default=4)
    p_tr.add_argument("--warmup-steps", type=int, default=500)
    p_tr.add_argument("--learning-rate", type=float, default=3e-5)
    p_tr.add_argument("--weight-decay", type=float, default=0.005)
    p_tr.add_argument("--max-length", type=int, default=256)
    p_tr.add_argument("--sample-size", type=int, default=None)

    p_ev = sub.add_parser("evaluate", help="Valuta il modello salvato sul 20% hold-out HSOL.")
    p_ev.add_argument("--model-dir", type=Path, default=ABUSE_MODEL_DIR)
    p_ev.add_argument("--hsol-csv", type=Path, default=RAW_HSOL_CSV)
    p_ev.add_argument("--batch-size", type=int, default=32)
    p_ev.add_argument("--max-length", type=int, default=256)
    p_ev.add_argument("--sample-size", type=int, default=None)

    p_pr = sub.add_parser("predict-imdb", help="Inferenza su recensioni e/o frasi IMDb (Parquet).")
    p_pr.add_argument("--model-dir", type=Path, default=ABUSE_MODEL_DIR)
    p_pr.add_argument("--processed-dir", type=Path, default=PROCESSED_DATA_DIR)
    p_pr.add_argument("--level", choices=("reviews", "sentences", "both"), default="both")
    p_pr.add_argument("--batch-size", type=int, default=64)
    p_pr.add_argument("--max-length", type=int, default=256)
    p_pr.add_argument("--chunk-size", type=int, default=50_000)
    p_pr.add_argument("--sample-reviews", type=int, default=None)
    p_pr.add_argument("--sample-sentences", type=int, default=None)
    p_pr.add_argument("--no-resume", action="store_true")

    p_tx = sub.add_parser("predict-text", help="Classifica una o più frasi da terminale.")
    p_tx.add_argument("--model-dir", type=Path, default=ABUSE_MODEL_DIR)
    p_tx.add_argument("--text", action="append", required=True)
    p_tx.add_argument("--max-length", type=int, default=256)

    return parser


def main(argv: Iterable[str] | None = None) -> None:
    parser = build_arg_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)

    if args.command == "download-hsol":
        path = download_hsol_dataset(output_csv=args.output_csv, source=args.source)
        df = pd.read_csv(path)
        print(f"HSOL scaricato e salvato in: {path} ({len(df):,} righe)")
        print(df["class"].value_counts().sort_index())

    elif args.command == "train":
        train_texts, val_texts, train_labels, val_labels = load_paper_hsol_split(
            hsol_csv=args.hsol_csv,
            auto_download=args.auto_download,
            sample_size=args.sample_size,
        )
        cfg = PaperTrainConfig(
            model_name_or_path=args.model_name,
            output_dir=str(args.output_dir),
            max_length=args.max_length,
            num_train_epochs=args.epochs,
            per_device_train_batch_size=args.batch_size,
            per_device_eval_batch_size=args.eval_batch_size,
            gradient_accumulation_steps=args.grad_accum,
            warmup_steps=args.warmup_steps,
            learning_rate=args.learning_rate,
            weight_decay=args.weight_decay,
            sample_size=args.sample_size,
        )
        metrics = train_paper_abuse_model(train_texts, val_texts, train_labels, val_labels, cfg)
        ev = metrics["eval_20pct"]
        print(f"Training (paper exact) completato | backend={metrics['backend']} | device={metrics['device']} | fp16={metrics['fp16']}")
        print(f"Modello salvato in: {args.output_dir}")
        print(ev["classification_report_text"])

    elif args.command == "evaluate":
        report = evaluate_saved_model_on_hsol(
            model_dir=args.model_dir,
            hsol_csv=args.hsol_csv,
            batch_size=args.batch_size,
            max_length=args.max_length,
            sample_size=args.sample_size,
        )
        print(report["classification_report_text"])
        print("Confusion Matrix:", report["confusion_matrix"])

    elif args.command == "predict-imdb":
        tokenizer, model, device = load_trained_abuse_model(args.model_dir)
        reviews_pred = None
        sentences_pred = None
        resume = not args.no_resume

        if args.level in ("reviews", "both"):
            reviews_pred = predict_abuse_on_parquet(
                input_parquet=args.processed_dir / "imdb_reviews_clean.parquet",
                output_parquet=args.processed_dir / "abuse_reviews.parquet",
                text_column="review_text",
                id_columns=["review_id", "movie_id", "rating", "rating_band"],
                model_dir=args.model_dir,
                chunk_size=args.chunk_size,
                batch_size=args.batch_size,
                max_length=args.max_length,
                sample_size=args.sample_reviews,
                resume=resume,
                tokenizer=tokenizer,
                model=model,
                device=device,
            )

        if args.level in ("sentences", "both"):
            sentences_pred = predict_abuse_on_parquet(
                input_parquet=args.processed_dir / "imdb_sentences.parquet",
                output_parquet=args.processed_dir / "abuse_sentences.parquet",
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
                batch_size=args.batch_size,
                max_length=args.max_length,
                sample_size=args.sample_sentences,
                resume=resume,
                tokenizer=tokenizer,
                model=model,
                device=device,
            )

        summary = summarize_abuse_predictions(reviews_pred, sentences_pred)
        summary_path = args.processed_dir / "abuse_summary.json"
        summary_path.write_text(
            json.dumps(summary, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        print(json.dumps(summary, indent=2, ensure_ascii=False))
        print(f"Riepilogo salvato in: {summary_path}")

    elif args.command == "predict-text":
        tokenizer, model, device = load_trained_abuse_model(args.model_dir)
        preds = predict_texts(
            args.text,
            tokenizer=tokenizer,
            model=model,
            device=device,
            batch_size=min(len(args.text), 16),
            max_length=args.max_length,
        )
        for text, row in zip(args.text, preds.itertuples(index=False)):
            print(f"\nTesto: {text}")
            print(f"  Pulito (paper): {preprocess_text(text)}")
            print(
                f"  -> Classe: {row.abuse_label} (confidenza: {row.abuse_confidence:.4f}) | "
                f"P(Hate)={row.prob_hate_speech:.4f}, "
                f"P(Offensive)={row.prob_offensive_language:.4f}, "
                f"P(Neither)={row.prob_neither:.4f}"
            )


if __name__ == "__main__":
    main()
