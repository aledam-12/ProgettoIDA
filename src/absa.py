"""Task 4 — Aspect-Based Sentiment Analysis (BART-large-MNLI + polarità ibrida).

Architettura:
- Subtask 4.1 (fedele a `paper_reference/aspect_classification/classification.py`):
  estrazione multi-label dei 5 aspetti cinematografici (`Storyline`, `Acting`,
  `Cinematography`, `Soundtrack`, `Rewatchability`) tramite `facebook/bart-large-mnli`
  con template `"This example is {}."`, softmax 2-classi `[contradiction, entailment]`
  identico a Hugging Face `zero-shot-classification(multi_label=True)` e soglia `> 0.3`.
- Subtask 4.2 (contributo originale — polarità ibrida per singolo aspetto):
  - frasi con 1 solo aspetto rilevato -> `cardiffnlp/twitter-roberta-base-sentiment-latest`
    (già usato dal paper in `BERTsentiment.py`), 3 classi native (`positive`/`negative`/`neutral`);
  - frasi con >=2 aspetti rilevati -> `facebook/bart-large-mnli` con ipotesi mirate per
    ciascun aspetto (`"The sentiment towards the {aspect} is {polarity}."`), così da
    distinguere giudizi opposti anche all'interno della stessa frase.
- Subtask 4.3:
  - supporto sia a campionamento stratificato per `review_id`/rating (mantenendo integre
    tutte le frasi delle recensioni campionate) sia all'esecuzione completa con
    checkpointing incrementale riprendibile su disco;
  - aggregazione automatica frase -> recensione (`absa_reviews_agg.parquet`) con flag
    `has_mixed_aspect_polarity`;
  - modalità dedicata per replicare l'estrazione aspetti del paper sulle intere recensioni.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import train_test_split
from torch import nn
from tqdm.auto import tqdm
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from src.config import (
    ABSA_ASPECT_THRESHOLD,
    BART_ZERO_SHOT_MODEL,
    CHECKPOINTS_DIR,
    MOVIE_ASPECTS,
    PROCESSED_DATA_DIR,
    ROBERTA_SENTIMENT_MODEL,
    SENTIMENT_POLARITIES,
)

ASPECT_HYPOTHESIS_TEMPLATE = "This example is {}."
POLARITY_HYPOTHESIS_TEMPLATE = "The sentiment towards the {aspect} is {polarity}."


def _resolve_nli_label_ids(model: nn.Module) -> tuple[int, int]:
    """Ricava `(contradiction_id, entailment_id)` dalla config del modello NLI."""
    label2id = {str(k).lower(): int(v) for k, v in getattr(model.config, "label2id", {}).items()}
    if "contradiction" in label2id and "entailment" in label2id:
        return label2id["contradiction"], label2id["entailment"]
    # Default MNLI / BART-large-MNLI: 0=contradiction, 1=neutral, 2=entailment
    return 0, 2


def _resolve_sentiment_id2label(model: nn.Module) -> dict[int, str]:
    """Ricava la mappa `{id: 'negative'|'neutral'|'positive'}` dal modello RoBERTa sentiment."""
    id2label = getattr(model.config, "id2label", None) or {}
    mapped: dict[int, str] = {}
    for k, v in id2label.items():
        name = str(v).lower()
        if "neg" in name:
            mapped[int(k)] = "negative"
        elif "pos" in name:
            mapped[int(k)] = "positive"
        elif "neu" in name:
            mapped[int(k)] = "neutral"
    if len(mapped) == 3:
        return mapped
    return {0: "negative", 1: "neutral", 2: "positive"}


def load_nli_model(
    model_name: str = BART_ZERO_SHOT_MODEL,
    device: str | None = None,
    local_files_only: bool = False,
) -> tuple[Any, nn.Module, torch.device]:
    """Carica il modello NLI zero-shot (`facebook/bart-large-mnli`) in `fp16` su CUDA."""
    target_device = torch.device(
        device if device is not None else ("cuda" if torch.cuda.is_available() else "cpu")
    )
    tokenizer = AutoTokenizer.from_pretrained(model_name, local_files_only=local_files_only)
    dtype = torch.float16 if target_device.type == "cuda" else torch.float32
    model = AutoModelForSequenceClassification.from_pretrained(
        model_name,
        local_files_only=local_files_only,
        dtype=dtype,
    )
    model.to(target_device)
    model.eval()
    return tokenizer, model, target_device


def load_sentiment_model(
    model_name: str = ROBERTA_SENTIMENT_MODEL,
    device: str | None = None,
    local_files_only: bool = False,
) -> tuple[Any, nn.Module, torch.device]:
    """Carica il modello di sentiment 3-classi (`twitter-roberta-base-sentiment-latest`)."""
    target_device = torch.device(
        device if device is not None else ("cuda" if torch.cuda.is_available() else "cpu")
    )
    tokenizer = AutoTokenizer.from_pretrained(model_name, local_files_only=local_files_only)
    dtype = torch.float16 if target_device.type == "cuda" else torch.float32
    model = AutoModelForSequenceClassification.from_pretrained(
        model_name,
        local_files_only=local_files_only,
        dtype=dtype,
    )
    model.to(target_device)
    model.eval()
    return tokenizer, model, target_device


def score_nli_pairs(
    premises: list[str],
    hypotheses: list[str],
    tokenizer: Any,
    model: nn.Module,
    device: torch.device,
    batch_size: int = 64,
    max_length: int = 128,
    show_progress: bool = False,
    progress_desc: str = "BART NLI",
) -> np.ndarray:
    """Calcola `P(entailment)` vs `contradiction` (formula esatta di HF zero-shot multi_label)."""
    n = len(premises)
    if n == 0:
        return np.zeros((0,), dtype=np.float32)

    contradiction_id, entailment_id = _resolve_nli_label_ids(model)
    order = sorted(range(n), key=lambda i: len(premises[i]) + len(hypotheses[i]))
    scores_out = np.zeros((n,), dtype=np.float32)
    use_fp16 = device.type == "cuda"

    iterator = range(0, n, batch_size)
    if show_progress:
        iterator = tqdm(iterator, desc=progress_desc, unit="batch")

    model.eval()
    with torch.inference_mode():
        for start in iterator:
            batch_idx = order[start : start + batch_size]
            batch_p = [premises[i] for i in batch_idx]
            batch_h = [hypotheses[i] for i in batch_idx]

            encoded = tokenizer(
                batch_p,
                batch_h,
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

            # Formula esatta di Hugging Face ZeroShotClassificationPipeline con multi_label=True:
            # softmax sui soli 2 logit [contradiction, entailment] e probabilità di entailment.
            entail_contra = logits.float()[:, [contradiction_id, entailment_id]]
            probs = torch.softmax(entail_contra, dim=-1)[:, 1].cpu().numpy()

            for local_i, orig_i in enumerate(batch_idx):
                scores_out[orig_i] = probs[local_i]

    return scores_out


def score_aspects_nli(
    texts: list[str],
    tokenizer: Any,
    model: nn.Module,
    device: torch.device,
    aspects: tuple[str, ...] = MOVIE_ASPECTS,
    batch_size: int = 64,
    max_length: int = 128,
    show_progress: bool = False,
) -> np.ndarray:
    """Restituisce matrice `(N, 5)` di score Zero-Shot per i 5 aspetti del paper."""
    n = len(texts)
    k = len(aspects)
    if n == 0:
        return np.zeros((0, k), dtype=np.float32)

    hypotheses_per_aspect = [ASPECT_HYPOTHESIS_TEMPLATE.format(a) for a in aspects]
    premises = [t for t in texts for _ in range(k)]
    hypotheses = [h for _ in range(n) for h in hypotheses_per_aspect]

    flat_scores = score_nli_pairs(
        premises=premises,
        hypotheses=hypotheses,
        tokenizer=tokenizer,
        model=model,
        device=device,
        batch_size=batch_size,
        max_length=max_length,
        show_progress=show_progress,
        progress_desc="ABSA aspects (BART-MNLI)",
    )
    return flat_scores.reshape(n, k)


def predict_roberta_sentiment(
    texts: list[str],
    tokenizer: Any,
    model: nn.Module,
    device: torch.device,
    batch_size: int = 128,
    max_length: int = 128,
    show_progress: bool = False,
) -> list[tuple[str, float]]:
    """Classifica la polarità 3-classi (`positive`, `negative`, `neutral`) con RoBERTa."""
    n = len(texts)
    if n == 0:
        return []

    id2label = _resolve_sentiment_id2label(model)
    order = sorted(range(n), key=lambda i: len(texts[i]))
    results: list[tuple[str, float]] = [("neutral", 0.0)] * n
    use_fp16 = device.type == "cuda"

    iterator = range(0, n, batch_size)
    if show_progress:
        iterator = tqdm(iterator, desc="ABSA polarity (RoBERTa)", unit="batch")

    model.eval()
    with torch.inference_mode():
        for start in iterator:
            batch_idx = order[start : start + batch_size]
            batch_texts = [texts[i] for i in batch_idx]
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

            probs = torch.softmax(logits.float(), dim=-1).cpu().numpy()
            pred_ids = np.argmax(probs, axis=-1)
            confs = np.max(probs, axis=-1)

            for local_i, orig_i in enumerate(batch_idx):
                results[orig_i] = (id2label[int(pred_ids[local_i])], round(float(confs[local_i]), 4))

    return results


def predict_bart_aspect_polarity(
    text_aspect_pairs: list[tuple[str, str]],
    tokenizer: Any,
    model: nn.Module,
    device: torch.device,
    batch_size: int = 64,
    max_length: int = 128,
    show_progress: bool = False,
) -> list[tuple[str, float]]:
    """Determina la polarità mirata per ciascuna coppia `(testo, aspetto)` via BART-MNLI."""
    m = len(text_aspect_pairs)
    if m == 0:
        return []

    polarities = SENTIMENT_POLARITIES  # ("positive", "negative", "neutral")
    premises: list[str] = []
    hypotheses: list[str] = []
    for text, aspect in text_aspect_pairs:
        for pol in polarities:
            premises.append(text)
            hypotheses.append(POLARITY_HYPOTHESIS_TEMPLATE.format(aspect=aspect.lower(), polarity=pol))

    flat_scores = score_nli_pairs(
        premises=premises,
        hypotheses=hypotheses,
        tokenizer=tokenizer,
        model=model,
        device=device,
        batch_size=batch_size,
        max_length=max_length,
        show_progress=show_progress,
        progress_desc="ABSA polarity (BART-NLI multi-aspect)",
    )
    mat = flat_scores.reshape(m, len(polarities))

    results: list[tuple[str, float]] = []
    for row_scores in mat:
        denom = float(row_scores.sum())
        norm = row_scores / denom if denom > 0 else np.full(len(polarities), 1.0 / len(polarities))
        best_idx = int(np.argmax(norm))
        results.append((polarities[best_idx], round(float(norm[best_idx]), 4)))
    return results


def run_absa_on_texts(
    texts: list[str],
    nli_tokenizer: Any,
    nli_model: nn.Module,
    device: torch.device,
    sentiment_tokenizer: Any | None = None,
    sentiment_model: nn.Module | None = None,
    aspects: tuple[str, ...] = MOVIE_ASPECTS,
    threshold: float = ABSA_ASPECT_THRESHOLD,
    polarity_mode: str = "hybrid",
    nli_batch_size: int = 64,
    sentiment_batch_size: int = 128,
    max_length: int = 128,
    show_progress: bool = False,
) -> pd.DataFrame:
    """Esegue ABSA completo (5 aspetti + polarità per aspetto) su una lista di testi."""
    if polarity_mode not in ("hybrid", "bart", "roberta"):
        raise ValueError(f"polarity_mode non valido: {polarity_mode}")

    n = len(texts)
    aspect_cols_low = [a.lower() for a in aspects]
    if n == 0:
        cols = (
            [f"score_{a}" for a in aspect_cols_low]
            + ["detected_aspects", "num_aspects", "target_dict"]
            + [f"polarity_{a}" for a in aspect_cols_low]
            + ["aspect_polarities_json", "polarity_backend", "has_mixed_polarity_in_sentence"]
        )
        return pd.DataFrame(columns=cols)

    # 1. Estrazione 5 aspetti fedele al paper (BART-large-MNLI, score > 0.3)
    aspect_scores = score_aspects_nli(
        texts=texts,
        tokenizer=nli_tokenizer,
        model=nli_model,
        device=device,
        aspects=aspects,
        batch_size=nli_batch_size,
        max_length=max_length,
        show_progress=show_progress,
    )

    detected_per_row: list[list[tuple[str, float]]] = []
    for row_i in range(n):
        active = [
            (aspects[a_i], round(float(aspect_scores[row_i, a_i]), 4))
            for a_i in range(len(aspects))
            if float(aspect_scores[row_i, a_i]) > threshold
        ]
        active.sort(key=lambda x: x[1], reverse=True)
        detected_per_row.append(active)

    # 2. Routing polarità per singolo aspetto
    roberta_row_indices: list[int] = []
    bart_pairs: list[tuple[str, str]] = []
    bart_pair_owners: list[tuple[int, str]] = []
    row_backends: list[str] = ["none"] * n

    use_roberta = sentiment_tokenizer is not None and sentiment_model is not None

    for row_i, active in enumerate(detected_per_row):
        if len(active) == 0:
            row_backends[row_i] = "none"
        elif polarity_mode == "roberta" or (polarity_mode == "hybrid" and len(active) == 1):
            if use_roberta:
                roberta_row_indices.append(row_i)
                row_backends[row_i] = "roberta"
            else:
                row_backends[row_i] = "bart_nli"
                for aspect_name, _ in active:
                    bart_pairs.append((texts[row_i], aspect_name))
                    bart_pair_owners.append((row_i, aspect_name))
        else:
            row_backends[row_i] = "bart_nli"
            for aspect_name, _ in active:
                bart_pairs.append((texts[row_i], aspect_name))
                bart_pair_owners.append((row_i, aspect_name))

    # Mappa row_i -> {aspect_name: (polarity, confidence)}
    polarities_by_row: list[dict[str, tuple[str, float]]] = [{} for _ in range(n)]

    if roberta_row_indices and use_roberta:
        rob_texts = [texts[i] for i in roberta_row_indices]
        rob_preds = predict_roberta_sentiment(
            texts=rob_texts,
            tokenizer=sentiment_tokenizer,
            model=sentiment_model,
            device=device,
            batch_size=sentiment_batch_size,
            max_length=max_length,
            show_progress=show_progress,
        )
        for row_i, (pol, conf) in zip(roberta_row_indices, rob_preds):
            for aspect_name, _ in detected_per_row[row_i]:
                polarities_by_row[row_i][aspect_name] = (pol, conf)

    if bart_pairs:
        bart_preds = predict_bart_aspect_polarity(
            text_aspect_pairs=bart_pairs,
            tokenizer=nli_tokenizer,
            model=nli_model,
            device=device,
            batch_size=nli_batch_size,
            max_length=max_length,
            show_progress=show_progress,
        )
        for (row_i, aspect_name), (pol, conf) in zip(bart_pair_owners, bart_preds):
            polarities_by_row[row_i][aspect_name] = (pol, conf)

    # 3. Assemblaggio DataFrame finale
    data: dict[str, Any] = {}
    for a_i, a_low in enumerate(aspect_cols_low):
        data[f"score_{a_low}"] = np.round(aspect_scores[:, a_i], 4)

    detected_str: list[str] = []
    num_aspects: list[int] = []
    target_dicts: list[str] = []
    pol_cols: dict[str, list[str | None]] = {a_low: [] for a_low in aspect_cols_low}
    aspect_pol_json: list[str] = []
    mixed_flags: list[bool] = []

    for row_i in range(n):
        active = detected_per_row[row_i]
        detected_str.append("|".join(a for a, _ in active))
        num_aspects.append(len(active))
        target_dicts.append(str({a: sc for a, sc in active}))

        row_pol_map = polarities_by_row[row_i]
        rich_dict: dict[str, dict[str, Any]] = {}
        seen_pols: set[str] = set()

        for a_name, sc in active:
            pol, conf = row_pol_map.get(a_name, ("neutral", 0.0))
            seen_pols.add(pol)
            rich_dict[a_name] = {"score": sc, "polarity": pol, "confidence": conf}

        for a_name, a_low in zip(aspects, aspect_cols_low):
            if a_name in row_pol_map:
                pol_cols[a_low].append(row_pol_map[a_name][0])
            else:
                pol_cols[a_low].append(None)

        aspect_pol_json.append(json.dumps(rich_dict, ensure_ascii=False))
        mixed_flags.append("positive" in seen_pols and "negative" in seen_pols)

    data["detected_aspects"] = detected_str
    data["num_aspects"] = num_aspects
    data["target_dict"] = target_dicts
    for a_low in aspect_cols_low:
        data[f"polarity_{a_low}"] = pol_cols[a_low]
    data["aspect_polarities_json"] = aspect_pol_json
    data["polarity_backend"] = row_backends
    data["has_mixed_polarity_in_sentence"] = mixed_flags

    return pd.DataFrame(data)


def select_stratified_review_ids(
    reviews_parquet: Path,
    n_reviews: int,
    random_state: int = 42,
) -> list[int]:
    """Seleziona `n_reviews` recensioni stratificate per `rating` (1..10) in modo riproducibile."""
    rev_df = pd.read_parquet(reviews_parquet, columns=["review_id", "rating"])
    if n_reviews >= len(rev_df):
        return rev_df["review_id"].astype(int).tolist()

    sampled, _ = train_test_split(
        rev_df,
        train_size=n_reviews,
        random_state=random_state,
        stratify=rev_df["rating"],
    )
    return sorted(sampled["review_id"].astype(int).tolist())


def aggregate_absa_to_reviews(
    sentences_absa_df: pd.DataFrame,
    aspects: tuple[str, ...] = MOVIE_ASPECTS,
) -> pd.DataFrame:
    """Aggrega i risultati ABSA da livello frase a livello di singola recensione."""
    aspect_cols_low = [a.lower() for a in aspects]
    if len(sentences_absa_df) == 0:
        return pd.DataFrame(
            columns=[
                "review_id",
                "movie_id",
                "rating",
                "rating_band",
                "total_sentences",
                "sentences_with_aspects",
                "detected_aspects_review",
                "num_aspects_review",
                "has_mixed_aspect_polarity",
            ]
        )

    rows: list[dict[str, Any]] = []
    for review_id, grp in sentences_absa_df.groupby("review_id", sort=True):
        first = grp.iloc[0]
        rec: dict[str, Any] = {
            "review_id": int(review_id),
            "movie_id": str(first["movie_id"]),
            "rating": int(first["rating"]),
            "rating_band": str(first["rating_band"]),
            "total_sentences": int(len(grp)),
            "sentences_with_aspects": int((grp["num_aspects"] > 0).sum()),
        }

        mentioned_aspects: list[str] = []
        any_pos = False
        any_neg = False

        for a_name, a_low in zip(aspects, aspect_cols_low):
            pol_series = grp[f"polarity_{a_low}"].dropna()
            mentions = int(len(pol_series))
            rec[f"mentions_{a_low}"] = mentions
            rec[f"max_score_{a_low}"] = round(float(grp[f"score_{a_low}"].max()), 4)

            pos_c = int((pol_series == "positive").sum())
            neg_c = int((pol_series == "negative").sum())
            neu_c = int((pol_series == "neutral").sum())
            rec[f"pos_{a_low}"] = pos_c
            rec[f"neg_{a_low}"] = neg_c
            rec[f"neu_{a_low}"] = neu_c

            if pos_c > 0:
                any_pos = True
            if neg_c > 0:
                any_neg = True

            if mentions == 0:
                dom = None
            else:
                mentioned_aspects.append(a_name)
                if pos_c > neg_c and pos_c >= neu_c:
                    dom = "positive"
                elif neg_c > pos_c and neg_c >= neu_c:
                    dom = "negative"
                elif pos_c == neg_c and pos_c > 0:
                    dom = "mixed"
                else:
                    dom = "neutral"
            rec[f"review_polarity_{a_low}"] = dom

        rec["detected_aspects_review"] = "|".join(mentioned_aspects)
        rec["num_aspects_review"] = len(mentioned_aspects)
        rec["has_mixed_aspect_polarity"] = bool(any_pos and any_neg)
        rows.append(rec)

    return pd.DataFrame(rows)


def run_absa_on_sentences_parquet(
    sentences_parquet: Path,
    reviews_parquet: Path,
    output_sentences_parquet: Path,
    output_reviews_agg_parquet: Path,
    checkpoint_dir: Path | None = None,
    stratified_reviews: int | None = None,
    polarity_mode: str = "hybrid",
    threshold: float = ABSA_ASPECT_THRESHOLD,
    chunk_size: int = 20_000,
    nli_batch_size: int = 64,
    sentiment_batch_size: int = 128,
    max_length: int = 128,
    resume: bool = True,
    random_state: int = 42,
    local_files_only: bool = False,
    nli_tokenizer: Any | None = None,
    nli_model: nn.Module | None = None,
    sentiment_tokenizer: Any | None = None,
    sentiment_model: nn.Module | None = None,
    device: torch.device | None = None,
    show_progress: bool = True,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Esegue ABSA su `imdb_sentences.parquet` (completo o stratificato per review_id) con checkpoint."""
    if not sentences_parquet.exists():
        raise FileNotFoundError(f"File frasi non trovato: {sentences_parquet}")

    id_cols = ["sentence_id", "review_id", "movie_id", "rating", "rating_band", "sentence_idx"]
    df = pd.read_parquet(sentences_parquet, columns=[*id_cols, "sentence_text"])

    if stratified_reviews is not None:
        selected_ids = set(
            select_stratified_review_ids(
                reviews_parquet=reviews_parquet,
                n_reviews=stratified_reviews,
                random_state=random_state,
            )
        )
        df = df[df["review_id"].isin(selected_ids)].reset_index(drop=True)

    if nli_tokenizer is None or nli_model is None or device is None:
        nli_tokenizer, nli_model, device = load_nli_model(local_files_only=local_files_only)

    if polarity_mode in ("hybrid", "roberta") and (sentiment_tokenizer is None or sentiment_model is None):
        sentiment_tokenizer, sentiment_model, _ = load_sentiment_model(
            device=str(device), local_files_only=local_files_only
        )

    ckpt_dir = checkpoint_dir or (CHECKPOINTS_DIR / output_sentences_parquet.stem)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    output_sentences_parquet.parent.mkdir(parents=True, exist_ok=True)
    output_reviews_agg_parquet.parent.mkdir(parents=True, exist_ok=True)

    total_rows = len(df)
    num_chunks = (total_rows + chunk_size - 1) // chunk_size
    chunk_frames: list[pd.DataFrame] = []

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
        preds = run_absa_on_texts(
            texts=chunk_slice["sentence_text"].astype(str).tolist(),
            nli_tokenizer=nli_tokenizer,
            nli_model=nli_model,
            device=device,
            sentiment_tokenizer=sentiment_tokenizer,
            sentiment_model=sentiment_model,
            threshold=threshold,
            polarity_mode=polarity_mode,
            nli_batch_size=nli_batch_size,
            sentiment_batch_size=sentiment_batch_size,
            max_length=max_length,
            show_progress=show_progress,
        )
        merged = pd.concat([chunk_slice[id_cols], preds], axis=1)
        merged.to_parquet(chunk_file, index=False)
        chunk_frames.append(merged)

    sentences_absa = pd.concat(chunk_frames, ignore_index=True) if chunk_frames else pd.DataFrame()
    sentences_absa.to_parquet(output_sentences_parquet, index=False)

    reviews_agg = aggregate_absa_to_reviews(sentences_absa)
    reviews_agg.to_parquet(output_reviews_agg_parquet, index=False)
    return sentences_absa, reviews_agg


def run_paper_aspects_on_reviews_parquet(
    reviews_parquet: Path,
    output_parquet: Path,
    checkpoint_dir: Path | None = None,
    threshold: float = ABSA_ASPECT_THRESHOLD,
    chunk_size: int = 10_000,
    batch_size: int = 32,
    max_length: int = 256,
    sample_reviews: int | None = None,
    resume: bool = True,
    random_state: int = 42,
    local_files_only: bool = False,
    nli_tokenizer: Any | None = None,
    nli_model: nn.Module | None = None,
    device: torch.device | None = None,
    show_progress: bool = True,
) -> pd.DataFrame:
    """Replica `paper_reference/aspect_classification/classification.py` sulle intere recensioni."""
    id_cols = ["review_id", "movie_id", "rating", "rating_band"]
    df = pd.read_parquet(reviews_parquet, columns=[*id_cols, "review_text"])
    if sample_reviews is not None and sample_reviews < len(df):
        selected = set(select_stratified_review_ids(reviews_parquet, sample_reviews, random_state))
        df = df[df["review_id"].isin(selected)].reset_index(drop=True)

    if nli_tokenizer is None or nli_model is None or device is None:
        nli_tokenizer, nli_model, device = load_nli_model(local_files_only=local_files_only)

    ckpt_dir = checkpoint_dir or (CHECKPOINTS_DIR / output_parquet.stem)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    output_parquet.parent.mkdir(parents=True, exist_ok=True)

    total_rows = len(df)
    num_chunks = (total_rows + chunk_size - 1) // chunk_size
    chunk_frames: list[pd.DataFrame] = []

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
        scores = score_aspects_nli(
            texts=chunk_slice["review_text"].astype(str).tolist(),
            tokenizer=nli_tokenizer,
            model=nli_model,
            device=device,
            batch_size=batch_size,
            max_length=max_length,
            show_progress=show_progress,
        )
        out_cols: dict[str, Any] = {}
        for i, a in enumerate(MOVIE_ASPECTS):
            out_cols[f"score_{a.lower()}"] = np.round(scores[:, i], 4)

        targets, detected, counts = [], [], []
        for row_i in range(len(chunk_slice)):
            active = sorted(
                [
                    (MOVIE_ASPECTS[a_i], round(float(scores[row_i, a_i]), 4))
                    for a_i in range(len(MOVIE_ASPECTS))
                    if float(scores[row_i, a_i]) > threshold
                ],
                key=lambda x: x[1],
                reverse=True,
            )
            targets.append(str({a: sc for a, sc in active}))
            detected.append("|".join(a for a, _ in active))
            counts.append(len(active))

        out_cols["detected_aspects"] = detected
        out_cols["num_aspects"] = counts
        out_cols["target_dict"] = targets

        merged = pd.concat([chunk_slice[id_cols], pd.DataFrame(out_cols)], axis=1)
        merged.to_parquet(chunk_file, index=False)
        chunk_frames.append(merged)

    result = pd.concat(chunk_frames, ignore_index=True) if chunk_frames else pd.DataFrame()
    result.to_parquet(output_parquet, index=False)
    return result


def summarize_absa_predictions(
    sentences_absa_df: pd.DataFrame,
    reviews_agg_df: pd.DataFrame | None = None,
    aspects: tuple[str, ...] = MOVIE_ASPECTS,
) -> dict[str, Any]:
    """Produce il riepilogo JSON con distribuzioni di aspetti e polarità (globale, rating, fascia)."""
    total_s = len(sentences_absa_df)
    if total_s == 0:
        return {"sentences": {"total": 0}}

    aspect_stats: dict[str, dict[str, Any]] = {}
    for a in aspects:
        a_low = a.lower()
        pols = sentences_absa_df[f"polarity_{a_low}"].dropna()
        n_m = len(pols)
        aspect_stats[a] = {
            "sentence_mentions": int(n_m),
            "sentence_mention_pct": round(n_m / total_s * 100, 3),
            "positive_pct": round(float((pols == "positive").mean() * 100), 3) if n_m else 0.0,
            "negative_pct": round(float((pols == "negative").mean() * 100), 3) if n_m else 0.0,
            "neutral_pct": round(float((pols == "neutral").mean() * 100), 3) if n_m else 0.0,
        }

    backend_counts = {
        str(k): int(v) for k, v in sentences_absa_df["polarity_backend"].value_counts().items()
    }

    by_band: dict[str, dict[str, Any]] = {}
    if "rating_band" in sentences_absa_df.columns:
        for band, grp in sentences_absa_df.groupby("rating_band"):
            band_aspects: dict[str, dict[str, float]] = {}
            for a in aspects:
                pols = grp[f"polarity_{a.lower()}"].dropna()
                n_m = len(pols)
                band_aspects[a] = {
                    "mentions": int(n_m),
                    "positive_pct": round(float((pols == "positive").mean() * 100), 2) if n_m else 0.0,
                    "negative_pct": round(float((pols == "negative").mean() * 100), 2) if n_m else 0.0,
                    "neutral_pct": round(float((pols == "neutral").mean() * 100), 2) if n_m else 0.0,
                }
            by_band[str(band)] = {"total_sentences": int(len(grp)), "aspects": band_aspects}

    summary: dict[str, Any] = {
        "sentences": {
            "total": int(total_s),
            "sentences_with_at_least_one_aspect_pct": round(
                float((sentences_absa_df["num_aspects"] > 0).mean() * 100), 3
            ),
            "avg_aspects_per_sentence": round(float(sentences_absa_df["num_aspects"].mean()), 3),
            "mixed_polarity_in_sentence_pct": round(
                float(sentences_absa_df["has_mixed_polarity_in_sentence"].mean() * 100), 3
            ),
            "polarity_backend_counts": backend_counts,
            "by_aspect": aspect_stats,
            "by_rating_band": by_band,
        }
    }

    if reviews_agg_df is not None and len(reviews_agg_df) > 0:
        n_r = len(reviews_agg_df)
        rev_aspects: dict[str, dict[str, Any]] = {}
        for a in aspects:
            a_low = a.lower()
            doms = reviews_agg_df[f"review_polarity_{a_low}"].dropna()
            n_m = len(doms)
            rev_aspects[a] = {
                "reviews_mentioning": int(n_m),
                "reviews_mentioning_pct": round(n_m / n_r * 100, 3),
                "positive_pct": round(float((doms == "positive").mean() * 100), 3) if n_m else 0.0,
                "negative_pct": round(float((doms == "negative").mean() * 100), 3) if n_m else 0.0,
                "neutral_pct": round(float((doms == "neutral").mean() * 100), 3) if n_m else 0.0,
                "mixed_pct": round(float((doms == "mixed").mean() * 100), 3) if n_m else 0.0,
            }

        summary["reviews_aggregated"] = {
            "total_reviews": int(n_r),
            "reviews_with_at_least_one_aspect_pct": round(
                float((reviews_agg_df["num_aspects_review"] > 0).mean() * 100), 3
            ),
            "reviews_with_mixed_aspect_polarity_pct": round(
                float(reviews_agg_df["has_mixed_aspect_polarity"].mean() * 100), 3
            ),
            "by_aspect": rev_aspects,
        }

    return summary


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Task 4 — Aspect-Based Sentiment Analysis (BART-large-MNLI + polarità ibrida)."
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_s = sub.add_parser(
        "predict-sentences",
        help="Esegue ABSA sulle frasi IMDb (completo o stratificato per review_id) e aggrega a recensione.",
    )
    p_s.add_argument("--processed-dir", type=Path, default=PROCESSED_DATA_DIR)
    p_s.add_argument("--output-prefix", type=str, default="absa")
    p_s.add_argument("--stratified-reviews", type=int, default=None)
    p_s.add_argument("--polarity-mode", choices=("hybrid", "bart", "roberta"), default="hybrid")
    p_s.add_argument("--threshold", type=float, default=ABSA_ASPECT_THRESHOLD)
    p_s.add_argument("--chunk-size", type=int, default=20_000)
    p_s.add_argument("--nli-batch-size", type=int, default=64)
    p_s.add_argument("--sentiment-batch-size", type=int, default=128)
    p_s.add_argument("--max-length", type=int, default=128)
    p_s.add_argument("--no-resume", action="store_true")
    p_s.add_argument("--local-files-only", action="store_true")

    p_r = sub.add_parser(
        "predict-reviews-paper",
        help="Replica classification.py del paper (solo 5 aspetti) sulle intere recensioni IMDb.",
    )
    p_r.add_argument("--processed-dir", type=Path, default=PROCESSED_DATA_DIR)
    p_r.add_argument("--output-name", type=str, default="absa_reviews_paper.parquet")
    p_r.add_argument("--stratified-reviews", type=int, default=None)
    p_r.add_argument("--threshold", type=float, default=ABSA_ASPECT_THRESHOLD)
    p_r.add_argument("--chunk-size", type=int, default=10_000)
    p_r.add_argument("--batch-size", type=int, default=32)
    p_r.add_argument("--max-length", type=int, default=256)
    p_r.add_argument("--no-resume", action="store_true")
    p_r.add_argument("--local-files-only", action="store_true")

    p_t = sub.add_parser("predict-text", help="Test ABSA interattivo su una o più frasi da terminale.")
    p_t.add_argument("--text", action="append", required=True)
    p_t.add_argument("--polarity-mode", choices=("hybrid", "bart", "roberta"), default="hybrid")
    p_t.add_argument("--threshold", type=float, default=ABSA_ASPECT_THRESHOLD)
    p_t.add_argument("--max-length", type=int, default=128)
    p_t.add_argument("--local-files-only", action="store_true")

    return parser


def main(argv: Iterable[str] | None = None) -> None:
    parser = build_arg_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)

    if args.command == "predict-sentences":
        suffix = f"_strat{args.stratified_reviews}" if args.stratified_reviews is not None else ""
        out_sent = args.processed_dir / f"{args.output_prefix}_sentences{suffix}.parquet"
        out_rev = args.processed_dir / f"{args.output_prefix}_reviews_agg{suffix}.parquet"
        out_sum = args.processed_dir / f"{args.output_prefix}_summary{suffix}.json"

        sent_df, rev_df = run_absa_on_sentences_parquet(
            sentences_parquet=args.processed_dir / "imdb_sentences.parquet",
            reviews_parquet=args.processed_dir / "imdb_reviews_clean.parquet",
            output_sentences_parquet=out_sent,
            output_reviews_agg_parquet=out_rev,
            stratified_reviews=args.stratified_reviews,
            polarity_mode=args.polarity_mode,
            threshold=args.threshold,
            chunk_size=args.chunk_size,
            nli_batch_size=args.nli_batch_size,
            sentiment_batch_size=args.sentiment_batch_size,
            max_length=args.max_length,
            resume=not args.no_resume,
            local_files_only=args.local_files_only,
        )
        summary = summarize_absa_predictions(sent_df, rev_df)
        out_sum.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print(json.dumps(summary, indent=2, ensure_ascii=False))
        print(f"Salvati:\n  - {out_sent}\n  - {out_rev}\n  - {out_sum}")

    elif args.command == "predict-reviews-paper":
        out_path = args.processed_dir / args.output_name
        df = run_paper_aspects_on_reviews_parquet(
            reviews_parquet=args.processed_dir / "imdb_reviews_clean.parquet",
            output_parquet=out_path,
            threshold=args.threshold,
            chunk_size=args.chunk_size,
            batch_size=args.batch_size,
            max_length=args.max_length,
            sample_reviews=args.stratified_reviews,
            resume=not args.no_resume,
            local_files_only=args.local_files_only,
        )
        print(f"Estrazione aspetti stile paper completata: {len(df):,} recensioni -> {out_path}")

    elif args.command == "predict-text":
        nli_tok, nli_mdl, dev = load_nli_model(local_files_only=args.local_files_only)
        sent_tok, sent_mdl = None, None
        if args.polarity_mode in ("hybrid", "roberta"):
            sent_tok, sent_mdl, _ = load_sentiment_model(
                device=str(dev), local_files_only=args.local_files_only
            )

        preds = run_absa_on_texts(
            texts=args.text,
            nli_tokenizer=nli_tok,
            nli_model=nli_mdl,
            device=dev,
            sentiment_tokenizer=sent_tok,
            sentiment_model=sent_mdl,
            threshold=args.threshold,
            polarity_mode=args.polarity_mode,
            max_length=args.max_length,
        )
        for text, row in zip(args.text, preds.itertuples(index=False)):
            print(f"\nTesto: {text}")
            print(f"  Aspetti (> {args.threshold}): {row.target_dict}")
            print(f"  Polarità per aspetto ({row.polarity_backend}): {row.aspect_polarities_json}")
            print(f"  Polarità mista nella frase: {row.has_mixed_polarity_in_sentence}")


if __name__ == "__main__":
    main()
