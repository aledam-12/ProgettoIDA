"""Task 7 — Validazione Manuale Cross-Domain su campione stratificato IMDb.

Fornisce l'intera pipeline di validazione umana sulle porzioni testuali IMDb:
1. `extract_validation_sample`: seleziona un campione stratificato riproducibile su 4 strati
   bilanciati (offese in rating bassi, offese in rating alti, testi puliti con aspetti e
   testi puliti senza aspetti/misti) generando un template CSV *blind* (privo delle predizioni
   dei modelli) e la chiave di riferimento Parquet.
2. `evaluate_manual_annotations`: confronta le annotazioni manuali con i 3 modelli su
   4 dimensioni (linguaggio offensivo/d'odio, emozioni, identificazione 5 aspetti con
   confronto soglia 0.3 vs 0.5, polarità per aspetto), calcolando Accuracy, Precision, Recall,
   F1, Cohen's Kappa, matrici di confusione, tabella degli errori e 5 grafici PNG singoli.
3. `compute_inter_annotator_agreement`: calcola Cohen's Kappa e percentuale di accordo tra
   due annotatori del gruppo sullo stesso campione.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
from pathlib import Path
from typing import Any, Iterable

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    cohen_kappa_score,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
)

from src.config import (
    ABUSE_LABELS,
    GO_EMOTIONS_LABELS,
    MASTER_SENTENCES_PARQUET,
    MOVIE_ASPECTS,
    PROJECT_ROOT,
    SENTIMENT_POLARITIES,
    VALIDATION_DIR,
)

sns.set_theme(style="whitegrid", context="notebook")

ABUSE_ORDER = ("Hate Speech", "Offensive Language", "Neither")
EMOTION_GROUP_ORDER = ("positive", "neutral", "negative", "ambiguous")
POLARITY_ORDER = ("positive", "neutral", "negative")
ASPECT_LOOKUP = {a.lower(): a for a in MOVIE_ASPECTS}

_ABUSE_SYNONYMS = {
    "0": "Hate Speech",
    "hate": "Hate Speech",
    "hate speech": "Hate Speech",
    "hateful": "Hate Speech",
    "odio": "Hate Speech",
    "d'odio": "Hate Speech",
    "linguaggio d'odio": "Hate Speech",
    "1": "Offensive Language",
    "offensive": "Offensive Language",
    "offensive language": "Offensive Language",
    "offensivo": "Offensive Language",
    "molesto": "Offensive Language",
    "linguaggio offensivo": "Offensive Language",
    "2": "Neither",
    "neither": "Neither",
    "none": "Neither",
    "nessuno": "Neither",
    "neutro": "Neither",
    "pulito": "Neither",
    "clean": "Neither",
}

_GROUP_SYNONYMS = {
    "positive": "positive",
    "positivo": "positive",
    "pos": "positive",
    "negative": "negative",
    "negativo": "negative",
    "neg": "negative",
    "neutral": "neutral",
    "neutrale": "neutral",
    "neutro": "neutral",
    "neu": "neutral",
    "ambiguous": "ambiguous",
    "ambiguo": "ambiguous",
    "amb": "ambiguous",
}

_POLARITY_SYNONYMS = {
    "positive": "positive",
    "positivo": "positive",
    "pos": "positive",
    "+": "positive",
    "negative": "negative",
    "negativo": "negative",
    "neg": "negative",
    "-": "negative",
    "neutral": "neutral",
    "neutrale": "neutral",
    "neutro": "neutral",
    "neu": "neutral",
    "0": "neutral",
}


def _rel_str(path: Path) -> str:
    return str(path.relative_to(PROJECT_ROOT)) if path.is_relative_to(PROJECT_ROOT) else str(path)


def _safe_kappa(y_true: list[Any], y_pred: list[Any]) -> float:
    """Calcola Cohen's Kappa gestendo casi degeneri (una sola classe presente)."""
    if len(y_true) == 0:
        return 0.0
    if len(set(y_true)) <= 1 and len(set(y_pred)) <= 1:
        return 1.0 if y_true == y_pred else 0.0
    val = cohen_kappa_score(y_true, y_pred)
    return 0.0 if np.isnan(val) else round(float(val), 4)


def read_annotated_csv(csv_path: Path) -> pd.DataFrame:
    """Legge il CSV annotato rilevando automaticamente il separatore (`,` o `;`, utile per Excel)."""
    if not csv_path.exists():
        raise FileNotFoundError(f"File annotato non trovato: {csv_path}")

    sample_text = csv_path.read_text(encoding="utf-8-sig", errors="replace")[:4096]
    try:
        dialect = csv.Sniffer().sniff(sample_text, delimiters=",;\t")
        sep = dialect.delimiter
    except csv.Error:
        sep = ";" if sample_text.count(";") > sample_text.count(",") else ","

    return pd.read_csv(csv_path, sep=sep, encoding="utf-8-sig", keep_default_na=True)


def normalize_abuse_label(value: object) -> str | None:
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return None
    raw = str(value).strip().lower()
    if not raw:
        return None
    if raw in _ABUSE_SYNONYMS:
        return _ABUSE_SYNONYMS[raw]
    raise ValueError(
        f"Etichetta manual_abuse_label non valida: '{value}'. "
        f"Valori ammessi: {list(ABUSE_ORDER)} (o sinonimi italiani)."
    )


def normalize_emotion_group(value: object) -> str | None:
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return None
    raw = str(value).strip().lower()
    if not raw:
        return None
    if raw in _GROUP_SYNONYMS:
        return _GROUP_SYNONYMS[raw]
    raise ValueError(
        f"Etichetta manual_emotion_group non valida: '{value}'. "
        f"Valori ammessi: {list(EMOTION_GROUP_ORDER)}."
    )


def normalize_polarity(value: object) -> str | None:
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return None
    raw = str(value).strip().lower()
    if not raw or raw in ("none", "na", "n/a", "null"):
        return None
    if raw in _POLARITY_SYNONYMS:
        return _POLARITY_SYNONYMS[raw]
    raise ValueError(
        f"Polarità manuale non valida: '{value}'. Valori ammessi: {list(SENTIMENT_POLARITIES)}."
    )


def normalize_aspects(value: object) -> list[str]:
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return []
    raw = str(value).strip()
    if not raw or raw.lower() in ("none", "nessuno", "null", "na", "n/a", "-"):
        return []
    tokens = [tok.strip() for tok in re.split(r"[|,;/]+", raw) if tok.strip()]
    resolved: list[str] = []
    for tok in tokens:
        key = tok.lower()
        if key not in ASPECT_LOOKUP:
            raise ValueError(
                f"Aspetto manuale non valido: '{tok}'. Valori ammessi: {list(MOVIE_ASPECTS)}."
            )
        canonical = ASPECT_LOOKUP[key]
        if canonical not in resolved:
            resolved.append(canonical)
    return resolved


# ---------------------------------------------------------------------------
# SUBTASK 7.2 — Estrazione campione stratificato blind
# ---------------------------------------------------------------------------
def _sample_from_pool(
    pool: pd.DataFrame,
    n: int,
    used_ids: set[str],
    random_state: int,
    prefer_readable: bool = True,
) -> pd.DataFrame:
    """Estrae fino a `n` righe non duplicate, preferendo frasi leggibili (5–45 parole)."""
    avail = pool[~pool["sentence_id"].isin(used_ids)]
    if len(avail) == 0 or n <= 0:
        return avail.iloc[0:0]

    if prefer_readable and "word_count" in avail.columns:
        readable = avail[(avail["word_count"] >= 5) & (avail["word_count"] <= 45)]
        if len(readable) >= n:
            return readable.sample(n=n, random_state=random_state)
        picked = readable.copy()
        rem = n - len(picked)
        rest = avail[~avail["sentence_id"].isin(set(picked["sentence_id"]))]
        if len(rest) > 0 and rem > 0:
            extra = rest.sample(n=min(rem, len(rest)), random_state=random_state)
            picked = pd.concat([picked, extra], ignore_index=True)
        return picked

    return avail.sample(n=min(n, len(avail)), random_state=random_state)


def extract_validation_sample(
    master_sentences_path: Path = MASTER_SENTENCES_PARQUET,
    output_dir: Path = VALIDATION_DIR,
    sample_size: int = 120,
    random_state: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Estrae un campione stratificato su 4 strati generando template blind e chiave di riferimento."""
    if sample_size < 4:
        raise ValueError("sample_size deve essere almeno 4.")

    df = pd.read_parquet(master_sentences_path)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Quote sui 4 strati ad alto valore informativo
    n_off_low = max(1, round(sample_size * 0.25))
    n_off_high = max(1, round(sample_size * 0.25))
    n_clean_asp = max(1, round(sample_size * 0.35))
    n_clean_other = max(1, sample_size - (n_off_low + n_off_high + n_clean_asp))

    used_ids: set[str] = set()
    selected_parts: list[pd.DataFrame] = []

    def _add_part(part: pd.DataFrame, stratum_name: str) -> None:
        if len(part) == 0:
            return
        part = part.copy()
        part["sampling_stratum"] = stratum_name
        used_ids.update(part["sentence_id"].tolist())
        selected_parts.append(part)

    # Strato 1: contenuti offensivi/d'odio in rating bassi (low 1–3)
    p1 = _sample_from_pool(
        df[df["is_abusive"] & (df["rating_band"] == "low")],
        n_off_low,
        used_ids,
        random_state + 1,
    )
    _add_part(p1, "offensive_or_hate_low")

    # Strato 2: contenuti offensivi/d'odio in rating alti (high 7–10 — verifica Exp 6 e falsi positivi)
    p2 = _sample_from_pool(
        df[df["is_abusive"] & (df["rating_band"] == "high")],
        n_off_high,
        used_ids,
        random_state + 2,
    )
    _add_part(p2, "offensive_or_hate_high")

    # Strato 3: porzioni pulite con aspetti, bilanciate equamente sulle 3 fasce
    per_band = max(1, n_clean_asp // 3)
    band_targets = {"low": per_band, "medium": per_band, "high": n_clean_asp - 2 * per_band}
    for idx_b, (band, cnt_b) in enumerate(band_targets.items()):
        pb = _sample_from_pool(
            df[(~df["is_abusive"]) & df["has_aspect"] & (df["rating_band"] == band)],
            cnt_b,
            used_ids,
            random_state + 10 + idx_b,
        )
        _add_part(pb, "clean_with_aspects")

    # Strato 4: porzioni pulite con polarità mista o senza aspetti
    p4 = _sample_from_pool(
        df[(~df["is_abusive"]) & ((~df["has_aspect"]) | df["has_mixed_polarity_in_sentence"])],
        n_clean_other,
        used_ids,
        random_state + 20,
    )
    _add_part(p4, "clean_other_or_mixed")

    combined = pd.concat(selected_parts, ignore_index=True) if selected_parts else df.iloc[0:0].copy()

    # Se qualche strato era scarso (es. su dataset di test ridotti), completa dal resto del pool
    if len(combined) < sample_size and len(df) > len(combined):
        rem = sample_size - len(combined)
        extra = _sample_from_pool(df, rem, used_ids, random_state + 99, prefer_readable=False)
        if len(extra) > 0:
            extra = extra.copy()
            extra["sampling_stratum"] = "fallback_fill"
            combined = pd.concat([combined, extra], ignore_index=True)

    # Shuffle casuale riproducibile per garantire annotazione 100% blind
    combined = combined.sample(frac=1.0, random_state=random_state).reset_index(drop=True)
    combined.insert(0, "sample_idx", range(1, len(combined) + 1))

    # Template blind (nessuna colonna di predizione automatica!)
    blind_df = combined[["sample_idx", "sentence_id", "review_id", "movie_id", "rating", "sentence_text"]].copy()
    blind_df["manual_abuse_label"] = ""
    blind_df["manual_emotion_group"] = ""
    blind_df["manual_primary_emotion"] = ""
    blind_df["manual_aspects"] = ""
    for a in MOVIE_ASPECTS:
        blind_df[f"manual_polarity_{a.lower()}"] = ""
    blind_df["annotator_notes"] = ""

    template_path = output_dir / "validation_blind_template.csv"
    ref_path = output_dir / "validation_reference_predictions.parquet"
    summary_path = output_dir / "validation_sample_summary.json"

    blind_df.to_csv(template_path, index=False, encoding="utf-8-sig")
    combined.to_parquet(ref_path, index=False)

    summary = {
        "sample_size": int(len(combined)),
        "random_state": int(random_state),
        "template_csv": _rel_str(template_path),
        "reference_parquet": _rel_str(ref_path),
        "by_stratum": {str(k): int(v) for k, v in combined["sampling_stratum"].value_counts().items()},
        "by_rating_band": {str(k): int(v) for k, v in combined["rating_band"].value_counts().items()},
    }
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return blind_df, combined, summary


# ---------------------------------------------------------------------------
# SUBTASK 7.3 — Motore di valutazione cross-domain, IAA e 5 grafici singoli
# ---------------------------------------------------------------------------
def _plot_confusion_matrix(
    cm: np.ndarray,
    labels: list[str],
    title: str,
    output_path: Path,
    cmap: str = "Blues",
) -> None:
    """Salva una matrice di confusione pulita (1 grafico singolo per PNG, 300 dpi)."""
    fig, ax = plt.subplots(figsize=(6.8, 5.4), dpi=300)
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap=cmap,
        xticklabels=labels,
        yticklabels=labels,
        linewidths=0.4,
        ax=ax,
        cbar_kws={"label": "Numero di porzioni testuali"},
    )
    ax.set_xlabel("Predizione automatica del modello")
    ax.set_ylabel("Annotazione manuale (ground truth)")
    ax.set_title(title, fontsize=11.5, fontweight="bold", pad=12)
    fig.tight_layout()
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def evaluate_manual_annotations(
    annotated_csv: Path,
    reference_parquet: Path = VALIDATION_DIR / "validation_reference_predictions.parquet",
    output_dir: Path = VALIDATION_DIR,
) -> dict[str, Any]:
    """Valuta le annotazioni manuali rispetto ai 3 modelli su tutte le 4 dimensioni."""
    if not reference_parquet.exists():
        raise FileNotFoundError(
            f"File di riferimento non trovato: {reference_parquet}. Esegui prima 'extract'."
        )

    ann_df = read_annotated_csv(annotated_csv)
    ref_df = pd.read_parquet(reference_parquet)

    if "sentence_id" not in ann_df.columns:
        raise ValueError("Colonna 'sentence_id' mancante nel file annotato.")

    merged = ann_df.merge(ref_df, on="sentence_id", how="inner", suffixes=("_ann", ""))
    if len(merged) == 0:
        raise ValueError("Nessuna corrispondenza su 'sentence_id' tra file annotato e riferimento.")

    figures_dir = output_dir / "figures"
    figures_dir.mkdir(parents=True, exist_ok=True)

    error_rows: list[dict[str, Any]] = []

    # ------------------------------------------------------------------
    # 1. Valutazione Linguaggio Offensivo / d'Odio (Twitter HSOL -> IMDb)
    # ------------------------------------------------------------------
    abuse_true: list[str] = []
    abuse_pred: list[str] = []
    abuse_strata: list[str] = []

    for row in merged.itertuples(index=False):
        m_lbl = normalize_abuse_label(getattr(row, "manual_abuse_label", None))
        if m_lbl is None:
            continue
        p_lbl = str(row.abuse_label)
        abuse_true.append(m_lbl)
        abuse_pred.append(p_lbl)
        abuse_strata.append(str(row.sampling_stratum))
        if m_lbl != p_lbl:
            error_rows.append(
                {
                    "sentence_id": row.sentence_id,
                    "rating": row.rating,
                    "stratum": row.sampling_stratum,
                    "error_dimension": "offensive_language",
                    "manual_label": m_lbl,
                    "model_label": p_lbl,
                    "sentence_text": row.sentence_text,
                    "annotator_notes": "" if pd.isna(getattr(row, "annotator_notes", "")) else str(getattr(row, "annotator_notes", "")),
                }
            )

    if not abuse_true:
        raise ValueError("Nessuna riga valida trovata in 'manual_abuse_label'.")

    ab_acc = float(accuracy_score(abuse_true, abuse_pred))
    ab_macro_f1 = float(f1_score(abuse_true, abuse_pred, labels=list(ABUSE_ORDER), average="macro", zero_division=0))
    ab_weighted_f1 = float(f1_score(abuse_true, abuse_pred, labels=list(ABUSE_ORDER), average="weighted", zero_division=0))
    ab_kappa = _safe_kappa(abuse_true, abuse_pred)
    ab_cm = confusion_matrix(abuse_true, abuse_pred, labels=list(ABUSE_ORDER))
    ab_report = classification_report(
        abuse_true, abuse_pred, labels=list(ABUSE_ORDER), output_dict=True, zero_division=0
    )

    # Metrica binaria (offensivo/d'odio vs Neither) + precisione per strato (low vs high rating)
    bin_true = [1 if y != "Neither" else 0 for y in abuse_true]
    bin_pred = [1 if y != "Neither" else 0 for y in abuse_pred]
    bin_p, bin_r, bin_f1, _ = precision_recall_fscore_support(
        bin_true, bin_pred, average="binary", zero_division=0
    )

    stratum_precision: dict[str, dict[str, Any]] = {}
    for st in ("offensive_or_hate_low", "offensive_or_hate_high"):
        idxs = [i for i, s in enumerate(abuse_strata) if s == st]
        if idxs:
            n_st = len(idxs)
            true_pos = sum(1 for i in idxs if bin_true[i] == 1)
            false_pos = n_st - true_pos
            stratum_precision[st] = {
                "evaluated": n_st,
                "confirmed_offensive_or_hate_pct": round(true_pos / n_st * 100, 2),
                "false_positive_rate_pct": round(false_pos / n_st * 100, 2),
            }

    fig1_path = figures_dir / "val1_offensive_confusion_matrix.png"
    _plot_confusion_matrix(
        ab_cm,
        list(ABUSE_ORDER),
        "Validazione manuale — Matrice di confusione linguaggio offensivo o d'odio",
        fig1_path,
        cmap="Oranges",
    )

    # ------------------------------------------------------------------
    # 2. Valutazione Emozioni (Reddit GoEmotions -> IMDb)
    # ------------------------------------------------------------------
    emo_true: list[str] = []
    emo_pred: list[str] = []
    fine_total = 0
    fine_top1_hits = 0
    fine_top3_hits = 0
    fine_active_hits = 0

    for row in merged.itertuples(index=False):
        m_grp = normalize_emotion_group(getattr(row, "manual_emotion_group", None))
        if m_grp is not None:
            p_grp = str(row.sentiment_group)
            emo_true.append(m_grp)
            emo_pred.append(p_grp)
            if m_grp != p_grp:
                error_rows.append(
                    {
                        "sentence_id": row.sentence_id,
                        "rating": row.rating,
                        "stratum": row.sampling_stratum,
                        "error_dimension": "emotion_group",
                        "manual_label": m_grp,
                        "model_label": p_grp,
                        "sentence_text": row.sentence_text,
                        "annotator_notes": "" if pd.isna(getattr(row, "annotator_notes", "")) else str(getattr(row, "annotator_notes", "")),
                    }
                )

        m_fine_raw = getattr(row, "manual_primary_emotion", None)
        if m_fine_raw is not None and not (isinstance(m_fine_raw, float) and pd.isna(m_fine_raw)):
            m_fine = str(m_fine_raw).strip().lower()
            if m_fine in GO_EMOTIONS_LABELS:
                fine_total += 1
                if str(row.top1_emotion).lower() == m_fine:
                    fine_top1_hits += 1
                top3_set = {
                    str(row.top1_emotion).lower(),
                    str(row.top2_emotion).lower(),
                    str(row.top3_emotion).lower(),
                }
                if m_fine in top3_set:
                    fine_top3_hits += 1
                active_set = {e.strip().lower() for e in str(row.active_emotions).split("|") if e.strip()}
                if m_fine in active_set:
                    fine_active_hits += 1

    emo_acc = float(accuracy_score(emo_true, emo_pred)) if emo_true else 0.0
    emo_macro_f1 = (
        float(f1_score(emo_true, emo_pred, labels=list(EMOTION_GROUP_ORDER), average="macro", zero_division=0))
        if emo_true
        else 0.0
    )
    emo_weighted_f1 = (
        float(f1_score(emo_true, emo_pred, labels=list(EMOTION_GROUP_ORDER), average="weighted", zero_division=0))
        if emo_true
        else 0.0
    )
    emo_kappa = _safe_kappa(emo_true, emo_pred)
    emo_cm = confusion_matrix(emo_true, emo_pred, labels=list(EMOTION_GROUP_ORDER)) if emo_true else np.zeros((4, 4), dtype=int)

    fig2_path = figures_dir / "val2_emotion_group_confusion_matrix.png"
    _plot_confusion_matrix(
        emo_cm,
        ["Positivo", "Neutrale", "Negativo", "Ambiguo"],
        "Validazione manuale — Matrice di confusione gruppi emotivi",
        fig2_path,
        cmap="Blues",
    )

    # ------------------------------------------------------------------
    # 3. Valutazione Identificazione dei 5 Aspetti (soglia 0.3 paper vs 0.5)
    # ------------------------------------------------------------------
    n_eval = len(merged)
    y_asp_true = np.zeros((n_eval, len(MOVIE_ASPECTS)), dtype=np.int32)
    y_asp_pred_03 = np.zeros((n_eval, len(MOVIE_ASPECTS)), dtype=np.int32)
    y_asp_pred_05 = np.zeros((n_eval, len(MOVIE_ASPECTS)), dtype=np.int32)

    for r_idx, row in enumerate(merged.itertuples(index=False)):
        manual_asps = set(normalize_aspects(getattr(row, "manual_aspects", None)))
        for a_idx, aspect in enumerate(MOVIE_ASPECTS):
            a_low = aspect.lower()
            if aspect in manual_asps:
                y_asp_true[r_idx, a_idx] = 1
            score_val = float(getattr(row, f"score_{a_low}"))
            if score_val > 0.3:
                y_asp_pred_03[r_idx, a_idx] = 1
            if score_val > 0.5:
                y_asp_pred_05[r_idx, a_idx] = 1

    def _aspect_metrics(y_pred_mat: np.ndarray) -> dict[str, Any]:
        micro_p, micro_r, micro_f1, _ = precision_recall_fscore_support(
            y_asp_true, y_pred_mat, average="micro", zero_division=0
        )
        macro_p, macro_r, macro_f1, _ = precision_recall_fscore_support(
            y_asp_true, y_pred_mat, average="macro", zero_division=0
        )
        per_aspect: dict[str, dict[str, float]] = {}
        for a_idx, aspect in enumerate(MOVIE_ASPECTS):
            p, r, f1, _ = precision_recall_fscore_support(
                y_asp_true[:, a_idx], y_pred_mat[:, a_idx], average="binary", zero_division=0
            )
            per_aspect[aspect] = {
                "support": int(y_asp_true[:, a_idx].sum()),
                "predicted": int(y_pred_mat[:, a_idx].sum()),
                "precision": round(float(p), 4),
                "recall": round(float(r), 4),
                "f1": round(float(f1), 4),
            }
        return {
            "micro_precision": round(float(micro_p), 4),
            "micro_recall": round(float(micro_r), 4),
            "micro_f1": round(float(micro_f1), 4),
            "macro_precision": round(float(macro_p), 4),
            "macro_recall": round(float(macro_r), 4),
            "macro_f1": round(float(macro_f1), 4),
            "per_aspect": per_aspect,
        }

    asp_m03 = _aspect_metrics(y_asp_pred_03)
    asp_m05 = _aspect_metrics(y_asp_pred_05)

    # Figura 3: Confronto F1 per aspetto a soglia 0.3 (paper) vs 0.5
    fig, ax = plt.subplots(figsize=(8.8, 4.8), dpi=300)
    x = np.arange(len(MOVIE_ASPECTS))
    w = 0.34
    f1_03 = [asp_m03["per_aspect"][a]["f1"] * 100 for a in MOVIE_ASPECTS]
    f1_05 = [asp_m05["per_aspect"][a]["f1"] * 100 for a in MOVIE_ASPECTS]
    b1 = ax.bar(x - w / 2, f1_03, w, label="Soglia > 0.3 (paper)", color="#4C72B0")
    b2 = ax.bar(x + w / 2, f1_05, w, label="Soglia > 0.5 (restrittiva)", color="#55A868")
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 1.2, f"{h:.1f}%", ha="center", va="bottom", fontsize=8.5)
    ax.set_ylim(0, 108)
    ax.set_xticks(x)
    ax.set_xticklabels(MOVIE_ASPECTS)
    ax.set_xlabel("Aspetto cinematografico")
    ax.set_ylabel("F1-score (%)")
    ax.set_title(
        "Validazione manuale — F1 di identificazione aspetti (soglia 0.3 vs 0.5)",
        fontsize=12,
        fontweight="bold",
        pad=12,
    )
    ax.legend(fontsize=9, loc="upper right")
    fig.tight_layout()
    fig3_path = figures_dir / "val3_aspect_detection_f1.png"
    fig.savefig(fig3_path, dpi=300, bbox_inches="tight")
    plt.close(fig)

    # ------------------------------------------------------------------
    # 4. Valutazione Polarità per Aspetto (sulle coppie matched manuale ∩ modello)
    # ------------------------------------------------------------------
    pol_true: list[str] = []
    pol_pred: list[str] = []

    for row in merged.itertuples(index=False):
        for aspect in MOVIE_ASPECTS:
            a_low = aspect.lower()
            m_pol = normalize_polarity(getattr(row, f"manual_polarity_{a_low}", None))
            p_pol = getattr(row, f"polarity_{a_low}", None)
            if m_pol is not None and p_pol is not None and not (isinstance(p_pol, float) and pd.isna(p_pol)):
                p_pol_str = str(p_pol).strip().lower()
                pol_true.append(m_pol)
                pol_pred.append(p_pol_str)
                if m_pol != p_pol_str:
                    error_rows.append(
                        {
                            "sentence_id": row.sentence_id,
                            "rating": row.rating,
                            "stratum": row.sampling_stratum,
                            "error_dimension": f"aspect_polarity:{aspect}",
                            "manual_label": m_pol,
                            "model_label": p_pol_str,
                            "sentence_text": row.sentence_text,
                            "annotator_notes": "" if pd.isna(getattr(row, "annotator_notes", "")) else str(getattr(row, "annotator_notes", "")),
                        }
                    )

    pol_acc = float(accuracy_score(pol_true, pol_pred)) if pol_true else 0.0
    pol_macro_f1 = (
        float(f1_score(pol_true, pol_pred, labels=list(POLARITY_ORDER), average="macro", zero_division=0))
        if pol_true
        else 0.0
    )
    pol_weighted_f1 = (
        float(f1_score(pol_true, pol_pred, labels=list(POLARITY_ORDER), average="weighted", zero_division=0))
        if pol_true
        else 0.0
    )
    pol_kappa = _safe_kappa(pol_true, pol_pred)
    pol_cm = confusion_matrix(pol_true, pol_pred, labels=list(POLARITY_ORDER)) if pol_true else np.zeros((3, 3), dtype=int)

    fig4_path = figures_dir / "val4_aspect_polarity_confusion_matrix.png"
    _plot_confusion_matrix(
        pol_cm,
        ["Positivo", "Neutrale", "Negativo"],
        "Validazione manuale — Matrice di confusione polarità per aspetto",
        fig4_path,
        cmap="Greens",
    )

    # Figura 5: Riepilogo comparativo Macro F1 sui 4 compiti cross-domain
    task_names = [
        "Linguaggio\noffensivo/d'odio\n(3 classi)",
        "Linguaggio\noffensivo/d'odio\n(binario)",
        "Gruppi emotivi\n(4 classi)",
        "Identificazione\naspetti\n(soglia 0.3)",
        "Polarità\nper aspetto\n(3 classi)",
    ]
    task_f1s = [
        round(ab_macro_f1 * 100, 1),
        round(float(bin_f1) * 100, 1),
        round(emo_macro_f1 * 100, 1),
        round(asp_m03["macro_f1"] * 100, 1),
        round(pol_macro_f1 * 100, 1),
    ]
    fig, ax = plt.subplots(figsize=(9.2, 4.8), dpi=300)
    x5 = np.arange(len(task_names))
    bars5 = ax.bar(x5, task_f1s, width=0.55, color=["#fd8d3c", "#e6550d", "#4C72B0", "#9467bd", "#55A868"])
    for bar, val in zip(bars5, task_f1s):
        ax.text(bar.get_x() + bar.get_width() / 2, val + 1.5, f"{val:.1f}%", ha="center", va="bottom", fontsize=9)
    ax.set_ylim(0, 108)
    ax.set_xticks(x5)
    ax.set_xticklabels(task_names, fontsize=8.5)
    ax.set_ylabel("F1-score (%)")
    ax.set_title(
        "Validazione manuale — Riepilogo prestazioni cross-domain su IMDb",
        fontsize=12,
        fontweight="bold",
        pad=12,
    )
    fig.tight_layout()
    fig5_path = figures_dir / "val5_cross_domain_summary.png"
    fig.savefig(fig5_path, dpi=300, bbox_inches="tight")
    plt.close(fig)

    # Salvataggio tabella degli errori
    errors_df = pd.DataFrame(
        error_rows,
        columns=[
            "sentence_id",
            "rating",
            "stratum",
            "error_dimension",
            "manual_label",
            "model_label",
            "sentence_text",
            "annotator_notes",
        ],
    )
    errors_path = output_dir / "validation_errors.csv"
    errors_df.to_csv(errors_path, index=False, encoding="utf-8-sig")

    metrics: dict[str, Any] = {
        "annotated_csv": str(annotated_csv),
        "evaluated_sentences": int(len(merged)),
        "offensive_language": {
            "num_evaluated": len(abuse_true),
            "accuracy": round(ab_acc, 4),
            "macro_f1": round(ab_macro_f1, 4),
            "weighted_f1": round(ab_weighted_f1, 4),
            "cohen_kappa": ab_kappa,
            "binary_offensive_or_hate": {
                "precision": round(float(bin_p), 4),
                "recall": round(float(bin_r), 4),
                "f1": round(float(bin_f1), 4),
            },
            "by_sampling_stratum": stratum_precision,
            "labels": list(ABUSE_ORDER),
            "confusion_matrix": ab_cm.tolist(),
            "per_class_report": ab_report,
        },
        "emotion_analysis": {
            "num_evaluated_group": len(emo_true),
            "group_accuracy": round(emo_acc, 4),
            "group_macro_f1": round(emo_macro_f1, 4),
            "group_weighted_f1": round(emo_weighted_f1, 4),
            "group_cohen_kappa": emo_kappa,
            "labels": list(EMOTION_GROUP_ORDER),
            "confusion_matrix": emo_cm.tolist(),
            "fine_grained_optional": {
                "num_evaluated": fine_total,
                "top1_match_pct": round(fine_top1_hits / fine_total * 100, 2) if fine_total else None,
                "in_top3_match_pct": round(fine_top3_hits / fine_total * 100, 2) if fine_total else None,
                "in_active_match_pct": round(fine_active_hits / fine_total * 100, 2) if fine_total else None,
            },
        },
        "aspect_identification": {
            "num_evaluated": n_eval,
            "threshold_03_paper": asp_m03,
            "threshold_05_strict": asp_m05,
        },
        "aspect_polarity": {
            "num_evaluated_pairs": len(pol_true),
            "accuracy": round(pol_acc, 4),
            "macro_f1": round(pol_macro_f1, 4),
            "weighted_f1": round(pol_weighted_f1, 4),
            "cohen_kappa": pol_kappa,
            "labels": list(POLARITY_ORDER),
            "confusion_matrix": pol_cm.tolist(),
        },
        "errors_csv": _rel_str(errors_path),
        "total_disagreements_logged": int(len(errors_df)),
        "figures": [
            _rel_str(fig1_path),
            _rel_str(fig2_path),
            _rel_str(fig3_path),
            _rel_str(fig4_path),
            _rel_str(fig5_path),
        ],
    }

    metrics_path = output_dir / "validation_metrics.json"
    metrics_path.write_text(json.dumps(metrics, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return metrics


def compute_inter_annotator_agreement(
    annotator_a_csv: Path,
    annotator_b_csv: Path,
    output_json: Path | None = None,
) -> dict[str, Any]:
    """Calcola Cohen's Kappa e % accordo tra due annotatori sullo stesso campione."""
    df_a = read_annotated_csv(annotator_a_csv)
    df_b = read_annotated_csv(annotator_b_csv)

    merged = df_a.merge(df_b, on="sentence_id", how="inner", suffixes=("_a", "_b"))
    if len(merged) == 0:
        raise ValueError("Nessun sentence_id in comune tra i due file annotati.")

    ab_a, ab_b = [], []
    emo_a, emo_b = [], []
    pol_a, pol_b = [], []
    asp_kappas: dict[str, float] = {}
    asp_agreements: dict[str, float] = {}

    asp_bin_a = {a: [] for a in MOVIE_ASPECTS}
    asp_bin_b = {a: [] for a in MOVIE_ASPECTS}

    for row in merged.itertuples(index=False):
        la = normalize_abuse_label(getattr(row, "manual_abuse_label_a", None))
        lb = normalize_abuse_label(getattr(row, "manual_abuse_label_b", None))
        if la is not None and lb is not None:
            ab_a.append(la)
            ab_b.append(lb)

        ea = normalize_emotion_group(getattr(row, "manual_emotion_group_a", None))
        eb = normalize_emotion_group(getattr(row, "manual_emotion_group_b", None))
        if ea is not None and eb is not None:
            emo_a.append(ea)
            emo_b.append(eb)

        set_a = set(normalize_aspects(getattr(row, "manual_aspects_a", None)))
        set_b = set(normalize_aspects(getattr(row, "manual_aspects_b", None)))
        for aspect in MOVIE_ASPECTS:
            a_low = aspect.lower()
            asp_bin_a[aspect].append(1 if aspect in set_a else 0)
            asp_bin_b[aspect].append(1 if aspect in set_b else 0)

            pa = normalize_polarity(getattr(row, f"manual_polarity_{a_low}_a", None))
            pb = normalize_polarity(getattr(row, f"manual_polarity_{a_low}_b", None))
            if pa is not None and pb is not None:
                pol_a.append(pa)
                pol_b.append(pb)

    for aspect in MOVIE_ASPECTS:
        va, vb = asp_bin_a[aspect], asp_bin_b[aspect]
        asp_kappas[aspect] = _safe_kappa(va, vb)
        asp_agreements[aspect] = round(float(np.mean([x == y for x, y in zip(va, vb)]) * 100), 2) if va else 0.0

    iaa = {
        "common_sentences": int(len(merged)),
        "offensive_language": {
            "n": len(ab_a),
            "raw_agreement_pct": round(float(np.mean([x == y for x, y in zip(ab_a, ab_b)]) * 100), 2) if ab_a else 0.0,
            "cohen_kappa": _safe_kappa(ab_a, ab_b),
        },
        "emotion_group": {
            "n": len(emo_a),
            "raw_agreement_pct": round(float(np.mean([x == y for x, y in zip(emo_a, emo_b)]) * 100), 2) if emo_a else 0.0,
            "cohen_kappa": _safe_kappa(emo_a, emo_b),
        },
        "aspect_identification": {
            "per_aspect_kappa": asp_kappas,
            "per_aspect_agreement_pct": asp_agreements,
            "mean_kappa": round(float(np.mean(list(asp_kappas.values()))), 4),
        },
        "aspect_polarity": {
            "n_shared_pairs": len(pol_a),
            "raw_agreement_pct": round(float(np.mean([x == y for x, y in zip(pol_a, pol_b)]) * 100), 2) if pol_a else 0.0,
            "cohen_kappa": _safe_kappa(pol_a, pol_b),
        },
    }

    if output_json is not None:
        output_json.parent.mkdir(parents=True, exist_ok=True)
        output_json.write_text(json.dumps(iaa, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return iaa


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Task 7 — Validazione Manuale Cross-Domain su campione IMDb."
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_ex = sub.add_parser("extract", help="Estrae il campione stratificato blind per l'annotazione manuale.")
    p_ex.add_argument("--master-sentences", type=Path, default=MASTER_SENTENCES_PARQUET)
    p_ex.add_argument("--output-dir", type=Path, default=VALIDATION_DIR)
    p_ex.add_argument("--sample-size", type=int, default=120)
    p_ex.add_argument("--seed", type=int, default=42)

    p_ev = sub.add_parser("evaluate", help="Valuta il CSV annotato manualmente rispetto ai modelli.")
    p_ev.add_argument("--annotated-csv", type=Path, required=True)
    p_ev.add_argument(
        "--reference-parquet",
        type=Path,
        default=VALIDATION_DIR / "validation_reference_predictions.parquet",
    )
    p_ev.add_argument("--output-dir", type=Path, default=VALIDATION_DIR)

    p_iaa = sub.add_parser("iaa", help="Calcola Cohen's Kappa tra due annotatori sullo stesso campione.")
    p_iaa.add_argument("--annotator-a", type=Path, required=True)
    p_iaa.add_argument("--annotator-b", type=Path, required=True)
    p_iaa.add_argument("--output-json", type=Path, default=VALIDATION_DIR / "inter_annotator_agreement.json")

    return parser


def main(argv: Iterable[str] | None = None) -> None:
    parser = build_arg_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)

    if args.command == "extract":
        _, _, summary = extract_validation_sample(
            master_sentences_path=args.master_sentences,
            output_dir=args.output_dir,
            sample_size=args.sample_size,
            random_state=args.seed,
        )
        print(json.dumps(summary, indent=2, ensure_ascii=False))

    elif args.command == "evaluate":
        metrics = evaluate_manual_annotations(
            annotated_csv=args.annotated_csv,
            reference_parquet=args.reference_parquet,
            output_dir=args.output_dir,
        )
        print(json.dumps(
            {
                "evaluated_sentences": metrics["evaluated_sentences"],
                "offensive_language_f1": metrics["offensive_language"]["macro_f1"],
                "offensive_binary_f1": metrics["offensive_language"]["binary_offensive_or_hate"]["f1"],
                "emotion_group_f1": metrics["emotion_analysis"]["group_macro_f1"],
                "aspect_f1_thr03": metrics["aspect_identification"]["threshold_03_paper"]["macro_f1"],
                "aspect_f1_thr05": metrics["aspect_identification"]["threshold_05_strict"]["macro_f1"],
                "aspect_polarity_f1": metrics["aspect_polarity"]["macro_f1"],
                "total_disagreements_logged": metrics["total_disagreements_logged"],
            },
            indent=2,
            ensure_ascii=False,
        ))
        print(f"Report completo salvato in: {args.output_dir / 'validation_metrics.json'}")

    elif args.command == "iaa":
        iaa = compute_inter_annotator_agreement(
            annotator_a_csv=args.annotator_a,
            annotator_b_csv=args.annotator_b,
            output_json=args.output_json,
        )
        print(json.dumps(iaa, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
