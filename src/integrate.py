"""Task 5 — Integrazione Dataset Finale (Master Tables per recensioni e frasi).

Unisce in modo verificato gli output dei Task 1–4 su chiavi condivise
(`review_id` e `sentence_id`):
- Livello frase (`master_sentences.parquet`):
  `imdb_sentences` + `abuse_sentences` + `emotions_sentences` + `absa_sentences`
  + feature analitiche derivate per gli esperimenti 2, 4, 5, 6 e 7.
- Livello recensione (`master_reviews.parquet`):
  `imdb_reviews_clean` + `abuse_reviews` + `emotions_reviews` + `absa_reviews_agg`
  + aggregati calcolati dalle singole frasi (conteggio/rapporto frasi abusive,
  accordo abuso recensione vs frasi, distribuzione emozioni per frase, contesti positivi).
- Report di integrità (`master_summary.json`): controlli su chiavi, metadati, nulli
  e metriche preliminari incrociate.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd

from src.config import (
    MASTER_REVIEWS_PARQUET,
    MASTER_SENTENCES_PARQUET,
    MASTER_SUMMARY_JSON,
    MOVIE_ASPECTS,
    PROCESSED_DATA_DIR,
)

ASPECT_POLARITY_COLS = tuple(f"polarity_{a.lower()}" for a in MOVIE_ASPECTS)
REVIEW_ASPECT_POLARITY_COLS = tuple(f"review_polarity_{a.lower()}" for a in MOVIE_ASPECTS)


def _assert_unique_keys(df: pd.DataFrame, key_col: str, table_name: str) -> None:
    """Verifica assenza di valori nulli o duplicati nella chiave primaria."""
    if key_col not in df.columns:
        raise ValueError(f"Chiave '{key_col}' mancante nella tabella '{table_name}'.")
    if df[key_col].isna().any():
        raise ValueError(f"Valori nulli trovati nella chiave '{key_col}' di '{table_name}'.")
    if not df[key_col].is_unique:
        n_dup = int(df[key_col].duplicated().sum())
        raise ValueError(f"Trovati {n_dup} valori duplicati per '{key_col}' in '{table_name}'.")


def _validate_and_merge(
    base_df: pd.DataFrame,
    right_df: pd.DataFrame,
    key_col: str,
    shared_meta_cols: list[str],
    right_name: str,
    allow_subset: bool = False,
) -> pd.DataFrame:
    """Esegue join controllato verificando allineamento ID e coerenza dei metadati condivisi."""
    _assert_unique_keys(base_df, key_col, "base")
    _assert_unique_keys(right_df, key_col, right_name)

    base_keys = set(base_df[key_col].tolist())
    right_keys = set(right_df[key_col].tolist())

    if not allow_subset:
        if len(base_df) != len(right_df) or base_keys != right_keys:
            only_base = len(base_keys - right_keys)
            only_right = len(right_keys - base_keys)
            raise ValueError(
                f"Disallineamento chiavi su '{key_col}' con '{right_name}': "
                f"base={len(base_df)}, right={len(right_df)}, "
                f"solo_base={only_base}, solo_right={only_right}."
            )
        how = "left"
    else:
        if not right_keys.issubset(base_keys):
            extra = len(right_keys - base_keys)
            raise ValueError(
                f"La tabella '{right_name}' contiene {extra} chiavi '{key_col}' assenti nella base."
            )
        how = "inner"

    meta_to_check = [c for c in shared_meta_cols if c in base_df.columns and c in right_df.columns]
    right_payload_cols = [c for c in right_df.columns if c not in meta_to_check and c != key_col]

    # Controlla coerenza dei metadati condivisi prima di scartare le copie ridondanti
    if meta_to_check:
        right_indexed = right_df.set_index(key_col)
        common_keys = base_df[key_col] if not allow_subset else base_df.loc[base_df[key_col].isin(right_keys), key_col]
        base_aligned = base_df.set_index(key_col).loc[common_keys, meta_to_check]
        right_aligned = right_indexed.loc[common_keys, meta_to_check]
        for col in meta_to_check:
            if not base_aligned[col].astype(str).equals(right_aligned[col].astype(str)):
                raise ValueError(
                    f"Incoerenza nei metadati per la colonna '{col}' tra base e '{right_name}'."
                )

    merged = base_df.merge(
        right_df[[key_col, *right_payload_cols]],
        on=key_col,
        how=how,
        validate="one_to_one",
    )
    return merged


def build_master_sentences(
    imdb_sentences_df: pd.DataFrame,
    abuse_sentences_df: pd.DataFrame,
    emotions_sentences_df: pd.DataFrame,
    absa_sentences_df: pd.DataFrame,
    allow_subset: bool = False,
) -> pd.DataFrame:
    """Costruisce la master table a livello di singola frase con feature analitiche derivate."""
    shared_meta = ["review_id", "movie_id", "rating", "rating_band", "sentence_idx"]

    df = _validate_and_merge(
        imdb_sentences_df,
        abuse_sentences_df,
        key_col="sentence_id",
        shared_meta_cols=shared_meta,
        right_name="abuse_sentences",
        allow_subset=allow_subset,
    )
    df = _validate_and_merge(
        df,
        emotions_sentences_df,
        key_col="sentence_id",
        shared_meta_cols=shared_meta,
        right_name="emotions_sentences",
        allow_subset=allow_subset,
    )
    df = _validate_and_merge(
        df,
        absa_sentences_df,
        key_col="sentence_id",
        shared_meta_cols=shared_meta,
        right_name="absa_sentences",
        allow_subset=allow_subset,
    )

    # Feature analitiche derivate (pronte per Esperimenti 1–7)
    df["is_hate_speech"] = df["abuse_label_id"] == 0
    df["is_offensive"] = df["abuse_label_id"] == 1
    df["is_abusive"] = df["abuse_label_id"].isin([0, 1])

    df["has_aspect"] = df["num_aspects"] > 0

    pol_cols = [c for c in ASPECT_POLARITY_COLS if c in df.columns]
    if pol_cols:
        pos_any = np.zeros(len(df), dtype=bool)
        neg_any = np.zeros(len(df), dtype=bool)
        for col in pol_cols:
            vals = df[col]
            pos_any |= (vals == "positive").to_numpy(dtype=bool, na_value=False)
            neg_any |= (vals == "negative").to_numpy(dtype=bool, na_value=False)
        df["has_positive_aspect"] = pos_any
        df["has_negative_aspect"] = neg_any
    else:
        df["has_positive_aspect"] = False
        df["has_negative_aspect"] = False

    # Flag per Esperimento 6 (linguaggio offensivo in contesti positivi)
    df["is_abusive_with_positive_emotion"] = df["is_abusive"] & df["has_positive_emotion"].astype(bool)
    df["is_abusive_with_positive_aspect"] = df["is_abusive"] & df["has_positive_aspect"]
    df["is_abusive_in_high_rating"] = df["is_abusive"] & (df["rating_band"] == "high")
    df["is_abusive_positive_context"] = df["is_abusive"] & (
        df["has_positive_emotion"].astype(bool)
        | df["has_positive_aspect"]
        | (df["rating_band"] == "high")
    )

    return df


def _aggregate_sentences_for_master_reviews(master_sentences_df: pd.DataFrame) -> pd.DataFrame:
    """Calcola feature aggregate dalle singole frasi per arricchire `master_reviews`."""
    if len(master_sentences_df) == 0:
        return pd.DataFrame(
            columns=[
                "review_id",
                "abusive_sentences_count",
                "hate_sentences_count",
                "offensive_sentences_count",
                "abusive_sentences_ratio",
                "has_abusive_sentence",
                "positive_emotion_sentences_count",
                "negative_emotion_sentences_count",
                "neutral_emotion_sentences_count",
                "positive_emotion_sentences_ratio",
                "negative_emotion_sentences_ratio",
                "abusive_positive_context_sentences_count",
                "dominant_sentence_emotion",
            ]
        )

    work = pd.DataFrame(
        {
            "review_id": master_sentences_df["review_id"],
            "is_abusive": master_sentences_df["is_abusive"].astype(np.int32),
            "is_hate": master_sentences_df["is_hate_speech"].astype(np.int32),
            "is_off": master_sentences_df["is_offensive"].astype(np.int32),
            "is_pos_emo": (master_sentences_df["sentiment_group"] == "positive").astype(np.int32),
            "is_neg_emo": (master_sentences_df["sentiment_group"] == "negative").astype(np.int32),
            "is_neu_emo": (master_sentences_df["sentiment_group"] == "neutral").astype(np.int32),
            "is_abuse_pos_ctx": master_sentences_df["is_abusive_positive_context"].astype(np.int32),
        }
    )

    agg = work.groupby("review_id", sort=True).agg(
        _n_sents=("is_abusive", "size"),
        abusive_sentences_count=("is_abusive", "sum"),
        hate_sentences_count=("is_hate", "sum"),
        offensive_sentences_count=("is_off", "sum"),
        positive_emotion_sentences_count=("is_pos_emo", "sum"),
        negative_emotion_sentences_count=("is_neg_emo", "sum"),
        neutral_emotion_sentences_count=("is_neu_emo", "sum"),
        abusive_positive_context_sentences_count=("is_abuse_pos_ctx", "sum"),
    )

    agg["abusive_sentences_ratio"] = np.round(agg["abusive_sentences_count"] / agg["_n_sents"], 5)
    agg["has_abusive_sentence"] = agg["abusive_sentences_count"] > 0
    agg["positive_emotion_sentences_ratio"] = np.round(
        agg["positive_emotion_sentences_count"] / agg["_n_sents"], 5
    )
    agg["negative_emotion_sentences_ratio"] = np.round(
        agg["negative_emotion_sentences_count"] / agg["_n_sents"], 5
    )

    # Emozione prevalente tra le frasi non-neutrali della recensione (fallback 'neutral')
    non_neu = master_sentences_df.loc[
        master_sentences_df["top1_emotion"] != "neutral", ["review_id", "top1_emotion"]
    ]
    if len(non_neu) > 0:
        emo_counts = (
            non_neu.groupby(["review_id", "top1_emotion"], sort=False)
            .size()
            .reset_index(name="cnt")
            .sort_values(["review_id", "cnt", "top1_emotion"], ascending=[True, False, True])
            .drop_duplicates(subset=["review_id"], keep="first")
            .set_index("review_id")["top1_emotion"]
        )
        agg["dominant_sentence_emotion"] = agg.index.map(emo_counts).fillna("neutral")
    else:
        agg["dominant_sentence_emotion"] = "neutral"

    agg = agg.drop(columns=["_n_sents"]).reset_index()
    return agg


def build_master_reviews(
    imdb_reviews_df: pd.DataFrame,
    abuse_reviews_df: pd.DataFrame,
    emotions_reviews_df: pd.DataFrame,
    absa_reviews_agg_df: pd.DataFrame,
    master_sentences_df: pd.DataFrame,
    allow_subset: bool = False,
) -> pd.DataFrame:
    """Costruisce la master table a livello di intera recensione unendo i 4 task + aggregati frasi."""
    shared_meta = ["movie_id", "rating", "rating_band"]

    df = _validate_and_merge(
        imdb_reviews_df,
        abuse_reviews_df,
        key_col="review_id",
        shared_meta_cols=shared_meta,
        right_name="abuse_reviews",
        allow_subset=allow_subset,
    )
    df = _validate_and_merge(
        df,
        emotions_reviews_df,
        key_col="review_id",
        shared_meta_cols=shared_meta,
        right_name="emotions_reviews",
        allow_subset=allow_subset,
    )
    df = _validate_and_merge(
        df,
        absa_reviews_agg_df,
        key_col="review_id",
        shared_meta_cols=shared_meta,
        right_name="absa_reviews_agg",
        allow_subset=allow_subset,
    )

    # Verifica coerenza conteggio frasi tra Task 1 e Task 4 e rimuove la colonna ridondante
    if "total_sentences" in df.columns and "sentence_count" in df.columns:
        if not df["total_sentences"].astype(int).equals(df["sentence_count"].astype(int)):
            raise ValueError("Incoerenza tra sentence_count (Task 1) e total_sentences (Task 4).")
        df = df.drop(columns=["total_sentences"])

    sent_agg = _aggregate_sentences_for_master_reviews(master_sentences_df)
    df = _validate_and_merge(
        df,
        sent_agg,
        key_col="review_id",
        shared_meta_cols=[],
        right_name="sentence_aggregates",
        allow_subset=allow_subset,
    )

    # Feature analitiche derivate a livello recensione
    df["review_is_hate_speech"] = df["abuse_label_id"] == 0
    df["review_is_offensive"] = df["abuse_label_id"] == 1
    df["review_is_abusive"] = df["abuse_label_id"].isin([0, 1])

    # Confronto esplicito tra abuso rilevato sull'intera recensione vs sulle singole frasi
    rev_ab = df["review_is_abusive"].to_numpy(dtype=bool)
    sent_ab = df["has_abusive_sentence"].to_numpy(dtype=bool)
    agreement = np.where(
        rev_ab & sent_ab,
        "both_abusive",
        np.where(
            (~rev_ab) & sent_ab,
            "only_sentence_abusive",
            np.where(rev_ab & (~sent_ab), "only_review_abusive", "neither_abusive"),
        ),
    )
    df["abuse_level_agreement"] = agreement

    df["is_abusive_in_positive_context_review"] = (df["review_is_abusive"] | df["has_abusive_sentence"]) & (
        (df["rating_band"] == "high") | df["has_positive_emotion"].astype(bool)
    )
    return df


def verify_master_tables(
    master_reviews_df: pd.DataFrame,
    master_sentences_df: pd.DataFrame,
) -> dict[str, Any]:
    """Esegue una batteria completa di controlli di integrità e calcola le metriche riepilogative."""
    _assert_unique_keys(master_reviews_df, "review_id", "master_reviews")
    _assert_unique_keys(master_sentences_df, "sentence_id", "master_sentences")

    # Ogni review_id in master_sentences deve esistere in master_reviews e viceversa
    rev_ids = set(master_reviews_df["review_id"].tolist())
    sent_rev_ids = set(master_sentences_df["review_id"].tolist())
    if rev_ids != sent_rev_ids:
        raise ValueError(
            f"Disallineamento review_id tra master_reviews ({len(rev_ids)}) "
            f"e master_sentences ({len(sent_rev_ids)})."
        )

    # Verifica che la somma di sentence_count corrisponda al numero di righe di master_sentences
    expected_sents = int(master_reviews_df["sentence_count"].sum())
    if expected_sents != len(master_sentences_df):
        raise ValueError(
            f"Somma sentence_count ({expected_sents}) != righe master_sentences ({len(master_sentences_df)})."
        )

    # Controllo valori nulli sulle colonne non opzionali (tutte tranne polarity_* / review_polarity_*)
    optional_cols = set(ASPECT_POLARITY_COLS) | set(REVIEW_ASPECT_POLARITY_COLS)
    rev_core_cols = [c for c in master_reviews_df.columns if c not in optional_cols]
    sent_core_cols = [c for c in master_sentences_df.columns if c not in optional_cols]

    rev_core_nulls = int(master_reviews_df[rev_core_cols].isna().sum().sum())
    sent_core_nulls = int(master_sentences_df[sent_core_cols].isna().sum().sum())
    if rev_core_nulls > 0 or sent_core_nulls > 0:
        raise ValueError(
            f"Trovati valori nulli inattesi: master_reviews={rev_core_nulls}, master_sentences={sent_core_nulls}."
        )

    # Riepilogo cross-dimensionale preliminare
    n_rev = len(master_reviews_df)
    n_sent = len(master_sentences_df)
    agreement_counts = {
        str(k): int(v) for k, v in master_reviews_df["abuse_level_agreement"].value_counts().items()
    }
    agreement_pct = {k: round(v / n_rev * 100, 3) for k, v in agreement_counts.items()} if n_rev else {}

    abusive_sents = master_sentences_df[master_sentences_df["is_abusive"]]
    non_abusive_sents = master_sentences_df[~master_sentences_df["is_abusive"]]

    n_ab_s = len(abusive_sents)
    top5_emo_abusive = (
        {
            str(k): round(int(v) / n_ab_s * 100, 3)
            for k, v in abusive_sents["top1_emotion"].value_counts().head(5).items()
        }
        if n_ab_s
        else {}
    )
    n_non_ab_s = len(non_abusive_sents)
    top5_emo_non_abusive = (
        {
            str(k): round(int(v) / n_non_ab_s * 100, 3)
            for k, v in non_abusive_sents["top1_emotion"].value_counts().head(5).items()
        }
        if n_non_ab_s
        else {}
    )

    return {
        "integrity_checks": {
            "all_checks_passed": True,
            "unique_keys_verified": True,
            "review_sentence_fk_match": True,
            "sentence_count_sum_match": True,
            "master_reviews_core_nulls": rev_core_nulls,
            "master_sentences_core_nulls": sent_core_nulls,
        },
        "master_reviews": {
            "rows": int(n_rev),
            "columns": int(master_reviews_df.shape[1]),
            "unique_movies": int(master_reviews_df["movie_id"].nunique()) if n_rev else 0,
            "abuse_level_agreement_counts": agreement_counts,
            "abuse_level_agreement_pct": agreement_pct,
            "reviews_with_mixed_aspect_polarity_pct": round(
                float(master_reviews_df["has_mixed_aspect_polarity"].mean() * 100), 3
            )
            if n_rev
            else 0.0,
            "reviews_abusive_in_positive_context_pct": round(
                float(master_reviews_df["is_abusive_in_positive_context_review"].mean() * 100), 3
            )
            if n_rev
            else 0.0,
        },
        "master_sentences": {
            "rows": int(n_sent),
            "columns": int(master_sentences_df.shape[1]),
            "abusive_sentences_count": int(n_ab_s),
            "abusive_sentences_pct": round(n_ab_s / n_sent * 100, 3) if n_sent else 0.0,
            "abusive_with_positive_emotion_pct_of_abusive": round(
                float(abusive_sents["has_positive_emotion"].mean() * 100), 3
            )
            if n_ab_s
            else 0.0,
            "abusive_with_positive_aspect_pct_of_abusive": round(
                float(abusive_sents["has_positive_aspect"].mean() * 100), 3
            )
            if n_ab_s
            else 0.0,
            "abusive_in_high_rating_pct_of_abusive": round(
                float((abusive_sents["rating_band"] == "high").mean() * 100), 3
            )
            if n_ab_s
            else 0.0,
            "top5_primary_emotions_in_abusive_sentences_pct": top5_emo_abusive,
            "top5_primary_emotions_in_non_abusive_sentences_pct": top5_emo_non_abusive,
        },
    }


def run_integration(
    processed_dir: Path = PROCESSED_DATA_DIR,
    absa_suffix: str = "",
    allow_subset: bool = False,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any], dict[str, Path]]:
    """Carica gli 8 Parquet dei Task 1–4, costruisce e verifica le master table e le salva."""
    required_files = {
        "imdb_reviews": processed_dir / "imdb_reviews_clean.parquet",
        "abuse_reviews": processed_dir / "abuse_reviews.parquet",
        "emotions_reviews": processed_dir / "emotions_reviews.parquet",
        "absa_reviews": processed_dir / f"absa_reviews_agg{absa_suffix}.parquet",
        "imdb_sentences": processed_dir / "imdb_sentences.parquet",
        "abuse_sentences": processed_dir / "abuse_sentences.parquet",
        "emotions_sentences": processed_dir / "emotions_sentences.parquet",
        "absa_sentences": processed_dir / f"absa_sentences{absa_suffix}.parquet",
    }
    missing = [f"{k}: {p}" for k, p in required_files.items() if not p.exists()]
    if missing:
        raise FileNotFoundError("File Parquet mancanti per l'integrazione:\n  - " + "\n  - ".join(missing))

    master_sentences = build_master_sentences(
        imdb_sentences_df=pd.read_parquet(required_files["imdb_sentences"]),
        abuse_sentences_df=pd.read_parquet(required_files["abuse_sentences"]),
        emotions_sentences_df=pd.read_parquet(required_files["emotions_sentences"]),
        absa_sentences_df=pd.read_parquet(required_files["absa_sentences"]),
        allow_subset=allow_subset,
    )

    master_reviews = build_master_reviews(
        imdb_reviews_df=pd.read_parquet(required_files["imdb_reviews"]),
        abuse_reviews_df=pd.read_parquet(required_files["abuse_reviews"]),
        emotions_reviews_df=pd.read_parquet(required_files["emotions_reviews"]),
        absa_reviews_agg_df=pd.read_parquet(required_files["absa_reviews"]),
        master_sentences_df=master_sentences,
        allow_subset=allow_subset,
    )

    summary = verify_master_tables(master_reviews, master_sentences)

    out_reviews = processed_dir / f"master_reviews{absa_suffix}.parquet"
    out_sentences = processed_dir / f"master_sentences{absa_suffix}.parquet"
    out_summary = processed_dir / f"master_summary{absa_suffix}.json"

    master_reviews.to_parquet(out_reviews, index=False)
    master_sentences.to_parquet(out_sentences, index=False)
    out_summary.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    saved = {
        "master_reviews": out_reviews,
        "master_sentences": out_sentences,
        "master_summary": out_summary,
    }
    return master_reviews, master_sentences, summary, saved


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Task 5 — Integrazione e verifica Master Tables (Task 1–4)."
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_b = sub.add_parser("build", help="Costruisce master_reviews.parquet e master_sentences.parquet.")
    p_b.add_argument("--processed-dir", type=Path, default=PROCESSED_DATA_DIR)
    p_b.add_argument("--absa-suffix", type=str, default="", help="Suffisso opzionale ABSA (es. '_strat20000').")
    p_b.add_argument("--allow-subset", action="store_true", help="Consente join inner su sottoinsieme ABSA.")

    p_v = sub.add_parser("verify", help="Verifica integrità delle master table già salvate su disco.")
    p_v.add_argument("--master-reviews", type=Path, default=MASTER_REVIEWS_PARQUET)
    p_v.add_argument("--master-sentences", type=Path, default=MASTER_SENTENCES_PARQUET)

    return parser


def main(argv: Iterable[str] | None = None) -> None:
    parser = build_arg_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)

    if args.command == "build":
        _, _, summary, saved = run_integration(
            processed_dir=args.processed_dir,
            absa_suffix=args.absa_suffix,
            allow_subset=args.allow_subset,
        )
        print(json.dumps(summary, indent=2, ensure_ascii=False))
        print("Output salvati:")
        for k, p in saved.items():
            print(f"  - {k}: {p}")

    elif args.command == "verify":
        rev_df = pd.read_parquet(args.master_reviews)
        sent_df = pd.read_parquet(args.master_sentences)
        summary = verify_master_tables(rev_df, sent_df)
        print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
