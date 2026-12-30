"""Task 6 — I 7 Esperimenti Analitici e Visualizzazioni (Beyond IMDb Ratings).

Implementa in modo riproducibile tutti e 7 gli esperimenti previsti dalla proposta,
generando **un solo grafico per ogni immagine PNG (300 dpi)** con titoli in sentence
case italiano, terminologia coerente (senza "abusivo"/"abuso") e scale omogenee:

1. Exp 1 — Relazione tra rating e linguaggio offensivo o d'odio (recensioni complete,
   confronto col paper, singole porzioni testuali, recensioni con ≥1 porzione).
2. Exp 2 — Relazione tra emozioni e linguaggio offensivo o d'odio (heatmap e Lift).
3. Exp 3 — Sentiment per aspetto cinematografico al variare del rating (menzioni,
   heatmap Net Sentiment e distribuzione polarità nelle 3 fasce di rating).
4. Exp 4 — Relazione tra aspetti cinematografici e linguaggio offensivo o d'odio.
5. Exp 5 — Relazione tra aspetti cinematografici ed emozioni.
6. Exp 6 — Linguaggio offensivo o d'odio in contesti positivi (+ esempi reali).
7. Exp 7 — Analisi multidimensionale congiunta (heatmap, profilo emotivo per segmento
   di concordanza e radar delle emozioni a scala radiale condivisa).
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any, Iterable

import matplotlib

matplotlib.use("Agg")
from matplotlib.patches import Patch
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy.stats import chi2_contingency, spearmanr

from src.config import (
    FIGURES_DIR,
    GO_EMOTIONS_LABELS,
    GO_EMOTIONS_POSITIVE,
    MASTER_REVIEWS_PARQUET,
    MASTER_SENTENCES_PARQUET,
    MOVIE_ASPECTS,
    PROJECT_ROOT,
    REPORTS_DIR,
    TABLES_DIR,
    emotion_to_group,
)

sns.set_theme(style="whitegrid", context="notebook")

ASPECT_COLORS = {
    "Storyline": "#1f77b4",
    "Acting": "#ff7f0e",
    "Cinematography": "#2ca02c",
    "Soundtrack": "#d62728",
    "Rewatchability": "#9467bd",
}
BAND_ORDER = ("low", "medium", "high")
GROUP_ORDER = ("positive", "neutral", "negative", "ambiguous")
GROUP_LABELS_IT = {
    "positive": "Positivo",
    "neutral": "Neutrale",
    "negative": "Negativo",
    "ambiguous": "Ambiguo",
}
GROUP_COLORS = {
    "positive": "#2ca02c",
    "neutral": "#7f7f7f",
    "negative": "#d62728",
    "ambiguous": "#ff7f0e",
}
AGREEMENT_LABELS = {
    "neither_abusive": "Nessun contenuto\noffensivo o d'odio",
    "only_sentence_abusive": "Solo nelle singole\nporzioni testuali",
    "both_abusive": "Sia recensione\nsia porzioni",
    "only_review_abusive": "Solo nella\nrecensione completa",
}


def _rel_str(path: Path) -> str:
    return str(path.relative_to(PROJECT_ROOT)) if path.is_relative_to(PROJECT_ROOT) else str(path)


def _cramers_v_and_chi2(contingency: pd.DataFrame) -> dict[str, float]:
    """Calcola Chi-quadro, p-value e Cramér's V su una tabella di contingenza."""
    arr = contingency.to_numpy(dtype=np.float64)
    arr = arr[arr.sum(axis=1) > 0]
    if arr.size == 0:
        return {"chi2": 0.0, "p_value": 1.0, "cramers_v": 0.0, "dof": 0}
    arr = arr[:, arr.sum(axis=0) > 0]
    if arr.shape[0] < 2 or arr.shape[1] < 2:
        return {"chi2": 0.0, "p_value": 1.0, "cramers_v": 0.0, "dof": 0}

    chi2, p_val, dof, _ = chi2_contingency(arr)
    n = arr.sum()
    min_dim = min(arr.shape) - 1
    v = math.sqrt(chi2 / (n * min_dim)) if n > 0 and min_dim > 0 else 0.0
    return {
        "chi2": round(float(chi2), 3),
        "p_value": float(f"{p_val:.3e}"),
        "cramers_v": round(float(v), 4),
        "dof": int(dof),
    }


def _safe_spearman(x: Iterable[float], y: Iterable[float]) -> dict[str, float]:
    """Calcola correlazione di Spearman gestendo serie costanti."""
    x_arr = np.asarray(list(x), dtype=np.float64)
    y_arr = np.asarray(list(y), dtype=np.float64)
    if len(x_arr) < 3 or np.std(x_arr) == 0 or np.std(y_arr) == 0:
        return {"rho": 0.0, "p_value": 1.0}
    rho, p_val = spearmanr(x_arr, y_arr)
    return {
        "rho": round(float(rho), 4),
        "p_value": float(f"{p_val:.3e}"),
    }


def _load_paper_original_abuse_by_rating(paper_dir: Path | None = None) -> pd.DataFrame | None:
    """Carica le percentuali del paper originale se i CSV locali sono presenti."""
    target_dir = paper_dir or (PROJECT_ROOT / "Processed data and plots")
    if not target_dir.exists():
        return None
    rows = []
    for rating in range(1, 11):
        csv_path = target_dir / f"processed_classified_file{rating}.csv"
        if not csv_path.exists():
            return None
        df = pd.read_csv(csv_path, usecols=["predicted_class"])
        counts = df["predicted_class"].value_counts(normalize=True) * 100
        rows.append(
            {
                "rating": rating,
                "paper_hate_pct": round(float(counts.get(0, 0.0)), 3),
                "paper_offensive_pct": round(float(counts.get(1, 0.0)), 3),
            }
        )
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# ESPERIMENTO 1 — Relazione tra rating e linguaggio offensivo o d'odio
# ---------------------------------------------------------------------------
def run_exp1_rating_vs_abuse(
    reviews_df: pd.DataFrame,
    sentences_df: pd.DataFrame,
    figures_dir: Path,
    tables_dir: Path,
    include_paper_baseline: bool = True,
) -> dict[str, Any]:
    """Exp 1: un grafico distinto per immagine (recensioni complete, confronto paper, porzioni, ≥1 porzione)."""
    ratings = sorted(reviews_df["rating"].unique().tolist())
    rows = []
    for r in ratings:
        r_rev = reviews_df[reviews_df["rating"] == r]
        r_sent = sentences_df[sentences_df["rating"] == r]
        rows.append(
            {
                "rating": int(r),
                "reviews_count": int(len(r_rev)),
                "review_hate_pct": round(float((r_rev["abuse_label_id"] == 0).mean() * 100), 3),
                "review_offensive_pct": round(float((r_rev["abuse_label_id"] == 1).mean() * 100), 3),
                "review_total_abuse_pct": round(float(r_rev["review_is_abusive"].mean() * 100), 3),
                "reviews_with_abusive_sentence_pct": round(
                    float(r_rev["has_abusive_sentence"].mean() * 100), 3
                ),
                "sentences_count": int(len(r_sent)),
                "sentence_hate_pct": round(float((r_sent["abuse_label_id"] == 0).mean() * 100), 3),
                "sentence_offensive_pct": round(float((r_sent["abuse_label_id"] == 1).mean() * 100), 3),
                "sentence_total_abuse_pct": round(float(r_sent["is_abusive"].mean() * 100), 3),
            }
        )

    table = pd.DataFrame(rows)
    paper_df = _load_paper_original_abuse_by_rating() if include_paper_baseline else None
    if paper_df is not None:
        table = table.merge(paper_df, on="rating", how="left")

    table_path = tables_dir / "exp1_rating_vs_abuse.csv"
    table.to_csv(table_path, index=False)

    spearman_rev = _safe_spearman(table["rating"], table["review_total_abuse_pct"])
    spearman_sent = _safe_spearman(table["rating"], table["sentence_total_abuse_pct"])
    spearman_any_sent = _safe_spearman(table["rating"], table["reviews_with_abusive_sentence_pct"])
    chi2_band_rev = _cramers_v_and_chi2(pd.crosstab(reviews_df["rating_band"], reviews_df["abuse_label"]))
    chi2_band_sent = _cramers_v_and_chi2(pd.crosstab(sentences_df["rating_band"], sentences_df["abuse_label"]))

    x = np.arange(len(table))
    width = 0.38
    saved_figs: list[str] = []

    # 1A: Analisi delle recensioni complete
    fig, ax = plt.subplots(figsize=(8.8, 4.8), dpi=300)
    ax.bar(x - width / 2, table["review_hate_pct"], width, label="Hate Speech (d'odio)", color="#6baed6")
    ax.bar(x + width / 2, table["review_offensive_pct"], width, label="Offensive Language (offensivo)", color="#fd8d3c")
    ax.set_xticks(x)
    ax.set_xticklabels(table["rating"].astype(str))
    ax.set_xlabel("Rating IMDb")
    ax.set_ylabel("Percentuale di recensioni (%)")
    ax.set_title("Esperimento 1 — Analisi delle recensioni complete", fontsize=12, fontweight="bold")
    ax.legend(fontsize=9, loc="upper right")
    fig.tight_layout()
    fig1a_path = figures_dir / "exp1a_reviews_complete.png"
    fig.savefig(fig1a_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    saved_figs.append(_rel_str(fig1a_path))

    # 1B: Confronto Offensive Language col paper originale (solo se presente)
    if "paper_offensive_pct" in table.columns:
        fig, ax = plt.subplots(figsize=(8.8, 4.8), dpi=300)
        ax.bar(x - width / 2, table["review_offensive_pct"], width, label="Nostro modello (Offensive Language %)", color="#fd8d3c")
        ax.bar(x + width / 2, table["paper_offensive_pct"], width, label="Paper originale (Offensive Language %)", color="#a63603")
        ax.set_xticks(x)
        ax.set_xticklabels(table["rating"].astype(str))
        ax.set_xlabel("Rating IMDb")
        ax.set_ylabel("Percentuale di recensioni (%)")
        ax.set_title(
            "Esperimento 1 — Confronto Offensive Language: nostro modello vs paper originale",
            fontsize=11.5,
            fontweight="bold",
        )
        ax.legend(fontsize=9, loc="upper right")
        fig.tight_layout()
        fig1b_path = figures_dir / "exp1b_paper_comparison.png"
        fig.savefig(fig1b_path, dpi=300, bbox_inches="tight")
        plt.close(fig)
        saved_figs.append(_rel_str(fig1b_path))

    # 1C: Analisi delle singole porzioni testuali
    fig, ax = plt.subplots(figsize=(8.8, 4.8), dpi=300)
    ax.bar(x - width / 2, table["sentence_hate_pct"], width, label="Hate Speech (d'odio)", color="#6baed6")
    ax.bar(x + width / 2, table["sentence_offensive_pct"], width, label="Offensive Language (offensivo)", color="#fd8d3c")
    ax.set_xticks(x)
    ax.set_xticklabels(table["rating"].astype(str))
    ax.set_xlabel("Rating IMDb")
    ax.set_ylabel("Percentuale di porzioni testuali (%)")
    ax.set_title("Esperimento 1 — Analisi delle singole porzioni testuali", fontsize=12, fontweight="bold")
    ax.legend(fontsize=9, loc="upper right")
    fig.tight_layout()
    fig1c_path = figures_dir / "exp1c_text_chunks.png"
    fig.savefig(fig1c_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    saved_figs.append(_rel_str(fig1c_path))

    # 1D: Recensioni con almeno una porzione testuale offensiva o d'odio
    fig, ax = plt.subplots(figsize=(8.8, 4.8), dpi=300)
    vals_1d = table["reviews_with_abusive_sentence_pct"].to_numpy()
    bars = ax.bar(x, vals_1d, width=0.6, color="#238b45", alpha=0.85)
    for bar, val in zip(bars, vals_1d):
        ax.text(bar.get_x() + bar.get_width() / 2, val + 0.5, f"{val:.1f}%", ha="center", va="bottom", fontsize=8.5)
    ax.set_ylim(0, max(float(vals_1d.max()) * 1.15, 5.0))
    ax.set_xticks(x)
    ax.set_xticklabels(table["rating"].astype(str))
    ax.set_xlabel("Rating IMDb")
    ax.set_ylabel("Recensioni con almeno una porzione offensiva o d'odio (%)")
    ax.set_title(
        "Esperimento 1 — Recensioni con almeno una porzione offensiva o d'odio",
        fontsize=12,
        fontweight="bold",
    )
    fig.tight_layout()
    fig1d_path = figures_dir / "exp1d_reviews_with_offensive_chunk.png"
    fig.savefig(fig1d_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    saved_figs.append(_rel_str(fig1d_path))

    return {
        "figures": saved_figs,
        "table": _rel_str(table_path),
        "has_paper_baseline_comparison": paper_df is not None,
        "spearman_rating_vs_review_abuse": spearman_rev,
        "spearman_rating_vs_sentence_abuse": spearman_sent,
        "spearman_rating_vs_any_abusive_sentence": spearman_any_sent,
        "chi2_rating_band_vs_review_abuse": chi2_band_rev,
        "chi2_rating_band_vs_sentence_abuse": chi2_band_sent,
        "rating_1_vs_10": {
            "rating_1_review_abuse_pct": float(table.iloc[0]["review_total_abuse_pct"]),
            "rating_10_review_abuse_pct": float(table.iloc[-1]["review_total_abuse_pct"]),
            "rating_1_any_abusive_sent_pct": float(table.iloc[0]["reviews_with_abusive_sentence_pct"]),
            "rating_10_any_abusive_sent_pct": float(table.iloc[-1]["reviews_with_abusive_sentence_pct"]),
        },
    }


# ---------------------------------------------------------------------------
# ESPERIMENTO 2 — Relazione tra emozioni e linguaggio offensivo o d'odio
# ---------------------------------------------------------------------------
def _explode_active_emotion_counts(df: pd.DataFrame) -> pd.Series:
    """Conta le occorrenze di ciascuna delle 28 emozioni nella colonna `active_emotions`."""
    if len(df) == 0:
        return pd.Series(0, index=list(GO_EMOTIONS_LABELS), dtype=int)
    exploded = df["active_emotions"].astype(str).str.split("|").explode()
    counts = exploded.value_counts()
    return pd.Series({e: int(counts.get(e, 0)) for e in GO_EMOTIONS_LABELS})


def run_exp2_emotions_vs_abuse(
    sentences_df: pd.DataFrame,
    figures_dir: Path,
    tables_dir: Path,
) -> dict[str, Any]:
    """Exp 2: 2 immagini singole (heatmap emozioni per classe + bar chart Lift)."""
    total_n = len(sentences_df)
    ab_mask = sentences_df["is_abusive"]
    off_mask = sentences_df["abuse_label_id"] == 1
    hate_mask = sentences_df["abuse_label_id"] == 0
    nei_mask = sentences_df["abuse_label_id"] == 2

    all_c = _explode_active_emotion_counts(sentences_df)
    ab_c = _explode_active_emotion_counts(sentences_df[ab_mask])
    off_c = _explode_active_emotion_counts(sentences_df[off_mask])
    hate_c = _explode_active_emotion_counts(sentences_df[hate_mask])
    nei_c = _explode_active_emotion_counts(sentences_df[nei_mask])

    n_ab = max(int(ab_mask.sum()), 1)
    n_off = max(int(off_mask.sum()), 1)
    n_hate = max(int(hate_mask.sum()), 1)
    n_nei = max(int(nei_mask.sum()), 1)

    rows = []
    for emo in GO_EMOTIONS_LABELS:
        p_all = all_c[emo] / max(total_n, 1)
        p_ab = ab_c[emo] / n_ab
        p_off = off_c[emo] / n_off
        p_hate = hate_c[emo] / n_hate
        p_nei = nei_c[emo] / n_nei
        lift = (p_ab / p_all) if p_all > 0 else 0.0
        rows.append(
            {
                "emotion": emo,
                "emotion_group": emotion_to_group(emo),
                "overall_pct": round(p_all * 100, 3),
                "neither_pct": round(p_nei * 100, 3),
                "offensive_pct": round(p_off * 100, 3),
                "hate_speech_pct": round(p_hate * 100, 3),
                "abusive_pct": round(p_ab * 100, 3),
                "lift_in_abusive": round(lift, 3),
                "abusive_count": int(ab_c[emo]),
            }
        )

    emo_table = pd.DataFrame(rows).sort_values("abusive_pct", ascending=False).reset_index(drop=True)
    emo_table_path = tables_dir / "exp2_emotions_vs_abuse_sentences.csv"
    emo_table.to_csv(emo_table_path, index=False)

    ct_groups = pd.crosstab(sentences_df["abuse_label"], sentences_df["sentiment_group"])
    ct_groups_pct = (ct_groups.div(ct_groups.sum(axis=1), axis=0) * 100).round(3)
    group_table_path = tables_dir / "exp2_emotion_groups_vs_abuse.csv"
    ct_groups_pct.to_csv(group_table_path)

    chi2_groups = _cramers_v_and_chi2(ct_groups)

    # 2A: Heatmap top 12 emozioni per classe di linguaggio
    top12 = emo_table.head(12)
    heat_df = top12.set_index("emotion")[["neither_pct", "offensive_pct", "hate_speech_pct"]]
    heat_df.columns = ["Neither (%)", "Offensive Language (%)", "Hate Speech (%)"]

    fig, ax = plt.subplots(figsize=(8.2, 5.8), dpi=300)
    sns.heatmap(
        heat_df,
        annot=True,
        fmt=".2f",
        cmap="YlOrRd",
        ax=ax,
        cbar_kws={"label": "Percentuale di porzioni testuali (%)"},
    )
    ax.set_ylabel("Emozione (GoEmotions)")
    ax.set_xlabel("Classe di linguaggio")
    ax.set_title("Esperimento 2 — Top 12 emozioni attive per classe di linguaggio", fontsize=12, fontweight="bold", pad=12)
    fig.tight_layout()
    fig2a_path = figures_dir / "exp2a_emotions_vs_offensive_heatmap.png"
    fig.savefig(fig2a_path, dpi=300, bbox_inches="tight")
    plt.close(fig)

    # 2B: Bar chart orizzontale del Lift
    lift_candidates = emo_table[emo_table["overall_pct"] >= 0.2].sort_values(
        "lift_in_abusive", ascending=True
    )
    lift_plot_df = pd.concat([lift_candidates.head(5), lift_candidates.tail(10)]).drop_duplicates("emotion")

    fig, ax = plt.subplots(figsize=(9.0, 5.6), dpi=300)
    bar_colors = [GROUP_COLORS[g] for g in lift_plot_df["emotion_group"]]
    ax.barh(lift_plot_df["emotion"], lift_plot_df["lift_in_abusive"], color=bar_colors)
    ax.axvline(1.0, color="black", linestyle="--", linewidth=1.2)
    ax.set_xlim(0, max(float(lift_plot_df["lift_in_abusive"].max()) * 1.12, 1.5))
    ax.set_xlabel("Lift nei testi offensivi o d'odio  [ P(emozione | offensivo/d'odio) / P(emozione) ]")
    ax.set_ylabel("Emozione (GoEmotions)")
    ax.set_title(
        "Esperimento 2 — Sovra e sotto-rappresentazione delle emozioni nei testi offensivi o d'odio (Lift)",
        fontsize=11.5,
        fontweight="bold",
        pad=12,
    )
    legend_handles = [Patch(facecolor=GROUP_COLORS[g], label=GROUP_LABELS_IT[g]) for g in GROUP_ORDER]
    ax.legend(handles=legend_handles, title="Gruppo emotivo", loc="lower right", fontsize=8.5)
    fig.tight_layout()
    fig2b_path = figures_dir / "exp2b_emotions_lift.png"
    fig.savefig(fig2b_path, dpi=300, bbox_inches="tight")
    plt.close(fig)

    top_lift = (
        emo_table[emo_table["overall_pct"] >= 0.2]
        .sort_values("lift_in_abusive", ascending=False)
        .head(8)[["emotion", "emotion_group", "abusive_pct", "overall_pct", "lift_in_abusive"]]
        .to_dict(orient="records")
    )
    return {
        "figures": [_rel_str(fig2a_path), _rel_str(fig2b_path)],
        "tables": [_rel_str(emo_table_path), _rel_str(group_table_path)],
        "chi2_abuse_vs_emotion_group": chi2_groups,
        "emotion_groups_pct_by_abuse": ct_groups_pct.to_dict(orient="index"),
        "top_lift_emotions_in_abusive": top_lift,
    }


# ---------------------------------------------------------------------------
# ESPERIMENTO 3 — Sentiment per aspetto cinematografico al variare del rating
# ---------------------------------------------------------------------------
def run_exp3_aspect_sentiment_vs_rating(
    sentences_df: pd.DataFrame,
    figures_dir: Path,
    tables_dir: Path,
) -> dict[str, Any]:
    """Exp 3: 5 immagini singole (menzioni, heatmap Net Sentiment e 1 immagine per fascia di rating)."""
    ratings = sorted(sentences_df["rating"].unique().tolist())
    rows = []
    for r in ratings:
        sub = sentences_df[sentences_df["rating"] == r]
        total_mentions = sum(int(sub[f"polarity_{a.lower()}"].notna().sum()) for a in MOVIE_ASPECTS)
        for a in MOVIE_ASPECTS:
            a_low = a.lower()
            pol = sub[f"polarity_{a_low}"].dropna()
            n_m = len(pol)
            pos_pct = float((pol == "positive").mean() * 100) if n_m else 0.0
            neg_pct = float((pol == "negative").mean() * 100) if n_m else 0.0
            neu_pct = float((pol == "neutral").mean() * 100) if n_m else 0.0
            avg_score = float(sub.loc[pol.index, f"score_{a_low}"].mean()) if n_m else 0.0
            rows.append(
                {
                    "rating": int(r),
                    "aspect": a,
                    "mentions": int(n_m),
                    "mention_share_pct": round((n_m / total_mentions * 100) if total_mentions else 0.0, 3),
                    "avg_intensity": round(avg_score, 4),
                    "positive_pct": round(pos_pct, 3),
                    "negative_pct": round(neg_pct, 3),
                    "neutral_pct": round(neu_pct, 3),
                    "net_sentiment": round(pos_pct - neg_pct, 3),
                }
            )

    table = pd.DataFrame(rows)
    table_path = tables_dir / "exp3_aspect_sentiment_by_rating.csv"
    table.to_csv(table_path, index=False)

    high_thr_summary: dict[str, dict[str, float]] = {}
    for a in MOVIE_ASPECTS:
        a_low = a.lower()
        mask50 = (sentences_df[f"score_{a_low}"] > 0.5) & sentences_df[f"polarity_{a_low}"].notna()
        pol50 = sentences_df.loc[mask50, f"polarity_{a_low}"]
        n50 = len(pol50)
        high_thr_summary[a] = {
            "mentions_thr05": int(n50),
            "mention_pct_thr05": round(n50 / max(len(sentences_df), 1) * 100, 3),
            "positive_pct_thr05": round(float((pol50 == "positive").mean() * 100), 2) if n50 else 0.0,
            "negative_pct_thr05": round(float((pol50 == "negative").mean() * 100), 2) if n50 else 0.0,
        }

    saved_figs: list[str] = []

    # 3A: Quota menzioni per aspetto e rating
    fig, ax = plt.subplots(figsize=(9.5, 5.0), dpi=300)
    for a in MOVIE_ASPECTS:
        sub_a = table[table["aspect"] == a].sort_values("rating")
        ax.plot(
            sub_a["rating"],
            sub_a["mention_share_pct"],
            color=ASPECT_COLORS[a],
            marker="o",
            markersize=6.5,
            lw=2.0,
            label=a,
        )
    ax.set_xticks(ratings)
    ax.set_xlabel("Rating IMDb")
    ax.set_ylabel("Quota di menzioni tra i 5 aspetti (%)")
    ax.set_title(
        "Esperimento 3 — Quota di menzioni per aspetto cinematografico al variare del rating",
        fontsize=12,
        fontweight="bold",
        pad=14,
    )
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=5, frameon=True, fontsize=9)
    fig.tight_layout()
    fig3a_path = figures_dir / "exp3a_aspect_mentions_by_rating.png"
    fig.savefig(fig3a_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    saved_figs.append(_rel_str(fig3a_path))

    # 3B: Heatmap Net Sentiment (5 aspetti x 10 rating)
    net_pivot = table.pivot(index="aspect", columns="rating", values="net_sentiment").loc[list(MOVIE_ASPECTS)]
    fig, ax = plt.subplots(figsize=(10.5, 4.6), dpi=300)
    sns.heatmap(
        net_pivot,
        annot=True,
        fmt=".1f",
        cmap="RdYlGn",
        center=0.0,
        linewidths=0.4,
        ax=ax,
        cbar_kws={"label": "Net Sentiment (% positivo − % negativo)"},
    )
    ax.set_xlabel("Rating IMDb")
    ax.set_ylabel("Aspetto cinematografico")
    ax.set_title(
        "Esperimento 3 — Net Sentiment per aspetto cinematografico e rating IMDb",
        fontsize=12,
        fontweight="bold",
        pad=12,
    )
    fig.tight_layout()
    fig3b_path = figures_dir / "exp3b_aspect_net_sentiment_heatmap.png"
    fig.savefig(fig3b_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    saved_figs.append(_rel_str(fig3b_path))

    # 3C, 3D, 3E: 3 immagini singole (una per fascia di rating, stessa scala Y 0..90%)
    band_specs = [
        ("low", "exp3c_aspect_polarity_band_low.png", "Esperimento 3 — Polarità per aspetto nella fascia low (rating 1–3)"),
        ("medium", "exp3d_aspect_polarity_band_medium.png", "Esperimento 3 — Polarità per aspetto nella fascia medium (rating 4–6)"),
        ("high", "exp3e_aspect_polarity_band_high.png", "Esperimento 3 — Polarità per aspetto nella fascia high (rating 7–10)"),
    ]
    x = np.arange(len(MOVIE_ASPECTS))
    w = 0.25

    for band, fname, title in band_specs:
        sub_b = sentences_df[sentences_df["rating_band"] == band]
        pos_v, neu_v, neg_v = [], [], []
        for a in MOVIE_ASPECTS:
            pol = sub_b[f"polarity_{a.lower()}"].dropna()
            n_m = len(pol)
            pos_v.append(float((pol == "positive").mean() * 100) if n_m else 0.0)
            neu_v.append(float((pol == "neutral").mean() * 100) if n_m else 0.0)
            neg_v.append(float((pol == "negative").mean() * 100) if n_m else 0.0)

        fig, ax = plt.subplots(figsize=(8.6, 4.8), dpi=300)
        ax.bar(x - w, pos_v, w, label="Positivo", color="#55A868")
        ax.bar(x, neu_v, w, label="Neutrale", color="#8C8C8C")
        ax.bar(x + w, neg_v, w, label="Negativo", color="#C44E52")
        ax.set_xticks(x)
        ax.set_xticklabels(MOVIE_ASPECTS)
        ax.set_ylim(0, 90)
        ax.set_xlabel("Aspetto cinematografico")
        ax.set_ylabel("Percentuale di porzioni testuali per aspetto (%)")
        ax.set_title(title, fontsize=12, fontweight="bold", pad=12)
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=3, frameon=True, fontsize=9)
        fig.tight_layout()
        fpath = figures_dir / fname
        fig.savefig(fpath, dpi=300, bbox_inches="tight")
        plt.close(fig)
        saved_figs.append(_rel_str(fpath))

    spearman_by_aspect = {
        a: _safe_spearman(
            table[table["aspect"] == a]["rating"],
            table[table["aspect"] == a]["net_sentiment"],
        )
        for a in MOVIE_ASPECTS
    }

    return {
        "figures": saved_figs,
        "table": _rel_str(table_path),
        "spearman_rating_vs_net_sentiment": spearman_by_aspect,
        "sensitivity_threshold_05": high_thr_summary,
    }


# ---------------------------------------------------------------------------
# ESPERIMENTO 4 — Relazione tra aspetti cinematografici e linguaggio offensivo o d'odio
# ---------------------------------------------------------------------------
def run_exp4_aspects_vs_abuse(
    sentences_df: pd.DataFrame,
    figures_dir: Path,
    tables_dir: Path,
) -> dict[str, Any]:
    """Exp 4: 2 immagini singole (barre impilate per aspetto + heatmap aspetto × polarità)."""
    baseline_abuse_pct = float(sentences_df["is_abusive"].mean() * 100) if len(sentences_df) else 0.0
    aspect_rows = []
    pair_rows = []
    chi2_per_aspect: dict[str, dict[str, float]] = {}

    for a in MOVIE_ASPECTS:
        col = f"polarity_{a.lower()}"
        present = sentences_df[col].notna()
        sub = sentences_df[present]
        n_m = len(sub)
        ab_pct = float(sub["is_abusive"].mean() * 100) if n_m else 0.0
        aspect_rows.append(
            {
                "aspect": a,
                "mentions": int(n_m),
                "hate_speech_pct": round(float((sub["abuse_label_id"] == 0).mean() * 100), 3) if n_m else 0.0,
                "offensive_pct": round(float((sub["abuse_label_id"] == 1).mean() * 100), 3) if n_m else 0.0,
                "total_abuse_pct": round(ab_pct, 3),
                "lift_vs_baseline": round(ab_pct / baseline_abuse_pct, 3) if baseline_abuse_pct > 0 else 0.0,
            }
        )
        chi2_per_aspect[a] = _cramers_v_and_chi2(pd.crosstab(present, sentences_df["is_abusive"]))

        for pol in ("positive", "neutral", "negative"):
            sub_p = sub[sub[col] == pol]
            n_p = len(sub_p)
            pair_rows.append(
                {
                    "aspect": a,
                    "polarity": pol,
                    "count": int(n_p),
                    "hate_speech_pct": round(float((sub_p["abuse_label_id"] == 0).mean() * 100), 3) if n_p else 0.0,
                    "offensive_pct": round(float((sub_p["abuse_label_id"] == 1).mean() * 100), 3) if n_p else 0.0,
                    "total_abuse_pct": round(float(sub_p["is_abusive"].mean() * 100), 3) if n_p else 0.0,
                }
            )

    no_asp = sentences_df[~sentences_df["has_aspect"]]
    n_no = len(no_asp)
    no_ab = float(no_asp["is_abusive"].mean() * 100) if n_no else 0.0
    aspect_rows.append(
        {
            "aspect": "Nessun aspetto",
            "mentions": int(n_no),
            "hate_speech_pct": round(float((no_asp["abuse_label_id"] == 0).mean() * 100), 3) if n_no else 0.0,
            "offensive_pct": round(float((no_asp["abuse_label_id"] == 1).mean() * 100), 3) if n_no else 0.0,
            "total_abuse_pct": round(no_ab, 3),
            "lift_vs_baseline": round(no_ab / baseline_abuse_pct, 3) if baseline_abuse_pct > 0 else 0.0,
        }
    )

    asp_table = pd.DataFrame(aspect_rows)
    pair_table = pd.DataFrame(pair_rows)

    asp_path = tables_dir / "exp4_aspects_vs_abuse.csv"
    pair_path = tables_dir / "exp4_aspect_polarity_vs_abuse.csv"
    asp_table.to_csv(asp_path, index=False)
    pair_table.to_csv(pair_path, index=False)

    # 4A: Barre impilate (Offensive + Hate) coerenti con la linea della media dataset
    fig, ax = plt.subplots(figsize=(8.8, 5.0), dpi=300)
    x = np.arange(len(asp_table))
    off_vals = asp_table["offensive_pct"].to_numpy()
    hate_vals = asp_table["hate_speech_pct"].to_numpy()
    tot_vals = off_vals + hate_vals

    ax.bar(x, off_vals, width=0.58, label="Offensive Language (offensivo)", color="#fd8d3c")
    ax.bar(x, hate_vals, width=0.58, bottom=off_vals, label="Hate Speech (d'odio)", color="#6baed6")
    ax.axhline(
        baseline_abuse_pct,
        color="black",
        linestyle="--",
        linewidth=1.2,
        label=f"Media dataset ({baseline_abuse_pct:.2f}%)",
    )
    for xi, tv in zip(x, tot_vals):
        ax.text(xi, tv + 0.08, f"{tv:.2f}%", ha="center", va="bottom", fontsize=8.5)
    ax.set_ylim(0, max(float(tot_vals.max()) * 1.18, baseline_abuse_pct * 1.25, 1.0))
    ax.set_xticks(x)
    ax.set_xticklabels(asp_table["aspect"], rotation=15, ha="right")
    ax.set_xlabel("Aspetto cinematografico")
    ax.set_ylabel("Porzioni testuali offensive o d'odio (%)")
    ax.set_title(
        "Esperimento 4 — Incidenza di linguaggio offensivo o d'odio per aspetto cinematografico",
        fontsize=11.5,
        fontweight="bold",
        pad=12,
    )
    ax.legend(fontsize=8.5, loc="upper left")
    fig.tight_layout()
    fig4a_path = figures_dir / "exp4a_aspects_vs_offensive_bars.png"
    fig.savefig(fig4a_path, dpi=300, bbox_inches="tight")
    plt.close(fig)

    # 4B: Heatmap (aspetto × polarità)
    pivot = pair_table.pivot(index="aspect", columns="polarity", values="total_abuse_pct").loc[
        list(MOVIE_ASPECTS), ["positive", "neutral", "negative"]
    ]
    pivot_display = pivot.rename(columns={"positive": "Positivo", "neutral": "Neutrale", "negative": "Negativo"})

    fig, ax = plt.subplots(figsize=(7.8, 4.8), dpi=300)
    sns.heatmap(
        pivot_display,
        annot=True,
        fmt=".2f",
        cmap="Reds",
        ax=ax,
        cbar_kws={"label": "Porzioni testuali offensive o d'odio (%)"},
    )
    ax.set_xlabel("Polarità sull'aspetto")
    ax.set_ylabel("Aspetto cinematografico")
    ax.set_title(
        "Esperimento 4 — Contenuti offensivi o d'odio per aspetto e polarità",
        fontsize=12,
        fontweight="bold",
        pad=12,
    )
    fig.tight_layout()
    fig4b_path = figures_dir / "exp4b_aspect_polarity_vs_offensive_heatmap.png"
    fig.savefig(fig4b_path, dpi=300, bbox_inches="tight")
    plt.close(fig)

    return {
        "figures": [_rel_str(fig4a_path), _rel_str(fig4b_path)],
        "tables": [_rel_str(asp_path), _rel_str(pair_path)],
        "baseline_sentence_abuse_pct": round(baseline_abuse_pct, 3),
        "by_aspect": asp_table.to_dict(orient="records"),
        "chi2_presence_vs_abuse": chi2_per_aspect,
        "abuse_pct_by_aspect_and_polarity": pivot.to_dict(orient="index"),
    }


# ---------------------------------------------------------------------------
# ESPERIMENTO 5 — Relazione tra aspetti cinematografici ed emozioni
# ---------------------------------------------------------------------------
def run_exp5_aspects_vs_emotions(
    sentences_df: pd.DataFrame,
    figures_dir: Path,
    tables_dir: Path,
) -> dict[str, Any]:
    """Exp 5: 2 immagini singole (heatmap top 10 emozioni + gruppi emotivi per aspetto)."""
    with_asp = sentences_df[sentences_df["has_aspect"]]
    all_non_neu = _explode_active_emotion_counts(with_asp).drop(labels=["neutral"], errors="ignore")
    top10_emotions = all_non_neu.sort_values(ascending=False).head(10).index.tolist()

    heat_rows = []
    group_rows = []
    for a in MOVIE_ASPECTS:
        sub = sentences_df[sentences_df[f"polarity_{a.lower()}"].notna()]
        n_m = max(len(sub), 1)
        counts = _explode_active_emotion_counts(sub)
        row = {"aspect": a, "mentions": int(len(sub))}
        for emo in top10_emotions:
            row[emo] = round(float(counts[emo] / n_m * 100), 3)
        heat_rows.append(row)

        g_counts = sub["sentiment_group"].value_counts(normalize=True) * 100
        group_rows.append(
            {
                "aspect": a,
                **{g: round(float(g_counts.get(g, 0.0)), 3) for g in GROUP_ORDER},
            }
        )

    heat_table = pd.DataFrame(heat_rows)
    group_table = pd.DataFrame(group_rows)
    table_path = tables_dir / "exp5_aspects_vs_emotions.csv"
    heat_table.to_csv(table_path, index=False)

    # 5A: Heatmap 5 aspetti × top 10 emozioni non neutrali
    fig, ax = plt.subplots(figsize=(10.5, 4.8), dpi=300)
    heat_mat = heat_table.set_index("aspect")[top10_emotions]
    sns.heatmap(
        heat_mat,
        annot=True,
        fmt=".1f",
        cmap="YlGnBu",
        ax=ax,
        cbar_kws={"label": "Percentuale di porzioni testuali dell'aspetto (%)"},
    )
    ax.set_xlabel("Emozione (GoEmotions)")
    ax.set_ylabel("Aspetto cinematografico")
    ax.tick_params(axis="x", rotation=28)
    ax.set_title(
        "Esperimento 5 — Relazione tra aspetti cinematografici ed emozioni",
        fontsize=12,
        fontweight="bold",
        pad=12,
    )
    fig.tight_layout()
    fig5a_path = figures_dir / "exp5a_aspects_vs_emotions_heatmap.png"
    fig.savefig(fig5a_path, dpi=300, bbox_inches="tight")
    plt.close(fig)

    # 5B: Gruppi emotivi per aspetto
    fig, ax = plt.subplots(figsize=(8.6, 5.0), dpi=300)
    bottom = np.zeros(len(group_table))
    x = np.arange(len(group_table))
    for g in GROUP_ORDER:
        vals = group_table[g].to_numpy()
        ax.bar(x, vals, bottom=bottom, label=GROUP_LABELS_IT[g], color=GROUP_COLORS[g], width=0.58)
        bottom += vals
    ax.set_ylim(0, 105)
    ax.set_xticks(x)
    ax.set_xticklabels(group_table["aspect"])
    ax.set_xlabel("Aspetto cinematografico")
    ax.set_ylabel("Distribuzione dei gruppi emotivi (%)")
    ax.set_title(
        "Esperimento 5 — Distribuzione dei gruppi emotivi per aspetto cinematografico",
        fontsize=12,
        fontweight="bold",
        pad=12,
    )
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=4, frameon=True, fontsize=9)
    fig.tight_layout()
    fig5b_path = figures_dir / "exp5b_aspect_emotion_groups.png"
    fig.savefig(fig5b_path, dpi=300, bbox_inches="tight")
    plt.close(fig)

    return {
        "figures": [_rel_str(fig5a_path), _rel_str(fig5b_path)],
        "table": _rel_str(table_path),
        "top10_emotions": top10_emotions,
        "emotion_groups_by_aspect": group_table.set_index("aspect").to_dict(orient="index"),
        "top3_non_neutral_per_aspect": {
            row["aspect"]: sorted(
                [(e, row[e]) for e in top10_emotions], key=lambda item: item[1], reverse=True
            )[:3]
            for row in heat_rows
        },
    }


# ---------------------------------------------------------------------------
# ESPERIMENTO 6 — Linguaggio offensivo o d'odio in contesti positivi
# ---------------------------------------------------------------------------
def run_exp6_abuse_in_positive_contexts(
    sentences_df: pd.DataFrame,
    figures_dir: Path,
    tables_dir: Path,
) -> dict[str, Any]:
    """Exp 6: 2 immagini singole (incidenza contesti positivi + top 8 emozioni positive)."""
    abusive = sentences_df[sentences_df["is_abusive"]].copy()
    n_ab = max(len(abusive), 1)

    strict_pos_mask = (
        (abusive["rating_band"] == "high")
        & abusive["has_positive_emotion"].astype(bool)
        & abusive["has_positive_aspect"].astype(bool)
    )
    any_pos_mask = abusive["is_abusive_positive_context"].astype(bool)

    context_rows = []
    definitions = [
        ("Rating alto (7–10)", abusive["rating_band"] == "high"),
        ("Emozione positiva attiva", abusive["has_positive_emotion"].astype(bool)),
        ("Aspetto con polarità positiva", abusive["has_positive_aspect"].astype(bool)),
        ("Almeno un segnale positivo", any_pos_mask),
        ("Tutti e tre (contesto positivo puro)", strict_pos_mask),
    ]
    for label, mask in definitions:
        sub = abusive[mask]
        n_c = len(sub)
        context_rows.append(
            {
                "positive_context_type": label,
                "count": int(n_c),
                "pct_of_abusive_sentences": round(n_c / n_ab * 100, 3),
                "offensive_share_pct": round(float((sub["abuse_label_id"] == 1).mean() * 100), 2) if n_c else 0.0,
                "hate_speech_share_pct": round(float((sub["abuse_label_id"] == 0).mean() * 100), 2) if n_c else 0.0,
            }
        )

    ctx_table = pd.DataFrame(context_rows)
    ctx_path = tables_dir / "exp6_abuse_positive_contexts.csv"
    ctx_table.to_csv(ctx_path, index=False)

    pos_emo_counts = _explode_active_emotion_counts(abusive)
    pos_only = pos_emo_counts.loc[sorted(GO_EMOTIONS_POSITIVE)].sort_values(ascending=False)
    pos_emo_df = pd.DataFrame(
        {
            "emotion": pos_only.index,
            "count": pos_only.values,
            "pct_of_abusive": np.round(pos_only.values / n_ab * 100, 3),
        }
    )

    strict_df = abusive[strict_pos_mask].sort_values(
        ["rating", "top1_prob", "abuse_confidence"], ascending=[False, False, False]
    )
    examples_cols = [
        "sentence_id",
        "movie_id",
        "rating",
        "abuse_label",
        "abuse_confidence",
        "top1_emotion",
        "top1_prob",
        "detected_aspects",
        "sentence_text",
    ]
    examples_df = strict_df[examples_cols].head(30)
    examples_path = tables_dir / "exp6_positive_abuse_examples.csv"
    examples_df.to_csv(examples_path, index=False)

    # 6A: Incidenza di contesti positivi tra le porzioni offensive o d'odio
    fig, ax = plt.subplots(figsize=(9.2, 4.8), dpi=300)
    y = np.arange(len(ctx_table))
    off_part = ctx_table["pct_of_abusive_sentences"] * (ctx_table["offensive_share_pct"] / 100.0)
    hate_part = ctx_table["pct_of_abusive_sentences"] * (ctx_table["hate_speech_share_pct"] / 100.0)
    tot_part = ctx_table["pct_of_abusive_sentences"].to_numpy()

    ax.barh(y, off_part, label="Offensive Language (offensivo)", color="#fd8d3c")
    ax.barh(y, hate_part, left=off_part, label="Hate Speech (d'odio)", color="#6baed6")
    for yi, tv in zip(y, tot_part):
        ax.text(tv + 0.8, yi, f"{tv:.1f}%", va="center", ha="left", fontsize=8.5)
    ax.set_xlim(0, max(float(tot_part.max()) * 1.16, 10.0))
    ax.set_yticks(y)
    ax.set_yticklabels(ctx_table["positive_context_type"])
    ax.invert_yaxis()
    ax.set_xlabel("Percentuale sulle porzioni offensive o d'odio totali (%)")
    ax.set_title(
        "Esperimento 6 — Incidenza di contesti positivi tra i contenuti offensivi o d'odio",
        fontsize=11.5,
        fontweight="bold",
        pad=12,
    )
    ax.legend(loc="lower right", fontsize=8.5)
    fig.tight_layout()
    fig6a_path = figures_dir / "exp6a_positive_contexts_incidence.png"
    fig.savefig(fig6a_path, dpi=300, bbox_inches="tight")
    plt.close(fig)

    # 6B: Top 8 emozioni positive nei testi offensivi o d'odio
    top8_pos = pos_emo_df.head(8)
    fig, ax = plt.subplots(figsize=(8.6, 4.8), dpi=300)
    ax.barh(top8_pos["emotion"], top8_pos["pct_of_abusive"], color="#55A868")
    ax.invert_yaxis()
    ax.set_xlabel("Percentuale di porzioni offensive o d'odio con l'emozione attiva (%)")
    ax.set_ylabel("Emozione positiva (GoEmotions)")
    ax.set_title(
        "Esperimento 6 — Top 8 emozioni positive nei testi offensivi o d'odio",
        fontsize=12,
        fontweight="bold",
        pad=12,
    )
    fig.tight_layout()
    fig6b_path = figures_dir / "exp6b_positive_emotions_in_offensive.png"
    fig.savefig(fig6b_path, dpi=300, bbox_inches="tight")
    plt.close(fig)

    return {
        "figures": [_rel_str(fig6a_path), _rel_str(fig6b_path)],
        "tables": [_rel_str(ctx_path), _rel_str(examples_path)],
        "total_abusive_sentences": int(len(abusive)),
        "context_breakdown": ctx_table.to_dict(orient="records"),
        "top_positive_emotions_in_abusive": top8_pos.to_dict(orient="records"),
        "sample_strict_positive_examples": examples_df.head(5)[
            ["rating", "abuse_label", "top1_emotion", "detected_aspects", "sentence_text"]
        ].to_dict(orient="records"),
    }


# ---------------------------------------------------------------------------
# ESPERIMENTO 7 — Analisi multidimensionale congiunta (4 immagini singole)
# ---------------------------------------------------------------------------
def run_exp7_multidimensional_analysis(
    reviews_df: pd.DataFrame,
    sentences_df: pd.DataFrame,
    figures_dir: Path,
    tables_dir: Path,
) -> dict[str, Any]:
    """Exp 7: 4 immagini singole (heatmap, profilo emotivo per concordanza, 2 radar separati a scala condivisa)."""
    multi_rows = []
    band_labels = {"low": "Low (1–3)", "medium": "Medium (4–6)", "high": "High (7–10)"}
    for band in BAND_ORDER:
        for abusive_flag in (False, True):
            sub = sentences_df[
                (sentences_df["rating_band"] == band) & (sentences_df["is_abusive"] == abusive_flag)
            ]
            label = f"{band_labels[band]} | {'Con offese o odio' if abusive_flag else 'Senza offese'}"
            rec: dict[str, Any] = {
                "segment": label,
                "rating_band": band,
                "is_abusive": abusive_flag,
                "sentences": int(len(sub)),
                "positive_emotion_pct": round(float(sub["has_positive_emotion"].mean() * 100), 2) if len(sub) else 0.0,
                "negative_emotion_pct": round(float(sub["has_negative_emotion"].mean() * 100), 2) if len(sub) else 0.0,
            }
            for a in MOVIE_ASPECTS:
                pol = sub[f"polarity_{a.lower()}"].dropna()
                net = float((pol == "positive").mean() * 100 - (pol == "negative").mean() * 100) if len(pol) else 0.0
                rec[f"net_{a.lower()}"] = round(net, 2)
            multi_rows.append(rec)

    multi_table = pd.DataFrame(multi_rows)
    multi_path = tables_dir / "exp7_multidimensional_profile.csv"
    multi_table.to_csv(multi_path, index=False)

    seg_rows = []
    seg_order = ["neither_abusive", "only_sentence_abusive", "both_abusive", "only_review_abusive"]
    for seg in seg_order:
        sub = reviews_df[reviews_df["abuse_level_agreement"] == seg]
        n_s = len(sub)
        seg_rows.append(
            {
                "segment": seg,
                "segment_label": AGREEMENT_LABELS[seg].replace("\n", " "),
                "reviews": int(n_s),
                "reviews_pct": round(n_s / max(len(reviews_df), 1) * 100, 3),
                "avg_rating": round(float(sub["rating"].mean()), 3) if n_s else 0.0,
                "avg_word_count": round(float(sub["word_count"].mean()), 1) if n_s else 0.0,
                "avg_sentence_count": round(float(sub["sentence_count"].mean()), 2) if n_s else 0.0,
                "mixed_aspect_polarity_pct": round(float(sub["has_mixed_aspect_polarity"].mean() * 100), 2) if n_s else 0.0,
                "has_positive_emotion_pct": round(float(sub["has_positive_emotion"].mean() * 100), 2) if n_s else 0.0,
                "has_negative_emotion_pct": round(float(sub["has_negative_emotion"].mean() * 100), 2) if n_s else 0.0,
            }
        )
    seg_table = pd.DataFrame(seg_rows)
    seg_path = tables_dir / "exp7_agreement_segments.csv"
    seg_table.to_csv(seg_path, index=False)

    # 7A: Heatmap multidimensionale
    fig, ax = plt.subplots(figsize=(9.8, 5.2), dpi=300)
    net_cols = [f"net_{a.lower()}" for a in MOVIE_ASPECTS]
    heat_df = multi_table.set_index("segment")[net_cols]
    heat_df.columns = list(MOVIE_ASPECTS)
    sns.heatmap(
        heat_df,
        annot=True,
        fmt=".1f",
        cmap="RdYlGn",
        center=0.0,
        linewidths=0.4,
        ax=ax,
        cbar_kws={"label": "Net Sentiment (% positivo − % negativo)"},
    )
    ax.set_title(
        "Esperimento 7 — Net Sentiment per aspetto (fascia di rating e presenza di contenuti offensivi o d'odio)",
        fontsize=11,
        fontweight="bold",
        pad=12,
    )
    ax.set_xlabel("Aspetto cinematografico")
    ax.set_ylabel("Segmento (fascia di rating e classe)")
    fig.tight_layout()
    fig7a_path = figures_dir / "exp7a_multidimensional_heatmap.png"
    fig.savefig(fig7a_path, dpi=300, bbox_inches="tight")
    plt.close(fig)

    # 7B: Solo profilo emotivo per segmento di concordanza (rimosso il grafico della polarità mista)
    plot_segs = seg_table[seg_table["reviews"] > 0].reset_index(drop=True)
    short_labels = [AGREEMENT_LABELS[s] for s in plot_segs["segment"]]
    x = np.arange(len(plot_segs))
    w = 0.34

    fig, ax = plt.subplots(figsize=(9.2, 5.0), dpi=300)
    b_pos = ax.bar(
        x - w / 2,
        plot_segs["has_positive_emotion_pct"],
        w,
        label="Con almeno una emozione positiva",
        color="#55A868",
    )
    b_neg = ax.bar(
        x + w / 2,
        plot_segs["has_negative_emotion_pct"],
        w,
        label="Con almeno una emozione negativa",
        color="#C44E52",
    )
    for bars in (b_pos, b_neg):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 1.0, f"{h:.1f}%", ha="center", va="bottom", fontsize=8.5)
    ax.set_ylim(0, 100)
    ax.set_xticks(x)
    ax.set_xticklabels(short_labels, fontsize=8.8)
    ax.set_xlabel("Segmento di concordanza (recensione completa vs porzioni testuali)")
    ax.set_ylabel("Percentuale di recensioni nel segmento (%)")
    ax.set_title(
        "Esperimento 7 — Profilo emotivo per segmento di concordanza",
        fontsize=12,
        fontweight="bold",
        pad=12,
    )
    ax.legend(fontsize=9, loc="upper right")
    fig.tight_layout()
    fig7b_path = figures_dir / "exp7b_agreement_emotion_profile.png"
    fig.savefig(fig7b_path, dpi=300, bbox_inches="tight")
    plt.close(fig)

    # 7C & 7D: Due radar separati (1 grafico per immagine) con la STESSA scala radiale condivisa
    top6_emo = (
        _explode_active_emotion_counts(reviews_df)
        .drop(labels=["neutral"], errors="ignore")
        .sort_values(ascending=False)
        .head(6)
        .index.tolist()
    )
    angles = [n / float(len(top6_emo)) * 2 * math.pi for n in range(len(top6_emo))]
    angles += angles[:1]

    radar_specs = [
        (
            "exp7c_emotion_radar_clean.png",
            "Esperimento 7 — Radar emozioni (recensioni senza porzioni offensive o d'odio)",
            reviews_df[~reviews_df["has_abusive_sentence"]],
        ),
        (
            "exp7d_emotion_radar_offensive.png",
            "Esperimento 7 — Radar emozioni (recensioni con almeno una porzione offensiva o d'odio)",
            reviews_df[reviews_df["has_abusive_sentence"]],
        ),
    ]

    panel_series: list[dict[str, tuple[int, list[float]]]] = []
    global_max = 10.0
    for _, _, subset in radar_specs:
        series_map: dict[str, tuple[int, list[float]]] = {}
        for band in BAND_ORDER:
            sub_b = subset[subset["rating_band"] == band]
            n_b = max(len(sub_b), 1)
            counts = _explode_active_emotion_counts(sub_b)
            vals = [float(counts[e] / n_b * 100) for e in top6_emo]
            if vals:
                global_max = max(global_max, max(vals))
            vals += vals[:1]
            series_map[band] = (len(sub_b), vals)
        panel_series.append(series_map)

    radial_max = math.ceil(global_max / 10.0) * 10.0
    radial_ticks = list(range(10, int(radial_max) + 1, max(10, int(radial_max // 5))))
    band_colors = {"low": "#d62728", "medium": "#ff7f0e", "high": "#1f77b4"}

    radar_paths: list[str] = []
    for (fname, title, _), series_map in zip(radar_specs, panel_series):
        fig, ax = plt.subplots(figsize=(7.2, 6.2), dpi=300, subplot_kw={"polar": True})
        for band in BAND_ORDER:
            cnt_b, vals = series_map[band]
            ax.plot(angles, vals, lw=2.0, label=f"Fascia {band} (n={cnt_b:,})", color=band_colors[band])
            ax.fill(angles, vals, alpha=0.14, color=band_colors[band])
        ax.set_ylim(0, radial_max)
        ax.set_yticks(radial_ticks)
        ax.set_xticks(angles[:-1])
        ax.set_xticklabels([e.capitalize() for e in top6_emo], fontsize=9.5)
        ax.set_title(title, pad=22, fontsize=11, fontweight="bold")
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.08), ncol=3, frameon=True, fontsize=8.5)
        fig.tight_layout()
        fpath = figures_dir / fname
        fig.savefig(fpath, dpi=300, bbox_inches="tight")
        plt.close(fig)
        radar_paths.append(_rel_str(fpath))

    return {
        "figures": [_rel_str(fig7a_path), _rel_str(fig7b_path), *radar_paths],
        "tables": [_rel_str(multi_path), _rel_str(seg_path)],
        "multidimensional_segments": multi_table.to_dict(orient="records"),
        "agreement_segments": seg_table.to_dict(orient="records"),
        "radar_top6_emotions": top6_emo,
        "radar_shared_radial_max": radial_max,
    }


def run_all_experiments(
    master_reviews_path: Path = MASTER_REVIEWS_PARQUET,
    master_sentences_path: Path = MASTER_SENTENCES_PARQUET,
    reports_dir: Path = REPORTS_DIR,
    experiments: tuple[int, ...] = (1, 2, 3, 4, 5, 6, 7),
    include_paper_baseline: bool = True,
) -> dict[str, Any]:
    """Esegue gli esperimenti selezionati sulle Master Tables salvando grafici, CSV e JSON."""
    figures_dir = reports_dir / "figures"
    tables_dir = reports_dir / "tables"
    figures_dir.mkdir(parents=True, exist_ok=True)
    tables_dir.mkdir(parents=True, exist_ok=True)

    reviews_df = pd.read_parquet(master_reviews_path)
    sentences_df = pd.read_parquet(master_sentences_path)

    results: dict[str, Any] = {
        "dataset": {
            "reviews": int(len(reviews_df)),
            "sentences": int(len(sentences_df)),
            "unique_movies": int(reviews_df["movie_id"].nunique()) if len(reviews_df) else 0,
        },
        "experiments": {},
    }

    if 1 in experiments:
        results["experiments"]["exp1_rating_vs_abuse"] = run_exp1_rating_vs_abuse(
            reviews_df, sentences_df, figures_dir, tables_dir, include_paper_baseline=include_paper_baseline
        )
    if 2 in experiments:
        results["experiments"]["exp2_emotions_vs_abuse"] = run_exp2_emotions_vs_abuse(
            sentences_df, figures_dir, tables_dir
        )
    if 3 in experiments:
        results["experiments"]["exp3_aspect_sentiment_vs_rating"] = run_exp3_aspect_sentiment_vs_rating(
            sentences_df, figures_dir, tables_dir
        )
    if 4 in experiments:
        results["experiments"]["exp4_aspects_vs_abuse"] = run_exp4_aspects_vs_abuse(
            sentences_df, figures_dir, tables_dir
        )
    if 5 in experiments:
        results["experiments"]["exp5_aspects_vs_emotions"] = run_exp5_aspects_vs_emotions(
            sentences_df, figures_dir, tables_dir
        )
    if 6 in experiments:
        results["experiments"]["exp6_abuse_in_positive_contexts"] = run_exp6_abuse_in_positive_contexts(
            sentences_df, figures_dir, tables_dir
        )
    if 7 in experiments:
        results["experiments"]["exp7_multidimensional_analysis"] = run_exp7_multidimensional_analysis(
            reviews_df, sentences_df, figures_dir, tables_dir
        )

    summary_path = reports_dir / "experiments_summary.json"
    summary_path.write_text(json.dumps(results, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return results


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Task 6 — Esecuzione dei 7 Esperimenti Analitici e Visualizzazioni."
    )
    parser.add_argument("--master-reviews", type=Path, default=MASTER_REVIEWS_PARQUET)
    parser.add_argument("--master-sentences", type=Path, default=MASTER_SENTENCES_PARQUET)
    parser.add_argument("--reports-dir", type=Path, default=REPORTS_DIR)
    parser.add_argument(
        "--experiments",
        type=int,
        nargs="+",
        default=[1, 2, 3, 4, 5, 6, 7],
        choices=[1, 2, 3, 4, 5, 6, 7],
        help="Numeri degli esperimenti da eseguire (default: tutti da 1 a 7).",
    )
    parser.add_argument("--no-paper-baseline", action="store_true")
    return parser


def main(argv: Iterable[str] | None = None) -> None:
    parser = build_arg_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)
    results = run_all_experiments(
        master_reviews_path=args.master_reviews,
        master_sentences_path=args.master_sentences,
        reports_dir=args.reports_dir,
        experiments=tuple(args.experiments),
        include_paper_baseline=not args.no_paper_baseline,
    )
    print(f"Completati {len(results['experiments'])} esperimenti.")
    print(f"Riepilogo salvato in: {args.reports_dir / 'experiments_summary.json'}")


if __name__ == "__main__":
    main()
