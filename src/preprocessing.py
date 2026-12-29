"""Task 1: Preprocessing e segmentazione in frasi delle recensioni IMDb.

Gestisce:
- caricamento automatico dei CSV IMDb (sia formato `imdb_reviews_by_rating*.csv`
  sia `reviews_rating_*.csv`);
- gestione valori mancanti e filtraggio dei record `No Rating`;
- pulizia del testo (entità HTML, tag residui, URL, caratteri invisibili/controllo,
  spazi mancanti dopo punteggiatura causati dallo scraping IMDb);
- rimozione duplicati esatti e per coppia `(movie_id, review_text)`;
- suddivisione delle recensioni in singole frasi/porzioni di testo (via NLTK
  `punkt_tab`/`punkt` se disponibile, con fallback regex robusto) e spezzamento
  di frasi run-on troppo lunghe per i limiti di contesto dei Transformer.
"""

from __future__ import annotations

import argparse
import html
import json
import re
import unicodedata
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable

import pandas as pd

from src.config import PROCESSED_DATA_DIR, RAW_IMDB_DIR, rating_to_band

# Abbreviazioni inglesi comuni da non spezzare durante la segmentazione
COMMON_ABBREVIATIONS = frozenset(
    {
        "mr",
        "mrs",
        "ms",
        "dr",
        "prof",
        "sr",
        "jr",
        "st",
        "vs",
        "etc",
        "no",
        "vol",
        "fig",
        "inc",
        "ltd",
        "co",
        "e.g",
        "i.e",
        "u.s",
        "u.k",
    }
)

HTML_TAG_RE = re.compile(r"<[a-zA-Z/][^>]*>")
URL_RE = re.compile(r"(?:https?://\S+|www\.\S+)", re.IGNORECASE)
CONTROL_CHARS_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f\u200b-\u200f\ufeff]")
WHITESPACE_RE = re.compile(r"\s+")
# Punteggiatura finale attaccata a una frase successiva (es. "movie.And", "bad!I")
MISSING_SPACE_RE = re.compile(
    r"(\b[A-Za-z0-9]+)([.!?]+)(?=[A-Z](?:[a-z]|['’]|\s|$))"
)
# Punteggiatura di chiusura per il fallback regex di sentence splitting
REGEX_SENT_SPLIT_RE = re.compile(r'(?<=[.!?])(?:["\'\)\]]+)?\s+(?=[A-Z0-9"\'\(\[])')


@dataclass
class PreprocessingStats:
    """Statistiche riassuntive prodotte dalla pipeline di preprocessing."""

    input_files: int
    raw_rows: int
    dropped_missing: int
    dropped_invalid_rating: int
    dropped_empty_or_short: int
    dropped_duplicates: int
    clean_reviews: int
    unique_movies: int
    total_sentences: int
    avg_sentences_per_review: float
    avg_words_per_review: float
    avg_words_per_sentence: float
    sentence_splitter_backend: str
    rating_distribution: dict[str, int]
    rating_band_distribution: dict[str, int]


def _has_nltk_punkt() -> bool:
    """Verifica se i tokenizzatori di frasi NLTK sono disponibili in locale."""
    try:
        import nltk
    except ImportError:
        return False

    for resource in ("tokenizers/punkt_tab", "tokenizers/punkt"):
        try:
            nltk.data.find(resource)
            return True
        except LookupError:
            continue
    return False


def ensure_nltk_punkt(download: bool = False) -> bool:
    """Ritorna True se NLTK punkt è pronto; opzionalmente tenta il download."""
    if _has_nltk_punkt():
        return True
    if not download:
        return False
    try:
        import nltk

        nltk.download("punkt_tab", quiet=True)
        if _has_nltk_punkt():
            return True
        nltk.download("punkt", quiet=True)
        return _has_nltk_punkt()
    except Exception:
        return False


def fix_missing_sentence_spaces(text: str) -> str:
    """Inserisce uno spazio dopo `.`, `!`, `?` attaccati alla frase successiva.

    Nelle recensioni IMDb del dataset originale oltre il 50% dei testi presenta
    frasi fuse (es. `movie.And`) dovute alla rimozione dei tag `<br/>` in fase
    di scraping. Preserva abbreviazioni comuni (`Mr.`, `Dr.`, `vs.`, ecc.) e
    iniziali singole (`J.K.`).
    """

    def _replace(match: re.Match[str]) -> str:
        word, punct = match.group(1), match.group(2)
        if punct == "." and (len(word) == 1 or word.lower() in COMMON_ABBREVIATIONS):
            return f"{word}{punct}"
        return f"{word}{punct} "

    return MISSING_SPACE_RE.sub(_replace, text)


def clean_review_text(text: object) -> str:
    """Pulisce una singola recensione preservando punteggiatura e struttura utile ai Transformer."""
    if text is None or (isinstance(text, float) and pd.isna(text)):
        return ""

    cleaned = str(text)
    cleaned = html.unescape(cleaned)
    cleaned = HTML_TAG_RE.sub(" ", cleaned)
    cleaned = unicodedata.normalize("NFKC", cleaned)
    cleaned = CONTROL_CHARS_RE.sub("", cleaned)
    cleaned = URL_RE.sub(" ", cleaned)
    cleaned = WHITESPACE_RE.sub(" ", cleaned).strip()
    cleaned = fix_missing_sentence_spaces(cleaned)
    cleaned = WHITESPACE_RE.sub(" ", cleaned).strip()
    return cleaned


def _regex_sentence_split(text: str) -> list[str]:
    """Splitter di frasi regex deterministico usato come fallback se NLTK punkt manca."""
    # Protegge abbreviazioni comuni con un segnaposto temporaneo prima dello split
    placeholder = "\u2063"
    protected = text
    for abbr in COMMON_ABBREVIATIONS:
        pattern = re.compile(rf"\b({re.escape(abbr)})\.(?=\s)", re.IGNORECASE)
        protected = pattern.sub(rf"\1{placeholder}", protected)

    parts = REGEX_SENT_SPLIT_RE.split(protected)
    return [part.replace(placeholder, ".").strip() for part in parts if part.strip()]


def _split_long_chunk(sentence: str, max_words: int) -> list[str]:
    """Spezza una frase run-on troppo lunga in porzioni gestibili dai Transformer."""
    words = sentence.split()
    if len(words) <= max_words:
        return [sentence]

    # Prova prima a spezzare su punto e virgola o virgole se presenti
    clauses = re.split(r"(?<=[;,])\s+", sentence)
    if len(clauses) > 1:
        chunks: list[str] = []
        current: list[str] = []
        current_len = 0
        for clause in clauses:
            clause_words = clause.split()
            if len(clause_words) > max_words:
                if current:
                    chunks.append(" ".join(current))
                    current, current_len = [], 0
                for start in range(0, len(clause_words), max_words):
                    chunks.append(" ".join(clause_words[start : start + max_words]))
            elif current_len + len(clause_words) > max_words and current:
                chunks.append(" ".join(current))
                current = [clause]
                current_len = len(clause_words)
            else:
                current.append(clause)
                current_len += len(clause_words)
        if current:
            chunks.append(" ".join(current))
        return chunks

    return [
        " ".join(words[start : start + max_words])
        for start in range(0, len(words), max_words)
    ]


def split_into_sentences(
    text: str,
    use_nltk: bool = True,
    min_words: int = 2,
    max_words: int | None = 120,
) -> list[str]:
    """Segmenta una recensione pulita in singole frasi o porzioni di testo."""
    if not text or not text.strip():
        return []

    if use_nltk and _has_nltk_punkt():
        from nltk.tokenize import sent_tokenize

        raw_sentences = sent_tokenize(text, language="english")
    else:
        raw_sentences = _regex_sentence_split(text)

    sentences: list[str] = []
    for raw in raw_sentences:
        piece = WHITESPACE_RE.sub(" ", raw).strip()
        if not piece:
            continue
        sub_chunks = (
            _split_long_chunk(piece, max_words)
            if max_words is not None and max_words > 0
            else [piece]
        )
        for chunk in sub_chunks:
            if len(chunk.split()) >= min_words and re.search(r"[A-Za-z0-9]", chunk):
                sentences.append(chunk)

    # Se la recensione era valida ma tutte le frasi sono sotto soglia, conserva il testo intero
    if not sentences and re.search(r"[A-Za-z0-9]", text):
        sentences = [text]

    return sentences


def discover_imdb_csv_files(input_dir: Path) -> list[Path]:
    """Individua i CSV delle recensioni IMDb nella cartella indicata."""
    if not input_dir.exists():
        raise FileNotFoundError(f"Cartella di input non trovata: {input_dir}")

    # Priorità 1: file imdb_reviews_by_rating*.csv (set completo senza doppioni da symlink)
    primary = sorted(
        p for p in input_dir.glob("imdb_reviews_by_rating*.csv") if not p.is_symlink()
    )
    if primary:
        return primary

    # Priorità 2: file reviews_rating_*.csv nella cartella o in sottocartelle Rating_*
    by_rating = sorted(
        p for p in input_dir.glob("reviews_rating_*.csv") if not p.is_symlink()
    )
    if by_rating:
        return by_rating

    nested = sorted(
        p for p in input_dir.glob("Rating_*/reviews_rating_*.csv") if not p.is_symlink()
    )
    if nested:
        return nested

    # Fallback: tutti i CSV non symlink nella directory
    fallback = sorted(p for p in input_dir.glob("*.csv") if not p.is_symlink())
    if not fallback:
        raise FileNotFoundError(f"Nessun file CSV IMDb trovato in: {input_dir}")
    return fallback


def load_raw_imdb_reviews(input_dir: Path) -> tuple[pd.DataFrame, list[Path]]:
    """Carica e concatena i CSV grezzi delle recensioni IMDb."""
    csv_files = discover_imdb_csv_files(input_dir)
    frames: list[pd.DataFrame] = []

    for path in csv_files:
        df = pd.read_csv(path, dtype={"MovieID": "string", "Rating": "string", "Review": "string"})
        required = {"MovieID", "Rating", "Review"}
        missing_cols = required - set(df.columns)
        if missing_cols:
            raise ValueError(f"Colonne mancanti in {path.name}: {sorted(missing_cols)}")
        frames.append(df[["MovieID", "Rating", "Review"]])

    combined = pd.concat(frames, ignore_index=True)
    return combined, csv_files


def preprocess_imdb_dataframe(
    raw_df: pd.DataFrame,
    min_review_chars: int = 5,
    min_sentence_words: int = 2,
    max_sentence_words: int | None = 120,
    download_nltk: bool = False,
    input_files_count: int = 1,
) -> tuple[pd.DataFrame, pd.DataFrame, PreprocessingStats]:
    """Esegue il preprocessing completo a livello di recensione e di singola frase."""
    raw_rows = len(raw_df)
    df = raw_df.copy()

    # 1. Rimozione valori mancanti
    df["MovieID"] = df["MovieID"].astype("string").str.strip()
    df["Rating"] = df["Rating"].astype("string").str.strip()
    df["Review"] = df["Review"].astype("string")

    missing_mask = (
        df["MovieID"].isna()
        | (df["MovieID"] == "")
        | df["Rating"].isna()
        | (df["Rating"] == "")
        | df["Review"].isna()
        | (df["Review"].str.strip() == "")
    )
    dropped_missing = int(missing_mask.sum())
    df = df.loc[~missing_mask].copy()

    # 2. Filtraggio rating validi (1..10, escludendo 'No Rating' o valori anomali)
    numeric_ratings = pd.to_numeric(df["Rating"], errors="coerce")
    valid_rating_mask = (
        numeric_ratings.notna()
        & (numeric_ratings >= 1)
        & (numeric_ratings <= 10)
        & (numeric_ratings % 1 == 0)
    )
    dropped_invalid_rating = int((~valid_rating_mask).sum())
    df = df.loc[valid_rating_mask].copy()
    df["rating"] = numeric_ratings.loc[valid_rating_mask].astype(int)

    # 3. Pulizia del testo
    df["movie_id"] = df["MovieID"].astype(str)
    df["review_text"] = [clean_review_text(t) for t in df["Review"].tolist()]

    # Rimozione testi vuoti o troppo corti dopo la pulizia
    valid_text_mask = df["review_text"].str.len() >= min_review_chars
    dropped_empty_or_short = int((~valid_text_mask).sum())
    df = df.loc[valid_text_mask].copy()

    # 4. Rimozione duplicati (su coppia movie_id + testo normalizzato in minuscolo)
    df["_dedup_key"] = df["review_text"].str.lower()
    before_dedup = len(df)
    df = df.drop_duplicates(subset=["movie_id", "_dedup_key"], keep="first").copy()
    dropped_duplicates = before_dedup - len(df)
    df = df.drop(columns=["_dedup_key"]).reset_index(drop=True)

    # 5. Campi derivati e segmentazione in frasi
    use_nltk = ensure_nltk_punkt(download=download_nltk)
    backend_name = "nltk_punkt" if use_nltk else "regex_fallback"

    df["review_id"] = range(len(df))
    df["rating_band"] = df["rating"].map(rating_to_band)
    df["char_count"] = df["review_text"].str.len()
    df["word_count"] = df["review_text"].str.split().str.len()

    sentence_rows: list[dict[str, object]] = []
    sentence_counts: list[int] = []

    for row in df.itertuples(index=False):
        sents = split_into_sentences(
            row.review_text,
            use_nltk=use_nltk,
            min_words=min_sentence_words,
            max_words=max_sentence_words,
        )
        sentence_counts.append(len(sents))
        for idx, sent in enumerate(sents):
            sentence_rows.append(
                {
                    "sentence_id": f"{row.review_id}_{idx}",
                    "review_id": row.review_id,
                    "movie_id": row.movie_id,
                    "rating": row.rating,
                    "rating_band": row.rating_band,
                    "sentence_idx": idx,
                    "sentence_text": sent,
                    "word_count": len(sent.split()),
                }
            )

    df["sentence_count"] = sentence_counts
    reviews_clean = df[
        [
            "review_id",
            "movie_id",
            "rating",
            "rating_band",
            "review_text",
            "char_count",
            "word_count",
            "sentence_count",
        ]
    ]

    sentences_df = pd.DataFrame(
        sentence_rows,
        columns=[
            "sentence_id",
            "review_id",
            "movie_id",
            "rating",
            "rating_band",
            "sentence_idx",
            "sentence_text",
            "word_count",
        ],
    )

    clean_count = len(reviews_clean)
    total_sentences = len(sentences_df)
    rating_dist = {
        str(k): int(v)
        for k, v in reviews_clean["rating"].value_counts().sort_index().items()
    }
    band_dist = {
        str(k): int(v)
        for k, v in reviews_clean["rating_band"].value_counts().items()
    }

    stats = PreprocessingStats(
        input_files=input_files_count,
        raw_rows=raw_rows,
        dropped_missing=dropped_missing,
        dropped_invalid_rating=dropped_invalid_rating,
        dropped_empty_or_short=dropped_empty_or_short,
        dropped_duplicates=dropped_duplicates,
        clean_reviews=clean_count,
        unique_movies=int(reviews_clean["movie_id"].nunique()) if clean_count else 0,
        total_sentences=total_sentences,
        avg_sentences_per_review=round(total_sentences / clean_count, 3) if clean_count else 0.0,
        avg_words_per_review=round(float(reviews_clean["word_count"].mean()), 3) if clean_count else 0.0,
        avg_words_per_sentence=round(float(sentences_df["word_count"].mean()), 3) if total_sentences else 0.0,
        sentence_splitter_backend=backend_name,
        rating_distribution=rating_dist,
        rating_band_distribution=band_dist,
    )
    return reviews_clean, sentences_df, stats


def save_outputs(
    reviews_df: pd.DataFrame,
    sentences_df: pd.DataFrame,
    stats: PreprocessingStats,
    output_dir: Path,
    output_format: str = "parquet",
) -> dict[str, Path]:
    """Salva i dataset processati e il report JSON nella cartella di output."""
    output_dir.mkdir(parents=True, exist_ok=True)
    saved: dict[str, Path] = {}

    if output_format == "parquet":
        reviews_path = output_dir / "imdb_reviews_clean.parquet"
        sentences_path = output_dir / "imdb_sentences.parquet"
        reviews_df.to_parquet(reviews_path, index=False)
        sentences_df.to_parquet(sentences_path, index=False)
    elif output_format == "csv":
        reviews_path = output_dir / "imdb_reviews_clean.csv"
        sentences_path = output_dir / "imdb_sentences.csv"
        reviews_df.to_csv(reviews_path, index=False)
        sentences_df.to_csv(sentences_path, index=False)
    else:
        raise ValueError(f"Formato output non supportato: {output_format}")

    summary_path = output_dir / "preprocessing_summary.json"
    summary_path.write_text(
        json.dumps(asdict(stats), indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    saved["reviews"] = reviews_path
    saved["sentences"] = sentences_path
    saved["summary"] = summary_path
    return saved


def run_preprocessing(
    input_dir: Path = RAW_IMDB_DIR,
    output_dir: Path = PROCESSED_DATA_DIR,
    output_format: str = "parquet",
    min_review_chars: int = 5,
    min_sentence_words: int = 2,
    max_sentence_words: int | None = 120,
    download_nltk: bool = False,
    sample_size: int | None = None,
    random_state: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame, PreprocessingStats, dict[str, Path]]:
    """Entry point programmatico completo della pipeline di preprocessing."""
    raw_df, csv_files = load_raw_imdb_reviews(input_dir)
    if sample_size is not None and sample_size < len(raw_df):
        raw_df = raw_df.sample(n=sample_size, random_state=random_state).reset_index(drop=True)

    reviews_df, sentences_df, stats = preprocess_imdb_dataframe(
        raw_df,
        min_review_chars=min_review_chars,
        min_sentence_words=min_sentence_words,
        max_sentence_words=max_sentence_words,
        download_nltk=download_nltk,
        input_files_count=len(csv_files),
    )
    saved_paths = save_outputs(
        reviews_df,
        sentences_df,
        stats,
        output_dir=output_dir,
        output_format=output_format,
    )
    return reviews_df, sentences_df, stats, saved_paths


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Task 1 — Preprocessing e segmentazione in frasi delle recensioni IMDb."
    )
    parser.add_argument(
        "--input-dir",
        type=Path,
        default=RAW_IMDB_DIR,
        help="Directory contenente i CSV grezzi IMDb (default: data/raw/imdb).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=PROCESSED_DATA_DIR,
        help="Directory di destinazione per i file processati (default: data/processed).",
    )
    parser.add_argument(
        "--output-format",
        choices=("parquet", "csv"),
        default="parquet",
        help="Formato dei dataset generati (default: parquet).",
    )
    parser.add_argument(
        "--min-review-chars",
        type=int,
        default=5,
        help="Lunghezza minima in caratteri di una recensione valida (default: 5).",
    )
    parser.add_argument(
        "--min-sentence-words",
        type=int,
        default=2,
        help="Numero minimo di parole per mantenere una frase (default: 2).",
    )
    parser.add_argument(
        "--max-sentence-words",
        type=int,
        default=120,
        help="Numero massimo di parole per porzione di testo; 0 disabilita il limite (default: 120).",
    )
    parser.add_argument(
        "--download-nltk",
        action="store_true",
        help="Scarica automaticamente NLTK punkt_tab/punkt se mancante (richiede rete).",
    )
    parser.add_argument(
        "--sample-size",
        type=int,
        default=None,
        help="Opzionale: processa solo un campione casuale di N righe per test rapidi.",
    )
    return parser


def main(argv: Iterable[str] | None = None) -> None:
    parser = build_arg_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)
    max_words = None if args.max_sentence_words <= 0 else args.max_sentence_words

    _, _, stats, saved = run_preprocessing(
        input_dir=args.input_dir,
        output_dir=args.output_dir,
        output_format=args.output_format,
        min_review_chars=args.min_review_chars,
        min_sentence_words=args.min_sentence_words,
        max_sentence_words=max_words,
        download_nltk=args.download_nltk,
        sample_size=args.sample_size,
    )

    print("Preprocessing IMDb completato:")
    print(f"  - Righe grezze caricate:    {stats.raw_rows:,} (da {stats.input_files} file)")
    print(f"  - Scartate (valori NaN):    {stats.dropped_missing:,}")
    print(f"  - Scartate (No Rating):     {stats.dropped_invalid_rating:,}")
    print(f"  - Scartate (testo corto):   {stats.dropped_empty_or_short:,}")
    print(f"  - Duplicati rimossi:        {stats.dropped_duplicates:,}")
    print(f"  - Recensioni pulite:        {stats.clean_reviews:,} ({stats.unique_movies:,} film)")
    print(f"  - Frasi generate:           {stats.total_sentences:,} (media {stats.avg_sentences_per_review} frasi/recensione)")
    print(f"  - Splitter utilizzato:      {stats.sentence_splitter_backend}")
    for label, path in saved.items():
        print(f"  - Output [{label}]: {path}")


if __name__ == "__main__":
    main()
