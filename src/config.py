"""Configurazione centrale di percorsi, etichette e costanti del progetto."""

from pathlib import Path

# Percorsi principali del progetto
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
RAW_IMDB_DIR = RAW_DATA_DIR / "imdb"
RAW_HSOL_DIR = RAW_DATA_DIR / "hsol"
RAW_HSOL_CSV = RAW_HSOL_DIR / "labeled_data.csv"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
CHECKPOINTS_DIR = PROCESSED_DATA_DIR / "checkpoints"
MASTER_REVIEWS_PARQUET = PROCESSED_DATA_DIR / "master_reviews.parquet"
MASTER_SENTENCES_PARQUET = PROCESSED_DATA_DIR / "master_sentences.parquet"
MASTER_SUMMARY_JSON = PROCESSED_DATA_DIR / "master_summary.json"
REPORTS_DIR = PROJECT_ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"
TABLES_DIR = REPORTS_DIR / "tables"
VALIDATION_DIR = REPORTS_DIR / "validation"
EXPERIMENTS_SUMMARY_JSON = REPORTS_DIR / "experiments_summary.json"
MODELS_DIR = PROJECT_ROOT / "models"
ABUSE_MODEL_DIR = MODELS_DIR / "abuse_distilbert"
EMOTION_MODEL_DIR = MODELS_DIR / "go_emotions_trained_model"
ZENODO_EMOTION_RECORD_ID = "19229696"

# Rating IMDb validi e fasce di valutazione (coerenti con il paper di riferimento)
VALID_RATINGS = tuple(range(1, 11))


def rating_to_band(rating: int) -> str:
    """Mappa un rating numerico (1-10) nella fascia corrispondente."""
    if 1 <= rating <= 3:
        return "low"
    if 4 <= rating <= 6:
        return "medium"
    if 7 <= rating <= 10:
        return "high"
    raise ValueError(f"Rating fuori intervallo 1..10: {rating}")


# Etichette Abuse Detection (dataset HSOL)
ABUSE_LABELS = {
    0: "Hate Speech",
    1: "Offensive Language",
    2: "Neither",
}
ABUSE_LABEL2ID = {label: idx for idx, label in ABUSE_LABELS.items()}

# Etichette Emotion Analysis (dataset GoEmotions: 27 emozioni + Neutral)
GO_EMOTIONS_LABELS = (
    "admiration",
    "amusement",
    "anger",
    "annoyance",
    "approval",
    "caring",
    "confusion",
    "curiosity",
    "desire",
    "disappointment",
    "disapproval",
    "disgust",
    "embarrassment",
    "excitement",
    "fear",
    "gratitude",
    "grief",
    "joy",
    "love",
    "nervousness",
    "optimism",
    "pride",
    "realization",
    "relief",
    "remorse",
    "sadness",
    "surprise",
    "neutral",
)

# Raggruppamento ufficiale GoEmotions (Demszky et al., ACL 2020: 12 + 11 + 4 + 1 = 28)
GO_EMOTIONS_POSITIVE = frozenset(
    {
        "admiration",
        "amusement",
        "approval",
        "caring",
        "desire",
        "excitement",
        "gratitude",
        "joy",
        "love",
        "optimism",
        "pride",
        "relief",
    }
)
GO_EMOTIONS_NEGATIVE = frozenset(
    {
        "anger",
        "annoyance",
        "disappointment",
        "disapproval",
        "disgust",
        "embarrassment",
        "fear",
        "grief",
        "nervousness",
        "remorse",
        "sadness",
    }
)
GO_EMOTIONS_AMBIGUOUS = frozenset({"confusion", "curiosity", "realization", "surprise"})


def emotion_to_group(emotion: str) -> str:
    """Mappa un'etichetta GoEmotions nel gruppo emotivo ufficiale."""
    key = emotion.strip().lower()
    if key in GO_EMOTIONS_POSITIVE:
        return "positive"
    if key in GO_EMOTIONS_NEGATIVE:
        return "negative"
    if key in GO_EMOTIONS_AMBIGUOUS:
        return "ambiguous"
    return "neutral"

# 5 aspetti cinematografici e polarità per Aspect-Based Sentiment Analysis (BART-large-MNLI)
MOVIE_ASPECTS = (
    "Storyline",
    "Acting",
    "Cinematography",
    "Soundtrack",
    "Rewatchability",
)

SENTIMENT_POLARITIES = ("positive", "negative", "neutral")

# Modelli Hugging Face di riferimento
DISTILBERT_BASE_MODEL = "distilbert-base-uncased"
BART_ZERO_SHOT_MODEL = "facebook/bart-large-mnli"
ROBERTA_SENTIMENT_MODEL = "cardiffnlp/twitter-roberta-base-sentiment-latest"
ABSA_ASPECT_THRESHOLD = 0.3
