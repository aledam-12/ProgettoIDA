# Gestione dei Dataset

I dataset grezzi e processati (`.csv`, `.tsv`, `.parquet`, `.zip`) sono esclusi dal repository tramite `.gitignore` per mantenere GitHub leggero e veloce.

## Fonti Ufficiali

1. **IMDb Movie Reviews Grouped by Ratings** (dataset principale)
   - Fonte: [Kaggle – IMDb Movie Reviews Grouped by Ratings](https://www.kaggle.com/datasets/mlopssss/imdb-movie-reviews-grouped-by-ratings)
   - Dove posizionarlo in locale o su Colab: `data/raw/imdb/` (i file `imdb_reviews_by_rating*.csv` oppure `reviews_rating_*.csv`).
2. **Hate Speech and Offensive Language (HSOL)** (fine-tuning Abuse Detection)
   - Fonte: [Kaggle – Hate Speech and Offensive Language](https://www.kaggle.com/datasets/mrmorj/hate-speech-and-offensive-language-dataset/data)
   - Dove posizionarlo: `data/raw/hsol/labeled_data.csv`.
3. **GoEmotions** (fine-tuning Emotion Analysis)
   - Fonte: [Hugging Face – google-research-datasets/go_emotions](https://huggingface.co/datasets/google-research-datasets/go_emotions) (caricabile direttamente via `datasets.load_dataset("go_emotions", "simplified")`) o [Kaggle – GoEmotions](https://www.kaggle.com/datasets/debarshichanda/goemotions).

## Struttura Attesa

```text
data/
├── raw/
│   ├── imdb/          # imdb_reviews_by_rating1..9.csv o reviews_rating_1..10.csv
│   └── hsol/          # labeled_data.csv
└── processed/
    ├── imdb_reviews_clean.parquet        # Output Task 1 (livello recensione)
    ├── imdb_sentences.parquet            # Output Task 1 (livello frase/porzione)
    └── preprocessing_summary.json        # Metriche e statistiche di pulizia
```
