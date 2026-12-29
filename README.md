# Beyond IMDb Ratings: An Integrated Analysis of Emotions, Offensive Language and Aspect-Based Sentiment

Progetto di **Internet Data Analysis** dedicato all'analisi integrata di emozioni, linguaggio offensivo e sentiment per aspetti cinematografici sulle recensioni IMDb.

Il lavoro estende lo studio di Guoxiang Ren e Rohitash Chandra (*"Analysis of IMDb Movie Reviews and Ratings Using a Language Model Framework"*, IEEE Access, 2025) integrando le analisi a livello sia di intera recensione sia di singola frase/porzione di testo.

## Obiettivi Principali

1. **Preprocessing e segmentazione (Task 1 — Implementato):** pulizia del dataset IMDb, gestione valori mancanti/`No Rating`, rimozione duplicati e caratteri non significativi, suddivisione delle recensioni in frasi.
2. **Abuse Detection (DistilBERT + HSOL):** classificazione in *Hate Speech*, *Offensive Language* e *Neither* su recensioni intere e singole frasi.
3. **Emotion Analysis (DistilBERT + GoEmotions):** classificazione multi-label (27 emozioni + `Neutral`) e studio delle co-occorrenze con il linguaggio offensivo (inclusi contesti positivi).
4. **Aspect-Based Sentiment Analysis (BART-large-MNLI Zero-Shot):** individuazione dei 5 aspetti cinematografici (*Storyline*, *Acting*, *Cinematography*, *Soundtrack*, *Rewatchability*) e determinazione della polarità (*positive*, *negative*, *neutral*).
5. **Analisi Integrata e Validazione Manuale:** 7 esperimenti incrociati tra rating, abuso, emozioni, aspetti e polarità + validazione manuale su un campione di recensioni IMDb.

> Le attività di *Rating Prediction* e *Review Summarization* del paper originale sono escluse dallo scope del progetto.

## Struttura del Repository

```text
.
├── README.md                 # Documentazione del progetto
├── requirements.txt          # Dipendenze Python (locale e Google Colab)
├── paper_reference/          # Script utili del paper originale (baseline di riferimento)
├── data/                     # Istruzioni dataset (CSV/ZIP/Parquet esclusi da Git)
│   ├── raw/                  # Dataset grezzi (IMDb, HSOL)
│   └── processed/            # Output puliti e segmentati
├── docs/                     # Documentazione di progetto
├── src/                      # Codice modulare del progetto
│   ├── config.py             # Percorsi e costanti condivise (aspetti, etichette, rating)
│   └── preprocessing.py      # Task 1: pulizia, deduplica e segmentazione in frasi
├── notebooks/                # Notebook pronti per Google Colab / Jupyter
│   └── 01_imdb_preprocessing.ipynb
└── tests/                    # Test automatici sui moduli in src/
    └── test_preprocessing.py
```

## Avvio Rapido (Locale o Google Colab)

### 1. Installazione dipendenze

```bash
pip install -r requirements.txt
```

### 2. Preparazione dati

Scarica il dataset IMDb seguendo le istruzioni in [data/README.md](data/README.md) e posiziona i file CSV in `data/raw/imdb/`.

### 3. Esecuzione Task 1 — Preprocessing IMDb

Da terminale:

```bash
python -m src.preprocessing \
  --input-dir data/raw/imdb \
  --output-dir data/processed \
  --output-format csv
```

Oppure apri il notebook Colab-ready [notebooks/01_imdb_preprocessing.ipynb](notebooks/01_imdb_preprocessing.ipynb).

### 4. Test automatici

```bash
python -m unittest discover -s tests -v
```

## Riferimenti

- **Paper originale:** G. Ren, R. Chandra, *Analysis of IMDb Movie Reviews and Ratings Using a Language Model Framework*, IEEE Access, 2025.
- **Modelli:** `distilbert-base-uncased`, `facebook/bart-large-mnli` (Hugging Face).
- **Dataset:** IMDb Movie Reviews Grouped by Ratings (Kaggle), HSOL (Kaggle), GoEmotions (Google Research).
