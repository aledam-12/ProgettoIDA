# Codice di Riferimento del Paper Originale

Questa cartella raccoglie esclusivamente gli script del repository originale associato a:

> Guoxiang Ren & Rohitash Chandra (2025), *Analysis of IMDb Movie Reviews and Ratings Using a Language Model Framework*, IEEE Access.

Sono stati mantenuti solo i moduli rilevanti per le fasi del nostro progetto, organizzati per area tematica (escludendo le parti fuori scope come lo scraping IMDb, i 4 case study, GloVe/Rating Prediction e Review Summarization):

- `data_prep/` — Unione e suddivisione delle recensioni per rating (`hebing.py`) e statistiche esplorative base (`numberofmovies.py`, `length.py`).
- `abuse_detection/` — Download dataset HSOL, fine-tuning DistilBERT a 3 classi (`Hate Speech`, `Offensive Language`, `Neither`), valutazione, inferenza e grafici percentuali.
- `emotion_analysis/` — Valutazione e inferenza DistilBERT multi-label sulle 27 emozioni + `Neutral` (GoEmotions) e radar plot per fasce di voto.
- `aspect_classification/` — Classificazione Zero-Shot con `facebook/bart-large-mnli` sui 5 aspetti cinematografici (`Storyline`, `Acting`, `Cinematography`, `Soundtrack`, `Rewatchability`) e scatterplot 2D.
- `ORIGINAL_README.md` — Documentazione originale del repository degli autori.

> Gli script qui presenti vengono conservati come baseline di riferimento non modificata; tutto il nuovo codice modulare e riproducibile si trova in `src/` e `notebooks/`.
