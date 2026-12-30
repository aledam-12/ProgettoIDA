# Roadmap e Suddivisione in Task — Beyond IMDb Ratings

Piano operativo derivato dalla proposta di progetto (*Beyond IMDb Ratings: An Integrated Analysis of Emotions, Offensive Language and Aspect-Based Sentiment*).

---

## Panoramica dei Task

| # | Task | Branch suggerito | Stato | Dipendenze | Ambiente consigliato |
|---|---|---|---|---|---|
| 1 | Preprocessing IMDb e segmentazione frasi | *(già su `main`)* | Completato | — | Locale (CPU) |
| 2 | Abuse Detection (DistilBERT + HSOL) | `feature/task-02-abuse-detection` | Completato | Task 1 | Locale (GPU CUDA) |
| 3 | Emotion Analysis (DistilBERT + GoEmotions) | `feature/task-03-emotion-analysis` | Completato | Task 1 | Locale (GPU CUDA) |
| 4 | Aspect-Based Sentiment Analysis (BART-large-MNLI) | `feature/task-04-absa` | Completato | Task 1 | Locale (GPU CUDA) |
| 5 | Integrazione dataset analitico unificato | `feature/task-05-data-integration` | Completato | Task 2, 3, 4 | Locale (CPU) |
| 6 | Esecuzione dei 7 esperimenti e visualizzazioni | `feature/task-06-experiments-viz` | Completato | Task 5 | Locale (CPU) |
| 7 | Validazione manuale cross-domain su campione IMDb | `feature/task-07-manual-validation` | Completato | Task 5 | Locale (CPU) |
| 8 | Rifinitura finale, documentazione e release `v1.0` | `feature/task-08-final-report` | Da fare | Task 6, 7 | Locale |

> **Nota sulla parallelizzazione:** i **Task 2, 3 e 4** dipendono solo dal Task 1 e sono indipendenti tra loro, quindi possono essere sviluppati in parallelo su branch separati (ideale per lavoro di gruppo).

---

## Dettaglio dei Task

### Task 1 — Preprocessing IMDb e Segmentazione Frasi *(Completato)*
- **Obiettivo:** pulire le recensioni IMDb, gestire `NaN`/`No Rating`, rimuovere duplicati e segmentare ogni recensione in singole frasi/porzioni.
- **Deliverable:** `src/config.py`, `src/preprocessing.py`, `notebooks/01_imdb_preprocessing.ipynb`, `tests/test_preprocessing.py`.
- **Output generati (in `data/processed/`):** `imdb_reviews_clean.parquet`, `imdb_sentences.parquet`, `preprocessing_summary.json`.

---

### Task 2 — Abuse Detection (DistilBERT + HSOL)
- **Branch:** `feature/task-02-abuse-detection`
- **Obiettivo:** addestrare un modello `distilbert-base-uncased` su HSOL (3 classi: `Hate Speech`, `Offensive Language`, `Neither`) ed eseguire inferenza sia sulle recensioni complete sia sulle singole frasi IMDb.
- **Attività:**
  1. Caricamento, pulizia `preprocess_text` e split stratificato 80/20 del dataset HSOL (`labeled_data.csv`), fedeli a `paper_reference/abuse_detection/hatespeechtraining.py`.
  2. Fine-tuning di `distilbert-base-uncased` con gli iperparametri esatti del paper (5 epoche, `batch_size=2`, `grad_accum=4`, `warmup_steps=500`, `lr=3e-5`, `weight_decay=0.005`, `max_length=256`, `fp16`, loss standard non pesata) e valutazione sullo split 20%.
  3. Inferenza batchata su `imdb_reviews_clean.parquet` e `imdb_sentences.parquet` con checkpointing incrementale su disco.
- **Deliverable:** `src/abuse_detection.py`, `notebooks/02_abuse_detection.ipynb`, `tests/test_abuse_detection.py`, `scripts/test_task2_manual.sh`.
- **Output (ignorati da Git):** `abuse_reviews.parquet`, `abuse_sentences.parquet`, metriche JSON.
- **Criterio di completamento:** modello valutato su test set HSOL (report + confusion matrix) e predizioni salvate a livello recensione e frase.

---

### Task 3 — Emotion Analysis (DistilBERT + GoEmotions)
- **Branch:** `feature/task-03-emotion-analysis`
- **Obiettivo:** utilizzare direttamente i **pesi ufficiali pre-addestrati del paper** (Zenodo DOI `10.5281/zenodo.19229696`, DistilBERT multi-label su GoEmotions: 27 emozioni + `neutral`), valutarli su GoEmotions ed eseguire inferenza su recensioni e frasi IMDb.
- **Attività:**
  1. Download automatico ed estrazione pulita dei pesi ufficiali Zenodo in `models/go_emotions_trained_model/`.
  2. Doppia valutazione su GoEmotions (`simplified`): single-label stile `paper_reference/emotion_analysis/test.py` + multi-label (`sigmoid`, Micro/Macro/Samples F1 con taratura soglia su `validation`) sullo split `test` ufficiale.
  3. Inferenza batchata su `imdb_reviews_clean.parquet` (`max_length=512`) e `imdb_sentences.parquet` (`max_length=128`) con checkpointing incrementale su disco (top-3 emozioni stile paper, emozioni attive sopra soglia e gruppi positivi/negativi/ambigui/neutrali).
- **Deliverable:** `src/emotion_analysis.py`, `notebooks/03_emotion_analysis.ipynb`, `tests/test_emotion_analysis.py`, `scripts/test_task3_manual.sh`.
- **Output (ignorati da Git):** `models/go_emotions_trained_model/`, `emotions_reviews.parquet`, `emotions_sentences.parquet`, `emotions_summary.json`, `eval_metrics.json`.
- **Criterio di completamento:** valutazione doppia documentata e predizioni coerenti su recensioni e frasi.

---

### Task 4 — Aspect-Based Sentiment Analysis (BART-large-MNLI)
- **Branch:** `feature/task-04-absa`
- **Obiettivo:** identificare i 5 aspetti cinematografici (`Storyline`, `Acting`, `Cinematography`, `Soundtrack`, `Rewatchability`) e determinare la polarità (`positive`, `negative`, `neutral`) associata a ciascun aspetto.
- **Attività:**
  1. Estrazione Zero-Shot dei 5 aspetti fedele a `paper_reference/aspect_classification/classification.py` (`facebook/bart-large-mnli`, `multi_label=True`, template `"This example is {}."`, soglia `> 0.3`).
  2. Polarità **ibrida** per ciascun aspetto rilevato: `cardiffnlp/twitter-roberta-base-sentiment-latest` sulle frasi con 1 solo aspetto e `facebook/bart-large-mnli` con ipotesi mirate per aspetto sulle frasi con ≥2 aspetti (distingue giudizi opposti anche nella stessa frase), più aggregazione frase→recensione (`has_mixed_aspect_polarity`).
  3. Supporto a **precisione mista (`fp16`)**, **checkpointing incrementale su disco locale** (blocchi da 20.000 frasi) e modalità sia su **campione stratificato riproducibile per `review_id`/rating** (es. 20.000 recensioni complete) sia sull'intero dataset.
- **Deliverable:** `src/absa.py`, `notebooks/04_absa.ipynb`, `tests/test_absa.py`, `scripts/test_task4_manual.sh`.
- **Output (ignorati da Git):** `absa_sentences*.parquet`, `absa_reviews_agg*.parquet`, `absa_summary*.json` (+ opzionale `absa_reviews_paper.parquet`).
- **Criterio di completamento:** ogni frase/recensione analizzata contiene gli aspetti rilevati con punteggio e polarità associata.

---

### Task 5 — Integrazione Dataset Finale (Master Table)
- **Branch:** `feature/task-05-data-integration`
- **Obiettivo:** unire in modo coerente rating IMDb, Abuse Detection, Emotion Analysis e ABSA su chiavi condivise (`review_id`, `sentence_id`).
- **Attività:**
  1. Join e controlli di integrità (nessuna riga duplicata, nessun disallineamento di ID, verifica valori nulli).
  2. Calcolo di feature aggregate utili agli esperimenti (es. presenza di abuso nella recensione, emozioni prevalenti per frase/aspetto, flag di polarità mista).
- **Deliverable:** `src/integrate.py`, `notebooks/05_data_integration.ipynb`, `tests/test_integrate.py`, `scripts/test_task5_manual.sh`.
- **Output (ignorati da Git):** `master_reviews.parquet`, `master_sentences.parquet`, `master_summary.json`.
- **Criterio di completamento:** dataset unificati verificati e pronti per gli esperimenti.

---

### Task 6 — I 7 Esperimenti Analitici e Visualizzazioni
- **Branch:** `feature/task-06-experiments-viz`
- **Obiettivo:** eseguire tutte le analisi previste dalla proposta e produrre tabelle, distribuzioni percentuali, grafici e heatmap.
- **Esperimenti inclusi:**
  1. **Rating vs Linguaggio Offensivo** (confronto con i risultati del paper originale).
  2. **Emozioni vs Linguaggio Offensivo** (co-occorrenze e lift/correlazioni).
  3. **Sentiment per Aspetto Cinematografico** al variare del rating.
  4. **Aspetti Cinematografici vs Linguaggio Offensivo** a livello di singola frase.
  5. **Aspetti Cinematografici vs Emozioni** (quali emozioni accompagnano i giudizi su trama, recitazione, ecc.).
  6. **Linguaggio Offensivo in Contesti Positivi** (analisi qualitativa e quantitativa su rating alti / emozioni positive / polarità positiva).
  7. **Analisi Multidimensionale** (integrazione congiunta di rating, abuso, emozioni, aspetti e polarità).
- **Deliverable:** `src/analysis.py`, `notebooks/06_experiments_and_plots.ipynb`, `tests/test_analysis.py`, `scripts/test_task6_manual.sh`.
- **Output (ignorati da Git):** `reports/figures/*.png` (21 grafici singoli 300 dpi), `reports/tables/*.csv` (11 tabelle), `reports/experiments_summary.json`.
- **Criterio di completamento:** tutti e 7 gli esperimenti riproducibili con grafici leggibili e tabelle numeriche salvate.

---

### Task 7 — Validazione Manuale Cross-Domain
- **Branch:** `feature/task-07-manual-validation`
- **Obiettivo:** valutare l'affidabilità e la capacità di generalizzazione dei modelli (addestrati su Twitter/Reddit) direttamente sulle recensioni IMDb.
- **Attività:**
  1. Estrazione di un campione stratificato di recensioni/frasi IMDb (bilanciato per fascia di rating e casi con/senza linguaggio offensivo) in formato pronto per l'annotazione manuale.
  2. Annotazione manuale (con linee guida condivise dal gruppo) di: abuso, emozioni principali, aspetti e polarità.
  3. Confronto automatico tra ground truth manuale e predizioni dei modelli (Accuracy, Precision, Recall, F1, matrici di confusione, analisi degli errori).
- **Deliverable:** `src/validation.py`, `docs/VALIDATION_GUIDELINES.md`, `notebooks/07_manual_validation.ipynb`, `tests/test_validation.py`, `scripts/test_task7_manual.sh`.
- **Output (ignorati da Git):** `reports/validation/validation_blind_template.csv`, `validation_reference_predictions.parquet`, `validation_metrics.json`, `validation_errors.csv`, `inter_annotator_agreement.json`, 5 grafici PNG (`reports/validation/figures/val*.png`).
- **Criterio di completamento:** metriche di validazione cross-domain e analisi qualitativa degli errori documentate.

---

### Task 8 — Rifinitura Finale e Consegna
- **Branch:** `feature/task-08-final-report`
- **Obiettivo:** finalizzare repository, documentazione e riproducibilità per la presentazione/consegna.
- **Attività:**
  1. Aggiornamento `README.md` con riepilogo risultati, grafici principali e guida completa.
  2. Verifica di tutti i test automatici e pulizia dei notebook.
  3. Merge finale `develop` → `main` e creazione tag `v1.0.0`.
