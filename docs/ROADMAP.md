# Roadmap e Suddivisione in Task — Beyond IMDb Ratings

Piano operativo derivato dalla proposta di progetto (*Beyond IMDb Ratings: An Integrated Analysis of Emotions, Offensive Language and Aspect-Based Sentiment*).

---

## Strategia di Branching (Git)

```text
main        ──●──────────────────────────────────────────────●── (stabile / milestone)
               \                                            /
develop         └──●────●────●────●────●────●────●────●────●     (integrazione continua)
                    \  / \  /
feature/task-XX      ●●   ●●                                     (sviluppo singolo task)
```

- **`main`**: codice stabile e pronto per consegna/presentazione (si aggiorna solo con merge da `develop` alle milestone).
- **`develop`**: branch principale di lavoro e integrazione tra i componenti del gruppo.
- **`feature/task-XX-<nome>`**: un branch dedicato per ogni task, creato da `develop` e riunito in `develop` tramite Pull Request o merge al completamento e verifica dei test.

---

## Panoramica dei Task

| # | Task | Branch suggerito | Stato | Dipendenze | Ambiente consigliato |
|---|---|---|---|---|---|
| 1 | Preprocessing IMDb e segmentazione frasi | *(già su `main`)* | Completato | — | Locale / Colab |
| 2 | Abuse Detection (DistilBERT + HSOL) | `feature/task-02-abuse-detection` | Da fare | Task 1 | Google Colab (GPU) |
| 3 | Emotion Analysis (DistilBERT + GoEmotions) | `feature/task-03-emotion-analysis` | Da fare | Task 1 | Google Colab (GPU) |
| 4 | Aspect-Based Sentiment Analysis (BART-large-MNLI) | `feature/task-04-absa` | Da fare | Task 1 | Google Colab (GPU) |
| 5 | Integrazione dataset analitico unificato | `feature/task-05-data-integration` | Da fare | Task 2, 3, 4 | Locale / Colab |
| 6 | Esecuzione dei 7 esperimenti e visualizzazioni | `feature/task-06-experiments-viz` | Da fare | Task 5 | Locale / Colab |
| 7 | Validazione manuale cross-domain su campione IMDb | `feature/task-07-manual-validation` | Da fare | Task 5 | Locale / Colab |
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
  1. Caricamento e split stratificato (train/val/test) del dataset HSOL (`labeled_data.csv`).
  2. Fine-tuning DistilBERT con gestione dello sbilanciamento delle classi (es. `class_weight` o metriche Macro-F1) e salvataggio pesi/metriche.
  3. Script/notebook di inferenza batchata su `imdb_reviews_clean.parquet` e `imdb_sentences.parquet` con salvataggio probabilità e classe predetta.
- **Deliverable:** `src/abuse_detection.py`, `notebooks/02_abuse_detection_colab.ipynb`, `tests/test_abuse_detection.py`.
- **Output (ignorati da Git):** `abuse_reviews.parquet`, `abuse_sentences.parquet`, metriche JSON.
- **Criterio di completamento:** modello valutato su test set HSOL (report + confusion matrix) e predizioni salvate a livello recensione e frase.

---

### Task 3 — Emotion Analysis (DistilBERT + GoEmotions)
- **Branch:** `feature/task-03-emotion-analysis`
- **Obiettivo:** addestrare un modello `distilbert-base-uncased` multi-label su GoEmotions (27 emozioni + `neutral`) ed eseguire inferenza su recensioni e frasi IMDb.
- **Attività:**
  1. Caricamento di GoEmotions (`simplified`, split ufficiali `train`/`validation`/`test`).
  2. Fine-tuning multi-label (`BCEWithLogitsLoss`), taratura soglia di attivazione su validation set e calcolo Micro/Macro F1.
  3. Inferenza batchata su `imdb_reviews_clean.parquet` e `imdb_sentences.parquet` (salvando probabilità e top-k/etichette sopra soglia).
- **Deliverable:** `src/emotion_analysis.py`, `notebooks/03_emotion_analysis_colab.ipynb`, `tests/test_emotion_analysis.py`.
- **Output (ignorati da Git):** `emotions_reviews.parquet`, `emotions_sentences.parquet`, metriche JSON.
- **Criterio di completamento:** valutazione multi-label documentata e predizioni coerenti su recensioni e frasi.

---

### Task 4 — Aspect-Based Sentiment Analysis (BART-large-MNLI)
- **Branch:** `feature/task-04-absa`
- **Obiettivo:** identificare i 5 aspetti cinematografici (`Storyline`, `Acting`, `Cinematography`, `Soundtrack`, `Rewatchability`) e determinare la polarità (`positive`, `negative`, `neutral`) associata a ciascun aspetto.
- **Attività:**
  1. Pipeline Zero-Shot con `facebook/bart-large-mnli` per estrazione multi-label degli aspetti a livello frase.
  2. Classificazione della polarità per ogni coppia *(frase, aspetto rilevato)*, così da distinguere giudizi opposti nella stessa recensione (es. trama negativa, recitazione positiva).
  3. Supporto a **checkpointing incrementale** (salvataggio a blocchi su Drive/disco) e a un eventuale **campione stratificato riproducibile** qualora i tempi su GPU Colab rendano troppo lenta l'esecuzione sull'intero milione e mezzo di frasi.
- **Deliverable:** `src/absa.py`, `notebooks/04_absa_colab.ipynb`, `tests/test_absa.py`.
- **Output (ignorati da Git):** `absa_sentences.parquet`, `absa_reviews_agg.parquet`.
- **Criterio di completamento:** ogni frase/recensione analizzata contiene gli aspetti rilevati con punteggio e polarità associata.

---

### Task 5 — Integrazione Dataset Finale (Master Table)
- **Branch:** `feature/task-05-data-integration`
- **Obiettivo:** unire in modo coerente rating IMDb, Abuse Detection, Emotion Analysis e ABSA su chiavi condivise (`review_id`, `sentence_id`).
- **Attività:**
  1. Join e controlli di integrità (nessuna riga duplicata, nessun disallineamento di ID, verifica valori nulli).
  2. Calcolo di feature aggregate utili agli esperimenti (es. presenza di abuso nella recensione, emozioni prevalenti per frase/aspetto, flag di polarità mista).
- **Deliverable:** `src/integrate.py`, `tests/test_integrate.py`.
- **Output (ignorati da Git):** `master_reviews.parquet`, `master_sentences.parquet`.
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
- **Deliverable:** `src/analysis.py`, `notebooks/05_experiments_and_plots.ipynb`, grafici/tabelle esportati.
- **Criterio di completamento:** tutti e 7 gli esperimenti riproducibili con grafici leggibili e tabelle numeriche salvate.

---

### Task 7 — Validazione Manuale Cross-Domain
- **Branch:** `feature/task-07-manual-validation`
- **Obiettivo:** valutare l'affidabilità e la capacità di generalizzazione dei modelli (addestrati su Twitter/Reddit) direttamente sulle recensioni IMDb.
- **Attività:**
  1. Estrazione di un campione stratificato di recensioni/frasi IMDb (bilanciato per fascia di rating e casi con/senza linguaggio offensivo) in formato pronto per l'annotazione manuale.
  2. Annotazione manuale (con linee guida condivise dal gruppo) di: abuso, emozioni principali, aspetti e polarità.
  3. Confronto automatico tra ground truth manuale e predizioni dei modelli (Accuracy, Precision, Recall, F1, matrici di confusione, analisi degli errori).
- **Deliverable:** `src/validation.py`, `notebooks/06_manual_validation.ipynb`, report metriche di validazione.
- **Criterio di completamento:** metriche di validazione cross-domain e analisi qualitativa degli errori documentate.

---

### Task 8 — Rifinitura Finale e Consegna
- **Branch:** `feature/task-08-final-report`
- **Obiettivo:** finalizzare repository, documentazione e riproducibilità per la presentazione/consegna.
- **Attività:**
  1. Aggiornamento `README.md` con riepilogo risultati, grafici principali e guida completa.
  2. Verifica di tutti i test automatici e pulizia dei notebook.
  3. Merge finale `develop` → `main` e creazione tag `v1.0.0`.
