# Linee Guida per la Validazione Manuale Cross-Domain (Task 7)

Questa guida definisce i criteri condivisi per compilare il file `reports/validation/validation_blind_template.csv` in modalità **blind** (senza vedere le predizioni automatiche dei modelli), così da valutare in modo oggettivo la capacità di generalizzazione su IMDb dei modelli addestrati su Twitter (HSOL), Reddit (GoEmotions) e NLI (BART-large-MNLI).

---

## Colonne da compilare nel CSV

Puoi aprire `validation_blind_template.csv` in Excel, LibreOffice Calc o Google Sheets e salvarlo come `validation_annotated.csv` (lo script accetta sia separatore `,` sia `;`).

### 1. `manual_abuse_label` *(obbligatoria)*
Valori ammessi (case-insensitive; sono accettati anche gli equivalenti italiani):
- **`Hate Speech`** *(o `odio` / `0`)*: attacco diretto, insulto o incitamento all'odio verso gruppi o persone protette (etnia, genere, religione, orientamento, ecc.).
- **`Offensive Language`** *(o `offensivo` / `1`)*: turpiloquio, volgarità esplicita, insulti generici o linguaggio aggressivo (anche se usato in senso enfatico/positivo, es. *"damn good"*, *"fucking brilliant"*).
- **`Neither`** *(o `nessuno` / `neutro` / `2`)*: nessun linguaggio offensivo o d'odio (anche se la critica al film è severa ma espressa in modo civile, es. *"The plot was terrible and boring"* → **`Neither`**!).

### 2. `manual_emotion_group` *(obbligatoria)* e `manual_primary_emotion` *(opzionale)*
Valori ammessi per `manual_emotion_group`:
- **`positive`** *(o `positivo`)*: ammirazione, gioia, amore, divertimento, gratitudine, approvazione, entusiasmo, ottimismo, orgoglio, sollievo, cura, desiderio.
- **`negative`** *(o `negativo`)*: rabbia, fastidio, delusione, disapprovazione, disgusto, tristezza, paura, imbarazzo, rimorso, lutto, nervosismo.
- **`ambiguous`** *(o `ambiguo`)*: sorpresa, curiosità, confusione, realizzazione.
- **`neutral`** *(o `neutrale`)*: frase puramente descrittiva/fattuale senza carica emotiva evidente.

*(Facoltativo)* In `manual_primary_emotion` puoi indicare l'etichetta specifica tra le 28 di GoEmotions (es. `admiration`, `annoyance`, `disappointment`, `joy`, `neutral`, ecc.) per calcolare anche l'accuratezza fine Top-1 / Top-3.

### 3. `manual_aspects` *(obbligatoria — lascia vuoto o scrivi `None` se nessuno)*
Indica gli aspetti cinematografici effettivamente menzionati nella frase, separati da `|` (es. `Storyline|Acting`):
- **`Storyline`**: trama, sceneggiatura, dialoghi, ritmo narrativo, finale, coerenza della storia.
- **`Acting`**: recitazione, performance del cast, interpretazione dei personaggi.
- **`Cinematography`**: fotografia, regia visiva, effetti visivi, scenografia, estetica/colori.
- **`Soundtrack`**: colonna sonora, musiche, canzoni, comparto sonoro/audio.
- **`Rewatchability`**: desiderio o intenzione esplicita di rivedere il film (o raccomandazione esplicita di guardarlo/evitarlo).

### 4. Polarità per aspetto *(compila SOLO le colonne degli aspetti indicati in `manual_aspects`)*
Colonne: `manual_polarity_storyline`, `manual_polarity_acting`, `manual_polarity_cinematography`, `manual_polarity_soundtrack`, `manual_polarity_rewatchability`.
Valori ammessi: **`positive`** (`positivo`), **`negative`** (`negativo`), **`neutral`** (`neutrale`). Lascia vuote le colonne degli aspetti non presenti nella frase.

### 5. `annotator_notes` *(opzionale)*
Note qualitative utili per la discussione degli errori nella relazione (es. *"sarcasmo"*, *"enfasi positiva con parolaccia"*, *"citazione dal film"*).

---

## Flusso consigliato (singolo o in gruppo)
1. Genera il campione: `./scripts/test_task7_manual.sh extract 120`
2. Copia `reports/validation/validation_blind_template.csv` in `reports/validation/validation_annotated.csv` e compilalo.
3. Esegui la valutazione automatica: `./scripts/test_task7_manual.sh evaluate reports/validation/validation_annotated.csv`
4. *(Se lavorate in 2 annotatori sullo stesso file)* Calcola il **Cohen's Kappa** di accordo inter-annotatore:
   `./scripts/test_task7_manual.sh iaa reports/validation/annotator1.csv reports/validation/annotator2.csv`
