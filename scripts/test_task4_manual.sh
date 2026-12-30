#!/usr/bin/env bash
# Script di test manuale per il Task 4 — Aspect-Based Sentiment Analysis (BART-large-MNLI + RoBERTa ibrido)
# Eseguire dalla root del repository: ./scripts/test_task4_manual.sh <comando>

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

if [[ -x "$REPO_ROOT/.venv/bin/python" ]]; then
    PYTHON="$REPO_ROOT/.venv/bin/python"
else
    PYTHON="python3"
fi

print_help() {
    cat <<'EOF'
Uso: ./scripts/test_task4_manual.sh <comando> [argomenti]

Comandi disponibili:
  status                          Mostra GPU/CUDA, cache dei modelli BART/RoBERTa e output Task 4
  unit                            Esegue tutti gli unit test automatici (Task 1 + 2 + 3 + 4, offline)
  smoke                           Smoke test reale su GPU con i modelli in cache (3 frasi test + 50 frasi IMDb)
  predict-sample [N_REVIEWS]      Test rapido su campione stratificato (default: 100 recensioni) in cartella temp
  predict-stratified [N_REVIEWS]  ABSA su campione stratificato riproducibile per rating (default: 20000 recensioni
                                  complete ≈ 215k frasi, ~35-45 min su RTX 5060, riprendibile)
  predict-full                    ABSA completo su tutte le 1.465.073 frasi e aggregazione 136.329 recensioni
                                  (riprendibile a blocchi da 20.000 frasi, ~4-5 ore totali su RTX 5060)
  predict-reviews-paper [N]       Replica classification.py del paper (solo 5 aspetti) sulle intere recensioni
                                  (ometti N per tutte le 136k recensioni, oppure passa N stratificato)
  interactive "frase" [...]       Testa al volo ABSA ibrida su una o più frasi scritte da terminale
  clean-outputs                   Rimuove output e checkpoint del Task 4 (preserva Task 1-3 e modelli in cache)
EOF
}

check_status() {
    echo "=== Stato Ambiente Locale (Task 4 — ABSA Ibrida) ==="
    "$PYTHON" -c "
import torch
from pathlib import Path
from transformers import AutoConfig

print('Python/Torch:', torch.__version__)
print('CUDA available:', torch.cuda.is_available())
if torch.cuda.is_available():
    print('GPU:', torch.cuda.get_device_name(0))
    print('VRAM (GB):', round(torch.cuda.get_device_properties(0).total_memory / 1e9, 2))

for model_id in ['facebook/bart-large-mnli', 'cardiffnlp/twitter-roberta-base-sentiment-latest']:
    try:
        AutoConfig.from_pretrained(model_id, local_files_only=True)
        print(f'  Cache {model_id}: OK')
    except Exception:
        print(f'  Cache {model_id}: NON IN CACHE (verrà scaricato al primo avvio)')

for p in [
    'data/processed/imdb_reviews_clean.parquet',
    'data/processed/imdb_sentences.parquet',
    'data/processed/absa_sentences.parquet',
    'data/processed/absa_reviews_agg.parquet',
    'data/processed/absa_summary.json',
    'data/processed/absa_sentences_strat20000.parquet',
    'data/processed/absa_reviews_agg_strat20000.parquet',
    'data/processed/absa_summary_strat20000.json',
    'data/processed/absa_reviews_paper.parquet',
]:
    print(f'  {p}: {\"OK\" if Path(p).exists() else \"MANCANTE\"}')
"
}

run_smoke() {
    echo "=== Smoke Test Reale su GPU (modelli veri in cache, output in /tmp) ==="
    "$PYTHON" -c "
import tempfile
from pathlib import Path
import pandas as pd
from src.absa import (
    load_nli_model,
    load_sentiment_model,
    run_absa_on_texts,
    run_absa_on_sentences_parquet,
    summarize_absa_predictions,
)

nli_tok, nli_mdl, dev = load_nli_model(local_files_only=True)
sent_tok, sent_mdl, _ = load_sentiment_model(device=str(dev), local_files_only=True)

examples = [
    'The acting was brilliant, but the storyline was terrible and boring.',
    'Gorgeous cinematography throughout the entire film!',
    'The film was released in 2019 in theaters.',
]
ex_df = run_absa_on_texts(
    examples, nli_tok, nli_mdl, dev, sent_tok, sent_mdl, polarity_mode='hybrid', max_length=128
)
for txt, row in zip(examples, ex_df.itertuples(index=False)):
    print(f'  [{row.polarity_backend}] {txt}')
    print(f'     -> {row.aspect_polarities_json} | mixed={row.has_mixed_polarity_in_sentence}')

sent_in = Path('data/processed/imdb_sentences.parquet')
rev_in = Path('data/processed/imdb_reviews_clean.parquet')
if sent_in.exists() and rev_in.exists():
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        s_df, r_df = run_absa_on_sentences_parquet(
            sentences_parquet=sent_in,
            reviews_parquet=rev_in,
            output_sentences_parquet=tmp_path / 'absa_s.parquet',
            output_reviews_agg_parquet=tmp_path / 'absa_r.parquet',
            checkpoint_dir=tmp_path / 'ckpt',
            stratified_reviews=10,
            chunk_size=50,
            nli_tokenizer=nli_tok,
            nli_model=nli_mdl,
            sentiment_tokenizer=sent_tok,
            sentiment_model=sent_mdl,
            device=dev,
            show_progress=False,
        )
        summary = summarize_absa_predictions(s_df, r_df)
        print('Smoke Parquet IMDb reali OK -> recensioni:', summary['reviews_aggregated']['total_reviews'],
              '| frasi:', summary['sentences']['total'],
              '| backends:', summary['sentences']['polarity_backend_counts'])
"
}

CMD="${1:-help}"
shift || true

case "$CMD" in
    status)
        check_status
        ;;
    unit)
        echo "=== Esecuzione Unit Test (Task 1 + Task 2 + Task 3 + Task 4) ==="
        "$PYTHON" -m unittest discover -s tests -v
        ;;
    smoke)
        run_smoke
        ;;
    predict-sample)
        N_REV="${1:-100}"
        TMP_OUT="data/processed/sample_test_absa"
        mkdir -p "$TMP_OUT"
        ln -sf "$REPO_ROOT/data/processed/imdb_reviews_clean.parquet" "$TMP_OUT/imdb_reviews_clean.parquet"
        ln -sf "$REPO_ROOT/data/processed/imdb_sentences.parquet" "$TMP_OUT/imdb_sentences.parquet"
        echo "=== ABSA Campione di Prova ($N_REV recensioni stratificate) ==="
        "$PYTHON" -m src.absa predict-sentences \
            --processed-dir "$TMP_OUT" \
            --stratified-reviews "$N_REV" \
            --polarity-mode hybrid \
            --no-resume \
            --local-files-only
        ;;
    predict-stratified)
        N_REV="${1:-20000}"
        echo "=== ABSA Campione Stratificato ($N_REV recensioni complete, riprendibile) ==="
        "$PYTHON" -m src.absa predict-sentences \
            --processed-dir data/processed \
            --stratified-reviews "$N_REV" \
            --polarity-mode hybrid \
            --chunk-size 20000 \
            --nli-batch-size 64 \
            --sentiment-batch-size 128 \
            --max-length 128 \
            --local-files-only
        ;;
    predict-full)
        echo "=== ABSA Completo su tutte le 1.46M frasi IMDb (riprendibile a blocchi da 20.000) ==="
        "$PYTHON" -m src.absa predict-sentences \
            --processed-dir data/processed \
            --polarity-mode hybrid \
            --chunk-size 20000 \
            --nli-batch-size 64 \
            --sentiment-batch-size 128 \
            --max-length 128 \
            --local-files-only
        ;;
    predict-reviews-paper)
        if [[ $# -gt 0 ]]; then
            echo "=== Replica aspetti stile paper su $1 recensioni stratificate ==="
            "$PYTHON" -m src.absa predict-reviews-paper \
                --processed-dir data/processed \
                --stratified-reviews "$1" \
                --output-name "absa_reviews_paper_strat${1}.parquet" \
                --local-files-only
        else
            echo "=== Replica aspetti stile paper su tutte le 136k recensioni ==="
            "$PYTHON" -m src.absa predict-reviews-paper \
                --processed-dir data/processed \
                --output-name absa_reviews_paper.parquet \
                --local-files-only
        fi
        ;;
    interactive)
        if [[ $# -eq 0 ]]; then
            echo "Errore: specifica almeno una frase tra virgolette."
            echo 'Esempio: ./scripts/test_task4_manual.sh interactive "The acting was brilliant, but the storyline was terrible."'
            exit 1
        fi
        ARGS=()
        for txt in "$@"; do
            ARGS+=(--text "$txt")
        done
        "$PYTHON" -m src.absa predict-text --local-files-only "${ARGS[@]}"
        ;;
    clean-outputs)
        echo "=== Rimozione output e checkpoint del Task 4 (Task 1-3 e cache modelli preservati) ==="
        rm -rf data/processed/absa_*.parquet \
               data/processed/absa_*.json \
               data/processed/checkpoints/absa_* \
               data/processed/sample_test_absa
        echo "Pulizia Task 4 completata."
        ;;
    help|-h|--help)
        print_help
        ;;
    *)
        echo "Comando sconosciuto: $CMD"
        echo ""
        print_help
        exit 1
        ;;
esac
