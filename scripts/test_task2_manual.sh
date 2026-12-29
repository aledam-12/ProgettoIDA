#!/usr/bin/env bash
# Script di test manuale per il Task 2 — Abuse Detection (replica fedele del paper)
# Eseguire dalla root del repository: ./scripts/test_task2_manual.sh <comando>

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
Uso: ./scripts/test_task2_manual.sh <comando> [argomenti]

Comandi disponibili:
  status                       Mostra GPU/CUDA, stato accelerate, dataset e modelli salvati
  unit                         Esegue tutti gli unit test automatici (Task 1 + Task 2, offline)
  smoke                        Smoke test end-to-end offline in /tmp (tiny model + Parquet IMDb reali)
  download-hsol                Scarica HSOL da Hugging Face in data/raw/hsol/labeled_data.csv
  train-quick [N]              Test veloce con i parametri del paper su N tweet (default: 1000, 1 epoca)
                               salvato in models/abuse_distilbert_quick
  train-full                   Training ESATTO del paper su tutto HSOL (5 epoche, bs=2, grad_accum=4,
                               warmup=500, lr=3e-5, wd=0.005, max_len=256, fp16) -> models/abuse_distilbert
  eval [MODEL_DIR]             Valuta il modello sullo split 20% HSOL (come abuse detection test.py)
  predict-sample [MODEL_DIR]   Inferenza di prova su 500 recensioni e 2000 frasi IMDb in cartella temp
  predict-full [MODEL_DIR]     Inferenza completa su tutte le recensioni e frasi IMDb (riprendibile)
  clean-outputs                Rimuove modelli e predizioni Task 2 precedenti (preserva HSOL e Task 1)
  interactive "frase" [...]    Classifica al volo una o più frasi scritte da terminale
EOF
}

check_status() {
    echo "=== Stato Ambiente Locale (Task 2 — Paper Exact) ==="
    "$PYTHON" -c "
import torch
from pathlib import Path
from src.abuse_detection import _has_compatible_accelerate

print('Python/Torch:', torch.__version__)
print('CUDA available:', torch.cuda.is_available())
if torch.cuda.is_available():
    print('GPU:', torch.cuda.get_device_name(0))
    print('VRAM (GB):', round(torch.cuda.get_device_properties(0).total_memory / 1e9, 2))
print('Training backend:', 'hf_trainer_exact (accelerate>=1.1.0)' if _has_compatible_accelerate() else 'pytorch_paper_equivalent (installa accelerate>=1.1.0 per HF Trainer)')
for p in [
    'data/raw/hsol/labeled_data.csv',
    'data/processed/imdb_reviews_clean.parquet',
    'data/processed/imdb_sentences.parquet',
    'models/abuse_distilbert',
    'models/abuse_distilbert_quick',
    'data/processed/abuse_reviews.parquet',
    'data/processed/abuse_sentences.parquet',
]:
    print(f'  {p}: {\"OK\" if Path(p).exists() else \"MANCANTE\"}')
"
}

run_smoke() {
    echo "=== Smoke Test Offline End-to-End (in /tmp, zero modifiche ai dati locali) ==="
    "$PYTHON" -c "
import tempfile
from pathlib import Path
import pandas as pd
from tests.test_abuse_detection import _build_tiny_model_and_tokenizer, _make_synthetic_hsol_lists
from src.abuse_detection import (
    PaperTrainConfig,
    load_paper_hsol_split,
    load_trained_abuse_model,
    predict_abuse_on_parquet,
    summarize_abuse_predictions,
    train_paper_abuse_model,
)

with tempfile.TemporaryDirectory() as tmp:
    tmp_path = Path(tmp)
    model_dir = tmp_path / 'tiny_model'
    tok, mdl = _build_tiny_model_and_tokenizer(tmp_path)
    texts, labels = _make_synthetic_hsol_lists(15)
    csv_path = tmp_path / 'labeled_data.csv'
    pd.DataFrame({'tweet': texts, 'class': labels}).to_csv(csv_path, index=False)
    tr_x, va_x, tr_y, va_y = load_paper_hsol_split(csv_path)

    cfg = PaperTrainConfig(
        model_name_or_path='tiny-smoke',
        output_dir=str(model_dir),
        max_length=32,
        num_train_epochs=1,
        per_device_train_batch_size=2,
        per_device_eval_batch_size=2,
        gradient_accumulation_steps=4,
        warmup_steps=2,
    )
    metrics = train_paper_abuse_model(tr_x, va_x, tr_y, va_y, cfg, tokenizer=tok, model=mdl, show_progress=False)
    print('Training smoke OK -> backend:', metrics['backend'], '| device:', metrics['device'], '| fp16:', metrics['fp16'])

    rev_in = Path('data/processed/imdb_reviews_clean.parquet')
    sent_in = Path('data/processed/imdb_sentences.parquet')
    if rev_in.exists() and sent_in.exists():
        ltok, lmdl, dev = load_trained_abuse_model(model_dir)
        rev_p = predict_abuse_on_parquet(
            input_parquet=rev_in,
            output_parquet=tmp_path / 'abuse_rev.parquet',
            text_column='review_text',
            id_columns=['review_id', 'movie_id', 'rating', 'rating_band'],
            checkpoint_dir=tmp_path / 'ckpt_rev',
            chunk_size=100,
            batch_size=32,
            max_length=32,
            sample_size=200,
            tokenizer=ltok,
            model=lmdl,
            device=dev,
            show_progress=False,
        )
        sent_p = predict_abuse_on_parquet(
            input_parquet=sent_in,
            output_parquet=tmp_path / 'abuse_sent.parquet',
            text_column='sentence_text',
            id_columns=['sentence_id', 'review_id', 'movie_id', 'rating', 'rating_band', 'sentence_idx'],
            checkpoint_dir=tmp_path / 'ckpt_sent',
            chunk_size=250,
            batch_size=64,
            max_length=32,
            sample_size=500,
            tokenizer=ltok,
            model=lmdl,
            device=dev,
            show_progress=False,
        )
        summary = summarize_abuse_predictions(rev_p, sent_p)
        print('Inferenza smoke su Parquet IMDb reali OK:')
        print('  Recensioni testate:', summary['reviews']['total'])
        print('  Frasi testate:     ', summary['sentences']['total'])
    else:
        print('Parquet Task 1 non trovati in data/processed/: saltata inferenza smoke.')
"
}

CMD="${1:-help}"
shift || true

case "$CMD" in
    status)
        check_status
        ;;
    unit)
        echo "=== Esecuzione Unit Test (Task 1 + Task 2) ==="
        "$PYTHON" -m unittest discover -s tests -v
        ;;
    smoke)
        run_smoke
        ;;
    download-hsol)
        echo "=== Download dataset HSOL da Hugging Face ==="
        "$PYTHON" -m src.abuse_detection download-hsol --source huggingface
        ;;
    train-quick)
        SAMPLE_N="${1:-1000}"
        echo "=== Training Rapido di Prova (N=$SAMPLE_N, 1 epoca, parametri del paper) ==="
        "$PYTHON" -m src.abuse_detection train \
            --auto-download \
            --sample-size "$SAMPLE_N" \
            --epochs 1 \
            --warmup-steps 50 \
            --output-dir models/abuse_distilbert_quick
        ;;
    train-full)
        echo "=== Training ESATTO del Paper su tutto HSOL (5 epoche, bs=2, grad_accum=4, fp16) ==="
        "$PYTHON" -m src.abuse_detection train \
            --auto-download \
            --epochs 5 \
            --batch-size 2 \
            --eval-batch-size 2 \
            --grad-accum 4 \
            --warmup-steps 500 \
            --learning-rate 3e-5 \
            --weight-decay 0.005 \
            --max-length 256 \
            --output-dir models/abuse_distilbert
        ;;
    eval)
        MODEL_DIR="${1:-models/abuse_distilbert}"
        echo "=== Valutazione sullo split 20% HSOL ($MODEL_DIR) ==="
        "$PYTHON" -m src.abuse_detection evaluate --model-dir "$MODEL_DIR"
        ;;
    predict-sample)
        MODEL_DIR="${1:-models/abuse_distilbert}"
        TMP_OUT="data/processed/sample_test_abuse"
        mkdir -p "$TMP_OUT"
        ln -sf "$REPO_ROOT/data/processed/imdb_reviews_clean.parquet" "$TMP_OUT/imdb_reviews_clean.parquet"
        ln -sf "$REPO_ROOT/data/processed/imdb_sentences.parquet" "$TMP_OUT/imdb_sentences.parquet"
        echo "=== Inferenza Campione IMDb (500 recensioni + 2000 frasi) ==="
        "$PYTHON" -m src.abuse_detection predict-imdb \
            --model-dir "$MODEL_DIR" \
            --processed-dir "$TMP_OUT" \
            --level both \
            --sample-reviews 500 \
            --sample-sentences 2000 \
            --no-resume
        ;;
    predict-full)
        MODEL_DIR="${1:-models/abuse_distilbert}"
        echo "=== Inferenza Completa IMDb (recensioni + frasi, con checkpointing) ==="
        "$PYTHON" -m src.abuse_detection predict-imdb \
            --model-dir "$MODEL_DIR" \
            --processed-dir data/processed \
            --level both \
            --batch-size 64 \
            --max-length 256 \
            --chunk-size 50000
        ;;
    clean-outputs)
        echo "=== Rimozione modelli, predizioni e checkpoint Task 2 precedenti ==="
        rm -rf models/abuse_distilbert models/abuse_distilbert_quick \
               data/processed/abuse_reviews.parquet \
               data/processed/abuse_sentences.parquet \
               data/processed/abuse_summary.json \
               data/processed/checkpoints/abuse_reviews \
               data/processed/checkpoints/abuse_sentences \
               data/processed/sample_test_abuse
        echo "Pulizia Task 2 completata (HSOL e output Task 1 preservati)."
        ;;
    interactive)
        if [[ $# -eq 0 ]]; then
            echo "Errore: specifica almeno una frase tra virgolette."
            echo 'Esempio: ./scripts/test_task2_manual.sh interactive "Great acting!" "What a stupid movie"'
            exit 1
        fi
        MODEL_DIR="${ABUSE_MODEL_DIR:-models/abuse_distilbert}"
        ARGS=()
        for txt in "$@"; do
            ARGS+=(--text "$txt")
        done
        "$PYTHON" -m src.abuse_detection predict-text --model-dir "$MODEL_DIR" "${ARGS[@]}"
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
