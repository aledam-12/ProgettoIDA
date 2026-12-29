#!/usr/bin/env bash
# Script di test manuale per il Task 3 — Emotion Analysis (pesi ufficiali Zenodo del paper)
# Eseguire dalla root del repository: ./scripts/test_task3_manual.sh <comando>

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
Uso: ./scripts/test_task3_manual.sh <comando> [argomenti]

Comandi disponibili:
  status                       Mostra stato GPU/CUDA, pesi Zenodo e output del Task 3
  unit                         Esegue tutti gli unit test automatici (Task 1 + 2 + 3, offline)
  smoke                        Smoke test end-to-end offline in /tmp (tiny 28-label + Parquet IMDb reali)
  download-model               Scarica i pesi ufficiali GoEmotions del paper da Zenodo
                               (DOI: 10.5281/zenodo.19229696 -> models/go_emotions_trained_model/)
  eval [SAMPLE_N]              Valuta il modello su GoEmotions (stile test.py + multi-label ufficiale)
  predict-sample               Inferenza di prova su 500 recensioni e 2000 frasi IMDb in cartella temp
  predict-full [THRESHOLD]     Inferenza completa su tutte le recensioni e frasi IMDb (default thr=0.3)
  interactive "frase" [...]    Classifica al volo le emozioni di una o più frasi da terminale
  clean-outputs                Rimuove predizioni e checkpoint del Task 3 (preserva pesi Zenodo e Task 1-2)
EOF
}

check_status() {
    echo "=== Stato Ambiente Locale (Task 3 — Emotion Analysis) ==="
    "$PYTHON" -c "
import torch
from pathlib import Path
from src.emotion_analysis import _is_model_ready

print('Python/Torch:', torch.__version__)
print('CUDA available:', torch.cuda.is_available())
if torch.cuda.is_available():
    print('GPU:', torch.cuda.get_device_name(0))
    print('VRAM (GB):', round(torch.cuda.get_device_properties(0).total_memory / 1e9, 2))
print('  models/go_emotions_trained_model:', 'OK (pesi pronti)' if _is_model_ready(Path('models/go_emotions_trained_model')) else 'MANCANTE')
for p in [
    'models/go_emotions_trained_model/eval_metrics.json',
    'data/processed/imdb_reviews_clean.parquet',
    'data/processed/imdb_sentences.parquet',
    'data/processed/emotions_reviews.parquet',
    'data/processed/emotions_sentences.parquet',
    'data/processed/emotions_summary.json',
]:
    print(f'  {p}: {\"OK\" if Path(p).exists() else \"MANCANTE\"}')
"
}

run_smoke() {
    echo "=== Smoke Test Offline End-to-End Task 3 (in /tmp, zero modifiche ai dati locali) ==="
    "$PYTHON" -c "
import tempfile
from pathlib import Path
from tests.test_emotion_analysis import _build_tiny_emotion_model
from src.emotion_analysis import (
    load_paper_emotion_model,
    predict_emotions_on_parquet,
    summarize_emotion_predictions,
)

with tempfile.TemporaryDirectory() as tmp:
    tmp_path = Path(tmp)
    model_dir = _build_tiny_emotion_model(tmp_path / 'tiny_emo')
    tok, mdl, dev = load_paper_emotion_model(model_dir)
    print('Tiny 28-label model OK -> device:', dev)

    rev_in = Path('data/processed/imdb_reviews_clean.parquet')
    sent_in = Path('data/processed/imdb_sentences.parquet')
    if rev_in.exists() and sent_in.exists():
        rev_p = predict_emotions_on_parquet(
            input_parquet=rev_in,
            output_parquet=tmp_path / 'emo_rev.parquet',
            text_column='review_text',
            id_columns=['review_id', 'movie_id', 'rating', 'rating_band'],
            checkpoint_dir=tmp_path / 'ckpt_rev',
            chunk_size=100,
            batch_size=32,
            max_length=32,
            sample_size=200,
            tokenizer=tok,
            model=mdl,
            device=dev,
            show_progress=False,
        )
        sent_p = predict_emotions_on_parquet(
            input_parquet=sent_in,
            output_parquet=tmp_path / 'emo_sent.parquet',
            text_column='sentence_text',
            id_columns=['sentence_id', 'review_id', 'movie_id', 'rating', 'rating_band', 'sentence_idx'],
            checkpoint_dir=tmp_path / 'ckpt_sent',
            chunk_size=250,
            batch_size=64,
            max_length=32,
            sample_size=500,
            tokenizer=tok,
            model=mdl,
            device=dev,
            show_progress=False,
        )
        summary = summarize_emotion_predictions(rev_p, sent_p)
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
        echo "=== Esecuzione Unit Test (Task 1 + Task 2 + Task 3) ==="
        "$PYTHON" -m unittest discover -s tests -v
        ;;
    smoke)
        run_smoke
        ;;
    download-model)
        echo "=== Download pesi ufficiali GoEmotions del paper da Zenodo (~2.2 GB) ==="
        "$PYTHON" -m src.emotion_analysis download-model
        ;;
    eval)
        if [[ $# -gt 0 ]]; then
            echo "=== Valutazione rapida su campione (N=$1) ==="
            "$PYTHON" -m src.emotion_analysis evaluate --sample-size "$1"
        else
            echo "=== Valutazione completa su GoEmotions (stile paper + multi-label test ufficiale) ==="
            "$PYTHON" -m src.emotion_analysis evaluate
        fi
        ;;
    predict-sample)
        TMP_OUT="data/processed/sample_test_emotions"
        mkdir -p "$TMP_OUT"
        ln -sf "$REPO_ROOT/data/processed/imdb_reviews_clean.parquet" "$TMP_OUT/imdb_reviews_clean.parquet"
        ln -sf "$REPO_ROOT/data/processed/imdb_sentences.parquet" "$TMP_OUT/imdb_sentences.parquet"
        echo "=== Inferenza Campione IMDb (500 recensioni + 2000 frasi) ==="
        "$PYTHON" -m src.emotion_analysis predict-imdb \
            --processed-dir "$TMP_OUT" \
            --level both \
            --sample-reviews 500 \
            --sample-sentences 2000 \
            --no-resume
        ;;
    predict-full)
        THR="${1:-0.3}"
        echo "=== Inferenza Completa IMDb — Emozioni (threshold=$THR, con checkpointing) ==="
        "$PYTHON" -m src.emotion_analysis predict-imdb \
            --processed-dir data/processed \
            --level both \
            --batch-size-reviews 64 \
            --batch-size-sentences 128 \
            --max-length-reviews 512 \
            --max-length-sentences 128 \
            --threshold "$THR" \
            --chunk-size 50000
        ;;
    interactive)
        if [[ $# -eq 0 ]]; then
            echo "Errore: specifica almeno una frase tra virgolette."
            echo 'Esempio: ./scripts/test_task3_manual.sh interactive "What a brilliant masterpiece!" "Boring and frustrating plot."'
            exit 1
        fi
        ARGS=()
        for txt in "$@"; do
            ARGS+=(--text "$txt")
        done
        "$PYTHON" -m src.emotion_analysis predict-text "${ARGS[@]}"
        ;;
    clean-outputs)
        echo "=== Rimozione predizioni e checkpoint Task 3 (pesi Zenodo preservati) ==="
        rm -rf data/processed/emotions_reviews.parquet \
               data/processed/emotions_sentences.parquet \
               data/processed/emotions_summary.json \
               data/processed/checkpoints/emotions_reviews \
               data/processed/checkpoints/emotions_sentences \
               data/processed/sample_test_emotions
        echo "Pulizia Task 3 completata."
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
