#!/usr/bin/env bash
# Script di test manuale per il Task 5 — Integrazione Dataset Finale (Master Tables)
# Eseguire dalla root del repository: ./scripts/test_task5_manual.sh <comando>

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
Uso: ./scripts/test_task5_manual.sh <comando>

Comandi disponibili:
  status         Mostra presenza degli 8 Parquet dei Task 1–4 e delle Master Tables
  unit           Esegue tutti gli unit test automatici (Task 1 + 2 + 3 + 4 + 5, offline)
  smoke          Test end-to-end in /tmp su un campione reale di 500 recensioni (zero modifiche ai file locali)
  build          Costruisce master_reviews.parquet, master_sentences.parquet e master_summary.json in data/processed/
  verify         Riesegue tutti i controlli di integrità sulle Master Tables salvate
  inspect        Stampa schemi, dimensioni su disco, metriche chiave ed esempi reali di abuso in contesti positivi
  clean-outputs  Rimuove solo master_*.parquet e master_*.json (preserva tutti gli output dei Task 1–4)
EOF
}

check_status() {
    echo "=== Stato File Task 5 (Integrazione Master Tables) ==="
    "$PYTHON" -c "
from pathlib import Path
files = [
    'data/processed/imdb_reviews_clean.parquet',
    'data/processed/abuse_reviews.parquet',
    'data/processed/emotions_reviews.parquet',
    'data/processed/absa_reviews_agg.parquet',
    'data/processed/imdb_sentences.parquet',
    'data/processed/abuse_sentences.parquet',
    'data/processed/emotions_sentences.parquet',
    'data/processed/absa_sentences.parquet',
    'data/processed/master_reviews.parquet',
    'data/processed/master_sentences.parquet',
    'data/processed/master_summary.json',
]
for f in files:
    p = Path(f)
    if p.exists():
        size_mb = p.stat().st_size / (1024 * 1024)
        print(f'  OK ({size_mb:6.2f} MB)  {f}')
    else:
        print(f'  MANCANTE          {f}')
"
}

run_smoke() {
    echo "=== Smoke Test Task 5 su 500 recensioni reali (output in /tmp) ==="
    "$PYTHON" -c "
import tempfile
from pathlib import Path
import pandas as pd
from src.integrate import run_integration

proc = Path('data/processed')
with tempfile.TemporaryDirectory() as tmp:
    tmp_path = Path(tmp)
    rev_ids = set(pd.read_parquet(proc / 'imdb_reviews_clean.parquet', columns=['review_id']).head(500)['review_id'])

    for name in ['imdb_reviews_clean.parquet', 'abuse_reviews.parquet', 'emotions_reviews.parquet', 'absa_reviews_agg.parquet']:
        df = pd.read_parquet(proc / name)
        df[df['review_id'].isin(rev_ids)].to_parquet(tmp_path / name, index=False)

    for name in ['imdb_sentences.parquet', 'abuse_sentences.parquet', 'emotions_sentences.parquet', 'absa_sentences.parquet']:
        df = pd.read_parquet(proc / name)
        df[df['review_id'].isin(rev_ids)].to_parquet(tmp_path / name, index=False)

    r_df, s_df, summary, _ = run_integration(processed_dir=tmp_path)
    print('Smoke integrazione OK -> master_reviews:', r_df.shape, '| master_sentences:', s_df.shape)
    print('  all_checks_passed:', summary['integrity_checks']['all_checks_passed'])
    print('  abuse_level_agreement_pct:', summary['master_reviews']['abuse_level_agreement_pct'])
"
}

run_inspect() {
    echo "=== Ispezione Master Tables Salvate ==="
    "$PYTHON" -c "
import json
from pathlib import Path
import pandas as pd

summary_path = Path('data/processed/master_summary.json')
if not summary_path.exists():
    raise SystemExit('master_summary.json non trovato. Esegui prima: ./scripts/test_task5_manual.sh build')

print(summary_path.read_text(encoding='utf-8'))

s_df = pd.read_parquet(
    'data/processed/master_sentences.parquet',
    columns=['rating', 'abuse_label', 'top1_emotion', 'detected_aspects', 'is_abusive_with_positive_emotion', 'sentence_text'],
)
ex = s_df[s_df['is_abusive_with_positive_emotion'] & (s_df['rating'] >= 8)].head(5)
print('=== Esempi reali: frasi abusive con emozione positiva in rating >= 8 ===')
for row in ex.itertuples(index=False):
    print(f'  [rating={row.rating} | {row.abuse_label} | {row.top1_emotion} | {row.detected_aspects}] {row.sentence_text[:140]}')
"
}

CMD="${1:-help}"
shift || true

case "$CMD" in
    status)
        check_status
        ;;
    unit)
        echo "=== Esecuzione Unit Test (Task 1 + 2 + 3 + 4 + 5) ==="
        "$PYTHON" -m unittest discover -s tests -v
        ;;
    smoke)
        run_smoke
        ;;
    build)
        echo "=== Costruzione Master Tables complete in data/processed/ ==="
        "$PYTHON" -m src.integrate build --processed-dir data/processed
        ;;
    verify)
        echo "=== Verifica Integrità Master Tables ==="
        "$PYTHON" -m src.integrate verify
        ;;
    inspect)
        run_inspect
        ;;
    clean-outputs)
        echo "=== Rimozione Master Tables (output Task 1–4 preservati) ==="
        rm -rf data/processed/master_*.parquet data/processed/master_*.json
        echo "Pulizia Task 5 completata."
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
