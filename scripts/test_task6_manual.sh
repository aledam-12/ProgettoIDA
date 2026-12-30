#!/usr/bin/env bash
# Script di test manuale per il Task 6 — I 7 Esperimenti Analitici e Visualizzazioni
# Eseguire dalla root del repository: ./scripts/test_task6_manual.sh <comando>

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

if [[ -x "$REPO_ROOT/.venv/bin/python" ]]; then
    PYTHON="$REPO_ROOT/.venv/bin/python"
else
    PYTHON="python3"
fi

export MPLBACKEND=Agg
export MPLCONFIGDIR="${MPLCONFIGDIR:-/tmp/matplotlib-cache}"
mkdir -p "$MPLCONFIGDIR"

print_help() {
    cat <<'EOF'
Uso: ./scripts/test_task6_manual.sh <comando> [argomenti]

Comandi disponibili:
  status            Mostra stato delle Master Tables e dei grafici/tabelle generati in reports/
  unit              Esegue tutti gli unit test automatici (Task 1–6, offline)
  smoke             Test end-to-end in /tmp su un campione reale di 1000 recensioni (tutti i 7 esperimenti)
  run-all           Esegue tutti e 7 gli esperimenti sulle Master Tables complete -> reports/
  run-exp <N ...>   Esegue solo gli esperimenti indicati (es. ./scripts/test_task6_manual.sh run-exp 1 6)
  inspect           Stampa i risultati principali da reports/experiments_summary.json e gli esempi Exp 6
  clean-outputs     Rimuove i file generati in reports/ (preserva Master Tables e Task 1–5)
EOF
}

check_status() {
    echo "=== Stato File Task 6 (7 Esperimenti e Visualizzazioni) ==="
    "$PYTHON" -c "
from pathlib import Path
for p in [
    'data/processed/master_reviews.parquet',
    'data/processed/master_sentences.parquet',
    'reports/experiments_summary.json',
]:
    path = Path(p)
    print(f'  {\"OK\" if path.exists() else \"MANCANTE\":8s}  {p}')

figs = sorted(Path('reports/figures').glob('*.png')) if Path('reports/figures').exists() else []
tabs = sorted(Path('reports/tables').glob('*.csv')) if Path('reports/tables').exists() else []
print(f'  Grafici PNG generati in reports/figures/: {len(figs)}')
for f in figs:
    print(f'    - {f.name} ({f.stat().st_size / 1024:.1f} KB)')
print(f'  Tabelle CSV generate in reports/tables/:  {len(tabs)}')
for t in tabs:
    print(f'    - {t.name}')
"
}

run_smoke() {
    echo "=== Smoke Test Task 6 su 1000 recensioni reali (output in /tmp) ==="
    "$PYTHON" -c "
import tempfile
from pathlib import Path
import pandas as pd
from src.analysis import run_all_experiments

with tempfile.TemporaryDirectory() as tmp:
    tmp_path = Path(tmp)
    rev_df = pd.read_parquet('data/processed/master_reviews.parquet').head(1000)
    ids = set(rev_df['review_id'])
    sent_df = pd.read_parquet('data/processed/master_sentences.parquet')
    sent_df = sent_df[sent_df['review_id'].isin(ids)]

    rev_p = tmp_path / 'master_reviews.parquet'
    sent_p = tmp_path / 'master_sentences.parquet'
    rev_df.to_parquet(rev_p, index=False)
    sent_df.to_parquet(sent_p, index=False)

    res = run_all_experiments(
        master_reviews_path=rev_p,
        master_sentences_path=sent_p,
        reports_dir=tmp_path / 'reports',
        include_paper_baseline=False,
    )
    figs = list((tmp_path / 'reports' / 'figures').glob('*.png'))
    tabs = list((tmp_path / 'reports' / 'tables').glob('*.csv'))
    print(f'Smoke Task 6 OK -> {len(res[\"experiments\"])} esperimenti, {len(figs)} grafici PNG, {len(tabs)} tabelle CSV.')
"
}

run_inspect() {
    echo "=== Sintesi Risultati Task 6 ==="
    "$PYTHON" -c "
import json
from pathlib import Path
import pandas as pd

sp = Path('reports/experiments_summary.json')
if not sp.exists():
    raise SystemExit('reports/experiments_summary.json non trovato. Esegui prima: ./scripts/test_task6_manual.sh run-all')

data = json.loads(sp.read_text(encoding='utf-8'))
exps = data['experiments']

if 'exp1_rating_vs_abuse' in exps:
    e1 = exps['exp1_rating_vs_abuse']
    print('\n[Exp 1] Rating vs Abuso:')
    print('  Spearman rating vs review abuse:', e1['spearman_rating_vs_review_abuse'])
    print('  Spearman rating vs sentence abuse:', e1['spearman_rating_vs_sentence_abuse'])
    print('  Rating 1 vs 10:', e1['rating_1_vs_10'])

if 'exp2_emotions_vs_abuse' in exps:
    e2 = exps['exp2_emotions_vs_abuse']
    print('\n[Exp 2] Top-5 Emozioni per Lift nelle frasi abusive:')
    for row in e2['top_lift_emotions_in_abusive'][:5]:
        print(f'  - {row[\"emotion\"]} ({row[\"emotion_group\"]}): lift={row[\"lift_in_abusive\"]}x ({row[\"abusive_pct\"]}% vs {row[\"overall_pct\"]}%)')

if 'exp4_aspects_vs_abuse' in exps:
    e4 = exps['exp4_aspects_vs_abuse']
    print('\n[Exp 4] Abuso (%) per aspetto (baseline=', e4['baseline_sentence_abuse_pct'], '%):')
    for row in e4['by_aspect']:
        print(f'  - {row[\"aspect\"]:15s}: total={row[\"total_abuse_pct\"]}% (lift={row[\"lift_vs_baseline\"]}x)')

if 'exp6_abuse_in_positive_contexts' in exps:
    e6 = exps['exp6_abuse_in_positive_contexts']
    print('\n[Exp 6] Frasi abusive in contesti positivi:')
    for row in e6['context_breakdown']:
        print(f'  - {row[\"positive_context_type\"]:35s}: {row[\"count\"]:6,d} ({row[\"pct_of_abusive_sentences\"]}% | Off={row[\"offensive_share_pct\"]}% Hate={row[\"hate_speech_share_pct\"]}%)')
    print('  Esempi reali (contesto positivo puro):')
    for ex in e6['sample_strict_positive_examples'][:3]:
        print(f'    [rating={ex[\"rating\"]} | {ex[\"abuse_label\"]} | {ex[\"top1_emotion\"]} | {ex[\"detected_aspects\"]}] {ex[\"sentence_text\"][:130]}')
"
}

CMD="${1:-help}"
shift || true

case "$CMD" in
    status)
        check_status
        ;;
    unit)
        echo "=== Esecuzione Unit Test (Task 1–6) ==="
        "$PYTHON" -m unittest discover -s tests -v
        ;;
    smoke)
        run_smoke
        ;;
    run-all)
        echo "=== Esecuzione Completa dei 7 Esperimenti su Master Tables -> reports/ ==="
        "$PYTHON" -m src.analysis
        ;;
    run-exp)
        if [[ $# -eq 0 ]]; then
            echo "Errore: specifica almeno un numero di esperimento (1..7)."
            exit 1
        fi
        echo "=== Esecuzione Esperimenti: $* ==="
        "$PYTHON" -m src.analysis --experiments "$@"
        ;;
    inspect)
        run_inspect
        ;;
    clean-outputs)
        echo "=== Rimozione output generati in reports/ ==="
        rm -rf reports/figures reports/tables reports/experiments_summary.json
        echo "Pulizia Task 6 completata."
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
