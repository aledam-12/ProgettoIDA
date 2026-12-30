#!/usr/bin/env bash
# Script di test manuale per il Task 7 — Validazione Manuale Cross-Domain
# Eseguire dalla root del repository: ./scripts/test_task7_manual.sh <comando>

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
Uso: ./scripts/test_task7_manual.sh <comando> [argomenti]

Comandi disponibili:
  status                         Mostra stato del campione estratto e dei risultati di validazione
  unit                           Esegue tutti gli unit test automatici (Task 1–7, offline)
  smoke                          Test end-to-end in /tmp su 40 frasi reali (estrazione + valutazione simulata + 5 grafici)
  extract [N]                    Estrae il campione stratificato blind in reports/validation/ (default: 120 frasi)
  evaluate <FILE_ANNOTATO.csv>   Valuta il CSV annotato manualmente rispetto ai 3 modelli e genera report + 5 grafici
  iaa <ANN1.csv> <ANN2.csv>      Calcola accordo inter-annotatore (Cohen's Kappa) tra due membri del gruppo
  clean-outputs                  Rimuove solo reports/validation/ (preserva Task 1–6 e grafici degli esperimenti)
EOF
}

check_status() {
    echo "=== Stato File Task 7 (Validazione Manuale Cross-Domain) ==="
    "$PYTHON" -c "
from pathlib import Path
for p in [
    'docs/VALIDATION_GUIDELINES.md',
    'reports/validation/validation_blind_template.csv',
    'reports/validation/validation_reference_predictions.parquet',
    'reports/validation/validation_sample_summary.json',
    'reports/validation/validation_annotated.csv',
    'reports/validation/validation_metrics.json',
    'reports/validation/validation_errors.csv',
    'reports/validation/inter_annotator_agreement.json',
]:
    path = Path(p)
    print(f'  {\"OK\" if path.exists() else \"MANCANTE\":8s}  {p}')

figs = sorted(Path('reports/validation/figures').glob('*.png')) if Path('reports/validation/figures').exists() else []
print(f'  Grafici PNG di validazione: {len(figs)}')
for f in figs:
    print(f'    - {f.name}')
"
}

run_smoke() {
    echo "=== Smoke Test Task 7 su 40 frasi reali (output isolato in /tmp) ==="
    "$PYTHON" -c "
import tempfile
from pathlib import Path
import pandas as pd
from src.validation import evaluate_manual_annotations, extract_validation_sample

with tempfile.TemporaryDirectory() as tmp:
    tmp_path = Path(tmp)
    blind_df, ref_df, summary = extract_validation_sample(
        output_dir=tmp_path,
        sample_size=40,
        random_state=42,
    )
    print('Estrazione blind OK -> strati:', summary['by_stratum'])

    # Simula un annotatore (copia le predizioni e modifica 5 righe per verificare error logging)
    ann = blind_df.copy()
    ref_map = ref_df.set_index('sentence_id')
    for idx, sid in enumerate(ann['sentence_id']):
        r = ref_map.loc[sid]
        ann.loc[idx, 'manual_abuse_label'] = 'Neither' if idx < 5 else r['abuse_label']
        ann.loc[idx, 'manual_emotion_group'] = r['sentiment_group']
        ann.loc[idx, 'manual_primary_emotion'] = r['top1_emotion']
        ann.loc[idx, 'manual_aspects'] = r['detected_aspects']
        for a in ('storyline', 'acting', 'cinematography', 'soundtrack', 'rewatchability'):
            val = r[f'polarity_{a}']
            ann.loc[idx, f'manual_polarity_{a}'] = '' if pd.isna(val) else val

    ann_csv = tmp_path / 'simulated_annotated.csv'
    ann.to_csv(ann_csv, index=False, encoding='utf-8-sig')
    metrics = evaluate_manual_annotations(
        annotated_csv=ann_csv,
        reference_parquet=tmp_path / 'validation_reference_predictions.parquet',
        output_dir=tmp_path,
    )
    figs = list((tmp_path / 'figures').glob('*.png'))
    print(f'Valutazione smoke OK -> {metrics[\"evaluated_sentences\"]} frasi, {len(figs)} grafici PNG, disaccordi={metrics[\"total_disagreements_logged\"]}')
"
}

CMD="${1:-help}"
shift || true

case "$CMD" in
    status)
        check_status
        ;;
    unit)
        echo "=== Esecuzione Unit Test (Task 1–7) ==="
        "$PYTHON" -m unittest discover -s tests -v
        ;;
    smoke)
        run_smoke
        ;;
    extract)
        N="${1:-120}"
        echo "=== Estrazione Campione Stratificato Blind (N=$N) -> reports/validation/ ==="
        "$PYTHON" -m src.validation extract --sample-size "$N"
        echo ""
        echo "Prossimo passo: copia reports/validation/validation_blind_template.csv in"
        echo "reports/validation/validation_annotated.csv, compilalo seguendo docs/VALIDATION_GUIDELINES.md,"
        echo "e lancia: ./scripts/test_task7_manual.sh evaluate reports/validation/validation_annotated.csv"
        ;;
    evaluate)
        if [[ $# -lt 1 ]]; then
            echo "Errore: specifica il percorso del CSV annotato manualmente."
            echo "Esempio: ./scripts/test_task7_manual.sh evaluate reports/validation/validation_annotated.csv"
            exit 1
        fi
        echo "=== Valutazione Cross-Domain su: $1 ==="
        "$PYTHON" -m src.validation evaluate --annotated-csv "$1"
        ;;
    iaa)
        if [[ $# -lt 2 ]]; then
            echo "Errore: specifica i due CSV annotati da confrontare."
            echo "Esempio: ./scripts/test_task7_manual.sh iaa reports/validation/ann1.csv reports/validation/ann2.csv"
            exit 1
        fi
        echo "=== Calcolo Accordo Inter-Annotatore (Cohen's Kappa) ==="
        "$PYTHON" -m src.validation iaa --annotator-a "$1" --annotator-b "$2"
        ;;
    clean-outputs)
        echo "=== Rimozione reports/validation/ (Task 1–6 preservati) ==="
        rm -rf reports/validation
        echo "Pulizia Task 7 completata."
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
