"""Unit test offline per il Task 7 (src.validation)."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import pandas as pd

from src.integrate import run_integration
from src.validation import (
    compute_inter_annotator_agreement,
    evaluate_manual_annotations,
    extract_validation_sample,
    normalize_abuse_label,
    normalize_aspects,
    normalize_emotion_group,
    normalize_polarity,
)
from tests.test_integrate import _create_mock_processed_dir


class TestNormalizationHelpers(unittest.TestCase):
    def test_italian_and_english_synonyms(self) -> None:
        self.assertEqual(normalize_abuse_label("odio"), "Hate Speech")
        self.assertEqual(normalize_abuse_label("Offensivo"), "Offensive Language")
        self.assertEqual(normalize_abuse_label("nessuno"), "Neither")
        self.assertEqual(normalize_emotion_group("Positivo"), "positive")
        self.assertEqual(normalize_emotion_group("neutrale"), "neutral")
        self.assertEqual(normalize_polarity("negativo"), "negative")
        self.assertIsNone(normalize_polarity("None"))
        self.assertEqual(normalize_aspects("storyline, Acting; SOUNDTRACK"), ["Storyline", "Acting", "Soundtrack"])
        self.assertEqual(normalize_aspects("nessuno"), [])

    def test_invalid_label_raises_value_error(self) -> None:
        with self.assertRaises(ValueError):
            normalize_abuse_label("etichetta_inventata")
        with self.assertRaises(ValueError):
            normalize_aspects("Storyline|RegiaInventata")


class TestManualValidationEndToEnd(unittest.TestCase):
    def test_extract_blind_evaluate_semicolon_csv_and_iaa(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            proc_dir = tmp_path / "processed"
            val_dir = tmp_path / "validation"
            _create_mock_processed_dir(proc_dir)
            _, _, _, saved = run_integration(processed_dir=proc_dir)

            # 1. Estrazione campione blind (4 frasi)
            blind_df, ref_df, sample_summary = extract_validation_sample(
                master_sentences_path=saved["master_sentences"],
                output_dir=val_dir,
                sample_size=4,
                random_state=42,
            )
            self.assertEqual(len(blind_df), 4)
            self.assertEqual(sample_summary["sample_size"], 4)
            # Il template blind NON deve esporre colonne di predizione automatica
            for forbidden in ("abuse_label", "top1_emotion", "score_storyline", "polarity_acting", "sampling_stratum"):
                self.assertNotIn(forbidden, blind_df.columns)

            # 2. Simula compilazione manuale in stile Excel italiano (separatore ';' e sinonimi italiani)
            ann1 = blind_df.copy()
            ref_map = ref_df.set_index("sentence_id")
            for idx, sid in enumerate(ann1["sentence_id"]):
                if sid == "0_0":
                    # Simula un falso positivo cross-domain (modello: Offensive, umano: Neither)
                    ann1.loc[idx, "manual_abuse_label"] = "nessuno"
                    ann1.loc[idx, "manual_emotion_group"] = "positivo"
                    ann1.loc[idx, "manual_primary_emotion"] = "admiration"
                    ann1.loc[idx, "manual_aspects"] = "Acting"
                    ann1.loc[idx, "manual_polarity_acting"] = "positivo"
                    ann1.loc[idx, "annotator_notes"] = "enfasi positiva"
                else:
                    row_ref = ref_map.loc[sid]
                    ann1.loc[idx, "manual_abuse_label"] = row_ref["abuse_label"]
                    ann1.loc[idx, "manual_emotion_group"] = row_ref["sentiment_group"]
                    ann1.loc[idx, "manual_primary_emotion"] = row_ref["top1_emotion"]
                    ann1.loc[idx, "manual_aspects"] = row_ref["detected_aspects"]
                    for a in ("storyline", "acting", "cinematography", "soundtrack", "rewatchability"):
                        val = row_ref[f"polarity_{a}"]
                        ann1.loc[idx, f"manual_polarity_{a}"] = "" if pd.isna(val) else val

            ann1_csv = val_dir / "annotator1.csv"
            ann1.to_csv(ann1_csv, index=False, sep=";", encoding="utf-8-sig")

            # 3. Valutazione automatica
            metrics = evaluate_manual_annotations(
                annotated_csv=ann1_csv,
                reference_parquet=val_dir / "validation_reference_predictions.parquet",
                output_dir=val_dir,
            )
            self.assertEqual(metrics["evaluated_sentences"], 4)
            self.assertEqual(metrics["offensive_language"]["accuracy"], 0.75)
            self.assertEqual(metrics["emotion_analysis"]["group_accuracy"], 1.0)
            self.assertEqual(metrics["emotion_analysis"]["fine_grained_optional"]["top1_match_pct"], 100.0)
            self.assertEqual(metrics["aspect_identification"]["threshold_03_paper"]["micro_f1"], 1.0)
            self.assertEqual(metrics["aspect_polarity"]["accuracy"], 1.0)
            self.assertEqual(metrics["total_disagreements_logged"], 1)

            # Verifica 5 grafici PNG singoli e file di output
            expected_figs = [
                "val1_offensive_confusion_matrix.png",
                "val2_emotion_group_confusion_matrix.png",
                "val3_aspect_detection_f1.png",
                "val4_aspect_polarity_confusion_matrix.png",
                "val5_cross_domain_summary.png",
            ]
            for fn in expected_figs:
                fp = val_dir / "figures" / fn
                self.assertTrue(fp.exists(), f"Figura mancante: {fn}")
                self.assertGreater(fp.stat().st_size, 1000)

            self.assertTrue((val_dir / "validation_errors.csv").exists())
            self.assertTrue((val_dir / "validation_metrics.json").exists())
            json.dumps(metrics)

            # 4. Inter-Annotator Agreement con un secondo annotatore identico -> Kappa = 1.0
            ann2_csv = val_dir / "annotator2.csv"
            ann1.to_csv(ann2_csv, index=False, sep=",", encoding="utf-8-sig")
            iaa = compute_inter_annotator_agreement(
                annotator_a_csv=ann1_csv,
                annotator_b_csv=ann2_csv,
                output_json=val_dir / "iaa.json",
            )
            self.assertEqual(iaa["common_sentences"], 4)
            self.assertEqual(iaa["offensive_language"]["raw_agreement_pct"], 100.0)
            self.assertEqual(iaa["offensive_language"]["cohen_kappa"], 1.0)
            self.assertEqual(iaa["aspect_polarity"]["cohen_kappa"], 1.0)


if __name__ == "__main__":
    unittest.main()
