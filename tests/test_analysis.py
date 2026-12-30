"""Unit test offline per il Task 6 (src.analysis — tutti e 7 gli esperimenti)."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import pandas as pd

from src.analysis import run_all_experiments
from src.integrate import run_integration
from tests.test_integrate import _create_mock_processed_dir


class TestAnalyticalExperiments(unittest.TestCase):
    def test_run_all_7_experiments_generates_figures_tables_and_summary(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            proc_dir = tmp_path / "processed"
            reports_dir = tmp_path / "reports"
            _create_mock_processed_dir(proc_dir)

            _, _, _, saved = run_integration(processed_dir=proc_dir)

            results = run_all_experiments(
                master_reviews_path=saved["master_reviews"],
                master_sentences_path=saved["master_sentences"],
                reports_dir=reports_dir,
                experiments=(1, 2, 3, 4, 5, 6, 7),
                include_paper_baseline=False,
            )

            self.assertEqual(len(results["experiments"]), 7)
            self.assertTrue((reports_dir / "experiments_summary.json").exists())

            expected_figures = [
                "exp1a_reviews_complete.png",
                "exp1c_text_chunks.png",
                "exp1d_reviews_with_offensive_chunk.png",
                "exp2a_emotions_vs_offensive_heatmap.png",
                "exp2b_emotions_lift.png",
                "exp3a_aspect_mentions_by_rating.png",
                "exp3b_aspect_net_sentiment_heatmap.png",
                "exp3c_aspect_polarity_band_low.png",
                "exp3d_aspect_polarity_band_medium.png",
                "exp3e_aspect_polarity_band_high.png",
                "exp4a_aspects_vs_offensive_bars.png",
                "exp4b_aspect_polarity_vs_offensive_heatmap.png",
                "exp5a_aspects_vs_emotions_heatmap.png",
                "exp5b_aspect_emotion_groups.png",
                "exp6a_positive_contexts_incidence.png",
                "exp6b_positive_emotions_in_offensive.png",
                "exp7a_multidimensional_heatmap.png",
                "exp7b_agreement_emotion_profile.png",
                "exp7c_emotion_radar_clean.png",
                "exp7d_emotion_radar_offensive.png",
            ]
            for fname in expected_figures:
                fpath = reports_dir / "figures" / fname
                self.assertTrue(fpath.exists(), f"Figura mancante: {fname}")
                self.assertGreater(fpath.stat().st_size, 1000)

            expected_tables = [
                "exp1_rating_vs_abuse.csv",
                "exp2_emotions_vs_abuse_sentences.csv",
                "exp2_emotion_groups_vs_abuse.csv",
                "exp3_aspect_sentiment_by_rating.csv",
                "exp4_aspects_vs_abuse.csv",
                "exp4_aspect_polarity_vs_abuse.csv",
                "exp5_aspects_vs_emotions.csv",
                "exp6_abuse_positive_contexts.csv",
                "exp6_positive_abuse_examples.csv",
                "exp7_multidimensional_profile.csv",
                "exp7_agreement_segments.csv",
            ]
            for tname in expected_tables:
                tpath = reports_dir / "tables" / tname
                self.assertTrue(tpath.exists(), f"Tabella mancante: {tname}")

            # Verifica che l'Esperimento 6 individui la frase abusiva in contesto positivo puro (0_0)
            ex6_df = pd.read_csv(reports_dir / "tables" / "exp6_positive_abuse_examples.csv")
            self.assertEqual(len(ex6_df), 1)
            self.assertEqual(ex6_df.loc[0, "sentence_id"], "0_0")

            # Verifica JSON valido
            parsed = json.loads((reports_dir / "experiments_summary.json").read_text(encoding="utf-8"))
            self.assertEqual(parsed["dataset"]["reviews"], 3)
            self.assertEqual(parsed["dataset"]["sentences"], 4)

    def test_can_run_single_experiment_subset(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            proc_dir = tmp_path / "processed"
            reports_dir = tmp_path / "reports"
            _create_mock_processed_dir(proc_dir)
            _, _, _, saved = run_integration(processed_dir=proc_dir)

            results = run_all_experiments(
                master_reviews_path=saved["master_reviews"],
                master_sentences_path=saved["master_sentences"],
                reports_dir=reports_dir,
                experiments=(1, 6),
                include_paper_baseline=False,
            )
            self.assertEqual(
                sorted(results["experiments"].keys()),
                ["exp1_rating_vs_abuse", "exp6_abuse_in_positive_contexts"],
            )


if __name__ == "__main__":
    unittest.main()
