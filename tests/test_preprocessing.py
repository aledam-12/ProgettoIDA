"""Unit test per il modulo Task 1 (src.preprocessing)."""

import json
import tempfile
import unittest
from pathlib import Path

import pandas as pd

from src.preprocessing import (
    clean_review_text,
    fix_missing_sentence_spaces,
    preprocess_imdb_dataframe,
    run_preprocessing,
    split_into_sentences,
)


class TestTextCleaning(unittest.TestCase):
    def test_removes_html_urls_and_control_chars(self) -> None:
        raw = "Great <b>movie</b> &amp; cast!\u200b Check https://example.com/review\x00 now."
        cleaned = clean_review_text(raw)
        self.assertEqual(cleaned, "Great movie & cast! Check now.")

    def test_fixes_missing_space_after_punctuation(self) -> None:
        raw = "Worst movie.And he won this time too!So bad.I hated it."
        fixed = fix_missing_sentence_spaces(raw)
        self.assertEqual(fixed, "Worst movie. And he won this time too! So bad. I hated it.")

    def test_preserves_abbreviations_and_initials(self) -> None:
        raw = "Mr.Jackson directed J.K.Rowling's book well.It worked."
        fixed = fix_missing_sentence_spaces(raw)
        self.assertIn("Mr.Jackson", fixed)
        self.assertIn("J.K.Rowling", fixed)
        self.assertIn("well. It worked.", fixed)


class TestSentenceSplitting(unittest.TestCase):
    def test_splits_standard_and_imdb_merged_sentences(self) -> None:
        text = clean_review_text(
            "The storyline was weak.However, the acting was brilliant! Would I rewatch it? Definitely yes."
        )
        sents = split_into_sentences(text, use_nltk=False, min_words=2)
        self.assertEqual(
            sents,
            [
                "The storyline was weak.",
                "However, the acting was brilliant!",
                "Would I rewatch it?",
                "Definitely yes.",
            ],
        )

    def test_splits_long_run_on_sentences(self) -> None:
        long_text = " ".join(["word"] * 50)
        sents = split_into_sentences(long_text, use_nltk=False, min_words=2, max_words=20)
        self.assertEqual(len(sents), 3)
        self.assertTrue(all(len(s.split()) <= 20 for s in sents))


class TestPipelineEndToEnd(unittest.TestCase):
    def test_filters_missing_no_rating_duplicates_and_outputs_files(self) -> None:
        sample = pd.DataFrame(
            [
                {"MovieID": "tt0001", "Rating": "9", "Review": "Amazing acting.Great soundtrack!"},
                {"MovieID": "tt0001", "Rating": "9", "Review": "amazing acting.Great soundtrack!"},
                {"MovieID": "tt0002", "Rating": "No Rating", "Review": "No score assigned here."},
                {"MovieID": "tt0003", "Rating": "2", "Review": "Terrible plot and boring pacing."},
                {"MovieID": "tt0004", "Rating": "5", "Review": None},
                {"MovieID": "tt0005", "Rating": "1", "Review": "bad"},
            ]
        )

        reviews_df, sentences_df, stats = preprocess_imdb_dataframe(
            sample, min_review_chars=5, min_sentence_words=2
        )

        self.assertEqual(stats.raw_rows, 6)
        self.assertEqual(stats.dropped_missing, 1)
        self.assertEqual(stats.dropped_invalid_rating, 1)
        self.assertEqual(stats.dropped_empty_or_short, 1)
        self.assertEqual(stats.dropped_duplicates, 1)
        self.assertEqual(stats.clean_reviews, 2)
        self.assertEqual(stats.unique_movies, 2)
        self.assertEqual(list(reviews_df["rating_band"]), ["high", "low"])
        self.assertEqual(len(sentences_df), 3)

    def test_run_preprocessing_from_disk(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            raw_dir = tmp_path / "raw"
            out_dir = tmp_path / "processed"
            raw_dir.mkdir()

            df = pd.DataFrame(
                [
                    {"MovieID": "tt100", "Rating": "8", "Review": "Solid cinematography.Good music."},
                    {"MovieID": "tt101", "Rating": "3", "Review": "Weak script and dull acting."},
                ]
            )
            df.to_csv(raw_dir / "imdb_reviews_by_rating1.csv", index=False)

            reviews_df, sentences_df, stats, saved = run_preprocessing(
                input_dir=raw_dir,
                output_dir=out_dir,
                output_format="parquet",
            )

            self.assertEqual(len(reviews_df), 2)
            self.assertEqual(len(sentences_df), 3)
            self.assertTrue(saved["reviews"].exists())
            self.assertTrue(saved["sentences"].exists())
            self.assertTrue(saved["summary"].exists())

            summary = json.loads(saved["summary"].read_text(encoding="utf-8"))
            self.assertEqual(summary["clean_reviews"], 2)
            self.assertEqual(summary["total_sentences"], 3)


if __name__ == "__main__":
    unittest.main()
