"""Unit test offline per il Task 5 (src.integrate)."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import pandas as pd

from src.integrate import (
    build_master_reviews,
    build_master_sentences,
    run_integration,
    verify_master_tables,
)


def _create_mock_processed_dir(base: Path, absa_suffix: str = "", subset_reviews: list[int] | None = None) -> None:
    """Crea un set coerente di 8 Parquet sintetici identici agli schemi dei Task 1–4."""
    base.mkdir(parents=True, exist_ok=True)

    imdb_reviews = pd.DataFrame(
        [
            {"review_id": 0, "movie_id": "tt001", "rating": 9, "rating_band": "high", "review_text": "Damn amazing acting! Terrible music.", "char_count": 36, "word_count": 5, "sentence_count": 2},
            {"review_id": 1, "movie_id": "tt002", "rating": 2, "rating_band": "low", "review_text": "Stupid trash storyline.", "char_count": 23, "word_count": 3, "sentence_count": 1},
            {"review_id": 2, "movie_id": "tt003", "rating": 6, "rating_band": "medium", "review_text": "Solid cinematography.", "char_count": 21, "word_count": 2, "sentence_count": 1},
        ]
    )
    abuse_reviews = pd.DataFrame(
        [
            {"review_id": 0, "movie_id": "tt001", "rating": 9, "rating_band": "high", "abuse_label_id": 2, "abuse_label": "Neither", "prob_hate_speech": 0.01, "prob_offensive_language": 0.09, "prob_neither": 0.90, "abuse_confidence": 0.90},
            {"review_id": 1, "movie_id": "tt002", "rating": 2, "rating_band": "low", "abuse_label_id": 1, "abuse_label": "Offensive Language", "prob_hate_speech": 0.05, "prob_offensive_language": 0.90, "prob_neither": 0.05, "abuse_confidence": 0.90},
            {"review_id": 2, "movie_id": "tt003", "rating": 6, "rating_band": "medium", "abuse_label_id": 2, "abuse_label": "Neither", "prob_hate_speech": 0.01, "prob_offensive_language": 0.02, "prob_neither": 0.97, "abuse_confidence": 0.97},
        ]
    )
    emotions_reviews = pd.DataFrame(
        [
            {"review_id": 0, "movie_id": "tt001", "rating": 9, "rating_band": "high", "top1_emotion": "admiration", "top1_prob": 0.85, "top2_emotion": "joy", "top2_prob": 0.40, "top3_emotion": "neutral", "top3_prob": 0.10, "top3_formatted": "Admiration(0.8500), Joy(0.4000), Neutral(0.1000)", "active_emotions": "admiration|joy", "num_active_emotions": 2, "sentiment_group": "positive", "has_positive_emotion": True, "has_negative_emotion": False},
            {"review_id": 1, "movie_id": "tt002", "rating": 2, "rating_band": "low", "top1_emotion": "annoyance", "top1_prob": 0.70, "top2_emotion": "disgust", "top2_prob": 0.50, "top3_emotion": "anger", "top3_prob": 0.35, "top3_formatted": "Annoyance(0.7000), Disgust(0.5000), Anger(0.3500)", "active_emotions": "annoyance|disgust|anger", "num_active_emotions": 3, "sentiment_group": "negative", "has_positive_emotion": False, "has_negative_emotion": True},
            {"review_id": 2, "movie_id": "tt003", "rating": 6, "rating_band": "medium", "top1_emotion": "neutral", "top1_prob": 0.60, "top2_emotion": "approval", "top2_prob": 0.25, "top3_emotion": "admiration", "top3_prob": 0.15, "top3_formatted": "Neutral(0.6000), Approval(0.2500), Admiration(0.1500)", "active_emotions": "neutral", "num_active_emotions": 1, "sentiment_group": "neutral", "has_positive_emotion": False, "has_negative_emotion": False},
        ]
    )
    absa_reviews = pd.DataFrame(
        [
            {"review_id": 0, "movie_id": "tt001", "rating": 9, "rating_band": "high", "total_sentences": 2, "sentences_with_aspects": 2, "mentions_storyline": 0, "max_score_storyline": 0.1, "pos_storyline": 0, "neg_storyline": 0, "neu_storyline": 0, "review_polarity_storyline": None, "mentions_acting": 1, "max_score_acting": 0.95, "pos_acting": 1, "neg_acting": 0, "neu_acting": 0, "review_polarity_acting": "positive", "mentions_cinematography": 0, "max_score_cinematography": 0.1, "pos_cinematography": 0, "neg_cinematography": 0, "neu_cinematography": 0, "review_polarity_cinematography": None, "mentions_soundtrack": 1, "max_score_soundtrack": 0.90, "pos_soundtrack": 0, "neg_soundtrack": 1, "neu_soundtrack": 0, "review_polarity_soundtrack": "negative", "mentions_rewatchability": 0, "max_score_rewatchability": 0.2, "pos_rewatchability": 0, "neg_rewatchability": 0, "neu_rewatchability": 0, "review_polarity_rewatchability": None, "detected_aspects_review": "Acting|Soundtrack", "num_aspects_review": 2, "has_mixed_aspect_polarity": True},
            {"review_id": 1, "movie_id": "tt002", "rating": 2, "rating_band": "low", "total_sentences": 1, "sentences_with_aspects": 1, "mentions_storyline": 1, "max_score_storyline": 0.92, "pos_storyline": 0, "neg_storyline": 1, "neu_storyline": 0, "review_polarity_storyline": "negative", "mentions_acting": 0, "max_score_acting": 0.1, "pos_acting": 0, "neg_acting": 0, "neu_acting": 0, "review_polarity_acting": None, "mentions_cinematography": 0, "max_score_cinematography": 0.1, "pos_cinematography": 0, "neg_cinematography": 0, "neu_cinematography": 0, "review_polarity_cinematography": None, "mentions_soundtrack": 0, "max_score_soundtrack": 0.1, "pos_soundtrack": 0, "neg_soundtrack": 0, "neu_soundtrack": 0, "review_polarity_soundtrack": None, "mentions_rewatchability": 0, "max_score_rewatchability": 0.1, "pos_rewatchability": 0, "neg_rewatchability": 0, "neu_rewatchability": 0, "review_polarity_rewatchability": None, "detected_aspects_review": "Storyline", "num_aspects_review": 1, "has_mixed_aspect_polarity": False},
            {"review_id": 2, "movie_id": "tt003", "rating": 6, "rating_band": "medium", "total_sentences": 1, "sentences_with_aspects": 1, "mentions_storyline": 0, "max_score_storyline": 0.1, "pos_storyline": 0, "neg_storyline": 0, "neu_storyline": 0, "review_polarity_storyline": None, "mentions_acting": 0, "max_score_acting": 0.1, "pos_acting": 0, "neg_acting": 0, "neu_acting": 0, "review_polarity_acting": None, "mentions_cinematography": 1, "max_score_cinematography": 0.88, "pos_cinematography": 1, "neg_cinematography": 0, "neu_cinematography": 0, "review_polarity_cinematography": "positive", "mentions_soundtrack": 0, "max_score_soundtrack": 0.1, "pos_soundtrack": 0, "neg_soundtrack": 0, "neu_soundtrack": 0, "review_polarity_soundtrack": None, "mentions_rewatchability": 0, "max_score_rewatchability": 0.1, "pos_rewatchability": 0, "neg_rewatchability": 0, "neu_rewatchability": 0, "review_polarity_rewatchability": None, "detected_aspects_review": "Cinematography", "num_aspects_review": 1, "has_mixed_aspect_polarity": False},
        ]
    )

    imdb_sentences = pd.DataFrame(
        [
            {"sentence_id": "0_0", "review_id": 0, "movie_id": "tt001", "rating": 9, "rating_band": "high", "sentence_idx": 0, "sentence_text": "Damn amazing acting!", "word_count": 3},
            {"sentence_id": "0_1", "review_id": 0, "movie_id": "tt001", "rating": 9, "rating_band": "high", "sentence_idx": 1, "sentence_text": "Terrible music.", "word_count": 2},
            {"sentence_id": "1_0", "review_id": 1, "movie_id": "tt002", "rating": 2, "rating_band": "low", "sentence_idx": 0, "sentence_text": "Stupid trash storyline.", "word_count": 3},
            {"sentence_id": "2_0", "review_id": 2, "movie_id": "tt003", "rating": 6, "rating_band": "medium", "sentence_idx": 0, "sentence_text": "Solid cinematography.", "word_count": 2},
        ]
    )
    abuse_sentences = pd.DataFrame(
        [
            {"sentence_id": "0_0", "review_id": 0, "movie_id": "tt001", "rating": 9, "rating_band": "high", "sentence_idx": 0, "abuse_label_id": 1, "abuse_label": "Offensive Language", "prob_hate_speech": 0.02, "prob_offensive_language": 0.85, "prob_neither": 0.13, "abuse_confidence": 0.85},
            {"sentence_id": "0_1", "review_id": 0, "movie_id": "tt001", "rating": 9, "rating_band": "high", "sentence_idx": 1, "abuse_label_id": 2, "abuse_label": "Neither", "prob_hate_speech": 0.01, "prob_offensive_language": 0.05, "prob_neither": 0.94, "abuse_confidence": 0.94},
            {"sentence_id": "1_0", "review_id": 1, "movie_id": "tt002", "rating": 2, "rating_band": "low", "sentence_idx": 0, "abuse_label_id": 0, "abuse_label": "Hate Speech", "prob_hate_speech": 0.70, "prob_offensive_language": 0.25, "prob_neither": 0.05, "abuse_confidence": 0.70},
            {"sentence_id": "2_0", "review_id": 2, "movie_id": "tt003", "rating": 6, "rating_band": "medium", "sentence_idx": 0, "abuse_label_id": 2, "abuse_label": "Neither", "prob_hate_speech": 0.01, "prob_offensive_language": 0.02, "prob_neither": 0.97, "abuse_confidence": 0.97},
        ]
    )
    emotions_sentences = pd.DataFrame(
        [
            {"sentence_id": "0_0", "review_id": 0, "movie_id": "tt001", "rating": 9, "rating_band": "high", "sentence_idx": 0, "top1_emotion": "admiration", "top1_prob": 0.90, "top2_emotion": "excitement", "top2_prob": 0.40, "top3_emotion": "neutral", "top3_prob": 0.05, "top3_formatted": "Admiration(0.9000), Excitement(0.4000), Neutral(0.0500)", "active_emotions": "admiration|excitement", "num_active_emotions": 2, "sentiment_group": "positive", "has_positive_emotion": True, "has_negative_emotion": False},
            {"sentence_id": "0_1", "review_id": 0, "movie_id": "tt001", "rating": 9, "rating_band": "high", "sentence_idx": 1, "top1_emotion": "disappointment", "top1_prob": 0.65, "top2_emotion": "annoyance", "top2_prob": 0.35, "top3_emotion": "neutral", "top3_prob": 0.10, "top3_formatted": "Disappointment(0.6500), Annoyance(0.3500), Neutral(0.1000)", "active_emotions": "disappointment|annoyance", "num_active_emotions": 2, "sentiment_group": "negative", "has_positive_emotion": False, "has_negative_emotion": True},
            {"sentence_id": "1_0", "review_id": 1, "movie_id": "tt002", "rating": 2, "rating_band": "low", "sentence_idx": 0, "top1_emotion": "annoyance", "top1_prob": 0.72, "top2_emotion": "disgust", "top2_prob": 0.45, "top3_emotion": "anger", "top3_prob": 0.32, "top3_formatted": "Annoyance(0.7200), Disgust(0.4500), Anger(0.3200)", "active_emotions": "annoyance|disgust|anger", "num_active_emotions": 3, "sentiment_group": "negative", "has_positive_emotion": False, "has_negative_emotion": True},
            {"sentence_id": "2_0", "review_id": 2, "movie_id": "tt003", "rating": 6, "rating_band": "medium", "sentence_idx": 0, "top1_emotion": "neutral", "top1_prob": 0.60, "top2_emotion": "approval", "top2_prob": 0.25, "top3_emotion": "admiration", "top3_prob": 0.15, "top3_formatted": "Neutral(0.6000), Approval(0.2500), Admiration(0.1500)", "active_emotions": "neutral", "num_active_emotions": 1, "sentiment_group": "neutral", "has_positive_emotion": False, "has_negative_emotion": False},
        ]
    )
    absa_sentences = pd.DataFrame(
        [
            {"sentence_id": "0_0", "review_id": 0, "movie_id": "tt001", "rating": 9, "rating_band": "high", "sentence_idx": 0, "score_storyline": 0.1, "score_acting": 0.95, "score_cinematography": 0.1, "score_soundtrack": 0.1, "score_rewatchability": 0.2, "detected_aspects": "Acting", "num_aspects": 1, "target_dict": "{'Acting': 0.95}", "polarity_storyline": None, "polarity_acting": "positive", "polarity_cinematography": None, "polarity_soundtrack": None, "polarity_rewatchability": None, "aspect_polarities_json": "{}", "polarity_backend": "roberta", "has_mixed_polarity_in_sentence": False},
            {"sentence_id": "0_1", "review_id": 0, "movie_id": "tt001", "rating": 9, "rating_band": "high", "sentence_idx": 1, "score_storyline": 0.1, "score_acting": 0.1, "score_cinematography": 0.1, "score_soundtrack": 0.90, "score_rewatchability": 0.1, "detected_aspects": "Soundtrack", "num_aspects": 1, "target_dict": "{'Soundtrack': 0.9}", "polarity_storyline": None, "polarity_acting": None, "polarity_cinematography": None, "polarity_soundtrack": "negative", "polarity_rewatchability": None, "aspect_polarities_json": "{}", "polarity_backend": "roberta", "has_mixed_polarity_in_sentence": False},
            {"sentence_id": "1_0", "review_id": 1, "movie_id": "tt002", "rating": 2, "rating_band": "low", "sentence_idx": 0, "score_storyline": 0.92, "score_acting": 0.1, "score_cinematography": 0.1, "score_soundtrack": 0.1, "score_rewatchability": 0.1, "detected_aspects": "Storyline", "num_aspects": 1, "target_dict": "{'Storyline': 0.92}", "polarity_storyline": "negative", "polarity_acting": None, "polarity_cinematography": None, "polarity_soundtrack": None, "polarity_rewatchability": None, "aspect_polarities_json": "{}", "polarity_backend": "roberta", "has_mixed_polarity_in_sentence": False},
            {"sentence_id": "2_0", "review_id": 2, "movie_id": "tt003", "rating": 6, "rating_band": "medium", "sentence_idx": 0, "score_storyline": 0.1, "score_acting": 0.1, "score_cinematography": 0.88, "score_soundtrack": 0.1, "score_rewatchability": 0.1, "detected_aspects": "Cinematography", "num_aspects": 1, "target_dict": "{'Cinematography': 0.88}", "polarity_storyline": None, "polarity_acting": None, "polarity_cinematography": "positive", "polarity_soundtrack": None, "polarity_rewatchability": None, "aspect_polarities_json": "{}", "polarity_backend": "roberta", "has_mixed_polarity_in_sentence": False},
        ]
    )

    if subset_reviews is not None:
        absa_reviews = absa_reviews[absa_reviews["review_id"].isin(subset_reviews)].reset_index(drop=True)
        absa_sentences = absa_sentences[absa_sentences["review_id"].isin(subset_reviews)].reset_index(drop=True)

    imdb_reviews.to_parquet(base / "imdb_reviews_clean.parquet", index=False)
    abuse_reviews.to_parquet(base / "abuse_reviews.parquet", index=False)
    emotions_reviews.to_parquet(base / "emotions_reviews.parquet", index=False)
    absa_reviews.to_parquet(base / f"absa_reviews_agg{absa_suffix}.parquet", index=False)

    imdb_sentences.to_parquet(base / "imdb_sentences.parquet", index=False)
    abuse_sentences.to_parquet(base / "abuse_sentences.parquet", index=False)
    emotions_sentences.to_parquet(base / "emotions_sentences.parquet", index=False)
    absa_sentences.to_parquet(base / f"absa_sentences{absa_suffix}.parquet", index=False)


class TestDataIntegration(unittest.TestCase):
    def test_full_integration_derived_features_and_verification(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            proc = Path(tmp)
            _create_mock_processed_dir(proc)

            rev_df, sent_df, summary, saved = run_integration(processed_dir=proc)

            self.assertEqual(len(rev_df), 3)
            self.assertEqual(len(sent_df), 4)
            self.assertTrue(summary["integrity_checks"]["all_checks_passed"])
            self.assertTrue(saved["master_reviews"].exists())
            self.assertTrue(saved["master_sentences"].exists())
            self.assertTrue(saved["master_summary"].exists())

            # Frase 0_0: offensiva + emozione positiva + aspetto positivo + rating alto
            s0 = sent_df[sent_df["sentence_id"] == "0_0"].iloc[0]
            self.assertTrue(bool(s0["is_abusive"]))
            self.assertTrue(bool(s0["is_abusive_with_positive_emotion"]))
            self.assertTrue(bool(s0["is_abusive_with_positive_aspect"]))
            self.assertTrue(bool(s0["is_abusive_in_high_rating"]))
            self.assertTrue(bool(s0["is_abusive_positive_context"]))

            # Recensione 0: non abusiva a livello recensione, ma ha 1 frase abusiva -> only_sentence_abusive
            r0 = rev_df[rev_df["review_id"] == 0].iloc[0]
            self.assertEqual(r0["abuse_level_agreement"], "only_sentence_abusive")
            self.assertEqual(int(r0["abusive_sentences_count"]), 1)
            self.assertAlmostEqual(float(r0["abusive_sentences_ratio"]), 0.5)
            self.assertTrue(bool(r0["has_mixed_aspect_polarity"]))

            # Recensione 1: abusiva a entrambi i livelli
            r1 = rev_df[rev_df["review_id"] == 1].iloc[0]
            self.assertEqual(r1["abuse_level_agreement"], "both_abusive")

            # Recensione 2: neutra a entrambi i livelli -> dominant_sentence_emotion='neutral'
            r2 = rev_df[rev_df["review_id"] == 2].iloc[0]
            self.assertEqual(r2["abuse_level_agreement"], "neither_abusive")
            self.assertEqual(r2["dominant_sentence_emotion"], "neutral")

            # Verifica serializzabilità JSON
            json.dumps(summary)

    def test_detects_key_mismatch_and_metadata_inconsistency(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            proc = Path(tmp)
            _create_mock_processed_dir(proc)

            s_imdb = pd.read_parquet(proc / "imdb_sentences.parquet")
            s_abuse = pd.read_parquet(proc / "abuse_sentences.parquet")
            s_emo = pd.read_parquet(proc / "emotions_sentences.parquet")
            s_absa = pd.read_parquet(proc / "absa_sentences.parquet")

            # 1. Rimuove una riga -> errore di disallineamento chiavi
            with self.assertRaises(ValueError):
                build_master_sentences(s_imdb, s_abuse.iloc[:-1], s_emo, s_absa, allow_subset=False)

            # 2. Altera un rating -> errore di incoerenza metadati
            s_abuse_bad = s_abuse.copy()
            s_abuse_bad.loc[0, "rating"] = 1
            with self.assertRaises(ValueError):
                build_master_sentences(s_imdb, s_abuse_bad, s_emo, s_absa, allow_subset=False)

            # 3. Duplica una chiave -> errore di unicità
            s_abuse_dup = pd.concat([s_abuse, s_abuse.iloc[[0]]], ignore_index=True)
            with self.assertRaises(ValueError):
                build_master_sentences(s_imdb, s_abuse_dup, s_emo, s_absa, allow_subset=False)

    def test_subset_integration_with_stratified_absa(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            proc = Path(tmp)
            _create_mock_processed_dir(proc, absa_suffix="_strat2", subset_reviews=[0, 1])

            rev_df, sent_df, summary, saved = run_integration(
                processed_dir=proc,
                absa_suffix="_strat2",
                allow_subset=True,
            )
            self.assertEqual(len(rev_df), 2)
            self.assertEqual(len(sent_df), 3)
            self.assertTrue(summary["integrity_checks"]["all_checks_passed"])
            self.assertEqual(saved["master_reviews"].name, "master_reviews_strat2.parquet")

    def test_verify_master_tables_detects_sentence_count_mismatch(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            proc = Path(tmp)
            _create_mock_processed_dir(proc)
            rev_df, sent_df, _, _ = run_integration(processed_dir=proc)

            rev_bad = rev_df.copy()
            rev_bad.loc[0, "sentence_count"] = 99
            with self.assertRaises(ValueError):
                verify_master_tables(rev_bad, sent_df)


if __name__ == "__main__":
    unittest.main()
