"""Unit test offline per il Task 3 (src.emotion_analysis)."""

from __future__ import annotations

import json
import tempfile
import unittest
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
from transformers import (
    DistilBertConfig,
    DistilBertForSequenceClassification,
    DistilBertTokenizerFast,
)

from src.config import (
    GO_EMOTIONS_AMBIGUOUS,
    GO_EMOTIONS_LABELS,
    GO_EMOTIONS_NEGATIVE,
    GO_EMOTIONS_POSITIVE,
    emotion_to_group,
)
from src.emotion_analysis import (
    compute_multilabel_metrics,
    compute_paper_single_label_metrics,
    extract_model_archives,
    find_best_threshold,
    format_emotion_predictions,
    load_paper_emotion_model,
    predict_emotion_texts,
    predict_emotions_on_parquet,
    summarize_emotion_predictions,
)


def _build_tiny_emotion_model(save_dir: Path) -> Path:
    """Salva su disco un tiny DistilBERT a 28 classi offline per i test."""
    vocab_tokens = [
        "[PAD]",
        "[UNK]",
        "[CLS]",
        "[SEP]",
        "[MASK]",
        "amazing",
        "love",
        "great",
        "acting",
        "boring",
        "angry",
        "terrible",
        "sad",
        "movie",
        "film",
        "story",
        "good",
        "bad",
        "this",
        "is",
        "the",
    ]
    save_dir.mkdir(parents=True, exist_ok=True)
    vocab_path = save_dir / "vocab.txt"
    vocab_path.write_text("\n".join(vocab_tokens) + "\n", encoding="utf-8")

    tokenizer = DistilBertTokenizerFast(vocab_file=str(vocab_path), do_lower_case=True)
    config = DistilBertConfig(
        vocab_size=len(vocab_tokens),
        max_position_embeddings=64,
        dim=32,
        hidden_dim=64,
        n_layers=1,
        n_heads=2,
        num_labels=28,
        problem_type="multi_label_classification",
    )
    model = DistilBertForSequenceClassification(config)
    model.save_pretrained(str(save_dir))
    tokenizer.save_pretrained(str(save_dir))
    return save_dir


class TestEmotionTaxonomyAndFormatting(unittest.TestCase):
    def test_taxonomy_covers_all_28_emotions_disjointly(self) -> None:
        self.assertEqual(len(GO_EMOTIONS_LABELS), 28)
        all_grouped = (
            set(GO_EMOTIONS_POSITIVE)
            | set(GO_EMOTIONS_NEGATIVE)
            | set(GO_EMOTIONS_AMBIGUOUS)
            | {"neutral"}
        )
        self.assertEqual(all_grouped, set(GO_EMOTIONS_LABELS))
        self.assertTrue(GO_EMOTIONS_POSITIVE.isdisjoint(GO_EMOTIONS_NEGATIVE))
        self.assertEqual(emotion_to_group("admiration"), "positive")
        self.assertEqual(emotion_to_group("anger"), "negative")
        self.assertEqual(emotion_to_group("surprise"), "ambiguous")
        self.assertEqual(emotion_to_group("neutral"), "neutral")

    def test_format_emotion_predictions_top3_and_threshold_fallback(self) -> None:
        probs = np.zeros((2, 28), dtype=np.float32)
        # Riga 0: admiration (0)=0.85, joy (17)=0.45, anger (2)=0.12
        probs[0, 0] = 0.85
        probs[0, 17] = 0.45
        probs[0, 2] = 0.12
        # Riga 1: tutte sotto soglia 0.3 -> fallback a top1 (disappointment=9)
        probs[1, 9] = 0.22
        probs[1, 27] = 0.18

        df = format_emotion_predictions(probs, threshold=0.3)
        self.assertEqual(df.loc[0, "top1_emotion"], "admiration")
        self.assertEqual(df.loc[0, "top2_emotion"], "joy")
        self.assertEqual(df.loc[0, "active_emotions"], "admiration|joy")
        self.assertTrue(bool(df.loc[0, "has_positive_emotion"]))
        self.assertFalse(bool(df.loc[0, "has_negative_emotion"]))
        self.assertEqual(df.loc[0, "sentiment_group"], "positive")

        self.assertEqual(df.loc[1, "top1_emotion"], "disappointment")
        self.assertEqual(df.loc[1, "active_emotions"], "disappointment")
        self.assertTrue(bool(df.loc[1, "has_negative_emotion"]))
        self.assertEqual(df.loc[1, "sentiment_group"], "negative")

    def test_multilabel_and_single_label_metrics(self) -> None:
        y_true = np.zeros((4, 28), dtype=np.int32)
        y_true[0, 0] = 1
        y_true[1, 2] = 1
        y_true[2, 17] = 1
        y_true[3, 27] = 1

        probs = np.full((4, 28), 0.05, dtype=np.float32)
        probs[0, 0] = 0.9
        probs[1, 2] = 0.85
        probs[2, 17] = 0.8
        probs[3, 27] = 0.75

        best_thr, best_f1 = find_best_threshold(y_true, probs)
        self.assertGreaterEqual(best_f1, 0.99)
        ml = compute_multilabel_metrics(y_true, probs, threshold=best_thr)
        self.assertEqual(ml["micro_f1"], 1.0)

        sl = compute_paper_single_label_metrics([0, 2, 17, 27], probs)
        self.assertEqual(sl["accuracy"], 1.0)


class TestArchiveExtractionAndInferenceEndToEnd(unittest.TestCase):
    def test_extract_model_archives_skips_checkpoints_and_normalizes(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            src_model = _build_tiny_emotion_model(tmp_path / "src_model")

            # Simula i 2 archivi split di Zenodo con cartella annidata + checkpoint intermedio
            zip1 = tmp_path / "part1.zip"
            zip2 = tmp_path / "part2.zip"
            all_files = sorted(src_model.iterdir())
            mid = len(all_files) // 2

            with zipfile.ZipFile(zip1, "w") as zf:
                for f in all_files[:mid]:
                    zf.write(f, arcname=f"go_emotions_trained_model/{f.name}")
                zf.writestr("go_emotions_trained_model/checkpoint-1000/dummy.bin", "skip-me")

            with zipfile.ZipFile(zip2, "w") as zf:
                for f in all_files[mid:]:
                    zf.write(f, arcname=f"go_emotions_trained_model/{f.name}")

            target_dir = tmp_path / "installed_model"
            extract_model_archives([zip1, zip2], target_dir=target_dir, keep_checkpoints=False)

            self.assertTrue((target_dir / "config.json").exists())
            self.assertFalse((target_dir / "checkpoint-1000").exists())

            tok, mdl, dev = load_paper_emotion_model(target_dir)
            self.assertEqual(mdl.config.num_labels, 28)

            preds = predict_emotion_texts(["amazing great movie", "boring sad film"], tok, mdl, dev, max_length=32)
            self.assertEqual(len(preds), 2)
            self.assertIn("top3_formatted", preds.columns)

    def test_parquet_inference_chunking_resume_and_summary(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            model_dir = _build_tiny_emotion_model(tmp_path / "emo_model")
            tok, mdl, dev = load_paper_emotion_model(model_dir)

            rev_in = tmp_path / "imdb_reviews_clean.parquet"
            sent_in = tmp_path / "imdb_sentences.parquet"
            pd.DataFrame(
                [
                    {"review_id": 0, "movie_id": "tt1", "rating": 9, "rating_band": "high", "review_text": "amazing great movie"},
                    {"review_id": 1, "movie_id": "tt2", "rating": 2, "rating_band": "low", "review_text": "boring terrible film"},
                    {"review_id": 2, "movie_id": "tt3", "rating": 5, "rating_band": "medium", "review_text": "this movie is good"},
                ]
            ).to_parquet(rev_in, index=False)
            pd.DataFrame(
                [
                    {"sentence_id": "0_0", "review_id": 0, "movie_id": "tt1", "rating": 9, "rating_band": "high", "sentence_idx": 0, "sentence_text": "amazing great movie"},
                    {"sentence_id": "1_0", "review_id": 1, "movie_id": "tt2", "rating": 2, "rating_band": "low", "sentence_idx": 0, "sentence_text": "boring terrible film"},
                    {"sentence_id": "1_1", "review_id": 1, "movie_id": "tt2", "rating": 2, "rating_band": "low", "sentence_idx": 1, "sentence_text": "sad story"},
                ]
            ).to_parquet(sent_in, index=False)

            ckpt_rev = tmp_path / "ckpt_rev"
            rev_out = tmp_path / "emotions_reviews.parquet"
            rev_preds = predict_emotions_on_parquet(
                input_parquet=rev_in,
                output_parquet=rev_out,
                text_column="review_text",
                id_columns=["review_id", "movie_id", "rating", "rating_band"],
                checkpoint_dir=ckpt_rev,
                chunk_size=2,
                batch_size=2,
                max_length=32,
                tokenizer=tok,
                model=mdl,
                device=dev,
                show_progress=False,
            )
            self.assertEqual(len(rev_preds), 3)
            self.assertTrue((ckpt_rev / "chunk_0000.parquet").exists())
            self.assertTrue((ckpt_rev / "chunk_0001.parquet").exists())

            rev_resumed = predict_emotions_on_parquet(
                input_parquet=rev_in,
                output_parquet=rev_out,
                text_column="review_text",
                id_columns=["review_id", "movie_id", "rating", "rating_band"],
                checkpoint_dir=ckpt_rev,
                chunk_size=2,
                batch_size=2,
                max_length=32,
                resume=True,
                tokenizer=tok,
                model=mdl,
                device=dev,
                show_progress=False,
            )
            pd.testing.assert_frame_equal(rev_preds, rev_resumed)

            sent_preds = predict_emotions_on_parquet(
                input_parquet=sent_in,
                output_parquet=tmp_path / "emotions_sentences.parquet",
                text_column="sentence_text",
                id_columns=["sentence_id", "review_id", "movie_id", "rating", "rating_band", "sentence_idx"],
                checkpoint_dir=tmp_path / "ckpt_sent",
                chunk_size=2,
                batch_size=2,
                max_length=32,
                tokenizer=tok,
                model=mdl,
                device=dev,
                show_progress=False,
            )

            summary = summarize_emotion_predictions(rev_preds, sent_preds)
            self.assertEqual(summary["reviews"]["total"], 3)
            self.assertEqual(summary["sentences"]["total"], 3)
            json.dumps(summary)


if __name__ == "__main__":
    unittest.main()
