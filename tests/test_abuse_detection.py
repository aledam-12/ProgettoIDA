"""Unit test offline per il Task 2 (replica fedele del paper in src.abuse_detection)."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import pandas as pd
from transformers import (
    DistilBertConfig,
    DistilBertForSequenceClassification,
    DistilBertTokenizerFast,
)

from src.abuse_detection import (
    AbuseDataset,
    PaperTrainConfig,
    load_paper_hsol_split,
    load_trained_abuse_model,
    predict_abuse_on_parquet,
    predict_texts,
    preprocess_text,
    summarize_abuse_predictions,
    train_paper_abuse_model,
)
from src.config import ABUSE_LABEL2ID, ABUSE_LABELS


def _build_tiny_model_and_tokenizer(tmp_dir: Path):
    """Costruisce un tokenizer WordPiece minimo e un tiny DistilBERT offline."""
    vocab_tokens = [
        "[PAD]",
        "[UNK]",
        "[CLS]",
        "[SEP]",
        "[MASK]",
        "hate",
        "terrible",
        "stupid",
        "trash",
        "offensive",
        "bad",
        "great",
        "movie",
        "acting",
        "storyline",
        "good",
        "love",
        "film",
        "this",
        "is",
        "a",
        "the",
        "very",
        "not",
        "boring",
        "amazing",
    ]
    vocab_path = tmp_dir / "vocab.txt"
    vocab_path.write_text("\n".join(vocab_tokens) + "\n", encoding="utf-8")

    tokenizer = DistilBertTokenizerFast(vocab_file=str(vocab_path), do_lower_case=True)
    config = DistilBertConfig(
        vocab_size=len(vocab_tokens),
        max_position_embeddings=64,
        dim=32,
        hidden_dim=64,
        n_layers=1,
        n_heads=2,
        num_labels=3,
        id2label=ABUSE_LABELS,
        label2id=ABUSE_LABEL2ID,
    )
    model = DistilBertForSequenceClassification(config)
    return tokenizer, model


def _make_synthetic_hsol_lists(n_per_class: int = 10) -> tuple[list[str], list[int]]:
    texts, labels = [], []
    for i in range(n_per_class):
        texts.append(f"hate terrible bad movie {i}")
        labels.append(0)
        texts.append(f"stupid trash offensive film {i}")
        labels.append(1)
        texts.append(f"great amazing acting love storyline {i}")
        labels.append(2)
    return texts, labels


class TestPaperPreprocessingAndSplit(unittest.TestCase):
    def test_preprocess_text_matches_paper_exactly(self) -> None:
        raw = "  RT @User123: This MOVIE!!! is   #100% trash...   "
        self.assertEqual(preprocess_text(raw), "rt user123 this movie is 100 trash")

    def test_load_paper_hsol_split_80_20_stratified(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            csv_path = Path(tmp) / "labeled_data.csv"
            texts, labels = _make_synthetic_hsol_lists(10)
            pd.DataFrame({"tweet": texts, "class": labels}).to_csv(csv_path, index=False)

            tr_x, va_x, tr_y, va_y = load_paper_hsol_split(csv_path)
            self.assertEqual(len(tr_x), 24)
            self.assertEqual(len(va_x), 6)
            self.assertEqual(sorted(va_y), [0, 0, 1, 1, 2, 2])

    def test_abuse_dataset_pads_to_exact_max_length(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tok, _ = _build_tiny_model_and_tokenizer(Path(tmp))
            ds = AbuseDataset(["great movie"], [2], tok, max_length=16)
            item = ds[0]
            self.assertEqual(tuple(item["input_ids"].shape), (16,))
            self.assertEqual(tuple(item["attention_mask"].shape), (16,))
            self.assertEqual(int(item["labels"]), 2)


class TestPaperTrainingAndInferenceEndToEnd(unittest.TestCase):
    def test_train_save_reload_and_chunked_parquet_inference(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            model_dir = tmp_path / "trained_model"
            processed_dir = tmp_path / "processed"
            processed_dir.mkdir()

            tokenizer, model = _build_tiny_model_and_tokenizer(tmp_path)
            texts, labels = _make_synthetic_hsol_lists(10)
            csv_path = tmp_path / "labeled_data.csv"
            pd.DataFrame({"tweet": texts, "class": labels}).to_csv(csv_path, index=False)
            tr_x, va_x, tr_y, va_y = load_paper_hsol_split(csv_path)

            cfg = PaperTrainConfig(
                model_name_or_path="tiny-offline",
                output_dir=str(model_dir),
                max_length=32,
                num_train_epochs=1,
                per_device_train_batch_size=2,
                per_device_eval_batch_size=2,
                gradient_accumulation_steps=4,
                warmup_steps=2,
                learning_rate=3e-5,
                weight_decay=0.005,
                fp16=True,
            )
            metrics = train_paper_abuse_model(
                tr_x,
                va_x,
                tr_y,
                va_y,
                config=cfg,
                tokenizer=tokenizer,
                model=model,
                show_progress=False,
            )
            self.assertIn("eval_20pct", metrics)
            self.assertEqual(len(metrics["eval_20pct"]["confusion_matrix"]), 3)
            self.assertTrue((model_dir / "eval_metrics.json").exists())
            self.assertTrue((model_dir / "training_config.json").exists())

            # Ricarica da disco e verifica predict_texts
            ltok, lmodel, device = load_trained_abuse_model(model_dir)
            preds = predict_texts(
                ["Great movie!", "Stupid trash film!!!"],
                tokenizer=ltok,
                model=lmodel,
                device=device,
                batch_size=2,
                max_length=32,
            )
            self.assertEqual(len(preds), 2)
            for s in (
                preds["prob_hate_speech"]
                + preds["prob_offensive_language"]
                + preds["prob_neither"]
            ):
                self.assertAlmostEqual(float(s), 1.0, places=3)

            # Inferenza Parquet (recensioni + frasi) e verifica checkpoint resume
            rev_in = processed_dir / "imdb_reviews_clean.parquet"
            sent_in = processed_dir / "imdb_sentences.parquet"
            pd.DataFrame(
                [
                    {"review_id": 0, "movie_id": "tt1", "rating": 9, "rating_band": "high", "review_text": "Great amazing movie!"},
                    {"review_id": 1, "movie_id": "tt2", "rating": 2, "rating_band": "low", "review_text": "Stupid trash film."},
                    {"review_id": 2, "movie_id": "tt3", "rating": 5, "rating_band": "medium", "review_text": "Boring storyline."},
                ]
            ).to_parquet(rev_in, index=False)
            pd.DataFrame(
                [
                    {"sentence_id": "0_0", "review_id": 0, "movie_id": "tt1", "rating": 9, "rating_band": "high", "sentence_idx": 0, "sentence_text": "Great amazing movie!"},
                    {"sentence_id": "1_0", "review_id": 1, "movie_id": "tt2", "rating": 2, "rating_band": "low", "sentence_idx": 0, "sentence_text": "Stupid trash film."},
                    {"sentence_id": "1_1", "review_id": 1, "movie_id": "tt2", "rating": 2, "rating_band": "low", "sentence_idx": 1, "sentence_text": "Terrible acting."},
                ]
            ).to_parquet(sent_in, index=False)

            ckpt_rev = processed_dir / "ckpt_rev"
            rev_out = processed_dir / "abuse_reviews.parquet"
            rev_preds = predict_abuse_on_parquet(
                input_parquet=rev_in,
                output_parquet=rev_out,
                text_column="review_text",
                id_columns=["review_id", "movie_id", "rating", "rating_band"],
                checkpoint_dir=ckpt_rev,
                chunk_size=2,
                batch_size=2,
                max_length=32,
                tokenizer=ltok,
                model=lmodel,
                device=device,
                show_progress=False,
            )
            self.assertEqual(len(rev_preds), 3)
            self.assertTrue((ckpt_rev / "chunk_0000.parquet").exists())
            self.assertTrue((ckpt_rev / "chunk_0001.parquet").exists())

            rev_preds_resumed = predict_abuse_on_parquet(
                input_parquet=rev_in,
                output_parquet=rev_out,
                text_column="review_text",
                id_columns=["review_id", "movie_id", "rating", "rating_band"],
                checkpoint_dir=ckpt_rev,
                chunk_size=2,
                batch_size=2,
                max_length=32,
                resume=True,
                tokenizer=ltok,
                model=lmodel,
                device=device,
                show_progress=False,
            )
            pd.testing.assert_frame_equal(rev_preds, rev_preds_resumed)

            sent_preds = predict_abuse_on_parquet(
                input_parquet=sent_in,
                output_parquet=processed_dir / "abuse_sentences.parquet",
                text_column="sentence_text",
                id_columns=["sentence_id", "review_id", "movie_id", "rating", "rating_band", "sentence_idx"],
                checkpoint_dir=processed_dir / "ckpt_sent",
                chunk_size=2,
                batch_size=2,
                max_length=32,
                tokenizer=ltok,
                model=lmodel,
                device=device,
                show_progress=False,
            )
            summary = summarize_abuse_predictions(rev_preds, sent_preds)
            self.assertEqual(summary["reviews"]["total"], 3)
            self.assertEqual(summary["sentences"]["total"], 3)
            json.dumps(summary)


if __name__ == "__main__":
    unittest.main()
