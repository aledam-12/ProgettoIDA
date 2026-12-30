"""Unit test offline per il Task 4 (src.absa)."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import torch
from torch import nn

from src.absa import (
    aggregate_absa_to_reviews,
    run_absa_on_sentences_parquet,
    run_absa_on_texts,
    run_paper_aspects_on_reviews_parquet,
    select_stratified_review_ids,
    summarize_absa_predictions,
)
from src.config import MOVIE_ASPECTS


class _MockTokenizer:
    """Tokenizer leggero deterministico per test offline di NLI e RoBERTa."""

    def __call__(self, texts_a, texts_b=None, **kwargs):
        if isinstance(texts_a, str):
            texts_a = [texts_a]
        if texts_b is not None and isinstance(texts_b, str):
            texts_b = [texts_b]

        # Codifica in tensori compatti basati su parole chiave per simulare logit realistici
        rows = []
        for idx, ta in enumerate(texts_a):
            tb = texts_b[idx] if texts_b is not None else ""
            low_a = ta.lower()
            low_b = tb.lower()
            # Feature binarie semplici lette dal mock model
            f = [
                1 if "storyline" in low_a else 0,
                1 if "acting" in low_a else 0,
                1 if "soundtrack" in low_a else 0,
                1 if "storyline" in low_b else 0,
                1 if "acting" in low_b else 0,
                1 if "soundtrack" in low_b else 0,
                1 if "positive" in low_b else 0,
                1 if "negative" in low_b else 0,
                1 if "neutral" in low_b else 0,
                1 if "brilliant" in low_a or "great" in low_a else 0,
                1 if "terrible" in low_a or "bad" in low_a else 0,
                1 if "this example is" in low_b else 0,
            ]
            rows.append(f)
        return {"input_ids": torch.tensor(rows, dtype=torch.long)}


class _MockBartNLI(nn.Module):
    """Simula BART-large-MNLI (`0: contradiction, 1: neutral, 2: entailment`)."""

    def __init__(self) -> None:
        super().__init__()
        self.config = SimpleNamespace(
            label2id={"contradiction": 0, "neutral": 1, "entailment": 2},
            id2label={0: "contradiction", 1: "neutral", 2: "entailment"},
        )

    def forward(self, input_ids: torch.Tensor):
        logits = []
        for row in input_ids.tolist():
            (
                has_story,
                has_act,
                has_sound,
                hyp_story,
                hyp_act,
                hyp_sound,
                hyp_pos,
                hyp_neg,
                hyp_neu,
                is_pos,
                is_neg,
                is_aspect_prompt,
            ) = row

            if is_aspect_prompt:
                matched = (has_story and hyp_story) or (has_act and hyp_act) or (has_sound and hyp_sound)
                logits.append([-2.0, 0.0, 2.5] if matched else [2.5, 0.0, -2.0])
            else:
                # Prompt di polarità mirata per aspetto: simula frase mista (acting positive, storyline negative)
                if hyp_act and hyp_pos and is_pos:
                    logits.append([-2.0, 0.0, 2.5])
                elif hyp_story and hyp_neg and is_neg:
                    logits.append([-2.0, 0.0, 2.5])
                elif hyp_sound and hyp_pos and is_pos:
                    logits.append([-2.0, 0.0, 2.0])
                elif hyp_neu and not is_pos and not is_neg:
                    logits.append([-1.0, 0.0, 1.5])
                else:
                    logits.append([2.0, 0.0, -1.5])
        return SimpleNamespace(logits=torch.tensor(logits, dtype=torch.float32, device=input_ids.device))


class _MockRobertaSentiment(nn.Module):
    """Simula `twitter-roberta-base-sentiment-latest` (`0: negative, 1: neutral, 2: positive`)."""

    def __init__(self) -> None:
        super().__init__()
        self.config = SimpleNamespace(
            id2label={0: "negative", 1: "neutral", 2: "positive"},
            label2id={"negative": 0, "neutral": 1, "positive": 2},
        )

    def forward(self, input_ids: torch.Tensor):
        logits = []
        for row in input_ids.tolist():
            is_pos, is_neg = row[9], row[10]
            if is_pos and not is_neg:
                logits.append([-2.0, -1.0, 3.0])
            elif is_neg and not is_pos:
                logits.append([3.0, -1.0, -2.0])
            else:
                logits.append([-1.0, 2.5, -1.0])
        return SimpleNamespace(logits=torch.tensor(logits, dtype=torch.float32, device=input_ids.device))


class TestABSAHybridRouting(unittest.TestCase):
    def test_hybrid_routing_and_mixed_polarity_in_single_sentence(self) -> None:
        tok = _MockTokenizer()
        nli = _MockBartNLI()
        rob = _MockRobertaSentiment()
        dev = torch.device("cpu")

        texts = [
            "The film was released in 2019.",  # 0 aspetti -> none
            "Great soundtrack overall!",  # 1 aspetto -> roberta (positive)
            "The acting was brilliant, but the storyline was terrible.",  # 2 aspetti -> bart_nli (misto)
        ]

        df = run_absa_on_texts(
            texts=texts,
            nli_tokenizer=tok,
            nli_model=nli,
            device=dev,
            sentiment_tokenizer=tok,
            sentiment_model=rob,
            polarity_mode="hybrid",
            threshold=0.3,
        )

        # Riga 0: nessun aspetto
        self.assertEqual(df.loc[0, "num_aspects"], 0)
        self.assertEqual(df.loc[0, "polarity_backend"], "none")
        self.assertFalse(bool(df.loc[0, "has_mixed_polarity_in_sentence"]))

        # Riga 1: 1 aspetto -> RoBERTa
        self.assertEqual(df.loc[1, "num_aspects"], 1)
        self.assertEqual(df.loc[1, "detected_aspects"], "Soundtrack")
        self.assertEqual(df.loc[1, "polarity_backend"], "roberta")
        self.assertEqual(df.loc[1, "polarity_soundtrack"], "positive")

        # Riga 2: 2 aspetti -> BART NLI mirato con polarità opposte nella stessa frase!
        self.assertEqual(df.loc[2, "num_aspects"], 2)
        self.assertEqual(df.loc[2, "polarity_backend"], "bart_nli")
        self.assertEqual(df.loc[2, "polarity_acting"], "positive")
        self.assertEqual(df.loc[2, "polarity_storyline"], "negative")
        self.assertTrue(bool(df.loc[2, "has_mixed_polarity_in_sentence"]))


class TestABSAParquetStratifiedAndAggregation(unittest.TestCase):
    def test_stratified_sampling_chunking_resume_and_review_aggregation(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            rev_in = tmp_path / "imdb_reviews_clean.parquet"
            sent_in = tmp_path / "imdb_sentences.parquet"

            # 20 recensioni (10 con rating 2, 10 con rating 9)
            rev_rows = []
            sent_rows = []
            for r_id in range(20):
                rating = 2 if r_id < 10 else 9
                band = "low" if rating == 2 else "high"
                rev_rows.append(
                    {
                        "review_id": r_id,
                        "movie_id": f"tt{r_id:04d}",
                        "rating": rating,
                        "rating_band": band,
                        "review_text": "Brilliant acting. Terrible storyline.",
                    }
                )
                sent_rows.append(
                    {
                        "sentence_id": f"{r_id}_0",
                        "review_id": r_id,
                        "movie_id": f"tt{r_id:04d}",
                        "rating": rating,
                        "rating_band": band,
                        "sentence_idx": 0,
                        "sentence_text": "Brilliant acting.",
                    }
                )
                sent_rows.append(
                    {
                        "sentence_id": f"{r_id}_1",
                        "review_id": r_id,
                        "movie_id": f"tt{r_id:04d}",
                        "rating": rating,
                        "rating_band": band,
                        "sentence_idx": 1,
                        "sentence_text": "Terrible storyline.",
                    }
                )

            pd.DataFrame(rev_rows).to_parquet(rev_in, index=False)
            pd.DataFrame(sent_rows).to_parquet(sent_in, index=False)

            # Campionamento stratificato di 10 recensioni -> 5 rating 2 + 5 rating 9
            ids = select_stratified_review_ids(rev_in, n_reviews=10, random_state=42)
            self.assertEqual(len(ids), 10)
            self.assertEqual(sum(1 for i in ids if i < 10), 5)

            tok = _MockTokenizer()
            nli = _MockBartNLI()
            rob = _MockRobertaSentiment()
            dev = torch.device("cpu")

            out_sent = tmp_path / "absa_sentences.parquet"
            out_rev = tmp_path / "absa_reviews_agg.parquet"
            ckpt = tmp_path / "ckpt_absa"

            # 10 recensioni x 2 frasi = 20 frasi; chunk_size=7 -> 3 chunk
            s_df, r_df = run_absa_on_sentences_parquet(
                sentences_parquet=sent_in,
                reviews_parquet=rev_in,
                output_sentences_parquet=out_sent,
                output_reviews_agg_parquet=out_rev,
                checkpoint_dir=ckpt,
                stratified_reviews=10,
                chunk_size=7,
                nli_tokenizer=tok,
                nli_model=nli,
                sentiment_tokenizer=tok,
                sentiment_model=rob,
                device=dev,
                show_progress=False,
            )
            self.assertEqual(len(s_df), 20)
            self.assertEqual(len(r_df), 10)
            self.assertTrue((ckpt / "chunk_0000.parquet").exists())
            self.assertTrue((ckpt / "chunk_0002.parquet").exists())
            # Ogni recensione ha Acting=positive e Storyline=negative -> mixed polarity = True
            self.assertTrue(bool(r_df["has_mixed_aspect_polarity"].all()))
            self.assertTrue((r_df["review_polarity_acting"] == "positive").all())
            self.assertTrue((r_df["review_polarity_storyline"] == "negative").all())

            # Verifica resume dai checkpoint
            s_resumed, _ = run_absa_on_sentences_parquet(
                sentences_parquet=sent_in,
                reviews_parquet=rev_in,
                output_sentences_parquet=out_sent,
                output_reviews_agg_parquet=out_rev,
                checkpoint_dir=ckpt,
                stratified_reviews=10,
                chunk_size=7,
                resume=True,
                nli_tokenizer=tok,
                nli_model=nli,
                sentiment_tokenizer=tok,
                sentiment_model=rob,
                device=dev,
                show_progress=False,
            )
            pd.testing.assert_frame_equal(s_df, s_resumed)

            # Verifica replica stile paper su intere recensioni
            paper_rev = run_paper_aspects_on_reviews_parquet(
                reviews_parquet=rev_in,
                output_parquet=tmp_path / "absa_reviews_paper.parquet",
                checkpoint_dir=tmp_path / "ckpt_paper",
                sample_reviews=10,
                chunk_size=5,
                nli_tokenizer=tok,
                nli_model=nli,
                device=dev,
                show_progress=False,
            )
            self.assertEqual(len(paper_rev), 10)
            self.assertIn("target_dict", paper_rev.columns)

            # Verifica riepilogo JSON
            summary = summarize_absa_predictions(s_df, r_df)
            self.assertEqual(summary["sentences"]["total"], 20)
            self.assertEqual(summary["reviews_aggregated"]["total_reviews"], 10)
            self.assertEqual(summary["reviews_aggregated"]["reviews_with_mixed_aspect_polarity_pct"], 100.0)
            for a in MOVIE_ASPECTS:
                self.assertIn(a, summary["sentences"]["by_aspect"])
            json.dumps(summary)


if __name__ == "__main__":
    unittest.main()
