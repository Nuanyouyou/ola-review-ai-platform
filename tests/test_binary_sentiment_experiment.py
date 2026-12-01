import json
import sys
import tempfile
import unittest
from pathlib import Path

import pandas as pd

ROOT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT_DIR))

from src.config import BINARY_LABEL_ORDER
from src.binary_sentiment_experiment import (
    build_binary_split_metadata,
    build_binary_vs_multiclass_comparison,
    filter_binary_reviews,
    fit_transform_binary_tfidf,
    merge_binary_metrics,
    split_binary_reviews_with_indices,
    write_binary_report_zh,
)


class BinarySentimentExperimentTests(unittest.TestCase):
    def test_filter_binary_reviews_removes_neutral_and_preserves_label_order(self):
        df = pd.DataFrame(
            {
                "review_id": ["n1", "u1", "p1", "n2"],
                "review_description": ["bad", "mixed", "good", "awful"],
                "sentiment_label": ["negative", "neutral", "positive", "negative"],
            }
        )

        filtered = filter_binary_reviews(df)

        self.assertEqual(filtered["sentiment_label"].tolist(), ["negative", "positive", "negative"])
        self.assertEqual(sorted(filtered["sentiment_label"].unique().tolist()), BINARY_LABEL_ORDER)
        self.assertNotIn("neutral", filtered["sentiment_label"].tolist())

    def test_split_metadata_is_deterministic_and_uses_binary_label_order(self):
        df = pd.DataFrame(
            {
                "review_id": [f"r{i}" for i in range(20)],
                "review_description": [f"text {i}" for i in range(20)],
                "sentiment_label": ["negative"] * 10 + ["positive"] * 10,
            }
        )

        split_one = split_binary_reviews_with_indices(df, test_size=0.25)
        split_two = split_binary_reviews_with_indices(df, test_size=0.25)
        metadata = build_binary_split_metadata(df, split_one, test_size=0.25)

        self.assertEqual(split_one["train_indices"].tolist(), split_two["train_indices"].tolist())
        self.assertEqual(split_one["test_indices"].tolist(), split_two["test_indices"].tolist())
        self.assertEqual(metadata["label_order"], BINARY_LABEL_ORDER)
        self.assertEqual(metadata["split_config"]["random_state"], 42)
        self.assertEqual(metadata["train_label_distribution"], {"negative": 7, "positive": 8})
        self.assertEqual(metadata["test_label_distribution"], {"negative": 3, "positive": 2})

    def test_tfidf_is_fit_only_on_training_text(self):
        X_train = pd.Series(
            [
                "driver late ride",
                "smooth ride clean car",
                "fare high issue",
                "fare booking worked well",
            ]
        )
        X_test = pd.Series(["leakonlytoken appears only in test"])

        vectorizer, X_train_tfidf, X_test_tfidf = fit_transform_binary_tfidf(X_train, X_test)

        self.assertEqual(X_train_tfidf.shape[0], 4)
        self.assertEqual(X_test_tfidf.shape[0], 1)
        self.assertNotIn("leakonlytoken", vectorizer.vocabulary_)

    def test_merge_binary_metrics_preserves_existing_phase_results(self):
        existing_payload = {
            "models": {"balanced": {"random_forest": {"macro_f1": 0.60}}},
            "embedding_models": {"sentence_bert_logistic_regression": {"macro_f1": 0.61}},
            "finetuned_models": {"distilbert": {"macro_f1": 0.65}},
            "best_model": {"model_key": "random_forest", "macro_f1": 0.60},
            "preprocessing_summary": {"processed_rows": 3578},
            "outputs": {"figures": {"model_comparison": "old.png"}},
        }
        binary_payload = {
            "label_order": BINARY_LABEL_ORDER,
            "models": {
                "tfidf_logistic_regression": {"accuracy": 0.95, "macro_f1": 0.95, "weighted_f1": 0.95}
            },
            "comparisons": {"vs_best_tfidf_three_class": {"macro_f1_delta": 0.34}},
            "outputs": {"report_zh": "reports/binary_sentiment_report_zh.md"},
        }

        merged = merge_binary_metrics(existing_payload, binary_payload)

        self.assertIn("balanced", merged["models"])
        self.assertIn("sentence_bert_logistic_regression", merged["embedding_models"])
        self.assertIn("distilbert", merged["finetuned_models"])
        self.assertIn("preprocessing_summary", merged)
        self.assertIn("binary_sentiment_experiment", merged)
        self.assertEqual(
            merged["binary_sentiment_experiment"]["comparisons"]["vs_best_tfidf_three_class"]["macro_f1_delta"],
            0.34,
        )

    def test_binary_comparison_tracks_negative_positive_and_overall_deltas(self):
        binary_best = {
            "accuracy": 0.96,
            "macro_f1": 0.96,
            "weighted_f1": 0.96,
            "per_class": {
                "negative": {"precision": 0.97, "recall": 0.95, "f1": 0.96},
                "positive": {"precision": 0.95, "recall": 0.97, "f1": 0.96},
            },
        }
        reference = {
            "accuracy": 0.85,
            "macro_f1": 0.65,
            "weighted_f1": 0.86,
            "per_class": {
                "negative": {"precision": 0.92, "recall": 0.86, "f1": 0.89},
                "neutral": {"precision": 0.13, "recall": 0.18, "f1": 0.15},
                "positive": {"precision": 0.87, "recall": 0.91, "f1": 0.89},
            },
        }

        comparison = build_binary_vs_multiclass_comparison(binary_best, reference, "DistilBERT three-class")

        self.assertEqual(comparison["reference_model_name"], "DistilBERT three-class")
        self.assertAlmostEqual(comparison["macro_f1_delta"], 0.31)
        self.assertAlmostEqual(comparison["negative_f1_delta"], 0.07)
        self.assertAlmostEqual(comparison["positive_f1_delta"], 0.07)
        self.assertNotIn("neutral_f1_delta", comparison)

    def test_binary_report_mentions_control_experiment_and_neutral_bottleneck(self):
        payload = {
            "label_order": BINARY_LABEL_ORDER,
            "data_summary": {
                "source_rows": 3578,
                "binary_rows": 3418,
                "removed_neutral_rows": 160,
                "binary_label_distribution": {"negative": 1888, "positive": 1530},
            },
            "split_config": {
                "train_rows": 2734,
                "test_rows": 684,
                "train_label_distribution": {"negative": 1510, "positive": 1224},
                "test_label_distribution": {"negative": 378, "positive": 306},
            },
            "tfidf_params": {"ngram_range": [1, 2], "min_df": 2, "max_df": 0.95, "max_features": 20000},
            "models": {
                "tfidf_random_forest": {
                    "accuracy": 0.96,
                    "macro_f1": 0.96,
                    "weighted_f1": 0.96,
                    "label_order": BINARY_LABEL_ORDER,
                    "per_class": {
                        "negative": {"precision": 0.97, "recall": 0.95, "f1": 0.96, "support": 378},
                        "positive": {"precision": 0.95, "recall": 0.97, "f1": 0.96, "support": 306},
                    },
                }
            },
            "best_model": {
                "model_key": "tfidf_random_forest",
                "model_name": "TF-IDF + Random Forest",
                "accuracy": 0.96,
                "macro_f1": 0.96,
                "weighted_f1": 0.96,
            },
            "comparisons": {
                "vs_best_tfidf_three_class": {"reference_model_name": "TF-IDF RF three-class", "macro_f1_delta": 0.35},
                "vs_minilm_three_class": {"reference_model_name": "MiniLM three-class", "macro_f1_delta": 0.34},
                "vs_distilbert_three_class": {"reference_model_name": "DistilBERT three-class", "macro_f1_delta": 0.31},
            },
        }
        with tempfile.TemporaryDirectory() as tmp_dir:
            report_path = Path(tmp_dir) / "binary_report_zh.md"
            write_binary_report_zh(payload, report_path)
            content = report_path.read_text(encoding="utf-8")

        self.assertIn("二分类实验不是替代三分类", content)
        self.assertIn("去掉 neutral 后，标签边界更清晰", content)
        self.assertIn("neutral 类确实是三分类任务的主要瓶颈", content)
        self.assertIn("三分类仍适合做业务全量分析", content)
        self.assertIn("满意/不满意识别", content)


if __name__ == "__main__":
    unittest.main()
