import json
import sys
import tempfile
import unittest
from pathlib import Path

import joblib
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import LabelEncoder

ROOT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT_DIR))

from src.config import EMBEDDING_MODEL_NAME, LABEL_ORDER
from src.train_embedding_model import (
    build_embedding_comparison,
    build_split_metadata,
    merge_embedding_metrics,
    save_classifier_bundle,
    split_reviews_with_indices,
    write_embedding_report_zh,
)


class TrainEmbeddingModelTests(unittest.TestCase):
    def test_split_metadata_preserves_deterministic_row_identities_and_label_order(self):
        df = pd.DataFrame(
            {
                "review_id": [f"r{i}" for i in range(12)],
                "review_description": [f"text {i}" for i in range(12)],
                "sentiment_label": ["negative"] * 4 + ["neutral"] * 4 + ["positive"] * 4,
            }
        )

        split_one = split_reviews_with_indices(df, test_size=0.25)
        split_two = split_reviews_with_indices(df, test_size=0.25)
        metadata = build_split_metadata(df, split_one)

        self.assertEqual(split_one["train_indices"].tolist(), split_two["train_indices"].tolist())
        self.assertEqual(split_one["test_indices"].tolist(), split_two["test_indices"].tolist())
        self.assertEqual(metadata["label_order"], LABEL_ORDER)
        self.assertEqual(metadata["split_config"]["random_state"], 42)
        self.assertEqual(metadata["train_review_ids"], df.loc[split_one["train_indices"], "review_id"].tolist())
        self.assertEqual(metadata["test_review_ids"], df.loc[split_one["test_indices"], "review_id"].tolist())

    def test_merge_embedding_metrics_preserves_existing_baseline_sections(self):
        baseline_payload = {
            "models": {"balanced": {"random_forest": {"macro_f1": 0.60}}},
            "best_model": {"model_key": "random_forest", "macro_f1": 0.60},
            "preprocessing_summary": {"processed_rows": 3578},
            "outputs": {"figures": {"model_comparison": "old.png"}},
        }
        embedding_metrics = {
            "accuracy": 0.7,
            "macro_f1": 0.5,
            "weighted_f1": 0.6,
            "label_order": LABEL_ORDER,
            "per_class": {
                "negative": {"precision": 0.8, "recall": 0.7, "f1": 0.75, "support": 10},
                "neutral": {"precision": 0.2, "recall": 0.1, "f1": 0.13, "support": 3},
                "positive": {"precision": 0.7, "recall": 0.8, "f1": 0.74, "support": 8},
            },
            "confusion_matrix": [[7, 1, 2], [2, 0, 1], [1, 1, 6]],
        }
        comparison = {"macro_f1_delta": -0.1}

        merged = merge_embedding_metrics(
            baseline_payload,
            embedding_metrics=embedding_metrics,
            comparison=comparison,
            split_metadata={"label_order": LABEL_ORDER},
            output_paths={"classifier_bundle": "model.pkl"},
        )

        self.assertIn("balanced", merged["models"])
        self.assertIn("best_model", merged)
        self.assertIn("preprocessing_summary", merged)
        self.assertIn("sentence_bert_logistic_regression", merged["embedding_models"])
        self.assertEqual(merged["embedding_vs_best_tfidf"]["macro_f1_delta"], -0.1)

    def test_save_classifier_bundle_excludes_sentence_transformer_object(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            bundle_path = Path(tmp_dir) / "bundle.pkl"
            classifier = LogisticRegression()
            label_encoder = LabelEncoder()
            label_encoder.fit(LABEL_ORDER)

            save_classifier_bundle(
                output_path=bundle_path,
                classifier=classifier,
                label_encoder=label_encoder,
                split_metadata={"label_order": LABEL_ORDER},
            )
            bundle = joblib.load(bundle_path)

        self.assertEqual(bundle["embedding_model_name"], EMBEDDING_MODEL_NAME)
        self.assertEqual(bundle["embedding_settings"]["normalize_embeddings"], True)
        self.assertEqual(bundle["label_order"], LABEL_ORDER)
        self.assertIn("classifier", bundle)
        self.assertIn("label_encoder", bundle)
        self.assertNotIn("sentence_transformer_model", bundle)

    def test_embedding_report_mentions_not_fine_tuning_and_tfidf_comparison(self):
        payload = {
            "embedding_model_name": EMBEDDING_MODEL_NAME,
            "embedding_settings": {"normalize_embeddings": True},
            "embedding_models": {
                "sentence_bert_logistic_regression": {
                    "accuracy": 0.82,
                    "macro_f1": 0.58,
                    "weighted_f1": 0.81,
                    "label_order": LABEL_ORDER,
                    "per_class": {
                        "negative": {"precision": 0.8, "recall": 0.9, "f1": 0.85, "support": 378},
                        "neutral": {"precision": 0.1, "recall": 0.03, "f1": 0.05, "support": 32},
                        "positive": {"precision": 0.82, "recall": 0.8, "f1": 0.81, "support": 306},
                    },
                }
            },
            "best_model": {"model_name": "Random Forest", "macro_f1": 0.6073, "weighted_f1": 0.8370},
            "embedding_vs_best_tfidf": {
                "baseline_model_name": "Random Forest",
                "macro_f1_delta": -0.0273,
                "weighted_f1_delta": -0.0270,
                "accuracy_delta": -0.02,
                "neutral_recall_delta": -0.0325,
            },
            "split_metadata": {
                "split_config": {"test_size": 0.2, "stratified": True, "random_state": 42},
                "train_label_distribution": {"negative": 1510, "neutral": 128, "positive": 1224},
                "test_label_distribution": {"negative": 378, "neutral": 32, "positive": 306},
            },
        }
        with tempfile.TemporaryDirectory() as tmp_dir:
            report_path = Path(tmp_dir) / "embedding_report_zh.md"
            write_embedding_report_zh(payload, report_path)
            content = report_path.read_text(encoding="utf-8")

        self.assertIn("embedding-based classification，不是 fine-tuning", content)
        self.assertIn(EMBEDDING_MODEL_NAME, content)
        self.assertIn("TF-IDF", content)
        self.assertIn("neutral", content)
        self.assertIn("rating=3", content)

    def test_build_embedding_comparison_tracks_neutral_and_majority_class_deltas(self):
        embedding_metrics = {
            "accuracy": 0.80,
            "macro_f1": 0.50,
            "weighted_f1": 0.70,
            "per_class": {
                "negative": {"precision": 0.8, "recall": 0.75, "f1": 0.77},
                "neutral": {"precision": 0.2, "recall": 0.10, "f1": 0.13},
                "positive": {"precision": 0.7, "recall": 0.8, "f1": 0.74},
            },
        }
        baseline_metrics = {
            "accuracy": 0.85,
            "macro_f1": 0.60,
            "weighted_f1": 0.84,
            "per_class": {
                "negative": {"precision": 0.89, "recall": 0.89, "f1": 0.89},
                "neutral": {"precision": 0.11, "recall": 0.06, "f1": 0.08},
                "positive": {"precision": 0.83, "recall": 0.87, "f1": 0.85},
            },
        }

        comparison = build_embedding_comparison(embedding_metrics, baseline_metrics, "Random Forest")

        self.assertEqual(comparison["baseline_model_name"], "Random Forest")
        self.assertAlmostEqual(comparison["macro_f1_delta"], -0.10)
        self.assertAlmostEqual(comparison["neutral_recall_delta"], 0.04)
        self.assertIn("negative_precision_delta", comparison)
        self.assertIn("positive_f1_delta", comparison)


if __name__ == "__main__":
    unittest.main()
