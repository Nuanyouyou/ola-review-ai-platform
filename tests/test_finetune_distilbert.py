import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT_DIR))

from src.config import DISTILBERT_MODEL_NAME, LABEL_ORDER
from src.finetune_distilbert import (
    build_distilbert_comparison,
    build_training_config,
    merge_distilbert_metrics,
    write_distilbert_report_zh,
)


class FinetuneDistilBertTests(unittest.TestCase):
    def test_training_config_uses_phase_three_point_five_defaults(self):
        config = build_training_config()

        self.assertEqual(config["model_name"], DISTILBERT_MODEL_NAME)
        self.assertEqual(config["max_length"], 128)
        self.assertEqual(config["epochs"], 2)
        self.assertEqual(config["learning_rate"], 2e-5)
        self.assertEqual(config["random_state"], 42)
        self.assertEqual(config["label_order"], LABEL_ORDER)

    def test_comparison_tracks_tfidf_and_minilm_deltas(self):
        distilbert_metrics = {
            "accuracy": 0.8,
            "macro_f1": 0.5,
            "weighted_f1": 0.7,
            "per_class": {
                "negative": {"precision": 0.8, "recall": 0.7, "f1": 0.75},
                "neutral": {"precision": 0.1, "recall": 0.2, "f1": 0.13},
                "positive": {"precision": 0.7, "recall": 0.8, "f1": 0.74},
            },
        }
        reference_metrics = {
            "accuracy": 0.85,
            "macro_f1": 0.6,
            "weighted_f1": 0.84,
            "per_class": {
                "negative": {"precision": 0.89, "recall": 0.89, "f1": 0.89},
                "neutral": {"precision": 0.12, "recall": 0.06, "f1": 0.08},
                "positive": {"precision": 0.83, "recall": 0.87, "f1": 0.85},
            },
        }

        comparison = build_distilbert_comparison(distilbert_metrics, reference_metrics, "Random Forest")

        self.assertEqual(comparison["reference_model_name"], "Random Forest")
        self.assertAlmostEqual(comparison["macro_f1_delta"], -0.1)
        self.assertAlmostEqual(comparison["neutral_recall_delta"], 0.14)
        self.assertIn("negative_f1_delta", comparison)
        self.assertIn("positive_precision_delta", comparison)

    def test_merge_distilbert_metrics_preserves_baseline_and_embedding_results(self):
        baseline_payload = {
            "models": {"balanced": {"random_forest": {"macro_f1": 0.60}}},
            "embedding_models": {"sentence_bert_logistic_regression": {"macro_f1": 0.61}},
            "best_model": {"model_key": "random_forest", "macro_f1": 0.60},
            "preprocessing_summary": {"processed_rows": 3578},
            "outputs": {"figures": {"model_comparison": "old.png"}},
        }
        distilbert_metrics = {
            "accuracy": 0.81,
            "macro_f1": 0.52,
            "weighted_f1": 0.75,
            "label_order": LABEL_ORDER,
            "per_class": {
                "negative": {"precision": 0.8, "recall": 0.7, "f1": 0.75, "support": 10},
                "neutral": {"precision": 0.2, "recall": 0.1, "f1": 0.13, "support": 3},
                "positive": {"precision": 0.7, "recall": 0.8, "f1": 0.74, "support": 8},
            },
            "confusion_matrix": [[7, 1, 2], [2, 0, 1], [1, 1, 6]],
        }

        merged = merge_distilbert_metrics(
            baseline_payload,
            distilbert_metrics=distilbert_metrics,
            comparisons={
                "vs_best_tfidf": {"macro_f1_delta": -0.08},
                "vs_minilm_embedding": {"macro_f1_delta": -0.09},
            },
            training_config=build_training_config(),
            split_metadata={"label_order": LABEL_ORDER},
            output_paths={"model_dir": "models/distilbert"},
            training_runtime={"seconds": 10.0, "device": "cpu"},
        )

        self.assertIn("balanced", merged["models"])
        self.assertIn("sentence_bert_logistic_regression", merged["embedding_models"])
        self.assertIn("distilbert", merged["finetuned_models"])
        self.assertEqual(merged["distilbert_comparisons"]["vs_best_tfidf"]["macro_f1_delta"], -0.08)
        self.assertIn("preprocessing_summary", merged)

    def test_distilbert_report_mentions_true_finetuning_and_limitations(self):
        payload = {
            "finetuned_models": {
                "distilbert": {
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
            "distilbert_training_config": build_training_config(),
            "distilbert_training_runtime": {"seconds": 120.0, "device": "cpu"},
            "distilbert_comparisons": {
                "vs_best_tfidf": {
                    "reference_model_name": "Random Forest",
                    "macro_f1_delta": -0.02,
                    "weighted_f1_delta": -0.03,
                    "accuracy_delta": -0.01,
                    "neutral_recall_delta": -0.03,
                },
                "vs_minilm_embedding": {
                    "reference_model_name": "MiniLM + LR",
                    "macro_f1_delta": -0.04,
                    "weighted_f1_delta": -0.04,
                    "accuracy_delta": 0.0,
                    "neutral_recall_delta": -0.12,
                },
            },
            "split_metadata": {
                "train_label_distribution": {"negative": 1510, "neutral": 128, "positive": 1224},
                "test_label_distribution": {"negative": 378, "neutral": 32, "positive": 306},
            },
        }
        with tempfile.TemporaryDirectory() as tmp_dir:
            report_path = Path(tmp_dir) / "distilbert_report_zh.md"
            write_distilbert_report_zh(payload, report_path)
            content = report_path.read_text(encoding="utf-8")

        self.assertIn("DistilBERT true fine-tuning", content)
        self.assertIn("不是 Sentence-BERT embedding", content)
        self.assertIn("TF-IDF", content)
        self.assertIn("MiniLM", content)
        self.assertIn("neutral", content)
        self.assertIn("rating=3", content)


if __name__ == "__main__":
    unittest.main()
