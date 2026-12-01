import sys
import tempfile
import unittest
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT_DIR))

from src.config import LABEL_ORDER
from src.evaluate_models import compute_model_metrics, write_chinese_model_report


class EvaluateModelsTests(unittest.TestCase):
    def test_metrics_use_fixed_label_order(self):
        y_true = ["positive", "negative", "neutral", "positive", "negative"]
        y_pred = ["positive", "neutral", "neutral", "negative", "negative"]

        metrics = compute_model_metrics(y_true, y_pred, label_order=LABEL_ORDER)

        self.assertEqual(metrics["label_order"], ["negative", "neutral", "positive"])
        self.assertEqual(list(metrics["per_class"].keys()), ["negative", "neutral", "positive"])
        self.assertEqual(metrics["confusion_matrix"], [[1, 1, 0], [0, 1, 0], [1, 0, 1]])
        self.assertIn("accuracy", metrics)
        self.assertIn("macro_f1", metrics)
        self.assertIn("weighted_f1", metrics)

    def test_write_chinese_model_report_mentions_required_phase_two_findings(self):
        payload = {
            "label_order": LABEL_ORDER,
            "data_summary": {
                "rows": 3578,
                "sentiment_label_distribution": {"negative": 1888, "neutral": 160, "positive": 1530},
            },
            "split_config": {
                "train_rows": 2862,
                "test_rows": 716,
                "train_label_distribution": {"negative": 1510, "neutral": 128, "positive": 1224},
                "test_label_distribution": {"negative": 378, "neutral": 32, "positive": 306},
            },
            "tfidf_params": {
                "ngram_range": [1, 2],
                "min_df": 2,
                "max_df": 0.95,
                "max_features": 20000,
                "sublinear_tf": True,
                "stop_words": "english",
            },
            "models": {
                "balanced": {
                    "logistic_regression": {
                        "accuracy": 0.8310,
                        "macro_f1": 0.6068,
                        "weighted_f1": 0.8346,
                        "label_order": LABEL_ORDER,
                        "per_class": {
                            "negative": {"precision": 0.8776, "recall": 0.8915, "f1": 0.8845, "support": 378},
                            "neutral": {"precision": 0.0769, "recall": 0.0938, "f1": 0.0845, "support": 32},
                            "positive": {"precision": 0.8703, "recall": 0.8333, "f1": 0.8514, "support": 306},
                        },
                    },
                    "random_forest": {
                        "accuracy": 0.8450,
                        "macro_f1": 0.6073,
                        "weighted_f1": 0.8370,
                        "label_order": LABEL_ORDER,
                        "per_class": {
                            "negative": {"precision": 0.8936, "recall": 0.8889, "f1": 0.8912, "support": 378},
                            "neutral": {"precision": 0.1176, "recall": 0.0625, "f1": 0.0816, "support": 32},
                            "positive": {"precision": 0.8266, "recall": 0.8725, "f1": 0.8490, "support": 306},
                        },
                    },
                }
            },
            "class_weight_comparison": {
                "logistic_regression": {
                    "neutral_recall_delta": 0.0938,
                    "negative_precision_delta": 0.0085,
                    "positive_precision_delta": -0.0039,
                    "accuracy_delta": -0.0391,
                    "macro_f1_delta": 0.0138,
                    "weighted_f1_delta": -0.0161,
                }
            },
            "best_model": {
                "model_key": "random_forest",
                "model_name": "Random Forest",
                "macro_f1": 0.6073,
                "accuracy": 0.8450,
                "weighted_f1": 0.8370,
            },
        }
        with tempfile.TemporaryDirectory() as tmp_dir:
            report_path = Path(tmp_dir) / "report_zh.md"
            write_chinese_model_report(payload, report_path)
            content = report_path.read_text(encoding="utf-8")

        self.assertIn("本阶段只完成 TF-IDF baseline", content)
        self.assertIn("negative=1888、neutral=160、positive=1530", content)
        self.assertIn("Macro F1", content)
        self.assertIn("Random Forest", content)
        self.assertIn("差距很小", content)
        self.assertIn("rating=3", content)
        self.assertIn("Sentence-BERT embedding", content)


if __name__ == "__main__":
    unittest.main()
