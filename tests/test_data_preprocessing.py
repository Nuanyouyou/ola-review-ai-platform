import sys
import tempfile
import unittest
import json
from pathlib import Path

import pandas as pd

ROOT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT_DIR))

from src.config import LABEL_ORDER
from src.data_preprocessing import clean_reviews, preprocess_reviews, summarize_reviews


class DataPreprocessingTests(unittest.TestCase):
    def test_clean_reviews_maps_three_class_labels_and_preserves_language_columns(self):
        raw_df = pd.DataFrame(
            {
                "review_id": ["r1", "r2", "r3", "r4", "r5"],
                "review_description": ["bad app", "   ", None, "okay app", "great app"],
                "rating": ["1", "5", "3", "3", "5"],
                "laguage_code": ["en", "en", "en", "hi", "en"],
                "country_code": ["in", "in", "in", "in", "in"],
            }
        )

        cleaned_df = clean_reviews(raw_df)

        self.assertEqual(len(cleaned_df), 3)
        self.assertIn("laguage_code", cleaned_df.columns)
        self.assertIn("language_code", cleaned_df.columns)
        self.assertEqual(cleaned_df["language_code"].tolist(), ["en", "hi", "en"])
        self.assertEqual(cleaned_df["rating"].tolist(), [1, 3, 5])
        self.assertEqual(cleaned_df["sentiment_label"].tolist(), ["negative", "neutral", "positive"])
        self.assertEqual(LABEL_ORDER, ["negative", "neutral", "positive"])

    def test_summary_reports_duplicate_text_without_dropping_it(self):
        raw_df = pd.DataFrame(
            {
                "review_id": ["r1", "r2", "r3"],
                "review_description": ["Same text", " same text ", "Different"],
                "rating": [1, 2, 4],
                "laguage_code": ["en", "en", "en"],
                "country_code": ["in", "in", "in"],
            }
        )

        cleaned_df = clean_reviews(raw_df)
        summary = summarize_reviews(raw_df, cleaned_df)

        self.assertEqual(len(cleaned_df), 3)
        self.assertEqual(summary["quality_checks"]["duplicate_review_text"], 1)
        self.assertEqual(summary["sentiment_label_distribution"]["negative"], 2)
        self.assertEqual(summary["sentiment_label_distribution"]["positive"], 1)

    def test_preprocess_reviews_saves_summary_json_with_flat_quality_fields(self):
        raw_df = pd.DataFrame(
            {
                "review_id": ["r1", "r2", "r3"],
                "review_description": ["Bad", " Bad ", "Good"],
                "rating": [1, 2, 5],
                "review_date": ["2025-01-01", "2025-01-02", "2025-01-03"],
                "laguage_code": ["en", "en", "en"],
                "country_code": ["in", "in", "in"],
            }
        )
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_path = Path(tmp_dir)
            raw_path = tmp_path / "raw.csv"
            output_path = tmp_path / "labeled.csv"
            summary_path = tmp_path / "summary.json"
            raw_df.to_csv(raw_path, index=False)

            _, summary = preprocess_reviews(raw_path=raw_path, output_path=output_path, summary_path=summary_path)
            saved_summary = json.loads(summary_path.read_text(encoding="utf-8"))

        self.assertEqual(summary["raw_rows"], 3)
        self.assertEqual(saved_summary["processed_rows"], 3)
        self.assertEqual(saved_summary["duplicate_full_rows"], 0)
        self.assertEqual(saved_summary["duplicate_review_id"], 0)
        self.assertEqual(saved_summary["duplicate_review_text"], 1)
        self.assertEqual(saved_summary["sentiment_label_distribution"], {"negative": 2, "neutral": 0, "positive": 1})


if __name__ == "__main__":
    unittest.main()
