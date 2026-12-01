import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

ROOT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT_DIR))

from src.config import TOPIC_CLUSTERING_REPORT_ZH_PATH
from src.topic_clustering import (
    build_topic_summary,
    evaluate_kmeans_range,
    extract_cluster_keywords,
    filter_negative_reviews,
    load_cached_embeddings,
    merge_topic_clustering_metrics,
    safe_console_text,
    select_best_k,
    select_representative_reviews,
    write_topic_clustering_report_zh,
)


class TopicClusteringTests(unittest.TestCase):
    def test_filter_negative_reviews_keeps_only_negative_texts(self):
        df = pd.DataFrame(
            {
                "review_id": ["n1", "p1", "n2", "u1", "n3"],
                "review_description": ["bad driver", "good ride", "fare issue", "mixed", "  "],
                "sentiment_label": ["negative", "positive", "negative", "neutral", "negative"],
            }
        )

        filtered = filter_negative_reviews(df)

        self.assertEqual(filtered["review_id"].tolist(), ["n1", "n2"])
        self.assertEqual(filtered["sentiment_label"].unique().tolist(), ["negative"])
        self.assertEqual(filtered["review_description"].tolist(), ["bad driver", "fare issue"])

    def test_kmeans_range_is_deterministic_and_selects_best_silhouette(self):
        embeddings = np.array(
            [
                [0.0, 0.0],
                [0.0, 0.1],
                [5.0, 5.0],
                [5.1, 5.0],
                [10.0, 0.0],
                [10.1, 0.0],
                [0.0, 10.0],
                [0.0, 10.1],
                [8.0, 8.0],
                [8.1, 8.0],
            ]
        )

        results_one = evaluate_kmeans_range(embeddings, k_values=[4, 5])
        results_two = evaluate_kmeans_range(embeddings, k_values=[4, 5])
        best = select_best_k(results_one)

        self.assertEqual(results_one, results_two)
        self.assertIn(best, [4, 5])
        self.assertEqual(set(results_one.keys()), {4, 5})
        for values in results_one.values():
            self.assertIn("silhouette_score", values)
            self.assertIn("inertia", values)

    def test_extract_cluster_keywords_uses_cluster_text_not_manual_topics(self):
        df = pd.DataFrame(
            {
                "review_description": [
                    "driver rude driver late",
                    "driver cancelled ride",
                    "refund payment refund stuck",
                    "payment refund failed",
                ],
                "topic_id": [0, 0, 1, 1],
            }
        )

        keywords = extract_cluster_keywords(df, top_n=3)

        self.assertIn("driver", keywords[0])
        self.assertIn("refund", keywords[1])

    def test_select_representative_reviews_uses_nearest_centroid(self):
        df = pd.DataFrame(
            {
                "review_id": ["a", "b", "c"],
                "review_description": ["far review", "nearest review", "other topic"],
                "topic_id": [0, 0, 1],
            }
        )
        embeddings = np.array([[0.0, 0.0], [0.1, 0.1], [5.0, 5.0]])
        centroids = np.array([[0.1, 0.1], [5.0, 5.0]])

        reps = select_representative_reviews(df, embeddings, centroids, top_n=1)

        self.assertEqual(reps[0][0]["review_id"], "b")
        self.assertEqual(reps[0][0]["review_description"], "nearest review")

    def test_build_topic_summary_outputs_size_share_keywords_and_reviews(self):
        df = pd.DataFrame(
            {
                "review_id": ["a", "b", "c", "d"],
                "review_description": [
                    "driver rude driver late",
                    "driver cancelled ride",
                    "refund payment refund stuck",
                    "payment refund failed",
                ],
                "topic_id": [0, 0, 1, 1],
            }
        )
        keywords = {0: ["driver", "ride"], 1: ["refund", "payment"]}
        representatives = {
            0: [{"review_id": "a", "review_description": "driver rude driver late", "distance_to_centroid": 0.1}],
            1: [{"review_id": "c", "review_description": "refund payment refund stuck", "distance_to_centroid": 0.2}],
        }

        summary = build_topic_summary(df, keywords, representatives)

        self.assertEqual(summary.loc[0, "topic_size"], 2)
        self.assertAlmostEqual(summary.loc[0, "topic_share"], 0.5)
        self.assertEqual(json.loads(summary.loc[0, "top_keywords"]), ["driver", "ride"])
        self.assertTrue(summary.loc[0, "topic_name"].startswith("Topic 0: driver / ride"))
        self.assertIn("driver rude", summary.loc[0, "representative_reviews"])

    def test_merge_topic_metrics_preserves_existing_phase_results(self):
        existing_payload = {
            "models": {"balanced": {"random_forest": {"macro_f1": 0.60}}},
            "embedding_models": {"sentence_bert_logistic_regression": {"macro_f1": 0.61}},
            "finetuned_models": {"distilbert": {"macro_f1": 0.65}},
            "binary_sentiment_experiment": {"best_model": {"macro_f1": 0.92}},
            "outputs": {"figures": {"model_comparison": "old.png"}},
        }
        topic_payload = {
            "negative_review_count": 1888,
            "selected_k": 5,
            "k_selection": {"4": {"silhouette_score": 0.1}},
            "outputs": {"topic_summary": "data/processed/topic_summary.csv"},
        }

        merged = merge_topic_clustering_metrics(existing_payload, topic_payload)

        self.assertIn("balanced", merged["models"])
        self.assertIn("sentence_bert_logistic_regression", merged["embedding_models"])
        self.assertIn("distilbert", merged["finetuned_models"])
        self.assertIn("binary_sentiment_experiment", merged)
        self.assertEqual(merged["topic_clustering"]["selected_k"], 5)

    def test_topic_report_mentions_real_clustering_and_exploratory_limits(self):
        payload = {
            "negative_review_count": 1888,
            "embedding_model_name": "sentence-transformers/all-MiniLM-L6-v2",
            "embedding_settings": {"normalize_embeddings": True},
            "k_range": [4, 5, 6, 7, 8],
            "selected_k": 4,
            "k_selection": {
                "4": {"silhouette_score": 0.2, "inertia": 12.0},
                "5": {"silhouette_score": 0.1, "inertia": 10.0},
            },
            "topic_summary_records": [
                {
                    "topic_id": 0,
                    "topic_name": "Topic 0: driver / ride",
                    "topic_size": 100,
                    "topic_share": 0.5,
                    "top_keywords": ["driver", "ride"],
                    "representative_reviews": [
                        {"review_id": "r1", "review_description": "driver was late", "distance_to_centroid": 0.1}
                    ],
                }
            ],
        }

        with tempfile.TemporaryDirectory() as tmp_dir:
            report_path = Path(tmp_dir) / "topic_report_zh.md"
            write_topic_clustering_report_zh(payload, report_path)
            content = report_path.read_text(encoding="utf-8")

        self.assertIn("本阶段只做真实聚类，不做 LLM 命名", content)
        self.assertIn("主题名称来自关键词", content)
        self.assertIn("探索性分析", content)
        self.assertIn("后续可用 LLM", content)
        self.assertIn(str(TOPIC_CLUSTERING_REPORT_ZH_PATH.name), str(TOPIC_CLUSTERING_REPORT_ZH_PATH))

    def test_safe_console_text_replaces_non_gbk_characters(self):
        self.assertEqual(safe_console_text("Topic: cab¹ / ride"), "Topic: cab? / ride")

    def test_load_cached_embeddings_returns_only_matching_row_count(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            cache_path = Path(tmp_dir) / "embeddings.npy"
            np.save(cache_path, np.ones((3, 2)))

            cached = load_cached_embeddings(cache_path, expected_rows=3)
            mismatched = load_cached_embeddings(cache_path, expected_rows=4)

        self.assertEqual(cached.shape, (3, 2))
        self.assertIsNone(mismatched)


if __name__ == "__main__":
    unittest.main()
