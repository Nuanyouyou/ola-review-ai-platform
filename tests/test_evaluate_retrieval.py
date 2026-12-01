import json
import sys
import tempfile
import unittest
from pathlib import Path


ROOT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT_DIR))

from src.build_vectorstore import ALL_REVIEWS_COLLECTION, NEGATIVE_REVIEWS_COLLECTION
from src.config import RETRIEVAL_EVAL_QUERIES_PATH
from src.evaluate_retrieval import (
    DETAIL_OUTPUT_FIELDS,
    evaluate_result_relevance,
    filter_queries_for_metric_scope,
    load_retrieval_eval_queries,
    merge_retrieval_evaluation_metrics,
    summarize_collection_metrics,
    write_retrieval_evaluation_report_zh,
)


class RetrievalEvaluationTests(unittest.TestCase):
    def test_query_set_is_fixed_and_declares_applicable_collections(self):
        queries = load_retrieval_eval_queries(RETRIEVAL_EVAL_QUERIES_PATH)

        self.assertGreaterEqual(len(queries), 15)
        self.assertLessEqual(len(queries), 20)
        self.assertTrue(any(q["expected_sentiment"] == "positive" for q in queries))
        self.assertTrue(any("driver" in q["expected_keywords"] for q in queries))
        for query in queries:
            self.assertIn("query_id", query)
            self.assertIn("query", query)
            self.assertIn("expected_sentiment", query)
            self.assertIn("expected_keywords", query)
            self.assertIn("expected_topic_keywords", query)
            self.assertIn("applicable_collections", query)
            self.assertTrue(query["applicable_collections"])

    def test_relevance_levels_distinguish_strong_weak_and_not_relevant(self):
        query = {
            "query_id": "q_driver",
            "query": "driver cancelled ride",
            "expected_sentiment": "negative",
            "expected_keywords": ["driver", "cancelled"],
            "expected_topic_keywords": ["ride", "driver"],
            "applicable_collections": [ALL_REVIEWS_COLLECTION, NEGATIVE_REVIEWS_COLLECTION],
        }

        strong = evaluate_result_relevance(
            query,
            {
                "sentiment_label": "negative",
                "review_description": "Driver cancelled the ride",
                "topic_name": "Topic 1: ride / driver / drivers",
            },
            ALL_REVIEWS_COLLECTION,
        )
        weak = evaluate_result_relevance(
            query,
            {
                "sentiment_label": "negative",
                "review_description": "Very bad experience",
                "topic_name": "Topic 6: bad / worst / good",
            },
            ALL_REVIEWS_COLLECTION,
        )
        not_relevant = evaluate_result_relevance(
            query,
            {
                "sentiment_label": "positive",
                "review_description": "Great discount offer",
                "topic_name": "",
            },
            ALL_REVIEWS_COLLECTION,
        )

        self.assertTrue(strong["is_relevant"])
        self.assertEqual(strong["match_level"], "strong_match")
        self.assertIn("sentiment", strong["relevance_reason"])
        self.assertFalse(weak["is_relevant"])
        self.assertEqual(weak["match_level"], "weak_match")
        self.assertFalse(not_relevant["is_relevant"])
        self.assertEqual(not_relevant["match_level"], "not_relevant")

    def test_positive_query_on_negative_collection_is_scope_mismatch(self):
        query = {
            "query_id": "q_positive",
            "query": "smooth ride good app",
            "expected_sentiment": "positive",
            "expected_keywords": ["smooth", "good"],
            "expected_topic_keywords": ["good"],
            "applicable_collections": [ALL_REVIEWS_COLLECTION],
        }

        result = evaluate_result_relevance(
            query,
            {
                "sentiment_label": "negative",
                "review_description": "Worst app",
                "topic_name": "Topic 5: app / worst app / worst",
            },
            NEGATIVE_REVIEWS_COLLECTION,
        )

        self.assertFalse(result["is_relevant"])
        self.assertEqual(result["match_level"], "scope_mismatch")
        self.assertIn("collection scope mismatch", result["relevance_reason"])

    def test_metrics_are_separated_for_all_and_suitable_queries(self):
        queries = [
            {"query_id": "q1", "applicable_collections": [ALL_REVIEWS_COLLECTION], "expected_sentiment": "negative"},
            {"query_id": "q2", "applicable_collections": [NEGATIVE_REVIEWS_COLLECTION], "expected_sentiment": "negative"},
        ]
        details = [
            {"query_id": "q1", "collection_name": ALL_REVIEWS_COLLECTION, "rank": 1, "is_relevant": True},
            {"query_id": "q1", "collection_name": ALL_REVIEWS_COLLECTION, "rank": 2, "is_relevant": False},
            {"query_id": "q2", "collection_name": ALL_REVIEWS_COLLECTION, "rank": 1, "is_relevant": False},
            {"query_id": "q1", "collection_name": NEGATIVE_REVIEWS_COLLECTION, "rank": 1, "is_relevant": False},
            {"query_id": "q2", "collection_name": NEGATIVE_REVIEWS_COLLECTION, "rank": 1, "is_relevant": True},
        ]

        all_metrics = summarize_collection_metrics(details, queries, ALL_REVIEWS_COLLECTION, suitable_only=False)
        suitable_metrics = summarize_collection_metrics(details, queries, ALL_REVIEWS_COLLECTION, suitable_only=True)

        self.assertEqual(all_metrics["query_count"], 2)
        self.assertEqual(suitable_metrics["query_count"], 1)
        self.assertAlmostEqual(all_metrics["precision_at_3"], 1 / 6)
        self.assertAlmostEqual(suitable_metrics["precision_at_3"], 1 / 3)
        self.assertAlmostEqual(suitable_metrics["hit_at_5"], 1.0)
        self.assertAlmostEqual(suitable_metrics["mrr"], 1.0)

    def test_filter_queries_for_complaint_subset_excludes_positive_scope(self):
        queries = [
            {"query_id": "q1", "expected_sentiment": "negative", "applicable_collections": [NEGATIVE_REVIEWS_COLLECTION]},
            {"query_id": "q2", "expected_sentiment": "positive", "applicable_collections": [ALL_REVIEWS_COLLECTION]},
        ]

        filtered = filter_queries_for_metric_scope(queries, NEGATIVE_REVIEWS_COLLECTION, scope="complaint_only")

        self.assertEqual([query["query_id"] for query in filtered], ["q1"])

    def test_detail_output_fields_include_required_real_result_columns(self):
        required = {
            "query_id",
            "query",
            "collection_name",
            "rank",
            "review_id",
            "review_description",
            "sentiment_label",
            "rating",
            "topic_id",
            "topic_name",
            "distance",
            "similarity",
            "expected_sentiment",
            "expected_keywords",
            "expected_topic_keywords",
            "is_relevant",
            "match_level",
            "relevance_reason",
        }

        self.assertTrue(required.issubset(set(DETAIL_OUTPUT_FIELDS)))

    def test_merge_metrics_preserves_phase_five_retrieval_payload(self):
        existing = {
            "rag_retrieval": {"collections": {ALL_REVIEWS_COLLECTION: {"document_count": 3578}}},
            "outputs": {"rag_retrieval": {"report_zh": "reports/rag_retrieval_report_zh.md"}},
        }
        evaluation_payload = {
            "metrics_by_collection": {
                ALL_REVIEWS_COLLECTION: {"all_queries": {"precision_at_3": 0.5}}
            },
            "outputs": {"report_zh": "reports/retrieval_evaluation_report_zh.md"},
        }

        merged = merge_retrieval_evaluation_metrics(existing, evaluation_payload)

        self.assertIn("rag_retrieval", merged)
        self.assertIn("rag_retrieval_evaluation", merged)
        self.assertEqual(merged["rag_retrieval"]["collections"][ALL_REVIEWS_COLLECTION]["document_count"], 3578)
        self.assertEqual(
            merged["outputs"]["rag_retrieval"]["report_zh"],
            "reports/rag_retrieval_report_zh.md",
        )

    def test_report_states_weak_supervision_and_unfinished_future_phases(self):
        payload = {
            "metrics_by_collection": {
                ALL_REVIEWS_COLLECTION: {
                    "all_queries": {"precision_at_3": 0.5, "precision_at_5": 0.4, "hit_at_5": 1.0, "mrr": 1.0},
                    "suitable_queries": {"precision_at_3": 0.5, "precision_at_5": 0.4, "hit_at_5": 1.0, "mrr": 1.0},
                }
            },
            "query_summaries": [
                {
                    "query_id": "q1",
                    "query": "driver cancelled ride",
                    "collection_name": ALL_REVIEWS_COLLECTION,
                    "is_applicable": True,
                    "precision_at_5": 0.4,
                    "hit_at_5": 1.0,
                    "mrr": 1.0,
                    "top_results": [
                        {
                            "rank": 1,
                            "review_id": "r1",
                            "review_description": "Driver cancelled the ride",
                            "match_level": "strong_match",
                            "relevance_reason": "sentiment and keyword match",
                        }
                    ],
                    "failure_reason": "",
                }
            ],
            "success_cases": [{"query_id": "q1", "collection_name": ALL_REVIEWS_COLLECTION, "query": "driver"}],
            "low_score_cases": [],
            "outputs": {},
        }
        with tempfile.TemporaryDirectory() as tmp_dir:
            report_path = Path(tmp_dir) / "retrieval_evaluation_report_zh.md"
            write_retrieval_evaluation_report_zh(payload, report_path)
            content = report_path.read_text(encoding="utf-8")

        self.assertIn("弱监督 retrieval evaluation", content)
        self.assertIn("不是人工标注 gold relevance benchmark", content)
        self.assertIn("当前没有完成 LLM answer generation", content)
        self.assertIn("当前没有完成完整 RAG", content)
        self.assertIn("当前没有完成 Agent", content)
        self.assertIn("当前没有完成 Streamlit Dashboard", content)


if __name__ == "__main__":
    unittest.main()
