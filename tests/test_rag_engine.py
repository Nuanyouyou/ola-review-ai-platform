import json
import math
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import pandas as pd

ROOT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT_DIR))

from src import build_vectorstore as build_vectorstore_module
from src import rag_engine as rag_engine_module
from src.build_vectorstore import (
    ALL_REVIEWS_COLLECTION,
    NEGATIVE_REVIEWS_COLLECTION,
    build_review_metadata,
    clean_metadata_value,
    prepare_chroma_records,
)
from src.rag_engine import (
    build_where_filter,
    format_query_results,
    merge_retrieval_metrics,
    write_retrieval_report_zh,
)


class RagEngineTests(unittest.TestCase):
    def test_clean_metadata_value_removes_nan_and_preserves_scalar_types(self):
        self.assertEqual(clean_metadata_value(None), "")
        self.assertEqual(clean_metadata_value(float("nan")), "")
        self.assertEqual(clean_metadata_value(pd.NA), "")
        self.assertEqual(clean_metadata_value(3), 3)
        self.assertEqual(clean_metadata_value(2.5), 2.5)
        self.assertEqual(clean_metadata_value(True), True)
        self.assertEqual(clean_metadata_value("in"), "in")

    def test_build_review_metadata_contains_required_fields_and_topic_fields(self):
        row = pd.Series(
            {
                "review_id": "r1",
                "rating": 1,
                "sentiment_label": "negative",
                "review_date": "2024-01-01",
                "country_code": "in",
                "appVersion": pd.NA,
                "thumbs_up": 5,
                "topic_id": 3,
                "topic_name": "Topic 3: driver / ride",
            }
        )

        metadata = build_review_metadata(row)

        self.assertEqual(metadata["review_id"], "r1")
        self.assertEqual(metadata["rating"], 1)
        self.assertEqual(metadata["sentiment_label"], "negative")
        self.assertEqual(metadata["review_date"], "2024-01-01")
        self.assertEqual(metadata["country_code"], "in")
        self.assertEqual(metadata["appVersion"], "")
        self.assertEqual(metadata["thumbs_up"], 5)
        self.assertEqual(metadata["topic_id"], 3)
        self.assertEqual(metadata["topic_name"], "Topic 3: driver / ride")

    def test_prepare_chroma_records_uses_review_description_as_document(self):
        df = pd.DataFrame(
            {
                "review_id": ["r1", "r2"],
                "review_description": ["driver cancelled ride", "app login failed"],
                "rating": [1, 2],
                "sentiment_label": ["negative", "negative"],
            }
        )

        ids, documents, metadatas = prepare_chroma_records(df)

        self.assertEqual(ids, ["r1", "r2"])
        self.assertEqual(documents, ["driver cancelled ride", "app login failed"])
        self.assertEqual(metadatas[0]["review_id"], "r1")
        self.assertEqual(metadatas[1]["rating"], 2)

    def test_all_reviews_can_left_join_negative_topic_metadata_by_review_id(self):
        all_reviews = pd.DataFrame(
            {
                "review_id": ["n1", "p1", "x1"],
                "review_description": ["bad driver", "great ride", "neutral ride"],
                "sentiment_label": ["negative", "positive", "neutral"],
                "rating": [1, 5, 3],
            }
        )
        negative_topics = pd.DataFrame(
            {
                "review_id": ["n1"],
                "topic_id": [2],
                "topic_name": ["Topic 2: driver / cancel"],
            }
        )

        merged = build_vectorstore_module.merge_negative_topics_into_all_reviews(all_reviews, negative_topics)

        negative_row = merged.loc[merged["review_id"].eq("n1")].iloc[0]
        positive_row = merged.loc[merged["review_id"].eq("p1")].iloc[0]
        neutral_row = merged.loc[merged["review_id"].eq("x1")].iloc[0]
        self.assertEqual(negative_row["topic_id"], 2)
        self.assertEqual(negative_row["topic_name"], "Topic 2: driver / cancel")
        self.assertTrue(pd.isna(positive_row["topic_id"]))
        self.assertTrue(pd.isna(positive_row["topic_name"]))
        self.assertTrue(pd.isna(neutral_row["topic_id"]))
        self.assertTrue(pd.isna(neutral_row["topic_name"]))

    def test_build_where_filter_supports_eq_and_in_filters(self):
        self.assertIsNone(build_where_filter(None))
        self.assertEqual(build_where_filter({"sentiment_label": "negative"}), {"sentiment_label": {"$eq": "negative"}})
        self.assertEqual(
            build_where_filter({"topic_id": [1, 3]}),
            {"topic_id": {"$in": [1, 3]}},
        )
        self.assertEqual(
            build_where_filter({"sentiment_label": "negative", "country_code": "in"}),
            {"$and": [{"sentiment_label": {"$eq": "negative"}}, {"country_code": {"$eq": "in"}}]},
        )

    def test_format_query_results_returns_real_review_payloads(self):
        chroma_result = {
            "ids": [["r1", "r2"]],
            "documents": [["driver cancelled ride", "refund payment issue"]],
            "metadatas": [
                [
                    {"review_id": "r1", "rating": 1, "sentiment_label": "negative", "topic_id": 1},
                    {"review_id": "r2", "rating": 2, "sentiment_label": "negative", "topic_name": "Topic 0"},
                ]
            ],
            "distances": [[0.12, 0.34]],
        }

        results = format_query_results(chroma_result)

        self.assertEqual(results[0]["review_id"], "r1")
        self.assertEqual(results[0]["review_description"], "driver cancelled ride")
        self.assertAlmostEqual(results[0]["distance"], 0.12)
        self.assertAlmostEqual(results[0]["similarity"], 0.88)
        self.assertEqual(results[0]["topic_id"], 1)
        self.assertEqual(results[1]["topic_name"], "Topic 0")

    def test_query_reviews_keeps_topic_fields_when_using_cached_embedding_model(self):
        class FakeCollection:
            def query(self, **kwargs):
                self.query_kwargs = kwargs
                return {
                    "ids": [["r1"]],
                    "documents": [["driver cancelled ride"]],
                    "metadatas": [
                        [
                            {
                                "review_id": "r1",
                                "rating": 1,
                                "sentiment_label": "negative",
                                "topic_id": 1,
                                "topic_name": "Topic 1: ride / driver",
                            }
                        ]
                    ],
                    "distances": [[0.12]],
                }

        class FakeClient:
            def get_collection(self, collection_name):
                self.collection_name = collection_name
                return FakeCollection()

        with patch.object(rag_engine_module, "get_chroma_client", return_value=FakeClient()):
            with patch.object(rag_engine_module, "encode_query", return_value=[0.1, 0.2, 0.3]):
                results = rag_engine_module.query_reviews("driver cancelled ride", top_k=1)

        self.assertEqual(results[0]["topic_id"], 1)
        self.assertEqual(results[0]["topic_name"], "Topic 1: ride / driver")
        self.assertIn("topic_id", results[0])
        self.assertIn("topic_name", results[0])

    def test_query_embedding_model_is_cached_between_queries(self):
        class FakeSentenceTransformer:
            load_count = 0

            def __init__(self, model_name):
                FakeSentenceTransformer.load_count += 1
                self.model_name = model_name

            def encode(self, texts, normalize_embeddings, show_progress_bar):
                return [[0.1, 0.2, 0.3]]

        rag_engine_module.reset_query_embedding_model_cache()
        with patch.object(rag_engine_module, "SentenceTransformer", FakeSentenceTransformer):
            first = rag_engine_module.encode_query("driver cancelled ride")
            second = rag_engine_module.encode_query("refund payment issue")

        self.assertEqual(first, [0.1, 0.2, 0.3])
        self.assertEqual(second, [0.1, 0.2, 0.3])
        self.assertEqual(FakeSentenceTransformer.load_count, 1)

    def test_merge_retrieval_metrics_preserves_prior_phase_sections(self):
        existing = {
            "models": {"balanced": {"random_forest": {"macro_f1": 0.6}}},
            "topic_clustering": {"selected_k": 7},
            "outputs": {"figures": {"old": "old.png"}},
        }
        retrieval_payload = {
            "collections": {
                ALL_REVIEWS_COLLECTION: {"document_count": 3578},
                NEGATIVE_REVIEWS_COLLECTION: {"document_count": 1888},
            },
            "outputs": {"report_zh": "reports/rag_retrieval_report_zh.md"},
        }

        merged = merge_retrieval_metrics(existing, retrieval_payload)

        self.assertIn("balanced", merged["models"])
        self.assertEqual(merged["topic_clustering"]["selected_k"], 7)
        self.assertEqual(merged["rag_retrieval"]["collections"][ALL_REVIEWS_COLLECTION]["document_count"], 3578)

    def test_retrieval_report_mentions_no_llm_and_example_queries(self):
        payload = {
            "phase": "Phase 5",
            "embedding_model_name": "sentence-transformers/all-MiniLM-L6-v2",
            "embedding_settings": {"normalize_embeddings": True},
            "persist_directory": "vectorstore/chroma",
            "collections": {
                ALL_REVIEWS_COLLECTION: {
                    "data_source": "data/processed/ola_reviews_labeled.csv",
                    "document_count": 3578,
                    "metadata_fields": ["review_id", "rating"],
                    "negative_topic_metadata_joined": True,
                    "topic_metadata_source": "data/processed/negative_reviews_with_topics.csv",
                    "topic_metadata_review_count": 1888,
                },
                NEGATIVE_REVIEWS_COLLECTION: {
                    "data_source": "data/processed/negative_reviews_with_topics.csv",
                    "document_count": 1888,
                    "metadata_fields": ["review_id", "topic_id"],
                },
            },
            "example_queries": {
                "driver cancelled ride": [
                    {"review_id": "r1", "review_description": "driver cancelled", "distance": 0.1}
                ]
            },
        }
        with tempfile.TemporaryDirectory() as tmp_dir:
            report_path = Path(tmp_dir) / "rag_retrieval_report_zh.md"
            write_retrieval_report_zh(payload, report_path)
            content = report_path.read_text(encoding="utf-8")

        self.assertIn("本阶段只做向量数据库与评论检索层，不做 LLM", content)
        self.assertIn("ola_all_reviews 已补充 negative 评论的 topic metadata", content)
        self.assertIn(ALL_REVIEWS_COLLECTION, content)
        self.assertIn(NEGATIVE_REVIEWS_COLLECTION, content)
        self.assertIn("driver cancelled ride", content)
        self.assertIn("Phase 5.5", content)


if __name__ == "__main__":
    unittest.main()
