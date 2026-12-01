from __future__ import annotations

import csv
import json
import tempfile
import unittest
from pathlib import Path

from src.evaluate_retrieval_v2 import (
    compute_ndcg_at_k,
    compute_query_metrics,
    export_gold_annotation_pool_csv,
    grade_result_relevance,
    load_gold_qrels_from_csv,
    load_v2_ablation_queries,
    run_retrieval_ablation_v2,
    write_ablation_outputs,
)
from src.hybrid_retriever import (
    BM25Index,
    infer_query_metadata_filters,
    reciprocal_rank_fusion,
    retrieve_reviews_v2,
    tokenize_for_bm25,
)
from src.reranker import rerank_candidates, resolve_cross_encoder_model_path


SAMPLE_CORPUS = [
    {
        "review_id": "r_pos_1",
        "review_description": "Good smooth ride experience and very polite driver",
        "rating": 5,
        "sentiment_label": "positive",
        "topic_id": "",
        "topic_name": "",
    },
    {
        "review_id": "r_neg_1",
        "review_description": "Worst experience ride driver cancelled my ride twice",
        "rating": 1,
        "sentiment_label": "negative",
        "topic_id": 1,
        "topic_name": "Topic 1: ride / driver / drivers",
    },
    {
        "review_id": "r_neg_2",
        "review_description": "Wallet postpaid recharge failed and money deducted without refund",
        "rating": 1,
        "sentiment_label": "negative",
        "topic_id": 0,
        "topic_name": "Topic 0: service / bad / customer",
    },
    {
        "review_id": "r_neg_3",
        "review_description": "Unable to sign in OTP verification call error on app login",
        "rating": 1,
        "sentiment_label": "negative",
        "topic_id": 4,
        "topic_name": "Topic 4: app / working / login",
    },
    {
        "review_id": "r_pos_2",
        "review_description": "Easy quick booking app and comfortable clean cab",
        "rating": 5,
        "sentiment_label": "positive",
        "topic_id": "",
        "topic_name": "",
    },
]


class HybridRetrieverV2Tests(unittest.TestCase):
    def test_bm25_tokenizer_preserves_negation_and_domain_tokens(self):
        tokens = tokenize_for_bm25("OTP verification not working, lost ₹2000!")
        self.assertIn("otp", tokens)
        self.assertIn("not", tokens)
        self.assertIn("working", tokens)
        self.assertIn("2000", tokens)

    def test_bm25_index_retrieves_exact_lexical_matches_and_respects_filters(self):
        index = BM25Index(SAMPLE_CORPUS)
        hits = index.search("wallet postpaid recharge failed", top_k=3)
        self.assertTrue(hits)
        self.assertEqual(hits[0]["review_id"], "r_neg_2")
        self.assertGreater(hits[0]["bm25_score"], 0.0)

        pos_only = index.search("ride experience", top_k=5, filters={"sentiment_label": "positive"})
        self.assertTrue(pos_only)
        self.assertTrue(all(item["sentiment_label"] == "positive" for item in pos_only))

    def test_infer_query_metadata_filters_handles_positive_negative_negation_and_scope(self):
        pos = infer_query_metadata_filters("good smooth ride experience", "ola_all_reviews")
        self.assertEqual(pos["filters"], {"sentiment_label": "positive"})
        self.assertEqual(pos["inferred_sentiment"], "positive")

        neg = infer_query_metadata_filters("driver cancelled my ride", "ola_all_reviews")
        self.assertEqual(neg["filters"], {"sentiment_label": "negative"})

        negated = infer_query_metadata_filters("not good ride", "ola_all_reviews")
        self.assertEqual(negated["filters"], {"sentiment_label": "negative"})

        scope_warn = infer_query_metadata_filters("good smooth ride experience", "ola_negative_reviews")
        self.assertEqual(scope_warn["filters"], {})
        self.assertTrue(scope_warn["warnings"])

        neutral = infer_query_metadata_filters("ola app version details", "ola_all_reviews")
        self.assertEqual(neutral["filters"], {})

    def test_reciprocal_rank_fusion_combines_dense_and_bm25_with_provenance(self):
        dense = [
            {"review_id": "r_neg_1", "review_description": "d1", "similarity": 0.90},
            {"review_id": "r_neg_2", "review_description": "d2", "similarity": 0.80},
        ]
        bm25 = [
            {"review_id": "r_neg_2", "review_description": "d2", "bm25_score": 8.5},
            {"review_id": "r_neg_3", "review_description": "d3", "bm25_score": 7.1},
        ]
        fused = reciprocal_rank_fusion(dense, bm25, top_n=5)
        self.assertEqual(fused[0]["review_id"], "r_neg_2")
        self.assertEqual(fused[0]["retrieval_sources"], ["dense", "bm25"])
        self.assertIn("rrf_score", fused[0])
        self.assertEqual(len(fused), 3)

    def test_reranker_reorders_by_scores_and_falls_back_cleanly_on_error(self):
        candidates = [
            {"review_id": "a", "review_description": "irrelevant"},
            {"review_id": "b", "review_description": "best match"},
        ]
        res = rerank_candidates(
            "query",
            candidates,
            top_k=2,
            score_fn=lambda q, docs: [-2.0, 3.5],
        )
        self.assertTrue(res["reranker_applied"])
        self.assertEqual([item["review_id"] for item in res["results"]], ["b", "a"])
        self.assertGreater(res["results"][0]["rerank_score"], 0.9)
        self.assertEqual(res["results"][0]["pre_rerank_rank"], 2)

        def failing_scorer(q, docs):
            raise RuntimeError("offline model missing")

        fallback = rerank_candidates(
            "query",
            candidates,
            top_k=2,
            score_fn=failing_scorer,
            fallback_on_error=True,
        )
        self.assertFalse(fallback["reranker_applied"])
        self.assertEqual([item["review_id"] for item in fallback["results"]], ["a", "b"])
        self.assertTrue(fallback["warnings"])

    def test_resolve_cross_encoder_model_path_uses_local_hf_snapshot(self):
        with tempfile.TemporaryDirectory() as tmp:
            cache = Path(tmp)
            snap = cache / "hub" / "models--cross-encoder--ms-marco-MiniLM-L-6-v2" / "snapshots" / "abc123"
            snap.mkdir(parents=True)
            (snap / "config.json").write_text("{}", encoding="utf-8")
            refs = cache / "hub" / "models--cross-encoder--ms-marco-MiniLM-L-6-v2" / "refs"
            refs.mkdir(parents=True)
            (refs / "main").write_text("abc123", encoding="utf-8")

            resolved = resolve_cross_encoder_model_path(
                "cross-encoder/ms-marco-MiniLM-L-6-v2",
                hf_cache_dir=cache,
            )
            self.assertEqual(Path(resolved), snap)

    def test_retrieve_reviews_v2_runs_all_four_strategies_with_injected_backends(self):
        index = BM25Index(SAMPLE_CORPUS)

        def fake_dense(question, collection_name="ola_all_reviews", top_k=5, filters=None):
            rows = [r for r in SAMPLE_CORPUS if not filters or r["sentiment_label"] == filters.get("sentiment_label")]
            # Deliberately place negative ride review first when unfiltered to simulate polarity flip
            rows = sorted(rows, key=lambda r: 0 if r["review_id"] == "r_neg_1" else 1)
            return [dict(r, similarity=0.8 - 0.05 * i) for i, r in enumerate(rows[:top_k])]

        def fake_bm25(question, collection_name="ola_all_reviews", top_k=20, filters=None):
            return index.search(question, top_k=top_k, filters=filters)

        def fake_rerank(question, docs):
            return [2.5 if "good" in d.lower() or "easy" in d.lower() else -1.0 for d in docs]

        dense_out = retrieve_reviews_v2(
            "good smooth ride experience",
            strategy="dense",
            top_k=2,
            dense_search_fn=fake_dense,
        )
        self.assertEqual(dense_out["results"][0]["review_id"], "r_neg_1")

        full_out = retrieve_reviews_v2(
            "good smooth ride experience",
            strategy="hybrid_rerank_filter",
            top_k=2,
            dense_search_fn=fake_dense,
            bm25_search_fn=fake_bm25,
            rerank_score_fn=fake_rerank,
        )
        self.assertEqual(full_out["applied_filters"], {"sentiment_label": "positive"})
        self.assertTrue(full_out["reranker_applied"])
        self.assertEqual(full_out["results"][0]["review_id"], "r_pos_1")
        self.assertTrue(all(r["sentiment_label"] == "positive" for r in full_out["results"]))

    def test_ndcg_gold_qrels_and_ablation_runner(self):
        self.assertAlmostEqual(compute_ndcg_at_k([2, 2, 2, 2, 2], k=5), 1.0)
        self.assertAlmostEqual(compute_ndcg_at_k([0, 0, 0, 0, 0], k=5), 0.0)
        self.assertGreater(compute_ndcg_at_k([2, 1, 0], k=3), compute_ndcg_at_k([0, 1, 2], k=3))

        queries = load_v2_ablation_queries()
        self.assertEqual(len(queries), 36)

        q0 = queries[10]  # q11_good_ride_experience
        gold = {q0["query_id"]: {"r_pos_1": 2, "r_neg_1": 0}}
        graded = grade_result_relevance(q0, SAMPLE_CORPUS[0], "ola_all_reviews", gold_qrels=gold)
        self.assertEqual(graded["label_source"], "human_gold")
        self.assertEqual(graded["grade"], 2)
        self.assertTrue(graded["is_relevant"])

        metrics = compute_query_metrics(
            [
                {"rank": 1, "grade": 2, "is_relevant": True, "polarity_match": True},
                {"rank": 2, "grade": 0, "is_relevant": False, "polarity_match": False},
            ]
        )
        self.assertEqual(metrics["mrr"], 1.0)
        self.assertEqual(metrics["top1_polarity_flip"], 0.0)

        index = BM25Index(SAMPLE_CORPUS)
        mini_queries = [queries[0], queries[10]]

        def fake_dense(question, collection_name="ola_all_reviews", top_k=5, filters=None):
            rows = [r for r in SAMPLE_CORPUS if not filters or r["sentiment_label"] == filters.get("sentiment_label")]
            return [dict(r, similarity=0.75) for r in rows[:top_k]]

        def fake_bm25(question, collection_name="ola_all_reviews", top_k=20, filters=None):
            return index.search(question, top_k=top_k, filters=filters)

        payload = run_retrieval_ablation_v2(
            mini_queries,
            collection_name="ola_all_reviews",
            top_k=2,
            dense_search_fn=fake_dense,
            bm25_search_fn=fake_bm25,
            rerank_score_fn=lambda q, docs: [1.0 for _ in docs],
        )
        self.assertEqual(payload["query_count"], 2)
        self.assertFalse(payload["is_human_gold_benchmark"])
        self.assertEqual(set(payload["summary_by_strategy"].keys()), {
            "dense",
            "hybrid",
            "hybrid_rerank",
            "hybrid_rerank_filter",
        })

        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            jpath = tmp_dir / "ablation.json"
            mpath = tmp_dir / "ablation.md"
            cpath = tmp_dir / "pool.csv"
            write_ablation_outputs(payload, json_path=jpath, report_path=mpath, pool_csv_path=cpath)
            self.assertTrue(jpath.exists())
            self.assertTrue(mpath.exists())
            self.assertTrue(cpath.exists())

            # Simulate user filling human_relevance_grade in CSV
            with cpath.open("r", encoding="utf-8-sig", newline="") as read_handle:
                rows = list(csv.DictReader(read_handle))
            rows[0]["human_relevance_grade"] = "2"
            with cpath.open("w", encoding="utf-8-sig", newline="") as handle:
                writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
                writer.writeheader()
                writer.writerows(rows)

            parsed_qrels = load_gold_qrels_from_csv(cpath)
            self.assertEqual(sum(len(v) for v in parsed_qrels.values()), 1)


if __name__ == "__main__":
    unittest.main()
