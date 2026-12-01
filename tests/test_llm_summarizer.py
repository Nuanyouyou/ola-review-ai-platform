import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch


ROOT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT_DIR))

from src.llm_summarizer import (
    build_grounded_prompt_messages,
    merge_grounded_summary_metrics,
    summarize_reviews,
    write_llm_summary_report_zh,
)


SAMPLE_REVIEWS = [
    {
        "review_id": "r1",
        "review_description": "Driver cancelled the ride and charged extra money.",
        "rating": 1,
        "sentiment_label": "negative",
        "topic_id": 1,
        "topic_name": "Topic 1: ride / driver / drivers",
        "similarity": 0.91,
    },
    {
        "review_id": "r2",
        "review_description": "Customer support did not help with refund.",
        "rating": 1,
        "sentiment_label": "negative",
        "topic_id": 3,
        "topic_name": "Topic 3: customer / refund / support",
        "similarity": 0.84,
    },
]


class LLMSummarizerTests(unittest.TestCase):
    def test_mock_summary_is_default_and_does_not_read_api_key(self):
        with patch.dict(os.environ, {"LLM_API_KEY": "secret"}, clear=False), patch(
            "src.llm_summarizer.load_llm_api_config"
        ) as load_config:
            result = summarize_reviews("driver cancellation refund issue", SAMPLE_REVIEWS)

        load_config.assert_not_called()
        self.assertEqual(result["generation_mode"], "mock")
        self.assertFalse(result["grounding_checks"]["api_called"])
        self.assertFalse(result["grounding_checks"]["unsupported_claims_detected"])
        self.assertIn("mock", result["warnings"][0].lower())

    def test_no_evidence_returns_limitations_without_business_claim(self):
        result = summarize_reviews("why are users angry", [])

        self.assertEqual(result["generated_summary"], "")
        self.assertEqual(result["evidence_used"], [])
        self.assertEqual(result["grounding_checks"]["evidence_count"], 0)
        self.assertEqual(result["grounding_checks"]["evidence_used_count"], 0)
        self.assertTrue(result["limitations"])
        self.assertIn("没有检索到可用评论证据", result["limitations"][0])

    def test_evidence_used_is_subset_of_retrieved_reviews(self):
        result = summarize_reviews("driver cancellation refund issue", SAMPLE_REVIEWS, max_evidence=1)
        allowed_ids = {review["review_id"] for review in SAMPLE_REVIEWS}
        used_ids = {review["review_id"] for review in result["evidence_used"]}

        self.assertTrue(used_ids)
        self.assertTrue(used_ids.issubset(allowed_ids))
        self.assertLessEqual(len(result["evidence_used"]), 1)
        self.assertIn("r1", result["generated_summary"])
        self.assertIn("rating=1", result["generated_summary"])

    def test_grounding_checks_and_limitations_are_always_present(self):
        result = summarize_reviews("driver cancellation refund issue", SAMPLE_REVIEWS)

        self.assertIn("limitations", result)
        self.assertIn("grounding_checks", result)
        self.assertIn("evidence_count", result["grounding_checks"])
        self.assertIn("evidence_used_count", result["grounding_checks"])
        self.assertEqual(result["grounding_checks"]["evidence_count"], 2)
        self.assertEqual(result["grounding_checks"]["evidence_used_count"], len(result["evidence_used"]))

    def test_positive_majority_outputs_positive_feedback_and_selects_positive_evidence(self):
        reviews = [
            {
                "review_id": "n1",
                "review_description": "Bad ride experience.",
                "rating": 1,
                "sentiment_label": "negative",
                "topic_name": "Topic 1: ride / driver / drivers",
            },
            {
                "review_id": "p1",
                "review_description": "Good and smooth ride experience.",
                "rating": 5,
                "sentiment_label": "positive",
                "topic_name": "",
            },
            {
                "review_id": "p2",
                "review_description": "Driver was polite and the trip was smooth.",
                "rating": 5,
                "sentiment_label": "positive",
                "topic_name": None,
            },
        ]

        result = summarize_reviews("good smooth ride experience", reviews)

        self.assertIn("体验亮点", result["generated_summary"])
        self.assertNotIn("主要抱怨点", result["generated_summary"])
        self.assertIn("review_id=p1", result["generated_summary"])
        self.assertIn("sentiment=positive", result["generated_summary"])

    def test_negative_majority_outputs_pain_point_and_selects_negative_evidence(self):
        reviews = [
            {
                "review_id": "p1",
                "review_description": "Cancellation fee was charged incorrectly.",
                "rating": 5,
                "sentiment_label": "positive",
                "topic_name": "",
            },
            {
                "review_id": "n1",
                "review_description": "Refund was not received and customer support did not help.",
                "rating": 1,
                "sentiment_label": "negative",
                "topic_name": "Topic 3: customer / refund / support",
            },
            {
                "review_id": "n2",
                "review_description": "Extra charge issue and payment problem.",
                "rating": 1,
                "sentiment_label": "negative",
                "topic_name": "Topic 3: customer / refund / support",
            },
        ]

        result = summarize_reviews("refund payment issue extra charge", reviews)

        self.assertIn("主要抱怨点", result["generated_summary"])
        self.assertNotIn("体验亮点", result["generated_summary"])
        self.assertIn("review_id=n1", result["generated_summary"])
        self.assertIn("sentiment=negative", result["generated_summary"])

    def test_equal_positive_and_negative_counts_outputs_mixed_signal(self):
        reviews = [
            {
                "review_id": "n1",
                "review_description": "Bad app experience.",
                "rating": 1,
                "sentiment_label": "negative",
                "topic_name": "Topic 5: app / worst app / worst",
            },
            {
                "review_id": "p1",
                "review_description": "Good app and smooth booking.",
                "rating": 5,
                "sentiment_label": "positive",
                "topic_name": "Topic 5: app / worst app / worst",
            },
        ]

        result = summarize_reviews("app experience", reviews)

        self.assertIn("证据呈现正负混合", result["generated_summary"])
        self.assertIn("排序不佳风险", result["generated_summary"])
        self.assertIn("review_id=n1", result["generated_summary"])

    def test_unknown_topic_is_not_reported_as_primary_topic(self):
        reviews = [
            {
                "review_id": "p1",
                "review_description": "Good ride.",
                "rating": 5,
                "sentiment_label": "positive",
                "topic_name": "",
            },
            {
                "review_id": "p2",
                "review_description": "Smooth trip.",
                "rating": 5,
                "sentiment_label": "positive",
                "topic_name": "unknown topic",
            },
        ]

        result = summarize_reviews("good ride", reviews)

        self.assertIn("本次 evidence 没有稳定 topic metadata", result["generated_summary"])
        self.assertNotIn("主要围绕 unknown topic", result["generated_summary"])

    def test_api_mode_without_key_does_not_crash_or_call_external_api(self):
        with patch.dict(os.environ, {}, clear=True):
            result = summarize_reviews("driver cancellation refund issue", SAMPLE_REVIEWS, mode="api")

        self.assertEqual(result["generation_mode"], "mock")
        self.assertFalse(result["grounding_checks"]["api_called"])
        self.assertTrue(any("API" in warning or "api" in warning for warning in result["warnings"]))

    def test_prompt_messages_contain_grounding_constraints(self):
        messages = build_grounded_prompt_messages("driver cancellation refund issue", SAMPLE_REVIEWS)
        prompt_text = json.dumps(messages, ensure_ascii=False)

        self.assertIn("only use provided evidence", prompt_text.lower())
        self.assertIn("不要编造", prompt_text)
        self.assertIn("review_id", prompt_text)
        self.assertIn("r1", prompt_text)

    def test_metrics_merge_preserves_existing_retrieval_metrics(self):
        existing = {
            "rag_retrieval": {"collections": {"ola_all_reviews": {"document_count": 3578}}},
            "rag_retrieval_evaluation": {"query_count": 18},
            "outputs": {"rag_retrieval": {"report_zh": "reports/rag_retrieval_report_zh.md"}},
        }
        payload = {"phase": "Phase 6", "example_count": 5, "outputs": {"examples_json": "reports/rag_summary_examples.json"}}

        merged = merge_grounded_summary_metrics(existing, payload)

        self.assertIn("rag_retrieval", merged)
        self.assertIn("rag_retrieval_evaluation", merged)
        self.assertIn("grounded_rag_summary_layer", merged)
        self.assertEqual(merged["rag_retrieval_evaluation"]["query_count"], 18)
        self.assertEqual(merged["grounded_rag_summary_layer"]["example_count"], 5)

    def test_report_states_mock_limits_and_future_phases_not_completed(self):
        payload = {
            "phase": "Phase 6",
            "examples": [
                {
                    "query": "driver cancelled my ride",
                    "collection_name": "ola_all_reviews",
                    "top_k": 5,
                    "retrieved_reviews": SAMPLE_REVIEWS[:1],
                    "summary": summarize_reviews("driver cancelled my ride", SAMPLE_REVIEWS[:1]),
                    "generation_mode": "mock",
                    "limitations": ["仅基于本次 top-k 检索评论。"],
                    "warnings": ["mock mode"],
                }
            ],
            "outputs": {},
        }
        with tempfile.TemporaryDirectory() as tmp_dir:
            report_path = Path(tmp_dir) / "llm_summary_report_zh.md"
            write_llm_summary_report_zh(payload, report_path)
            content = report_path.read_text(encoding="utf-8")

        self.assertIn("当前完成的是 grounded summary layer", content)
        self.assertIn("当前不是完整 Agent", content)
        self.assertIn("当前不是 Streamlit Dashboard", content)
        self.assertIn("mock mode 不等于真实 LLM API 效果", content)
        self.assertNotIn("Agent 已完成", content)
        self.assertNotIn("Streamlit Dashboard 已完成", content)


if __name__ == "__main__":
    unittest.main()
