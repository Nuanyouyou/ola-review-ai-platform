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
    merge_openai_compatible_api_metrics,
    parse_api_summary_response,
    summarize_reviews,
    write_llm_summary_report_zh,
)
from src.rag_pipeline import run_grounded_rag_summary


SAMPLE_REVIEWS = [
    {
        "review_id": "r1",
        "review_description": "Driver cancelled the ride and charged extra money.",
        "rating": 1,
        "sentiment_label": "negative",
        "topic_name": "Topic 1: ride / driver / drivers",
        "similarity": 0.91,
    },
    {
        "review_id": "r2",
        "review_description": "Customer support did not help with refund.",
        "rating": 1,
        "sentiment_label": "negative",
        "topic_name": "Topic 3: customer / refund / support",
        "similarity": 0.84,
    },
]


class FakeAPIClient:
    def __init__(self, response_text):
        self.response_text = response_text
        self.calls = []

    def __call__(self, messages, config):
        self.calls.append({"messages": messages, "config": config})
        return self.response_text


class LLMSummarizerAPIModeTests(unittest.TestCase):
    def test_mock_mode_remains_default(self):
        result = summarize_reviews("driver cancellation refund issue", SAMPLE_REVIEWS)

        self.assertEqual(result["generation_mode"], "mock")
        self.assertFalse(result["grounding_checks"]["api_called"])
        self.assertFalse(result["grounding_checks"]["fallback_to_mock"])
        self.assertEqual(result["grounding_checks"]["invalid_evidence_ids"], [])

    def test_api_mode_without_key_falls_back_to_mock_without_crashing(self):
        with patch.dict(os.environ, {}, clear=True):
            result = summarize_reviews("driver cancellation refund issue", SAMPLE_REVIEWS, mode="api")

        self.assertEqual(result["generation_mode"], "mock")
        self.assertFalse(result["grounding_checks"]["api_called"])
        self.assertTrue(result["grounding_checks"]["fallback_to_mock"])
        self.assertFalse(result["grounding_checks"]["parse_error"])
        self.assertTrue(any("API key" in warning or "api key" in warning.lower() for warning in result["warnings"]))

    def test_api_mode_uses_fake_client_without_external_api_call(self):
        fake_payload = {
            "generated_summary": "API summary based on r1 and r2.",
            "evidence_used": [{"review_id": "r1"}, {"review_id": "r2"}],
            "limitations": ["Only based on provided top-k evidence."],
            "warnings": ["fake client response"],
        }
        fake_client = FakeAPIClient(json.dumps(fake_payload))

        result = summarize_reviews(
            "driver cancellation refund issue",
            SAMPLE_REVIEWS,
            mode="api",
            api_client=fake_client,
            api_source="fake_client",
        )

        self.assertEqual(len(fake_client.calls), 1)
        self.assertEqual(result["generation_mode"], "api")
        self.assertEqual(result["api_source"], "fake_client")
        self.assertFalse(result["external_api_called"])
        self.assertTrue(result["grounding_checks"]["api_called"])
        self.assertFalse(result["grounding_checks"]["fallback_to_mock"])
        self.assertEqual([item["review_id"] for item in result["evidence_used"]], ["r1", "r2"])

    def test_api_prompt_contains_evidence_only_constraints(self):
        messages = build_grounded_prompt_messages("driver cancellation refund issue", SAMPLE_REVIEWS)
        prompt_text = json.dumps(messages, ensure_ascii=False).lower()

        self.assertIn("only use provided evidence", prompt_text)
        self.assertIn("不要编造", prompt_text)
        self.assertIn("不要编造评论", prompt_text)
        self.assertIn("不要编造全局比例", prompt_text)
        self.assertIn("review_id", prompt_text)
        self.assertIn("mixed evidence", prompt_text)
        self.assertIn("ranking risk", prompt_text)
        self.assertIn("top-1 may not represent the whole top-k", prompt_text)
        self.assertIn("warnings", prompt_text)
        self.assertIn("limitations", prompt_text)

    def test_parse_api_response_supports_plain_json_and_markdown_fence(self):
        plain = parse_api_summary_response('{"generated_summary": "ok", "evidence_used": []}')
        fenced = parse_api_summary_response(
            '```json\n{"generated_summary": "from fence", "evidence_used": []}\n```'
        )

        self.assertEqual(plain["generated_summary"], "ok")
        self.assertEqual(fenced["generated_summary"], "from fence")

    def test_parse_failure_falls_back_to_mock_with_warning(self):
        fake_client = FakeAPIClient("not json at all")

        result = summarize_reviews(
            "driver cancellation refund issue",
            SAMPLE_REVIEWS,
            mode="api",
            api_client=fake_client,
            api_source="fake_client",
        )

        self.assertEqual(result["generation_mode"], "mock")
        self.assertTrue(result["grounding_checks"]["api_called"])
        self.assertTrue(result["grounding_checks"]["fallback_to_mock"])
        self.assertTrue(result["grounding_checks"]["parse_error"])
        self.assertTrue(any("parse" in warning.lower() for warning in result["warnings"]))

    def test_invalid_review_ids_are_removed_and_recorded(self):
        fake_payload = {
            "generated_summary": "API summary references one invalid review.",
            "evidence_used": [{"review_id": "r1"}, {"review_id": "missing-review"}],
            "limitations": [],
            "warnings": [],
        }
        fake_client = FakeAPIClient(json.dumps(fake_payload))

        result = summarize_reviews(
            "driver cancellation refund issue",
            SAMPLE_REVIEWS,
            mode="api",
            api_client=fake_client,
            api_source="fake_client",
        )

        self.assertEqual([item["review_id"] for item in result["evidence_used"]], ["r1"])
        self.assertEqual(result["grounding_checks"]["invalid_evidence_ids"], ["missing-review"])
        self.assertTrue(any("invalid" in warning.lower() for warning in result["warnings"]))

    def test_empty_evidence_does_not_call_api_client_or_generate_claim(self):
        fake_client = FakeAPIClient('{"generated_summary": "should not be used"}')

        result = summarize_reviews("why are users angry", [], mode="api", api_client=fake_client)

        self.assertEqual(len(fake_client.calls), 0)
        self.assertEqual(result["generated_summary"], "")
        self.assertEqual(result["generation_mode"], "mock")
        self.assertFalse(result["grounding_checks"]["api_called"])
        self.assertTrue(result["limitations"])

    def test_pipeline_structure_is_stable_in_api_mode_with_fake_client(self):
        fake_client = FakeAPIClient(
            json.dumps(
                {
                    "generated_summary": "API summary based on r1.",
                    "evidence_used": [{"review_id": "r1"}],
                    "limitations": ["Only provided evidence."],
                    "warnings": [],
                }
            )
        )

        result = run_grounded_rag_summary(
            "driver cancelled my ride",
            generation_mode="api",
            retrieval_fn=lambda query, collection_name="ola_all_reviews", top_k=5, filters=None: SAMPLE_REVIEWS,
            summarizer_kwargs={"api_client": fake_client, "api_source": "fake_client"},
        )

        self.assertEqual(result["generation_mode"], "api")
        self.assertIn("retrieved_reviews", result)
        self.assertIn("summary", result)
        self.assertEqual(result["summary"]["api_source"], "fake_client")
        self.assertFalse(result["summary"]["external_api_called"])

    def test_openai_api_metrics_merge_preserves_prior_phase_payloads(self):
        existing = {
            "rag_retrieval": {"collections": {"ola_all_reviews": {"document_count": 3578}}},
            "rag_retrieval_evaluation": {"query_count": 18},
            "grounded_rag_summary_layer": {"revision": "Phase 6.1"},
            "outputs": {"grounded_rag_summary_layer": {"report_zh": "reports/llm_summary_report_zh.md"}},
        }
        payload = {
            "phase": "Phase 6.5",
            "default_mode": "mock",
            "api_mode_supported": True,
            "external_api_called": False,
            "fake_client_tested": True,
            "fallback_to_mock_supported": True,
        }

        merged = merge_openai_compatible_api_metrics(existing, payload)

        self.assertIn("rag_retrieval", merged)
        self.assertIn("rag_retrieval_evaluation", merged)
        self.assertIn("grounded_rag_summary_layer", merged)
        self.assertIn("openai_compatible_api_mode", merged)
        self.assertEqual(merged["grounded_rag_summary_layer"]["revision"], "Phase 6.1")
        self.assertTrue(merged["openai_compatible_api_mode"]["api_mode_supported"])

    def test_report_documents_api_mode_as_optional_not_agent_or_dashboard(self):
        payload = {
            "phase": "Phase 6",
            "examples": [
                {
                    "query": "driver cancelled my ride",
                    "collection_name": "ola_all_reviews",
                    "top_k": 5,
                    "retrieved_reviews": SAMPLE_REVIEWS,
                    "summary": summarize_reviews("driver cancelled my ride", SAMPLE_REVIEWS),
                    "generation_mode": "mock",
                    "limitations": ["Only top-k evidence."],
                    "warnings": ["mock mode"],
                }
            ],
            "outputs": {},
        }

        with tempfile.TemporaryDirectory() as tmp_dir:
            report_path = Path(tmp_dir) / "llm_summary_report_zh.md"
            write_llm_summary_report_zh(payload, report_path)
            content = report_path.read_text(encoding="utf-8")

        self.assertIn("Phase 6.5 OpenAI-compatible API Mode", content)
        self.assertIn("API mode 是可选能力", content)
        self.assertIn("默认仍然是 mock", content)
        self.assertIn("fake client 用于测试 API path", content)
        self.assertIn("本阶段没有真实外部 API 调用", content)
        self.assertIn("当前不是完整 Agent", content)
        self.assertIn("当前不是 Streamlit Dashboard", content)
        self.assertNotIn("API mode 是默认必需能力", content)
        self.assertNotIn("Dashboard 已完成", content)


if __name__ == "__main__":
    unittest.main()
