import json
import sys
import tempfile
import unittest
from pathlib import Path


ROOT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT_DIR))

from src.run_real_api_summary_examples import (
    REAL_API_EXAMPLE_QUERIES,
    build_real_api_payload,
    build_real_api_summary_example,
    merge_real_api_summary_metrics,
    redacts_secrets,
    run_connectivity_preflight,
    write_real_api_summary_examples,
    write_real_api_summary_validation_report_zh,
)


SAMPLE_CONFIG = {
    "provider": "openai_compatible",
    "api_key": "fake-real-secret-value",
    "base_url": "https://api.deepseek.com",
    "model": "deepseek-v4-pro",
    "temperature": 0.0,
    "timeout_seconds": 30.0,
    "max_retries": 2,
}

SAMPLE_REVIEWS = [
    {
        "review_id": "r1",
        "review_description": "Driver cancelled the ride.",
        "sentiment_label": "negative",
        "rating": 1,
        "similarity": 0.91,
    },
    {
        "review_id": "r2",
        "review_description": "Good ride experience.",
        "sentiment_label": "positive",
        "rating": 5,
        "similarity": 0.82,
    },
]


def fake_api_summary(query, retrieved_reviews, mode="api", api_source="deepseek"):
    return {
        "query": query,
        "generation_mode": "api",
        "generated_summary": "Based only on r1, the retrieved evidence reports a driver cancellation.",
        "evidence_used": [retrieved_reviews[0]],
        "limitations": ["Only the retrieved top-k reviews are used."],
        "warnings": ["external API test fixture"],
        "api_source": api_source,
        "external_api_called": True,
        "grounding_checks": {
            "evidence_count": len(retrieved_reviews),
            "evidence_used_count": 1,
            "unsupported_claims_detected": False,
            "api_called": True,
            "fallback_to_mock": False,
            "parse_error": False,
            "invalid_evidence_ids": [],
        },
    }


class RealAPISummaryExampleTests(unittest.TestCase):
    def test_fixed_query_set_uses_three_expected_queries(self):
        queries = [item["query"] for item in REAL_API_EXAMPLE_QUERIES]

        self.assertEqual(
            queries,
            [
                "driver cancelled my ride",
                "refund payment issue extra charge",
                "good smooth ride experience",
            ],
        )

    def test_preflight_models_success_confirms_model_without_leaking_key(self):
        result = run_connectivity_preflight(
            SAMPLE_CONFIG,
            env_file_exists=True,
            model_list_fn=lambda config: ["deepseek-v4-flash", "deepseek-v4-pro"],
            minimal_chat_check_fn=lambda config: {"success": True},
        )
        encoded = json.dumps(result, ensure_ascii=False)

        self.assertTrue(result["can_run_examples"])
        self.assertTrue(result["models_check"]["success"])
        self.assertTrue(result["models_check"]["model_available"])
        self.assertNotIn(SAMPLE_CONFIG["api_key"], encoded)

    def test_preflight_models_failure_falls_back_to_minimal_chat_check(self):
        result = run_connectivity_preflight(
            SAMPLE_CONFIG,
            env_file_exists=True,
            model_list_fn=lambda config: (_ for _ in ()).throw(RuntimeError("models endpoint down")),
            minimal_chat_check_fn=lambda config: {"success": True, "parse_success": True},
        )

        self.assertTrue(result["can_run_examples"])
        self.assertFalse(result["models_check"]["success"])
        self.assertTrue(result["minimal_chat_check"]["attempted"])
        self.assertTrue(result["minimal_chat_check"]["success"])

    def test_model_unavailable_does_not_auto_change_model_name(self):
        result = run_connectivity_preflight(
            SAMPLE_CONFIG,
            env_file_exists=True,
            model_list_fn=lambda config: ["deepseek-v4-flash"],
            minimal_chat_check_fn=lambda config: {"success": True},
        )

        self.assertFalse(result["can_run_examples"])
        self.assertEqual(result["model"], "deepseek-v4-pro")
        self.assertTrue(any("deepseek-v4-pro" in error for error in result["errors"]))

    def test_build_example_parses_fake_real_api_response_and_runs_quality_guard(self):
        example = build_real_api_summary_example(
            REAL_API_EXAMPLE_QUERIES[0],
            SAMPLE_CONFIG,
            retrieval_fn=lambda query, collection_name="ola_all_reviews", top_k=5, filters=None: SAMPLE_REVIEWS,
            summarizer_fn=fake_api_summary,
        )

        self.assertEqual(example["generation_mode"], "api")
        self.assertTrue(example["external_api_called"])
        self.assertEqual(example["model"], "deepseek-v4-pro")
        self.assertTrue(example["api_key_present"])
        self.assertIn("quality_guard_result", example)
        self.assertTrue(example["quality_guard_result"]["citation_valid"])

    def test_parse_failure_or_fallback_is_recorded_without_crashing(self):
        def fallback_summary(query, retrieved_reviews, mode="api", api_source="deepseek"):
            return {
                "query": query,
                "generation_mode": "mock",
                "generated_summary": "",
                "evidence_used": retrieved_reviews,
                "limitations": ["API parse failed; fallback to mock."],
                "warnings": ["parse failure"],
                "grounding_checks": {
                    "evidence_count": len(retrieved_reviews),
                    "evidence_used_count": len(retrieved_reviews),
                    "unsupported_claims_detected": False,
                    "api_called": True,
                    "fallback_to_mock": True,
                    "parse_error": True,
                    "invalid_evidence_ids": [],
                },
            }

        example = build_real_api_summary_example(
            REAL_API_EXAMPLE_QUERIES[0],
            SAMPLE_CONFIG,
            retrieval_fn=lambda query, collection_name="ola_all_reviews", top_k=5, filters=None: SAMPLE_REVIEWS,
            summarizer_fn=fallback_summary,
        )

        self.assertEqual(example["generation_mode"], "mock")
        self.assertTrue(example["grounding_checks"]["parse_error"])
        self.assertTrue(example["grounding_checks"]["fallback_to_mock"])
        self.assertTrue(example["external_api_called"])

    def test_output_files_do_not_include_api_key_or_env_content(self):
        payload = build_real_api_payload(
            examples=[
                build_real_api_summary_example(
                    REAL_API_EXAMPLE_QUERIES[0],
                    SAMPLE_CONFIG,
                    retrieval_fn=lambda query, collection_name="ola_all_reviews", top_k=5, filters=None: SAMPLE_REVIEWS,
                    summarizer_fn=fake_api_summary,
                )
            ],
            preflight={
                "can_run_examples": True,
                "api_key_present": True,
                "env_file_present": True,
                "models_check": {"success": True, "model_available": True},
                "minimal_chat_check": {"attempted": False},
                "warnings": [],
                "errors": [],
            },
            config=SAMPLE_CONFIG,
        )

        with tempfile.TemporaryDirectory() as tmp_dir:
            json_path = Path(tmp_dir) / "real_api_summary_examples.json"
            report_path = Path(tmp_dir) / "real_api_summary_validation_report_zh.md"
            write_real_api_summary_examples(payload, json_path)
            write_real_api_summary_validation_report_zh(payload, report_path)
            combined = json_path.read_text(encoding="utf-8") + report_path.read_text(encoding="utf-8")

        self.assertNotIn(SAMPLE_CONFIG["api_key"], combined)
        self.assertNotIn("LLM_" + "API_KEY=", combined)
        self.assertNotIn(".env " + "contents", combined)
        self.assertTrue(redacts_secrets(payload, [SAMPLE_CONFIG["api_key"]]))

    def test_quality_guard_flags_invalid_evidence_unsupported_claim_and_mixed_risk(self):
        mixed_reviews = [
            {"review_id": "r1", "review_description": "Bad ride.", "sentiment_label": "negative"},
            {"review_id": "r2", "review_description": "Good ride.", "sentiment_label": "positive"},
        ]

        def risky_summary(query, retrieved_reviews, mode="api", api_source="deepseek"):
            return {
                "query": query,
                "generation_mode": "api",
                "generated_summary": "Most users always have this issue.",
                "evidence_used": [{"review_id": "missing"}],
                "limitations": ["Only top-k evidence."],
                "warnings": [],
                "external_api_called": True,
                "grounding_checks": {
                    "evidence_count": len(retrieved_reviews),
                    "evidence_used_count": 1,
                    "unsupported_claims_detected": True,
                    "api_called": True,
                    "fallback_to_mock": False,
                    "parse_error": False,
                    "invalid_evidence_ids": ["missing"],
                },
            }

        example = build_real_api_summary_example(
            REAL_API_EXAMPLE_QUERIES[2],
            SAMPLE_CONFIG,
            retrieval_fn=lambda query, collection_name="ola_all_reviews", top_k=5, filters=None: mixed_reviews,
            summarizer_fn=risky_summary,
        )
        guard = example["quality_guard_result"]

        self.assertFalse(guard["citation_valid"])
        self.assertTrue(guard["unsupported_claims"]["has_high_risk_unsupported_claim"])
        self.assertTrue(guard["mixed_evidence_check"]["is_mixed_evidence"])
        self.assertTrue(guard["mixed_evidence_check"]["positive_query_top1_mismatch"])

    def test_metrics_merge_preserves_prior_phase_payloads(self):
        existing = {
            "grounded_rag_summary_layer": {"phase": "Phase 6"},
            "openai_compatible_api_mode": {"phase": "Phase 6.5"},
            "summary_quality_evaluation": {"phase": "Phase 6.6"},
            "outputs": {"summary_quality_evaluation": {"report_zh": "reports/summary_quality_evaluation_report_zh.md"}},
        }
        payload = build_real_api_payload(
            examples=[],
            preflight={
                "can_run_examples": False,
                "api_key_present": True,
                "env_file_present": True,
                "models_check": {"success": False},
                "minimal_chat_check": {"attempted": True, "success": False},
                "warnings": ["connectivity failed"],
                "errors": ["no examples generated"],
            },
            config=SAMPLE_CONFIG,
        )

        merged = merge_real_api_summary_metrics(existing, payload)

        self.assertIn("grounded_rag_summary_layer", merged)
        self.assertIn("openai_compatible_api_mode", merged)
        self.assertIn("summary_quality_evaluation", merged)
        self.assertIn("real_api_summary_validation", merged)
        self.assertEqual(merged["summary_quality_evaluation"]["phase"], "Phase 6.6")

    def test_gitignore_excludes_env_but_allows_env_example(self):
        gitignore = (ROOT_DIR / ".gitignore").read_text(encoding="utf-8").splitlines()
        self.assertIn(".env", gitignore)
        self.assertIn("!.env.example", gitignore)
        self.assertTrue((ROOT_DIR / ".env.example").exists())

    def test_source_does_not_import_agent_or_streamlit(self):
        source = (ROOT_DIR / "src" / "run_real_api_summary_examples.py").read_text(encoding="utf-8")
        import_lines = [
            line.strip().lower()
            for line in source.splitlines()
            if line.strip().startswith(("import ", "from "))
        ]
        combined = "\n".join(import_lines)

        self.assertNotIn("streamlit", combined)
        self.assertNotIn("agentexecutor", combined)
        self.assertNotIn("agent_tools", combined)


if __name__ == "__main__":
    unittest.main()
