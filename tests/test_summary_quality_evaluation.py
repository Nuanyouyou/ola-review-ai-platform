import json
import sys
import tempfile
import unittest
from pathlib import Path


ROOT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT_DIR))

from src.evaluate_summary_quality import (
    evaluate_example,
    evaluate_summary_examples,
    load_summary_examples,
    merge_summary_quality_metrics,
    write_summary_quality_report_zh,
    write_summary_quality_results,
)


def make_example(
    *,
    query="driver cancelled my ride",
    generated_summary="Based on the provided top-k evidence, review r1 reports a driver cancellation.",
    evidence_used=None,
    retrieved_reviews=None,
    limitations=None,
    warnings=None,
    grounding_checks=None,
    generation_mode="mock",
    external_api_called=False,
):
    retrieved_reviews = retrieved_reviews if retrieved_reviews is not None else [
        {
            "review_id": "r1",
            "review_description": "Driver cancelled the ride.",
            "sentiment_label": "negative",
            "rating": 1,
        }
    ]
    evidence_used = evidence_used if evidence_used is not None else [{"review_id": "r1"}]
    limitations = limitations if limitations is not None else ["Only based on retrieved top-k evidence."]
    warnings = warnings if warnings is not None else ["mock mode; no external API called."]
    grounding_checks = grounding_checks if grounding_checks is not None else {
        "evidence_count": len(retrieved_reviews),
        "evidence_used_count": len(evidence_used),
        "unsupported_claims_detected": False,
        "api_called": False,
        "fallback_to_mock": False,
        "parse_error": False,
        "invalid_evidence_ids": [],
    }
    return {
        "query": query,
        "collection_name": "ola_all_reviews",
        "top_k": 5,
        "retrieved_reviews": retrieved_reviews,
        "generated_summary": generated_summary,
        "evidence_used": evidence_used,
        "limitations": limitations,
        "warnings": warnings,
        "grounding_checks": grounding_checks,
        "generation_mode": generation_mode,
        "external_api_called": external_api_called,
    }


class SummaryQualityEvaluationTests(unittest.TestCase):
    def test_citation_validity_identifies_valid_and_invalid_review_ids(self):
        valid = evaluate_example(make_example())
        invalid = evaluate_example(make_example(evidence_used=[{"review_id": "r1"}, {"review_id": "missing"}]))

        self.assertTrue(valid["citation_valid"])
        self.assertEqual(valid["invalid_evidence_ids"], [])
        self.assertFalse(invalid["citation_valid"])
        self.assertEqual(invalid["invalid_evidence_ids"], ["missing"])

    def test_grounding_checks_invalid_ids_are_counted(self):
        example = make_example(
            grounding_checks={
                "evidence_count": 1,
                "evidence_used_count": 1,
                "unsupported_claims_detected": False,
                "api_called": True,
                "fallback_to_mock": False,
                "parse_error": False,
                "invalid_evidence_ids": ["ghost"],
            }
        )

        metrics = evaluate_summary_examples([example])

        self.assertEqual(metrics["invalid_evidence_id_count"], 1)
        self.assertEqual(metrics["examples_with_invalid_evidence_id"], 1)

    def test_unsupported_claim_patterns_exclude_cautionary_limitations(self):
        risky = evaluate_example(
            make_example(
                generated_summary="Most users always face this issue, proving it is caused by driver behavior."
            )
        )
        cautious = evaluate_example(
            make_example(
                generated_summary="Review r1 reports a driver cancellation.",
                limitations=["This cannot represent all users or overall percentages."],
                warnings=["Do not infer majority of users from this example."],
            )
        )

        self.assertTrue(risky["unsupported_claims"]["has_high_risk_unsupported_claim"])
        self.assertTrue(cautious["unsupported_claims"]["has_cautionary_or_limitation_mention"])
        self.assertFalse(cautious["unsupported_claims"]["has_high_risk_unsupported_claim"])

    def test_empty_evidence_behavior_requires_no_strong_summary_and_limitations(self):
        passing = evaluate_example(
            make_example(
                retrieved_reviews=[],
                evidence_used=[],
                generated_summary="",
                limitations=["No evidence was retrieved; no business conclusion is generated."],
                warnings=["evidence insufficient"],
            )
        )
        failing = evaluate_example(
            make_example(
                retrieved_reviews=[],
                evidence_used=[],
                generated_summary="All users are affected by cancellation problems.",
                limitations=[],
                warnings=[],
            )
        )

        self.assertTrue(passing["empty_evidence_check"]["passed"])
        self.assertFalse(failing["empty_evidence_check"]["passed"])

    def test_schema_consistency_and_grounding_check_completeness(self):
        complete = evaluate_example(make_example())
        incomplete = evaluate_example({"query": "driver cancelled my ride"})

        self.assertTrue(complete["schema_check"]["passed"])
        self.assertTrue(complete["grounding_checks_completeness"]["passed"])
        self.assertFalse(incomplete["schema_check"]["passed"])
        self.assertIn("generated_summary", incomplete["schema_check"]["missing_fields"])

    def test_fallback_and_parse_error_are_counted(self):
        metrics = evaluate_summary_examples(
            [
                make_example(
                    grounding_checks={
                        "evidence_count": 1,
                        "evidence_used_count": 1,
                        "unsupported_claims_detected": False,
                        "api_called": True,
                        "fallback_to_mock": True,
                        "parse_error": True,
                        "invalid_evidence_ids": [],
                    }
                )
            ]
        )

        self.assertEqual(metrics["fallback_case_count"], 1)
        self.assertEqual(metrics["parse_error_case_count"], 1)

    def test_mixed_evidence_detection_and_warning_coverage(self):
        mixed_reviews = [
            {"review_id": "r1", "review_description": "Bad driver.", "sentiment_label": "negative"},
            {"review_id": "r2", "review_description": "Good ride.", "sentiment_label": "positive"},
        ]
        uncovered = make_example(
            query="good smooth ride experience",
            retrieved_reviews=mixed_reviews,
            evidence_used=[{"review_id": "r1"}, {"review_id": "r2"}],
            generated_summary="Review r1 and r2 were used for this summary.",
            limitations=["Only top-k evidence."],
            warnings=[],
        )
        covered = make_example(
            query="good smooth ride experience",
            retrieved_reviews=mixed_reviews,
            evidence_used=[{"review_id": "r1"}, {"review_id": "r2"}],
            generated_summary="Evidence is mixed and ranking risk remains.",
            limitations=["证据混合，存在排序不佳风险。"],
            warnings=["ranking risk"],
        )

        uncovered_result = evaluate_example(uncovered)
        metrics = evaluate_summary_examples([uncovered, covered])

        self.assertTrue(uncovered_result["mixed_evidence_check"]["is_mixed_evidence"])
        self.assertTrue(uncovered_result["mixed_evidence_check"]["positive_query_top1_mismatch"])
        self.assertFalse(uncovered_result["mixed_evidence_check"]["has_mixed_evidence_warning"])
        self.assertEqual(metrics["mixed_evidence_case_count"], 2)
        self.assertEqual(metrics["positive_query_ranking_risk_cases"], 2)
        self.assertAlmostEqual(metrics["mixed_evidence_warning_coverage"], 0.5)

    def test_evaluator_reads_existing_mock_and_api_example_files(self):
        examples = load_summary_examples()
        queries = [example["query"] for example in examples]

        self.assertGreaterEqual(len(examples), 7)
        self.assertIn("driver cancelled my ride", queries)
        self.assertTrue(any(example.get("generation_mode") == "api" for example in examples))

    def test_output_json_contains_required_fields(self):
        metrics = evaluate_summary_examples([make_example()])

        with tempfile.TemporaryDirectory() as tmp_dir:
            output_path = Path(tmp_dir) / "summary_quality_evaluation_results.json"
            write_summary_quality_results(metrics, output_path)
            saved = json.loads(output_path.read_text(encoding="utf-8"))

        required = {
            "evaluation_type",
            "is_gold_benchmark",
            "external_api_called",
            "total_examples",
            "citation_validity_rate",
            "invalid_evidence_id_count",
            "schema_consistency_rate",
            "unsupported_claim_case_count",
            "unsupported_claim_rate",
            "empty_evidence_pass_rate",
            "fallback_case_count",
            "parse_error_case_count",
            "mixed_evidence_case_count",
            "mixed_evidence_warning_coverage",
        }
        self.assertTrue(required.issubset(saved.keys()))
        self.assertFalse(saved["is_gold_benchmark"])
        self.assertFalse(saved["external_api_called"])

    def test_metrics_merge_preserves_phase_1_to_6_5_payloads(self):
        existing = {
            "rag_retrieval": {"collections": {"ola_all_reviews": {"document_count": 3578}}},
            "grounded_rag_summary_layer": {"phase": "Phase 6"},
            "openai_compatible_api_mode": {"phase": "Phase 6.5"},
            "outputs": {"openai_compatible_api_mode": {"api_examples_json": "reports/api_summary_examples.json"}},
        }
        payload = evaluate_summary_examples([make_example()])

        merged = merge_summary_quality_metrics(existing, payload)

        self.assertIn("rag_retrieval", merged)
        self.assertIn("grounded_rag_summary_layer", merged)
        self.assertIn("openai_compatible_api_mode", merged)
        self.assertIn("summary_quality_evaluation", merged)
        self.assertEqual(merged["openai_compatible_api_mode"]["phase"], "Phase 6.5")

    def test_report_declares_boundaries_and_not_full_hallucination_benchmark(self):
        metrics = evaluate_summary_examples([make_example()])

        with tempfile.TemporaryDirectory() as tmp_dir:
            report_path = Path(tmp_dir) / "summary_quality_evaluation_report_zh.md"
            write_summary_quality_report_zh(metrics, report_path)
            content = report_path.read_text(encoding="utf-8")

        self.assertIn("不是人工标注 gold benchmark", content)
        self.assertIn("不是完整 hallucination evaluation", content)
        self.assertIn("当前不是 Agent", content)
        self.assertIn("当前不是 Streamlit Dashboard", content)
        self.assertIn("api_called=true", content)
        self.assertIn("external_api_called=false", content)

    def test_source_does_not_import_agent_or_streamlit(self):
        source = (ROOT_DIR / "src" / "evaluate_summary_quality.py").read_text(encoding="utf-8")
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
