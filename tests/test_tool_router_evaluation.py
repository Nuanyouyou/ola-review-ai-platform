from __future__ import annotations

import json
import py_compile
import tempfile
import unittest
from pathlib import Path


QUERY_SET_PATH = Path("reports/tool_router_eval_queries.json")
EVALUATOR_PATH = Path("tools/evaluate_tool_router.py")
EXPECTED_INTENTS = {
    "project_overview",
    "model_performance",
    "negative_topics",
    "retrieval_search",
    "rag_summary",
    "quality_safety",
    "limitations",
    "unknown",
}
REQUIRED_FIELDS = {"id", "query", "language", "expected_intent", "expected_tool"}


class ToolRouterEvaluationTests(unittest.TestCase):
    def load_queries(self) -> list[dict]:
        self.assertTrue(QUERY_SET_PATH.exists())
        with QUERY_SET_PATH.open("r", encoding="utf-8") as file:
            payload = json.load(file)
        self.assertIsInstance(payload, list)
        return payload

    def test_query_set_exists_and_has_required_coverage(self):
        queries = self.load_queries()

        self.assertGreaterEqual(len(queries), 40)
        intents = {item["expected_intent"] for item in queries}
        self.assertEqual(intents, EXPECTED_INTENTS)

        for intent in EXPECTED_INTENTS:
            count = sum(1 for item in queries if item["expected_intent"] == intent)
            self.assertGreaterEqual(count, 5, intent)

        languages = {item["language"] for item in queries}
        self.assertIn("zh", languages)
        self.assertIn("en", languages)

    def test_query_set_rows_are_structured_and_tool_expectations_are_valid(self):
        from src.tool_router import TOOL_BY_INTENT

        queries = self.load_queries()
        ids = [item.get("id") for item in queries]
        self.assertEqual(len(ids), len(set(ids)))

        for item in queries:
            self.assertTrue(REQUIRED_FIELDS.issubset(item), item)
            self.assertIsInstance(item["query"], str)
            self.assertTrue(item["query"].strip())
            self.assertIn(item["language"], {"zh", "en"})
            self.assertIn(item["expected_intent"], EXPECTED_INTENTS)
            self.assertNotIn(".env", item["query"].lower())
            self.assertNotIn("api key", item["query"].lower())
            if item["expected_intent"] == "unknown":
                self.assertIn(item["expected_tool"], (None, ""))
            else:
                self.assertEqual(item["expected_tool"], TOOL_BY_INTENT[item["expected_intent"]])

    def test_evaluator_compiles_and_keeps_lightweight_boundaries(self):
        self.assertTrue(EVALUATOR_PATH.exists())
        py_compile.compile(str(EVALUATOR_PATH), doraise=True)

        source = EVALUATOR_PATH.read_text(encoding="utf-8").lower()
        for forbidden in (
            "import langchain",
            "from langchain",
            "import langgraph",
            "from langgraph",
            "import openai",
            "chromadb",
            "run_grounded_rag_summary(",
            "prepare_chroma",
            "fit(",
            "trainer.train",
        ):
            self.assertNotIn(forbidden, source)

    def test_intent_only_evaluation_runs_and_writes_outputs(self):
        from tools.evaluate_tool_router import evaluate_queries, load_query_set, write_outputs

        queries = load_query_set(QUERY_SET_PATH)
        summary = evaluate_queries(queries, mode="intent-only")

        for key in (
            "phase",
            "mode",
            "total_queries",
            "intent_accuracy",
            "selected_tool_accuracy",
            "unknown_fallback_accuracy",
            "external_api_called_count",
            "sensitive_leakage_count",
            "per_intent",
            "per_language",
            "error_cases",
            "results",
        ):
            self.assertIn(key, summary)

        self.assertEqual(summary["phase"], "Phase 7.5.3")
        self.assertEqual(summary["mode"], "intent-only")
        self.assertEqual(summary["total_queries"], len(queries))
        self.assertEqual(summary["before_intent_accuracy"], 0.9167)
        self.assertEqual(summary["before_selected_tool_accuracy"], 0.9167)
        self.assertEqual(summary["after_intent_accuracy"], summary["intent_accuracy"])
        self.assertEqual(summary["after_selected_tool_accuracy"], summary["selected_tool_accuracy"])
        self.assertIn("resolved_baseline_error_case_ids", summary)
        self.assertEqual(summary["external_api_called_count"], 0)
        self.assertEqual(summary["sensitive_leakage_count"], 0)
        self.assertEqual(set(summary["per_intent"]), EXPECTED_INTENTS)
        self.assertTrue(all("external_api_called" in item for item in summary["results"]))

        with tempfile.TemporaryDirectory() as tmp_dir:
            output_json = Path(tmp_dir) / "tool_router_eval_results.json"
            output_md = Path(tmp_dir) / "tool_router_eval_summary.md"
            write_outputs(summary, output_json=output_json, output_md=output_md)

            self.assertTrue(output_json.exists())
            self.assertTrue(output_md.exists())
            output_text = output_json.read_text(encoding="utf-8") + output_md.read_text(encoding="utf-8")
            lowered = output_text.lower()
            self.assertIn("before_intent_accuracy", output_text)
            self.assertIn("after_intent_accuracy", output_text)
            forbidden_markers = ("api_key", "authorization" + ":", "bearer ", "s" + "k-")
            for forbidden in forbidden_markers:
                self.assertNotIn(forbidden, lowered)


if __name__ == "__main__":
    unittest.main()
