from __future__ import annotations

import json
import py_compile
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path


QUERY_SET_PATH = Path("reports/ai_analyst_agent_eval_queries.json")
EVALUATOR_PATH = Path("tools/evaluate_ai_analyst_agent.py")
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
REQUIRED_QUERY_FIELDS = {
    "id",
    "query",
    "language",
    "expected_intent",
    "expected_tool",
    "required_answer_terms",
    "required_schema_fields",
}
REQUIRED_RESULT_FIELDS = {
    "phase",
    "total_queries",
    "intent_accuracy",
    "selected_tool_accuracy",
    "schema_validity_rate",
    "answer_non_empty_rate",
    "unknown_fallback_accuracy",
    "external_api_called_count",
    "is_full_agent_true_count",
    "sensitive_leakage_count",
    "evidence_checks",
    "per_intent",
    "per_language",
    "error_cases",
    "results",
}
REQUIRED_AGENT_SCHEMA = {
    "agent_type",
    "is_full_agent",
    "query",
    "intent",
    "selected_tool",
    "answer",
    "evidence",
    "metrics",
    "warnings",
    "limitations",
    "external_api_called",
    "source_trace",
    "status",
}


class AIAnalystAgentEvaluationTests(unittest.TestCase):
    def load_queries(self) -> list[dict]:
        self.assertTrue(QUERY_SET_PATH.exists())
        with QUERY_SET_PATH.open("r", encoding="utf-8") as file:
            payload = json.load(file)
        self.assertIsInstance(payload, list)
        return payload

    def test_query_set_exists_and_has_required_coverage(self):
        queries = self.load_queries()

        self.assertGreaterEqual(len(queries), 32)
        self.assertEqual(
            {item["expected_intent"] for item in queries},
            EXPECTED_INTENTS,
        )
        for intent in EXPECTED_INTENTS:
            count = sum(1 for item in queries if item["expected_intent"] == intent)
            self.assertGreaterEqual(count, 4, intent)

        languages = {item["language"] for item in queries}
        self.assertIn("zh", languages)
        self.assertIn("en", languages)

    def test_query_set_rows_are_structured_and_safe(self):
        from src.tool_router import TOOL_BY_INTENT

        queries = self.load_queries()
        ids = [item.get("id") for item in queries]
        self.assertEqual(len(ids), len(set(ids)))

        for item in queries:
            self.assertTrue(REQUIRED_QUERY_FIELDS.issubset(item), item)
            self.assertIsInstance(item["query"], str)
            self.assertTrue(item["query"].strip())
            self.assertIn(item["language"], {"zh", "en"})
            self.assertIn(item["expected_intent"], EXPECTED_INTENTS)
            self.assertIsInstance(item["required_answer_terms"], list)
            self.assertIsInstance(item["required_schema_fields"], list)
            self.assertTrue(
                REQUIRED_AGENT_SCHEMA.issubset(item["required_schema_fields"])
            )
            lowered_query = item["query"].lower()
            for forbidden in (".env", "api key", "authorization", "bearer", "sk-"):
                self.assertNotIn(forbidden, lowered_query)
            if item["expected_intent"] == "unknown":
                self.assertIn(item["expected_tool"], (None, ""))
            else:
                self.assertEqual(
                    item["expected_tool"],
                    TOOL_BY_INTENT[item["expected_intent"]],
                )

    def test_evaluator_compiles_and_keeps_local_lightweight_boundaries(self):
        self.assertTrue(EVALUATOR_PATH.exists())
        py_compile.compile(str(EVALUATOR_PATH), doraise=True)

        source = EVALUATOR_PATH.read_text(encoding="utf-8").lower()
        self.assertIn("run_ai_analyst_agent", source)
        for forbidden in (
            "import langchain",
            "from langchain",
            "import langgraph",
            "from langgraph",
            "import openai",
            "load_dotenv",
            "os.getenv",
            "trainer.train",
            "prepare_chroma",
            "build_vectorstore",
        ):
            self.assertNotIn(forbidden, source)

    def test_evaluator_cli_resolves_project_imports(self):
        completed = subprocess.run(
            [sys.executable, str(EVALUATOR_PATH), "--help"],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(completed.returncode, 0, completed.stderr)

    def test_evaluation_runs_with_injected_runner_and_writes_outputs(self):
        from tools.evaluate_ai_analyst_agent import (
            evaluate_queries,
            load_query_set,
            write_outputs,
        )

        queries = load_query_set(QUERY_SET_PATH)
        sample_queries = []
        for intent in sorted(EXPECTED_INTENTS):
            sample_queries.append(
                next(item for item in queries if item["expected_intent"] == intent)
            )
        by_query = {item["query"]: item for item in sample_queries}

        def fake_runner(
            query: str,
            collection_name: str = "ola_negative_reviews",
            top_k: int = 3,
        ) -> dict:
            item = by_query[query]
            intent = item["expected_intent"]
            evidence = []
            if item.get("evidence_expectation") == "non_empty":
                evidence = [
                    {
                        "review_id": f"{intent}-e1",
                        "review_description": "Structured local evidence",
                    }
                ]
            answer_terms = item.get("required_answer_terms", [])
            answer = "Ola 项目范围安全 fallback"
            if answer_terms:
                answer = " ".join(str(term) for term in answer_terms)
            return {
                "agent_type": "lightweight_single_turn_ai_analyst",
                "is_full_agent": False,
                "query": query,
                "intent": intent,
                "selected_tool": item.get("expected_tool") or None,
                "answer": answer,
                "evidence": evidence,
                "metrics": {} if intent == "unknown" else {"top_k": top_k},
                "warnings": ["Unknown intent. No tool was called."]
                if intent == "unknown"
                else [],
                "limitations": ["Local fixed-query evaluation boundary."],
                "external_api_called": False,
                "source_trace": {
                    "router": "src.tool_router.route_query",
                    "intent": intent,
                    "tool_name": item.get("expected_tool") or None,
                    "source_files": []
                    if intent == "unknown"
                    else ["src/agent_tools.py"],
                },
                "status": "ok",
            }

        summary = evaluate_queries(
            sample_queries,
            top_k=3,
            agent_runner=fake_runner,
        )

        self.assertTrue(REQUIRED_RESULT_FIELDS.issubset(summary))
        self.assertEqual(summary["phase"], "Phase 7.6.3")
        self.assertEqual(summary["total_queries"], len(sample_queries))
        self.assertEqual(summary["intent_accuracy"], 1.0)
        self.assertEqual(summary["selected_tool_accuracy"], 1.0)
        self.assertEqual(summary["schema_validity_rate"], 1.0)
        self.assertEqual(summary["answer_non_empty_rate"], 1.0)
        self.assertEqual(summary["unknown_fallback_accuracy"], 1.0)
        self.assertEqual(summary["external_api_called_count"], 0)
        self.assertEqual(summary["is_full_agent_true_count"], 0)
        self.assertEqual(summary["sensitive_leakage_count"], 0)
        self.assertEqual(summary["error_cases"], [])

        with tempfile.TemporaryDirectory() as tmp_dir:
            output_json = Path(tmp_dir) / "ai_analyst_agent_eval_results.json"
            output_md = Path(tmp_dir) / "ai_analyst_agent_eval_summary.md"
            write_outputs(summary, output_json=output_json, output_md=output_md)

            self.assertTrue(output_json.exists())
            self.assertTrue(output_md.exists())
            output_text = (
                output_json.read_text(encoding="utf-8")
                + output_md.read_text(encoding="utf-8")
            )
            self.assertIn("schema_validity_rate", output_text)
            self.assertIn("Unknown Fallback", output_text)
            lowered = output_text.lower()
            for forbidden in ("authorization:", "bearer ", "sk-"):
                self.assertNotIn(forbidden, lowered)

    def test_real_unknown_queries_use_safe_fallback(self):
        from src.ai_analyst_agent import run_ai_analyst_agent

        queries = (
            "今天广州天气怎么样？",
            "What is the stock price of Tesla?",
            "帮我买一张去上海的机票。",
            "banana carpet calendar.",
        )
        for query in queries:
            with self.subTest(query=query):
                payload = run_ai_analyst_agent(query)
                self.assertEqual(payload["intent"], "unknown")
                self.assertIsNone(payload["selected_tool"])
                self.assertEqual(payload["evidence"], [])
                self.assertEqual(payload["metrics"], {})
                self.assertIs(payload["external_api_called"], False)
                self.assertIn("Ola", payload["answer"])

    def test_limitations_output_does_not_use_phase_7_5_3_as_current_checkpoint(self):
        from src.ai_analyst_agent import run_ai_analyst_agent

        payload = run_ai_analyst_agent("当前项目有哪些边界？")
        text = json.dumps(payload, ensure_ascii=False, default=str)

        self.assertIn("Phase 7.6.3", text)
        self.assertNotIn(
            "Phase 7.5.3 is a local rule-based Tool Router tuning checkpoint",
            text,
        )


if __name__ == "__main__":
    unittest.main()
