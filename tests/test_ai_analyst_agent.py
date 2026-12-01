from __future__ import annotations

import hashlib
import importlib
import json
import sys
import unittest
from pathlib import Path
from unittest.mock import patch


REQUIRED_KEYS = {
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
}
EVALUATION_FILES = (
    Path("reports/tool_router_eval_queries.json"),
    Path("reports/tool_router_eval_results.json"),
    Path("reports/tool_router_eval_summary.md"),
)


def stringify_payload(payload) -> str:
    return json.dumps(payload, ensure_ascii=False, default=str)


def file_hash(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def tool_router_payload(
    *,
    query: str,
    intent: str,
    selected_tool: str | None,
    data: dict | None = None,
    warnings: list[str] | None = None,
    limitations: list[str] | None = None,
    source_files: list[str] | None = None,
    status: str = "ok",
) -> dict:
    tool_warnings = list(warnings or [])
    tool_limitations = list(limitations or [])
    return {
        "query": query,
        "intent": intent,
        "selected_tool": selected_tool,
        "status": status,
        "warnings": ["router warning"] if tool_warnings else [],
        "limitations": ["router limitation"] if tool_limitations else [],
        "external_api_called": False,
        "tool_result": {
            "tool_name": selected_tool,
            "status": status,
            "data": data or {},
            "warnings": tool_warnings,
            "limitations": tool_limitations,
            "source_files": source_files or [],
        },
    }


class AIAnalystAgentTests(unittest.TestCase):
    def test_module_imports_without_ui_agent_frameworks_or_external_api_modules(self):
        sys.modules.pop("src.ai_analyst_agent", None)
        before_modules = set(sys.modules)
        module = importlib.import_module("src.ai_analyst_agent")
        imported_modules = set(sys.modules) - before_modules

        self.assertTrue(hasattr(module, "compose_agent_response"))
        self.assertTrue(hasattr(module, "run_ai_analyst_agent"))
        self.assertNotIn("streamlit", imported_modules)
        self.assertFalse(any(name.startswith("langchain") for name in imported_modules))
        self.assertFalse(any(name.startswith("langgraph") for name in imported_modules))
        self.assertNotIn("openai", imported_modules)
        self.assertNotIn("chromadb", imported_modules)

    def test_run_model_performance_returns_stable_schema_and_boundaries(self):
        from src.ai_analyst_agent import run_ai_analyst_agent

        payload = run_ai_analyst_agent("展示模型表现")

        self.assertTrue(REQUIRED_KEYS.issubset(payload))
        self.assertEqual(payload["agent_type"], "lightweight_single_turn_ai_analyst")
        self.assertIs(payload["is_full_agent"], False)
        self.assertIs(payload["external_api_called"], False)
        self.assertIsInstance(payload["answer"], str)
        self.assertTrue(payload["answer"])
        self.assertIsInstance(payload["evidence"], list)
        self.assertIsInstance(payload["metrics"], dict)
        self.assertIsInstance(payload["warnings"], list)
        self.assertIsInstance(payload["limitations"], list)
        self.assertIsInstance(payload["source_trace"], dict)
        self.assertIn("DistilBERT", payload["answer"])
        self.assertIn("Macro F1", payload["answer"])
        self.assertIn("0.6485", payload["answer"])
        self.assertIn("0.9215", payload["answer"])
        self.assertEqual(payload["source_trace"]["router"], "src.tool_router.route_query")

    def test_run_reuses_route_query_and_passes_arguments(self):
        from src.ai_analyst_agent import run_ai_analyst_agent

        routed = tool_router_payload(
            query="展示模型表现",
            intent="model_performance",
            selected_tool="get_model_performance_tool",
            data={"models": {}},
        )
        with patch("src.ai_analyst_agent.route_query", return_value=routed) as router:
            payload = run_ai_analyst_agent(
                "展示模型表现",
                collection_name="ola_all_reviews",
                top_k=3,
            )

        router.assert_called_once_with(
            "展示模型表现",
            collection_name="ola_all_reviews",
            top_k=3,
        )
        self.assertEqual(payload["intent"], "model_performance")

    def test_project_overview_composition_uses_only_tool_data(self):
        from src.ai_analyst_agent import compose_agent_response

        routed = tool_router_payload(
            query="当前项目状态是什么？",
            intent="project_overview",
            selected_tool="get_project_overview_tool",
            data={
                "current_checkpoint": "Phase 7.6.1",
                "cleaned_review_count": 3578,
                "sentiment_distribution": [{"label": "negative", "count": 1888}],
                "completed_capabilities": ["data cleaning", "Tool Router"],
            },
        )
        payload = compose_agent_response(routed)

        self.assertIn("Phase 7.6.1", payload["answer"])
        self.assertIn("3578", payload["answer"])
        self.assertIn("不是生产系统", payload["answer"])
        self.assertEqual(payload["metrics"]["cleaned_review_count"], 3578)
        self.assertEqual(payload["evidence"], [])

    def test_negative_topics_composition_preserves_representative_reviews(self):
        from src.ai_analyst_agent import compose_agent_response

        review = {"review_id": "r1", "review_description": "Driver cancelled"}
        routed = tool_router_payload(
            query="用户主要负面主题有哪些？",
            intent="negative_topics",
            selected_tool="get_negative_topics_tool",
            data={
                "k": 7,
                "negative_reviews_count": 1888,
                "top_topics": [
                    {
                        "topic_name": "ride / driver",
                        "topic_size": 486,
                        "topic_share": 0.2574,
                        "representative_reviews": [review],
                    }
                ],
            },
            warnings=["Topic clustering is exploratory."],
        )
        payload = compose_agent_response(routed)

        self.assertIn("ride / driver", payload["answer"])
        self.assertIn("探索性", payload["answer"])
        self.assertEqual(payload["evidence"], [review])
        self.assertEqual(payload["metrics"]["k"], 7)

    def test_negative_topics_normalizes_stringified_reviews_to_structured_evidence(self):
        from src.ai_analyst_agent import compose_agent_response

        routed = tool_router_payload(
            query="用户主要负面主题有哪些？",
            intent="negative_topics",
            selected_tool="get_negative_topics_tool",
            data={
                "k": 7,
                "negative_reviews_count": 1888,
                "top_topics": [
                    {
                        "topic_name": "ride / driver",
                        "topic_size": 486,
                        "topic_share": 0.2574,
                        "representative_reviews": [
                            "{'review_id': 'r1', 'review_description': 'Driver cancelled'}"
                        ],
                    }
                ],
            },
            source_files=["data/processed/topic_summary.csv"],
        )
        payload = compose_agent_response(routed)

        self.assertEqual(
            payload["evidence"],
            [{"review_id": "r1", "review_description": "Driver cancelled"}],
        )

    def test_retrieval_composition_preserves_exact_evidence(self):
        from src.ai_analyst_agent import compose_agent_response

        evidence = [{"review_id": "r1", "review_description": "Driver cancelled"}]
        routed = tool_router_payload(
            query="检索司机取消订单相关评论",
            intent="retrieval_search",
            selected_tool="search_reviews_tool",
            data={
                "collection_name": "ola_negative_reviews",
                "top_k": 5,
                "result_count": 1,
                "retrieved_evidence": evidence,
            },
            source_files=["src/rag_engine.py", "vectorstore/chroma"],
        )
        payload = compose_agent_response(routed)

        self.assertEqual(payload["evidence"], evidence)
        self.assertIn("1 条", payload["answer"])
        self.assertIn("ola_negative_reviews", payload["answer"])
        self.assertEqual(payload["metrics"]["top_k"], 5)

    def test_retrieval_without_evidence_does_not_claim_specific_findings(self):
        from src.ai_analyst_agent import compose_agent_response

        routed = tool_router_payload(
            query="检索司机取消订单相关评论",
            intent="retrieval_search",
            selected_tool="search_reviews_tool",
            data={
                "collection_name": "ola_negative_reviews",
                "top_k": 5,
                "result_count": 0,
                "retrieved_evidence": [],
            },
            status="warning",
        )
        payload = compose_agent_response(routed)

        self.assertEqual(payload["evidence"], [])
        self.assertIn("没有获得可用 evidence", payload["answer"])

    def test_rag_summary_composition_preserves_summary_evidence_and_checks(self):
        from src.ai_analyst_agent import compose_agent_response

        evidence = [{"review_id": "r1", "review_description": "Driver cancelled"}]
        checks = {
            "api_called": False,
            "evidence_used_count": 1,
            "fallback_to_mock": False,
        }
        routed = tool_router_payload(
            query="基于 evidence 总结司机相关投诉",
            intent="rag_summary",
            selected_tool="generate_grounded_summary_tool",
            data={
                "summary": {
                    "generated_summary": "基于本次 evidence，司机取消订单是主要问题。",
                    "evidence_used": evidence,
                    "grounding_checks": checks,
                },
                "evidence_used": evidence,
                "retrieved_reviews": evidence,
                "grounding_checks": checks,
                "external_api_called": False,
            },
            limitations=["Only the retrieved evidence is summarized."],
        )
        payload = compose_agent_response(routed)

        self.assertEqual(payload["evidence"], evidence)
        self.assertEqual(payload["metrics"]["grounding_checks"], checks)
        self.assertIn("司机取消订单", payload["answer"])
        self.assertIn("mock mode", payload["answer"])
        self.assertIs(payload["external_api_called"], False)

    def test_quality_safety_composition_preserves_guard_metrics(self):
        from src.ai_analyst_agent import compose_agent_response

        metrics = {
            "citation_validity_rate": 1.0,
            "schema_consistency_rate": 1.0,
            "unsupported_claim_rate": 0.0,
        }
        routed = tool_router_payload(
            query="展示 quality guard 结果",
            intent="quality_safety",
            selected_tool="get_quality_safety_tool",
            data={
                "summary_quality_guard": metrics,
                "real_api_smoke_validation": {
                    "provider": "deepseek",
                    "num_queries": 3,
                },
            },
        )
        payload = compose_agent_response(routed)

        self.assertEqual(payload["metrics"]["summary_quality_guard"], metrics)
        self.assertIn("citation_validity_rate=1.0000", payload["answer"])
        self.assertIn("3-query smoke validation", payload["answer"])
        self.assertIn("不是完整 hallucination benchmark", payload["answer"])

    def test_limitations_query_keeps_non_production_and_framework_boundaries(self):
        from src.ai_analyst_agent import run_ai_analyst_agent

        payload = run_ai_analyst_agent("当前项目有哪些边界？")
        payload_text = stringify_payload(payload)

        self.assertEqual(payload["intent"], "limitations")
        self.assertIn("不是生产系统", payload["answer"])
        self.assertIn("不是完整 Agent", payload["answer"])
        self.assertIn("没有使用 LangChain / LangGraph", payload["answer"])
        self.assertIn("没有云部署", payload["answer"])
        self.assertIn("Phase 7.6.3", payload_text)
        self.assertNotIn(
            "Phase 7.5.3 is a local rule-based Tool Router tuning checkpoint",
            payload_text,
        )

    def test_current_project_outputs_do_not_use_phase_7_5_3_as_current_checkpoint(self):
        from src.ai_analyst_agent import run_ai_analyst_agent

        overview = run_ai_analyst_agent("当前项目状态是什么？")
        limitations = run_ai_analyst_agent("当前项目有哪些边界？")

        self.assertIn("Phase 7.6.3", overview["answer"])
        self.assertIn("Phase 7.6.3", stringify_payload(limitations))
        self.assertNotIn(
            "当前项目 checkpoint 为 Phase 7.5.3",
            overview["answer"],
        )
        self.assertNotIn(
            "Phase 7.5.3 is a local rule-based Tool Router tuning checkpoint",
            stringify_payload(limitations),
        )

    def test_unknown_query_returns_project_scope_fallback(self):
        from src.ai_analyst_agent import run_ai_analyst_agent

        payload = run_ai_analyst_agent("今天广州天气怎么样？")

        self.assertEqual(payload["intent"], "unknown")
        self.assertIsNone(payload["selected_tool"])
        self.assertEqual(payload["evidence"], [])
        self.assertEqual(payload["metrics"], {})
        self.assertIn("只支持 Ola 项目相关问题", payload["answer"])
        self.assertIn("不回答天气、股票、订票", payload["answer"])

    def test_unknown_queries_do_not_answer_external_domain_questions(self):
        from src.ai_analyst_agent import run_ai_analyst_agent

        cases = (
            ("今天广州天气怎么样？", "晴天"),
            ("What is the stock price of Tesla?", "$"),
            ("帮我预订明天去上海的机票。", "预订成功"),
            ("banana carpet calendar", "香蕉"),
        )
        for query, forbidden_answer_fragment in cases:
            with self.subTest(query=query):
                payload = run_ai_analyst_agent(query)
                self.assertEqual(payload["intent"], "unknown")
                self.assertIsNone(payload["selected_tool"])
                self.assertEqual(payload["evidence"], [])
                self.assertEqual(payload["metrics"], {})
                self.assertNotIn(forbidden_answer_fragment, payload["answer"])
                self.assertIs(payload["external_api_called"], False)

    def test_empty_query_returns_unknown_without_calling_router(self):
        from src.ai_analyst_agent import run_ai_analyst_agent

        with patch("src.ai_analyst_agent.route_query") as router:
            payload = run_ai_analyst_agent("   ")

        router.assert_not_called()
        self.assertEqual(payload["intent"], "unknown")
        self.assertIn("输入不能为空", stringify_payload(payload["warnings"]))
        self.assertIs(payload["external_api_called"], False)

    def test_router_exception_returns_sanitized_stable_payload(self):
        from src.ai_analyst_agent import run_ai_analyst_agent

        sensitive_fragment = "s" + "k-" + "example-secret-value"
        with patch(
            "src.ai_analyst_agent.route_query",
            side_effect=RuntimeError(f"provider failed {sensitive_fragment}"),
        ):
            payload = run_ai_analyst_agent("展示模型表现")

        payload_text = stringify_payload(payload)
        self.assertEqual(payload["status"], "error")
        self.assertEqual(payload["intent"], "unknown")
        self.assertIn("工具路由执行失败", payload["answer"])
        self.assertNotIn(sensitive_fragment, payload_text)
        self.assertIs(payload["external_api_called"], False)

    def test_router_warning_credentials_are_redacted(self):
        from src.ai_analyst_agent import compose_agent_response

        sensitive_fragment = "s" + "k-" + "warning-secret-value"
        routed = tool_router_payload(
            query="展示模型表现",
            intent="model_performance",
            selected_tool="get_model_performance_tool",
            data={"models": {}},
            warnings=[f"provider failed with {sensitive_fragment}"],
        )

        payload = compose_agent_response(routed)
        payload_text = stringify_payload(payload)

        self.assertNotIn(sensitive_fragment, payload_text)
        self.assertIn("[REDACTED]", payload_text)

    def test_router_and_tool_warnings_and_limitations_are_merged_without_duplicates(self):
        from src.ai_analyst_agent import compose_agent_response

        routed = tool_router_payload(
            query="展示模型表现",
            intent="model_performance",
            selected_tool="get_model_performance_tool",
            data={"models": {}},
            warnings=["tool warning"],
            limitations=["tool limitation"],
        )
        routed["warnings"].append("tool warning")
        routed["limitations"].append("tool limitation")

        payload = compose_agent_response(routed)

        self.assertEqual(
            payload["warnings"],
            ["router warning", "tool warning"],
        )
        self.assertEqual(
            payload["limitations"],
            ["router limitation", "tool limitation"],
        )

    def test_source_has_no_env_framework_training_or_vectorstore_build_logic(self):
        source_path = Path("src/ai_analyst_agent.py")
        cli_path = Path("tools/run_ai_analyst_agent_demo.py")
        source = source_path.read_text(encoding="utf-8").lower()
        cli_source = cli_path.read_text(encoding="utf-8").lower()

        for forbidden in (
            "import streamlit",
            "import langchain",
            "from langchain",
            "import langgraph",
            "from langgraph",
            "import openai",
            "load_dotenv",
            "dotenv",
            "os.getenv",
            "trainer.train",
            "prepare_chroma",
            "build_vectorstore",
        ):
            self.assertNotIn(forbidden, source)
            self.assertNotIn(forbidden, cli_source)

        self.assertIn("run_ai_analyst_agent", cli_source)
        self.assertIn("sys.stdout.reconfigure", cli_source)

    def test_agent_run_does_not_modify_tool_router_evaluation_files(self):
        from src.ai_analyst_agent import run_ai_analyst_agent

        before_hashes = {path: file_hash(path) for path in EVALUATION_FILES}
        run_ai_analyst_agent("展示模型表现")
        after_hashes = {path: file_hash(path) for path in EVALUATION_FILES}

        self.assertEqual(before_hashes, after_hashes)

    def test_output_contains_no_sensitive_markers(self):
        from src.ai_analyst_agent import run_ai_analyst_agent

        payload_text = stringify_payload(
            [
                run_ai_analyst_agent("展示模型表现"),
                run_ai_analyst_agent("当前项目有哪些边界？"),
                run_ai_analyst_agent("今天广州天气怎么样？"),
            ]
        ).lower()
        forbidden_markers = (
            "api_key",
            "authorization" + ":",
            "bearer ",
            "s" + "k-",
        )
        for marker in forbidden_markers:
            self.assertNotIn(marker, payload_text)


if __name__ == "__main__":
    unittest.main()
