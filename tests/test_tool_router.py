from __future__ import annotations

import importlib
import json
import sys
import unittest
from pathlib import Path
from unittest.mock import patch


def stringify_payload(payload) -> str:
    return json.dumps(payload, ensure_ascii=False, default=str)


class ToolRouterTests(unittest.TestCase):
    def test_tool_router_imports_without_streamlit_or_heavy_frameworks(self):
        sys.modules.pop("src.tool_router", None)
        before_modules = set(sys.modules)
        module = importlib.import_module("src.tool_router")
        imported_modules = set(sys.modules) - before_modules

        self.assertTrue(hasattr(module, "classify_intent"))
        self.assertNotIn("streamlit", imported_modules)
        self.assertNotIn("chromadb", imported_modules)
        self.assertNotIn("openai", imported_modules)

    def test_classify_intent_project_overview(self):
        from src.tool_router import classify_intent

        result = classify_intent("What is the current project status?")

        self.assertEqual(result["intent"], "project_overview")
        self.assertGreater(result["confidence"], 0)

    def test_project_overview_context_overrides_summarize_keyword(self):
        from src.tool_router import classify_intent

        result = classify_intent("Summarize the current status of this Ola analysis project.")

        self.assertEqual(result["intent"], "project_overview")

    def test_classify_intent_model_performance(self):
        from src.tool_router import classify_intent

        result = classify_intent("Show model Macro F1 performance")

        self.assertEqual(result["intent"], "model_performance")

    def test_classify_intent_model_performance_chinese_query(self):
        from src.tool_router import classify_intent

        result = classify_intent("展示模型表现")

        self.assertEqual(result["intent"], "model_performance")

    def test_classify_intent_model_performance_model_names(self):
        from src.tool_router import classify_intent

        result = classify_intent("Compare TF-IDF, MiniLM and DistilBERT.")

        self.assertEqual(result["intent"], "model_performance")

    def test_classify_intent_negative_topics(self):
        from src.tool_router import classify_intent

        result = classify_intent("What are the main negative complaint topics?")

        self.assertEqual(result["intent"], "negative_topics")

    def test_classify_intent_retrieval_search(self):
        from src.tool_router import classify_intent

        result = classify_intent("search related reviews as evidence")

        self.assertEqual(result["intent"], "retrieval_search")

    def test_classify_intent_retrieval_search_chinese_query(self):
        from src.tool_router import classify_intent

        result = classify_intent("检索司机取消订单相关评论")

        self.assertEqual(result["intent"], "retrieval_search")

    def test_classify_intent_retrieval_search_natural_chinese_query(self):
        from src.tool_router import classify_intent

        result = classify_intent("找一些和 app 登录失败相关的评论。")

        self.assertEqual(result["intent"], "retrieval_search")

    def test_classify_intent_rag_summary(self):
        from src.tool_router import classify_intent

        result = classify_intent("Summarize driver complaints with grounded RAG")

        self.assertEqual(result["intent"], "rag_summary")

    def test_rag_summary_priority_wins_when_summary_query_mentions_complaints(self):
        from src.tool_router import classify_intent

        result = classify_intent("Summarize driver complaints with evidence")

        self.assertEqual(result["intent"], "rag_summary")

    def test_rag_summary_priority_wins_for_chinese_evidence_query(self):
        from src.tool_router import classify_intent

        result = classify_intent("基于 evidence 总结司机相关投诉")

        self.assertEqual(result["intent"], "rag_summary")

    def test_classify_intent_quality_safety(self):
        from src.tool_router import classify_intent

        result = classify_intent("Show hallucination guard and citation quality")

        self.assertEqual(result["intent"], "quality_safety")

    def test_quality_context_overrides_rag_summary_for_hallucination_risk(self):
        from src.tool_router import classify_intent

        result = classify_intent("这个 RAG 总结有没有幻觉风险？")

        self.assertEqual(result["intent"], "quality_safety")

    def test_quality_context_overrides_retrieval_for_citation_validity(self):
        from src.tool_router import classify_intent

        result = classify_intent("引用证据有效率是多少？")

        self.assertEqual(result["intent"], "quality_safety")

    def test_quality_context_overrides_summarize_keyword(self):
        from src.tool_router import classify_intent

        result = classify_intent("Summarize the quality and safety checks.")

        self.assertEqual(result["intent"], "quality_safety")

    def test_classify_intent_limitations(self):
        from src.tool_router import classify_intent

        result = classify_intent("What are the current limitations and boundaries?")

        self.assertEqual(result["intent"], "limitations")

    def test_limitations_context_is_not_overridden_by_current_project_phrase(self):
        from src.tool_router import classify_intent

        result = classify_intent("当前项目有哪些边界？")

        self.assertEqual(result["intent"], "limitations")

    def test_classify_intent_limitations_agent_boundary_queries(self):
        from src.tool_router import classify_intent

        english_result = classify_intent("Is this a full Agent?")
        chinese_result = classify_intent("它是不是完整 Agent？")

        self.assertEqual(english_result["intent"], "limitations")
        self.assertEqual(chinese_result["intent"], "limitations")

    def test_unknown_query_returns_unknown(self):
        from src.tool_router import classify_intent

        result = classify_intent("banana carpet calendar")

        self.assertEqual(result["intent"], "unknown")
        self.assertEqual(result["confidence"], 0.0)

    def test_route_query_unknown_does_not_call_tool(self):
        from src.tool_router import route_query

        with patch("src.tool_router.agent_tools.get_project_overview_tool") as overview_tool:
            result = route_query("banana carpet calendar")

        overview_tool.assert_not_called()
        self.assertEqual(result["intent"], "unknown")
        self.assertEqual(result["selected_tool"], None)
        self.assertFalse(result["external_api_called"])

    def test_route_query_returns_external_api_called_false(self):
        from src.tool_router import route_query

        result = route_query("Show model performance")

        self.assertEqual(result["intent"], "model_performance")
        self.assertFalse(result["external_api_called"])
        self.assertIn(result["tool_result"]["status"], {"ok", "warning"})

    def test_route_query_validates_collection_name(self):
        from src.tool_router import route_query

        result = route_query("search related reviews", collection_name="bad_collection")

        self.assertEqual(result["status"], "error")
        self.assertEqual(result["selected_tool"], "search_reviews_tool")
        self.assertFalse(result["external_api_called"])
        self.assertIn("allowed_collections", stringify_payload(result))

    def test_route_query_clamps_top_k_to_1_to_10(self):
        from src.tool_router import route_query

        with patch("src.tool_router.agent_tools.search_reviews_tool") as search_tool:
            search_tool.return_value = {
                "tool_name": "search_reviews_tool",
                "status": "warning",
                "data": {"top_k": 10},
                "warnings": ["stub"],
                "limitations": [],
                "source_files": [],
            }
            result = route_query("search related reviews", top_k=999)

        search_tool.assert_called_once()
        self.assertEqual(search_tool.call_args.kwargs["top_k"], 10)
        self.assertFalse(result["external_api_called"])

    def test_list_available_tools_returns_tool_metadata(self):
        from src.tool_router import list_available_tools

        tools = list_available_tools()
        names = {item["tool_name"] for item in tools}

        self.assertIn("get_project_overview_tool", names)
        self.assertIn("generate_grounded_summary_tool", names)
        self.assertTrue(all("intent" in item for item in tools))

    def test_source_contains_no_real_keys_or_heavy_framework_imports(self):
        source = Path("src/tool_router.py").read_text(encoding="utf-8")
        lowered = source.lower()

        self.assertNotIn("sk-", source)
        self.assertNotIn("authorization", lowered)
        self.assertNotIn("bearer", lowered)
        self.assertNotIn("import langchain", lowered)
        self.assertNotIn("from langchain", lowered)
        self.assertNotIn("import langgraph", lowered)
        self.assertNotIn("from langgraph", lowered)
        self.assertNotIn("import streamlit", lowered)

    def test_cli_demo_configures_stdout_for_windows_console(self):
        source = Path("tools/run_tool_router_demo.py").read_text(encoding="utf-8")

        self.assertIn("sys.stdout.reconfigure", source)
        self.assertIn('errors="replace"', source)


if __name__ == "__main__":
    unittest.main()
