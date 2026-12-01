from __future__ import annotations

import ast
import copy
import py_compile
import unittest
from pathlib import Path
from unittest.mock import patch


STREAMLIT_APP = Path("app/streamlit_app.py")


class DummyColumn:
    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, traceback):
        return False


class AIAnalystTabSourceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.source = STREAMLIT_APP.read_text(encoding="utf-8")
        cls.lowered = cls.source.lower()
        cls.tree = ast.parse(cls.source)

    def test_streamlit_app_compiles(self):
        py_compile.compile(str(STREAMLIT_APP), doraise=True)

    def test_ai_analyst_tab_copy_and_controls_are_present(self):
        self.assertIn("AI Analyst / 单轮分析助手 Demo", self.source)
        self.assertIn("lightweight single-turn AI Analyst Orchestrator", self.source)
        self.assertIn("没有多轮记忆、planner 或 autonomous loop", self.source)
        self.assertIn("不是完整 Agent", self.source)
        self.assertIn("没有使用 LangChain / LangGraph", self.source)
        self.assertIn("不会调用外部 API", self.source)
        self.assertIn("mock mode", self.lowered)
        self.assertIn("基于 evidence 总结司机相关投诉", self.source)
        self.assertIn("今天广州天气怎么样？", self.source)
        self.assertIn("ola_negative_reviews", self.source)
        self.assertIn("ola_all_reviews", self.source)
        self.assertIn("示例问题", self.source)
        self.assertIn("用户问题 / Query", self.source)
        self.assertIn("开始分析", self.source)

    def test_ai_analyst_tab_displays_orchestrator_schema(self):
        for expected in (
            "intent",
            "selected_tool",
            "agent_type",
            "is_full_agent",
            "external_api_called",
            "status",
            "AI Analyst Answer",
            "evidence",
            "metrics",
            "warnings",
            "limitations",
            "source_trace",
            "Raw Output",
        ):
            self.assertIn(expected, self.source)

    def test_ai_analyst_metadata_uses_readable_labels_and_preserves_raw_identifiers(self):
        from app import streamlit_app

        self.assertEqual(
            streamlit_app.ai_analyst_metadata_display(
                "selected_tool", "generate_grounded_summary_tool"
            ),
            ("Grounded RAG Summary", "generate_grounded_summary_tool"),
        )
        self.assertEqual(
            streamlit_app.ai_analyst_metadata_display(
                "agent_type", "lightweight_single_turn_ai_analyst"
            ),
            (
                "Lightweight Single-turn AI Analyst",
                "lightweight_single_turn_ai_analyst",
            ),
        )

        metadata_function = next(
            node
            for node in self.tree.body
            if isinstance(node, ast.FunctionDef) and node.name == "render_ai_analyst_metadata"
        )
        metadata_source = ast.unparse(metadata_function)

        self.assertIn("ai-analyst-meta-grid", metadata_source)
        self.assertIn("ai-analyst-meta-value", metadata_source)
        self.assertIn("ai-analyst-meta-raw", metadata_source)
        self.assertIn("ai_analyst_metadata_display", metadata_source)
        self.assertIn("_breakable_identifier_html", metadata_source)
        self.assertIn("unsafe_allow_html=True", metadata_source)
        self.assertNotIn("render_compact_metric_grid", metadata_source)

    def test_ai_analyst_answer_normalizes_noisy_topic_for_display_only(self):
        from app import streamlit_app

        raw_topic_name = "Topic 2: hai / ola / nahi"
        expected_display = "Topic 2: noisy / mixed-language complaints"
        payloads = [
            {
                "answer": f"当前主要投诉主题为 {raw_topic_name}。",
                "evidence": [{"topic_id": 2, "topic_name": raw_topic_name}],
                "metrics": {},
                "status": "ok",
            },
            {
                "answer": f"当前主要投诉主题为 {raw_topic_name}。",
                "evidence": [],
                "metrics": {
                    "top_topics": [{"topic_id": 2, "topic_name": raw_topic_name}]
                },
                "status": "ok",
            },
        ]

        for payload in payloads:
            with self.subTest(source="evidence" if payload["evidence"] else "metrics"):
                original = copy.deepcopy(payload)
                display_answer = streamlit_app.normalize_ai_analyst_answer_display(payload)

                self.assertIn(expected_display, display_answer)
                self.assertNotIn(raw_topic_name, display_answer)
                self.assertEqual(payload, original)
                self.assertIn(raw_topic_name, payload["answer"])

        normal_topic = "Topic 1: ride / driver / drivers"
        normal_payload = {
            "answer": f"当前主要投诉主题为 {normal_topic}。",
            "evidence": [{"topic_id": 1, "topic_name": normal_topic}],
        }
        self.assertEqual(
            streamlit_app.normalize_ai_analyst_answer_display(normal_payload),
            normal_payload["answer"],
        )

        with patch.object(streamlit_app.st, "markdown"), patch.object(
            streamlit_app.st, "success"
        ) as success_mock:
            streamlit_app.render_ai_analyst_answer(payloads[0])
        success_mock.assert_called_once_with(
            f"当前主要投诉主题为 {expected_display}。"
        )

    def test_ai_analyst_evidence_uses_two_column_rows_without_dropping_items(self):
        from app import streamlit_app

        evidence = [
            {"review_id": f"r{index}", "review_description": f"review {index}"}
            for index in range(1, 6)
        ]
        rendered_titles: list[str] = []

        with patch.object(streamlit_app.st, "markdown"), patch.object(
            streamlit_app.st,
            "columns",
            side_effect=lambda count: [DummyColumn() for _ in range(count)],
        ) as columns_mock, patch.object(
            streamlit_app,
            "render_evidence_card",
            side_effect=lambda item, title, fallback_rank: rendered_titles.append(title),
        ):
            streamlit_app.render_ai_analyst_evidence(evidence)

        self.assertEqual(
            rendered_titles,
            ["Evidence 1", "Evidence 2", "Evidence 3", "Evidence 4", "Evidence 5"],
        )
        self.assertEqual(columns_mock.call_count, 2)
        columns_mock.assert_called_with(2)

        evidence_function = next(
            node
            for node in self.tree.body
            if isinstance(node, ast.FunctionDef) and node.name == "render_ai_analyst_evidence"
        )
        self.assertIn("render_evidence_grid", ast.unparse(evidence_function))

    def test_ai_analyst_metrics_summarize_real_fields_and_keep_raw_json(self):
        from app import streamlit_app

        result = {
            "evidence": [{"review_id": "r1"}, {"review_id": "r2"}],
            "metrics": {
                "collection_name": "ola_negative_reviews",
                "top_k": 5,
                "generation_mode": "mock",
                "grounding_checks": {
                    "evidence_used_count": 2,
                    "unsupported_claims_detected": [],
                    "api_called": False,
                    "fallback_to_mock": False,
                    "parse_error": False,
                    "invalid_evidence_ids": [],
                },
            },
        }
        original = copy.deepcopy(result)

        metric_items = streamlit_app.build_ai_analyst_metric_items(result)
        items = {label: value for label, value, _ in metric_items}

        self.assertEqual(items["Collection"], "Negative Reviews")
        self.assertEqual(items["Top K"], 5)
        self.assertEqual(items["Evidence"], 2)
        self.assertEqual(items["Evidence Used"], 2)
        self.assertEqual(items["Unsupported Claims"], 0)
        self.assertIs(items["API Called"], False)
        self.assertIs(items["Fallback"], False)
        self.assertIs(items["Parse Error"], False)
        self.assertEqual(items["Invalid Evidence IDs"], 0)
        self.assertEqual(items["Generation Mode"], "mock")
        self.assertEqual(result, original)
        self.assertEqual(result["metrics"]["collection_name"], "ola_negative_reviews")

        self.assertEqual(
            streamlit_app.ai_analyst_collection_display_name("ola_all_reviews"),
            "All Reviews",
        )
        self.assertEqual(
            streamlit_app.ai_analyst_collection_display_name("custom_collection"),
            "custom_collection",
        )

        with patch.object(streamlit_app.st, "markdown"), patch.object(
            streamlit_app, "render_ai_analyst_metric_grid"
        ) as grid_mock, patch.object(
            streamlit_app.st, "expander", return_value=DummyColumn()
        ), patch.object(streamlit_app.st, "json") as json_mock:
            streamlit_app.render_ai_analyst_metrics(result)

        grid_mock.assert_called_once_with(metric_items, columns_per_row=4)
        json_mock.assert_called_once_with(result["metrics"])

        metrics_function = next(
            node
            for node in self.tree.body
            if isinstance(node, ast.FunctionDef) and node.name == "render_ai_analyst_metrics"
        )
        metrics_source = ast.unparse(metrics_function)
        self.assertIn("render_ai_analyst_metric_grid", metrics_source)
        self.assertIn("查看完整 Metrics JSON", metrics_source)
        self.assertIn("st.json(metrics)", metrics_source)

    def test_ai_analyst_collection_uses_text_card_without_ellipsis(self):
        from app import streamlit_app

        columns = [DummyColumn() for _ in range(4)]
        items = [
            ("Collection", "Negative Reviews", "raw identifier in full Metrics JSON"),
            ("Top K", 5, "requested retrieval depth"),
            ("Evidence", 5, "returned evidence items"),
            ("Evidence Used", 5, "summary citations"),
        ]
        with patch.object(
            streamlit_app.st,
            "columns",
            return_value=columns,
        ), patch.object(
            streamlit_app,
            "render_text_metric_card",
        ) as text_card_mock, patch.object(
            streamlit_app,
            "render_kpi_card",
        ) as kpi_mock:
            streamlit_app.render_ai_analyst_metric_grid(items)

        text_card_mock.assert_called_once_with(
            columns[0],
            "Collection",
            "Negative Reviews",
            "raw identifier in full Metrics JSON",
        )
        self.assertEqual(kpi_mock.call_count, 3)

        class MarkdownColumn:
            def __init__(self):
                self.html = ""

            def markdown(self, html, **kwargs):
                self.html = html

        for display_value in ("Negative Reviews", "All Reviews"):
            with self.subTest(display_value=display_value):
                column = MarkdownColumn()
                streamlit_app.render_text_metric_card(
                    column,
                    "Collection",
                    display_value,
                )
                self.assertIn(display_value, column.html)
                self.assertNotIn("...", column.html)
                self.assertIn("text-metric-value", column.html)

        self.assertIn("white-space: normal", self.source)
        self.assertIn("text-overflow: clip", self.source)

    def test_ai_analyst_summary_and_details_use_compact_two_level_layout(self):
        demo_function = next(
            node
            for node in self.tree.body
            if isinstance(node, ast.FunctionDef) and node.name == "render_ai_analyst_demo"
        )
        demo_source = ast.unparse(demo_function)

        self.assertIn("st.columns([1, 2])", demo_source)
        self.assertIn("render_ai_analyst_summary(result)", demo_source)
        self.assertIn("render_ai_analyst_detail_tabs(result)", demo_source)
        self.assertIn("详细结果 / Detail Inspector", demo_source)

    def test_ai_analyst_details_are_grouped_into_five_tabs(self):
        detail_function = next(
            node
            for node in self.tree.body
            if isinstance(node, ast.FunctionDef) and node.name == "render_ai_analyst_detail_tabs"
        )
        detail_source = ast.unparse(detail_function)

        self.assertIn("st.tabs", detail_source)
        for label in (
            "Evidence",
            "Metrics",
            "Warnings & Limitations",
            "Source Trace",
            "Raw Output",
        ):
            self.assertIn(label, detail_source)
        self.assertIn("render_ai_analyst_evidence", detail_source)
        self.assertIn("render_ai_analyst_metrics", detail_source)
        self.assertIn("st.columns(2)", detail_source)
        self.assertIn("st.json(result)", detail_source)
        self.assertNotIn("st.expander", detail_source)

    def test_ai_analyst_controls_do_not_render_an_empty_html_shell(self):
        render_function = next(
            node
            for node in self.tree.body
            if isinstance(node, ast.FunctionDef) and node.name == "render_ai_analyst_demo"
        )
        render_source = ast.unparse(render_function)

        self.assertNotIn("rag-shell", render_source)

    def test_source_does_not_import_heavy_agent_frameworks_or_secret_keys(self):
        for forbidden in (
            "import langchain",
            "from langchain",
            "import langgraph",
            "from langgraph",
            "llm_api_key",
            "openai_api_key",
            "authorization",
            "bearer",
            "sk-",
        ):
            self.assertNotIn(forbidden, self.lowered)

    def test_ai_analyst_agent_is_lazy_and_called_only_inside_analyze_button_branch(self):
        for node in self.tree.body:
            if isinstance(node, ast.ImportFrom) and node.module == "src.ai_analyst_agent":
                self.fail("streamlit_app.py should not import src.ai_analyst_agent at module import time")

        self.assertIn("@st.cache_resource(show_spinner=False)", self.source)
        self.assertIn("def load_ai_analyst_agent", self.source)
        self.assertIn("from src.ai_analyst_agent import run_ai_analyst_agent", self.source)
        self.assertIn("analyze_clicked = st.button", self.source)
        self.assertIn("if analyze_clicked:", self.source)

        render_function = next(
            node
            for node in self.tree.body
            if isinstance(node, ast.FunctionDef) and node.name == "render_ai_analyst_demo"
        )
        analyze_branch = next(
            node
            for node in ast.walk(render_function)
            if isinstance(node, ast.If)
            and isinstance(node.test, ast.Name)
            and node.test.id == "analyze_clicked"
        )
        calls_inside_branch = {
            node.func.id
            for node in ast.walk(analyze_branch)
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
        }
        self.assertIn("load_ai_analyst_agent", calls_inside_branch)
        self.assertIn("agent", calls_inside_branch)

    def test_ai_analyst_tab_does_not_call_tool_router_directly(self):
        render_function = next(
            node
            for node in self.tree.body
            if isinstance(node, ast.FunctionDef) and node.name == "render_ai_analyst_demo"
        )
        render_source = ast.unparse(render_function)

        self.assertNotIn("route_query(", render_source)
        self.assertNotIn("load_tool_router", render_source)
        self.assertNotIn("def load_tool_router", self.source)

    def test_ai_analyst_tab_is_between_rag_and_quality_tabs(self):
        tabs_start = self.source.index("tabs = st.tabs(")
        rag_index = self.source.index('"RAG Summary Demo"', tabs_start)
        ai_index = self.source.index('"AI Analyst"', tabs_start)
        quality_index = self.source.index('"Quality & Safety"', tabs_start)

        self.assertLess(rag_index, ai_index)
        self.assertLess(ai_index, quality_index)


if __name__ == "__main__":
    unittest.main()
