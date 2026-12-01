import ast
import copy
from contextlib import contextmanager
import py_compile
import unittest
from pathlib import Path
from unittest.mock import patch


class DummyColumn:
    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, traceback):
        return False

    def metric(self, *args, **kwargs):
        return None


@contextmanager
def dummy_expander(*args, **kwargs):
    yield


class StreamlitAppSourceTests(unittest.TestCase):
    def test_streamlit_app_compiles(self):
        py_compile.compile("app/streamlit_app.py", doraise=True)

    def test_streamlit_app_source_guards_external_api_and_agent_boundaries(self):
        source = Path("app/streamlit_app.py")
        self.assertTrue(source.exists())
        text = source.read_text(encoding="utf-8")
        lowered = text.lower()

        self.assertNotIn("agent_tools", lowered)
        self.assertNotIn("llm_api" + "_key", lowered)
        self.assertNotIn("openai_api" + "_key", lowered)
        self.assertNotIn("author" + "ization", lowered)
        self.assertNotIn("bear" + "er", lowered)
        self.assertNotIn(".env " + "contents", lowered)
        self.assertNotIn("print(", lowered)
        self.assertIn("allow_external_api = false", lowered)
        self.assertIn("generation_mode == \"api\" and not allow_external_api", lowered)

    def test_rag_pipeline_import_is_lazy(self):
        source = Path("app/streamlit_app.py")
        text = source.read_text(encoding="utf-8")
        tree = ast.parse(text)

        for node in tree.body:
            if isinstance(node, ast.ImportFrom) and node.module == "src.rag_pipeline":
                self.fail("streamlit_app.py should not import src.rag_pipeline at module import time")
            if isinstance(node, ast.Import):
                imported_names = {alias.name for alias in node.names}
                self.assertNotIn("src.rag_pipeline", imported_names)

        self.assertIn("def load_rag_summary_runner", text)

    def test_ai_analyst_agent_import_is_lazy(self):
        source = Path("app/streamlit_app.py")
        text = source.read_text(encoding="utf-8")
        tree = ast.parse(text)

        for node in tree.body:
            if isinstance(node, ast.ImportFrom) and node.module == "src.ai_analyst_agent":
                self.fail("streamlit_app.py should not import src.ai_analyst_agent at module import time")
            if isinstance(node, ast.Import):
                imported_names = {alias.name for alias in node.names}
                self.assertNotIn("src.ai_analyst_agent", imported_names)

        self.assertIn("def load_ai_analyst_agent", text)

    def test_ai_analyst_evidence_renderer_handles_empty_dict_and_string_payloads(self):
        from app import streamlit_app

        payloads = [
            [],
            [{"review_id": "r1", "review_description": "Driver cancelled", "rating": 1}],
            ["plain evidence text"],
            [{"custom_field": {"nested": True}}],
        ]

        with patch.object(streamlit_app.st, "info"), patch.object(
            streamlit_app.st, "code"
        ), patch.object(streamlit_app.st, "json"), patch.object(
            streamlit_app, "render_evidence_card"
        ):
            for payload in payloads:
                streamlit_app.render_ai_analyst_evidence(payload)

    def test_retrieval_success_table_uses_display_rows_without_full_top_results(self):
        source = Path("app/streamlit_app.py")
        text = source.read_text(encoding="utf-8")

        self.assertIn('retrieval["success_case_display_rows"]', text)
        self.assertNotIn('safe_display_dataframe(retrieval["success_cases"])', text)

    def test_product_style_dashboard_source_contains_width_limit_and_workbench_helpers(self):
        source = Path("app/streamlit_app.py")
        text = source.read_text(encoding="utf-8")
        lowered = text.lower()

        self.assertIn("max-width: min(1500px, 92vw)", lowered)
        self.assertIn("render_section_header", text)
        self.assertIn("render_feature_card", text)
        self.assertIn("render_pipeline_timeline", text)
        self.assertIn("render_evidence_card", text)
        self.assertIn("Release Readiness", text)
        self.assertIn('"Phase 7.6.3 "', text)
        self.assertIn('"Phase 7.7.0 "', text)
        self.assertIn('"Phase 7.7.1 "', text)
        self.assertIn('"Phase 7.7.1.1 "', text)
        self.assertIn('"Phase 7.7.1.2 "', text)
        self.assertIn('"Phase 7.7.1.3 "', text)
        self.assertIn("capability_checkpoint", text)
        self.assertIn("current_packaging_stage", text)
        self.assertIn("roadmap-group", text)
        self.assertIn("current-phase", text)

    def test_release_readiness_roadmap_marks_only_phase_7_7_1_3_current(self):
        from app import streamlit_app
        from src.dashboard_data import load_dashboard_snapshot

        project = load_dashboard_snapshot()["project"]
        with patch.object(streamlit_app.st, "markdown") as markdown_mock:
            streamlit_app.render_pipeline_timeline(
                project["completed_phases"],
                project["current_packaging_stage"],
            )

        roadmap_html = markdown_mock.call_args.args[0]
        phase_7_7_1_2 = (
            "Phase 7.7.1.2 RAG Evidence Layout Consistency &amp; Final Freeze Recheck"
        )
        phase_7_7_1_3 = (
            "Phase 7.7.1.3 Final Display Consistency Fix &amp; Dashboard Freeze Approval Prep"
        )
        self.assertIn(phase_7_7_1_2, roadmap_html)
        self.assertIn(phase_7_7_1_3, roadmap_html)
        self.assertEqual(roadmap_html.count('class="phase-row current-phase"'), 1)
        self.assertIn(
            '<div class="phase-row current-phase">'
            f'<div class="phase-detail">{phase_7_7_1_3}</div>'
            '<span class="phase-badge">Current</span>',
            roadmap_html,
        )
        self.assertNotIn(
            '<div class="phase-row current-phase">'
            f'<div class="phase-detail">{phase_7_7_1_2}</div>',
            roadmap_html,
        )
        self.assertNotIn("Phase 7.7.1.4", roadmap_html)

    def test_dashboard_snapshot_cache_key_uses_current_packaging_stage(self):
        source = Path("app/streamlit_app.py").read_text(encoding="utf-8")

        self.assertIn("def get_dashboard_snapshot(snapshot_version", source)
        self.assertIn("get_dashboard_snapshot(CURRENT_PACKAGING_STAGE)", source)

    def test_dashboard_truth_boundaries_and_distilbert_training_copy_are_current(self):
        source = Path("app/streamlit_app.py")
        text = source.read_text(encoding="utf-8")

        self.assertIn("deterministic rule-based Tool Router", text)
        self.assertIn("lightweight single-turn AI Analyst Orchestrator", text)
        self.assertIn("不是完整 Agent", text)
        self.assertIn("没有多轮 memory、planner 或 autonomous loop", text)
        self.assertIn("没有使用 LangChain / LangGraph", text)
        self.assertIn("不是生产系统或云部署系统", text)
        self.assertIn("custom PyTorch training loop", text)
        self.assertNotIn("HuggingFace Trainer", text)

    def test_top_results_expander_helper_is_defined(self):
        source = Path("app/streamlit_app.py")
        text = source.read_text(encoding="utf-8")
        tree = ast.parse(text)
        defined_functions = {node.name for node in tree.body if isinstance(node, ast.FunctionDef)}

        self.assertIn("render_top_results_expanders", defined_functions)

    def test_nested_expander_prone_helpers_do_not_open_expanders(self):
        source = Path("app/streamlit_app.py")
        tree = ast.parse(source.read_text(encoding="utf-8"))
        function_bodies = {
            node.name: ast.unparse(node)
            for node in tree.body
            if isinstance(node, ast.FunctionDef)
        }

        self.assertNotIn("st.expander", function_bodies["render_representative_review_card"])
        self.assertNotIn("st.expander", function_bodies["render_evidence_card"])
        self.assertIn("st.expander", function_bodies["render_top_results_expanders"])
        self.assertNotIn("render_representative_review_card(", function_bodies["render_top_results_expanders"])
        self.assertNotIn("render_evidence_card(", function_bodies["render_top_results_expanders"])

    def test_run_app_uses_8601_default_port(self):
        text = Path("run_app.bat").read_text(encoding="utf-8").lower()

        self.assertIn("--server.address=127.0.0.1", text)
        self.assertIn("--server.port=8601", text)

    def test_called_custom_render_helpers_are_defined(self):
        source = Path("app/streamlit_app.py")
        tree = ast.parse(source.read_text(encoding="utf-8"))
        defined_functions = {node.name for node in tree.body if isinstance(node, ast.FunctionDef)}
        helper_prefixes = (
            "render_",
            "parse_",
            "safe_",
            "format_",
            "truncate_",
            "html_",
            "readable_",
            "rag_",
            "show_",
            "as_",
            "load_",
            "get_",
        )
        imported_or_builtin_helpers = {"load_dashboard_snapshot", "normalize_dataframe_for_streamlit"}
        called_helpers = {
            node.func.id
            for node in ast.walk(tree)
            if isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id.startswith(helper_prefixes)
        }

        self.assertFalse(called_helpers - defined_functions - imported_or_builtin_helpers)

    def test_render_top_results_expanders_handles_empty_dict_list_and_stringified_payloads(self):
        from app import streamlit_app

        cases = [
            None,
            [],
            [
                {
                    "query_id": "q1",
                    "query": "refund issue",
                    "top_results": [
                        {
                            "rank": 1,
                            "review_id": "r1",
                            "rating": 1,
                            "sentiment_label": "negative",
                            "topic_name": "refund",
                            "similarity": 0.9,
                            "review_description": "charged extra and no refund",
                        }
                    ],
                }
            ],
            [
                {
                    "query_id": "q2",
                    "query": "login issue",
                    "top_results": "[{'rank': 1, 'review_id': 'r2', 'review_description': 'app does not open'}]",
                }
            ],
            [{"query_id": "q3", "query": "missing payload"}],
        ]

        with patch.object(streamlit_app.st, "expander", dummy_expander), patch.object(
            streamlit_app.st, "caption"
        ), patch.object(streamlit_app.st, "markdown"), patch.object(streamlit_app, "safe_display_dataframe"):
            for payload in cases:
                streamlit_app.render_top_results_expanders(payload, "Top results")

    def test_representative_review_formatting_handles_dict_stringified_dict_and_missing_fields(self):
        from app import streamlit_app

        dict_payload = {
            "review_description": "Driver cancelled after I waited.",
            "rating": 1,
            "review_date": "2021-01-01",
            "country_code": "in",
            "laguage_code": "en",
            "review_id": "r1",
        }
        stringified_payload = "{'review_description': 'App does not open', 'rating': 2, 'review_id': 'r2'}"
        missing_payload = {"review_id": "r3"}

        formatted_dict = streamlit_app.format_representative_review(dict_payload)
        formatted_string = streamlit_app.format_representative_review(stringified_payload)
        formatted_missing = streamlit_app.format_representative_review(missing_payload)

        self.assertEqual(formatted_dict["text"], "Driver cancelled after I waited.")
        self.assertEqual(formatted_dict["language_code"], "en")
        self.assertEqual(formatted_string["text"], "App does not open")
        self.assertEqual(formatted_string["review_date"], "N/A")
        self.assertEqual(formatted_missing["text"], "N/A")
        self.assertEqual(formatted_missing["rating"], "N/A")

    def test_generated_summary_is_split_into_display_sections(self):
        from app import streamlit_app

        summary_text = (
            "用户问题：refund payment issue\n"
            "主要抱怨点：用户提到退款和额外扣费。\n"
            "代表性证据：review_id=r1, rating=1: charged cancellation fee.\n"
            "谨慎建议：保留多条 evidence 交叉判断。\n"
            "注意：仅代表本次 top-k evidence。"
        )

        sections = streamlit_app.format_summary_sections(summary_text)

        self.assertEqual(sections["核心结论 / Main finding"], "用户提到退款和额外扣费。")
        self.assertEqual(sections["代表证据 / Representative evidence"], "review_id=r1, rating=1: charged cancellation fee.")
        self.assertIn("保留多条 evidence", sections["注意事项 / Caveat"])

    def test_evidence_title_uses_fallback_rank_when_rank_is_missing(self):
        from app import streamlit_app

        self.assertEqual(streamlit_app.evidence_display_title({}, 1), "Top-1")
        self.assertEqual(streamlit_app.evidence_display_title({"rank": ""}, 2), "Top-2")
        self.assertEqual(streamlit_app.evidence_display_title({"rank": 3}, 9), "Top-3")

    def test_evidence_grid_preserves_order_for_odd_even_and_empty_lists(self):
        from app import streamlit_app

        for item_count in range(7):
            evidence = list(range(item_count))
            rendered: list[tuple[int, int]] = []
            with self.subTest(item_count=item_count), patch.object(
                streamlit_app.st,
                "columns",
                side_effect=lambda count: [DummyColumn() for _ in range(count)],
            ) as columns_mock:
                streamlit_app.render_evidence_grid(
                    evidence,
                    lambda item, index: rendered.append((item, index)),
                )

            self.assertEqual(rendered, [(item, item + 1) for item in evidence])
            self.assertEqual(columns_mock.call_count, item_count // 2)

    def test_rag_review_grids_keep_retrieved_and_used_titles_and_all_five_items(self):
        from app import streamlit_app

        evidence = [{"review_id": f"r{index}"} for index in range(1, 6)]
        rendered: list[tuple[str | None, int, str]] = []

        with patch.object(
            streamlit_app.st,
            "columns",
            side_effect=lambda count: [DummyColumn() for _ in range(count)],
        ) as columns_mock, patch.object(
            streamlit_app,
            "render_evidence_card",
            side_effect=lambda item, title, fallback_rank: rendered.append(
                (title, fallback_rank, item["review_id"])
            ),
        ):
            streamlit_app.render_review_evidence_grid(evidence)
            streamlit_app.render_review_evidence_grid(evidence, title_prefix="Evidence")

        self.assertEqual(
            rendered[:5],
            [(None, index, f"r{index}") for index in range(1, 6)],
        )
        self.assertEqual(
            rendered[5:],
            [(f"Evidence {index}", index, f"r{index}") for index in range(1, 6)],
        )
        self.assertEqual(columns_mock.call_count, 4)
        columns_mock.assert_called_with(2)

    def test_rag_evidence_inspector_keeps_tabs_empty_states_and_table_audit_entry(self):
        from app import streamlit_app

        result = {"retrieved_reviews": [], "summary": {"evidence_used": []}}
        with patch.object(streamlit_app.st, "markdown"), patch.object(
            streamlit_app.st,
            "tabs",
            return_value=[DummyColumn(), DummyColumn()],
        ) as tabs_mock, patch.object(
            streamlit_app.st, "expander", wraps=dummy_expander
        ) as expander_mock, patch.object(
            streamlit_app.st, "warning"
        ) as warning_mock, patch.object(
            streamlit_app.st, "caption"
        ) as caption_mock, patch.object(
            streamlit_app, "safe_display_dataframe"
        ) as dataframe_mock:
            streamlit_app.render_rag_evidence_inspector(result)

        tabs_mock.assert_called_once_with(["Retrieved Evidence", "Evidence Used"])
        expander_mock.assert_called_once_with("查看 retrieved evidence 表格", expanded=False)
        warning_mock.assert_called_once_with("没有检索到评论证据。")
        caption_mock.assert_called_once_with("本次 summary 没有使用 evidence。")
        dataframe_mock.assert_called_once_with([], height=260)

    def test_evidence_topic_display_is_normalized_without_mutating_payload(self):
        from app import streamlit_app

        noisy = {
            "review_id": "r-noisy",
            "topic_id": 2,
            "topic_name": "Topic 2: hai / ola / nahi",
            "review_description": "Mixed-language complaint",
        }
        normal = {
            "review_id": "r-normal",
            "topic_id": 4,
            "topic_name": "Topic 4: app / working / login",
            "review_description": "Login failed",
        }
        original_noisy = copy.deepcopy(noisy)
        original_normal = copy.deepcopy(normal)

        with patch.object(streamlit_app.st, "markdown") as markdown_mock:
            streamlit_app.render_evidence_card(noisy, fallback_rank=1)
            noisy_html = markdown_mock.call_args.args[0]
            streamlit_app.render_evidence_card(normal, fallback_rank=2)
            normal_html = markdown_mock.call_args.args[0]

        self.assertIn("Topic 2: noisy / mixed-language complaints", noisy_html)
        self.assertIn("Topic 4: app / working / login", normal_html)
        self.assertNotIn("topic Topic 2", noisy_html)
        self.assertNotIn("topic Topic 4", normal_html)
        self.assertEqual(noisy, original_noisy)
        self.assertEqual(normal, original_normal)

    def test_rag_controls_do_not_render_an_empty_html_shell(self):
        source = Path("app/streamlit_app.py")
        tree = ast.parse(source.read_text(encoding="utf-8"))
        render_function = next(
            node
            for node in tree.body
            if isinstance(node, ast.FunctionDef) and node.name == "render_rag_summary_demo"
        )

        self.assertNotIn("rag-shell", ast.unparse(render_function))

    def test_rag_demo_reuses_one_existing_runner_and_one_evidence_inspector(self):
        source = Path("app/streamlit_app.py")
        tree = ast.parse(source.read_text(encoding="utf-8"))
        render_function = next(
            node
            for node in tree.body
            if isinstance(node, ast.FunctionDef) and node.name == "render_rag_summary_demo"
        )
        called_names = [
            node.func.id
            for node in ast.walk(render_function)
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
        ]

        self.assertEqual(called_names.count("load_rag_summary_runner"), 1)
        self.assertEqual(called_names.count("run_grounded_rag_summary"), 1)
        self.assertEqual(called_names.count("render_rag_evidence_inspector"), 1)

    def test_render_retrieval_evaluation_handles_empty_and_missing_top_results(self):
        from app import streamlit_app

        snapshot = {
            "retrieval": {
                "metrics_by_collection": {
                    "ola_all_reviews": {
                        "all_queries": {
                            "precision_at_3": 0.5,
                            "hit_at_5": 1.0,
                            "mrr": 0.5,
                        }
                    },
                    "ola_negative_reviews": {
                        "suitable_queries": {"precision_at_3": 1.0, "mrr": 1.0},
                        "complaint_only": {"mrr": 1.0},
                    },
                },
                "success_cases": [{"query_id": "q1", "query": "refund", "top_results": ""}],
                "success_case_display_rows": [{"query_id": "q1", "query": "refund"}],
                "low_score_cases": [],
                "low_score_case_display_rows": [],
            }
        }

        with patch.object(streamlit_app.st, "columns", return_value=[DummyColumn(), DummyColumn(), DummyColumn(), DummyColumn()]), patch.object(
            streamlit_app.st, "subheader"
        ), patch.object(streamlit_app.st, "expander", dummy_expander), patch.object(
            streamlit_app.st, "markdown"
        ), patch.object(streamlit_app, "safe_display_dataframe"), patch.object(
            streamlit_app, "render_top_results_expanders"
        ):
            streamlit_app.render_retrieval_evaluation(snapshot)


if __name__ == "__main__":
    unittest.main()
