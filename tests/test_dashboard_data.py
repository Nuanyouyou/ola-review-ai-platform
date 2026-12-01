import json
import unittest
from pathlib import Path

import pandas as pd
import pyarrow as pa


class DashboardDataTests(unittest.TestCase):
    def test_module_does_not_import_streamlit_agent_or_api_runner(self):
        source = Path("src/dashboard_data.py")
        self.assertTrue(source.exists())
        text = source.read_text(encoding="utf-8").lower()

        self.assertNotIn("import streamlit", text)
        self.assertNotIn("agent_tools", text)
        self.assertNotIn("tool_router", text)
        self.assertNotIn("call_openai_compatible_api", text)
        self.assertNotIn("run_real_api_summary_examples", text)

    def test_safe_read_json_handles_missing_and_invalid_files(self):
        from src.dashboard_data import safe_read_json

        missing = safe_read_json(Path("missing-dashboard-file.json"))
        self.assertIsNone(missing["data"])
        self.assertTrue(missing["warnings"])
        self.assertIn("missing", missing["warnings"][0].lower())

        tmp_path = Path("tmp_bad_dashboard.json")
        tmp_path.write_text("{bad json", encoding="utf-8")
        try:
            invalid = safe_read_json(tmp_path)
        finally:
            tmp_path.unlink(missing_ok=True)
        self.assertIsNone(invalid["data"])
        self.assertTrue(invalid["warnings"])
        self.assertIn("json", invalid["warnings"][0].lower())

    def test_safe_read_csv_handles_missing_files(self):
        from src.dashboard_data import safe_read_csv

        result = safe_read_csv(Path("missing-dashboard-file.csv"))
        self.assertIsNone(result["data"])
        self.assertTrue(result["warnings"])
        self.assertIn("missing", result["warnings"][0].lower())

    def test_load_sentiment_overview_reads_distribution_and_neutral_note(self):
        from src.dashboard_data import load_sentiment_overview

        overview = load_sentiment_overview()
        self.assertEqual(overview["total_reviews"], 3578)
        self.assertEqual(overview["sentiment_counts"]["negative"], 1888)
        self.assertEqual(overview["sentiment_counts"]["neutral"], 160)
        self.assertEqual(overview["sentiment_counts"]["positive"], 1530)
        self.assertIn("neutral", overview["neutral_bottleneck_note"].lower())
        self.assertFalse(overview["warnings"])

    def test_load_model_performance_uses_macro_f1_and_labels_minilm_correctly(self):
        from src.dashboard_data import load_model_performance

        performance = load_model_performance()
        rows = performance["rows"]
        names = [row["model"] for row in rows]
        self.assertIn("TF-IDF Random Forest", names)
        self.assertIn("MiniLM embedding + Logistic Regression", names)
        self.assertIn("DistilBERT true fine-tuning", names)
        self.assertIn("Negative vs Positive TF-IDF + Logistic Regression", names)
        self.assertTrue(all("macro_f1" in row for row in rows))

        minilm_row = next(row for row in rows if row["model"].startswith("MiniLM"))
        self.assertIn("embedding", minilm_row["method_note"].lower())
        self.assertNotIn("fine-tuning", minilm_row["method_note"].lower())

        distilbert_row = next(row for row in rows if row["model"].startswith("DistilBERT"))
        self.assertIn("custom pytorch training loop", distilbert_row["method_note"].lower())
        self.assertNotIn("huggingface trainer", distilbert_row["method_note"].lower())
        self.assertIn("neutral", performance["neutral_bottleneck_note"].lower())

    def test_load_topic_summary_reads_seven_topics(self):
        from src.dashboard_data import load_topic_summary

        topics = load_topic_summary()
        self.assertEqual(topics["negative_review_count"], 1888)
        self.assertEqual(topics["kmeans_k"], 7)
        self.assertEqual(len(topics["topics"]), 7)
        self.assertIn("topic_name", topics["topics"][0])
        self.assertIn("topic_display_name", topics["topics"][0])
        self.assertIn("representative_reviews", topics["topics"][0])

    def test_topic_summary_adds_clean_display_names_without_overwriting_original(self):
        from src.dashboard_data import load_topic_summary

        topics = load_topic_summary()["topics"]

        self.assertTrue(all(topic.get("topic_display_name") for topic in topics))
        noisy_topics = [
            topic
            for topic in topics
            if topic.get("topic_display_name") != topic.get("topic_name")
        ]
        self.assertTrue(noisy_topics)
        self.assertTrue(
            any("noisy" in topic["topic_display_name"].lower() or "mixed-language" in topic["topic_display_name"].lower() for topic in noisy_topics)
        )
        self.assertTrue(all("topic_original_name" in topic for topic in topics))

    def test_load_retrieval_metrics_reads_collection_scopes(self):
        from src.dashboard_data import load_retrieval_metrics

        retrieval = load_retrieval_metrics()
        collections = retrieval["metrics_by_collection"]
        self.assertIn("ola_all_reviews", collections)
        self.assertIn("ola_negative_reviews", collections)
        self.assertAlmostEqual(collections["ola_all_reviews"]["all_queries"]["precision_at_3"], 0.8888888888888888)
        self.assertAlmostEqual(collections["ola_negative_reviews"]["suitable_queries"]["precision_at_5"], 1.0)
        self.assertIn("weak", retrieval["evaluation_note"].lower())
        self.assertIn("gold", retrieval["evaluation_note"].lower())

    def test_load_summary_quality_and_real_api_validation(self):
        from src.dashboard_data import load_real_api_validation, load_summary_quality_metrics

        quality = load_summary_quality_metrics()
        self.assertEqual(quality["evaluation_type"], "lightweight_engineering_guard")
        self.assertFalse(quality["is_gold_benchmark"])
        self.assertIn("mixed_evidence_warning_coverage", quality["metrics"])

        real_api = load_real_api_validation()
        self.assertEqual(real_api["num_queries"], 3)
        self.assertEqual(real_api["model"], "deepseek-v4-pro")
        self.assertTrue(real_api["external_api_called"])
        self.assertAlmostEqual(real_api["quality_guard_summary"]["mixed_evidence_warning_coverage"], 1.0)

    def test_load_dashboard_snapshot_omits_api_key_and_env_content(self):
        from src.dashboard_data import load_dashboard_snapshot

        snapshot = load_dashboard_snapshot()
        encoded = json.dumps(snapshot, ensure_ascii=False)
        self.assertIn("sentiment", snapshot)
        self.assertIn("model_performance", snapshot)
        self.assertIn("real_api_validation", snapshot)
        self.assertNotIn("LLM_API" + "_KEY", encoded)
        self.assertNotIn("OPENAI_API" + "_KEY", encoded)
        self.assertNotIn("Bear" + "er" + " ", encoded)
        self.assertNotIn(".env " + "contents", encoded)

    def test_normalize_dataframe_for_streamlit_handles_complex_object_columns(self):
        from src.dashboard_data import normalize_dataframe_for_streamlit

        dataframe = pd.DataFrame(
            {
                "query_id": ["q1", "q2", "q3", "q4"],
                "top_results": [
                    [{"review_id": "r1", "rank": 1}],
                    "",
                    {"review_id": "r2", "rank": 2},
                    None,
                ],
                "mixed_object": ["", None, ["positive", "negative"], {"risk": "ranking"}],
                "precision_at_3": [1.0, 0.5, 0.0, 0.25],
                "count": [3, 2, 1, 0],
            }
        )

        normalized = normalize_dataframe_for_streamlit(dataframe)

        self.assertEqual(normalized.loc[3, "top_results"], "")
        self.assertIn('"review_id": "r1"', normalized.loc[0, "top_results"])
        self.assertIn('"risk": "ranking"', normalized.loc[3, "mixed_object"])
        self.assertTrue(pd.api.types.is_numeric_dtype(normalized["precision_at_3"]))
        self.assertTrue(pd.api.types.is_integer_dtype(normalized["count"]))
        pa.Table.from_pandas(normalized, preserve_index=False)

    def test_completed_phase_list_and_current_checkpoints_are_truth_consistent(self):
        from src.dashboard_data import load_dashboard_snapshot

        project = load_dashboard_snapshot()["project"]
        phases = project["completed_phases"]

        self.assertIn("Phase 6.5 OpenAI-compatible API mode", phases)
        self.assertIn("Phase 6.6 summary quality guard", phases)
        self.assertIn("Phase 6.7 real API small-sample validation", phases)
        self.assertIn("Phase 6.7.1 mixed evidence prompt guard", phases)
        self.assertIn("Phase 7 Streamlit Dashboard", phases)
        self.assertIn("Phase 7.1 Dashboard smoke check and polish", phases)
        self.assertIn("Phase 7.1.1 Dashboard DataFrame rendering bugfix", phases)
        self.assertIn("Phase 7.3 Dashboard Product-style Redesign", phases)
        self.assertIn("Phase 7.3.1 Dashboard runtime bugfix and layout tuning", phases)
        self.assertIn("Phase 7.3.2 Dashboard nested expander bugfix and port update", phases)
        self.assertIn("Phase 7.3.3 RAG Demo polish and evidence display cleanup", phases)
        self.assertIn("Phase 7.6.3 Agent Orchestrator Evaluation + Checkpoint Consistency Fix", phases)
        self.assertIn("Phase 7.7.0 Dashboard Truth Consistency & Release Readiness Gate", phases)
        self.assertIn(
            "Phase 7.7.1 Final Dashboard Polish + AI Analyst Layout Optimization + Final Screenshot Packaging",
            phases,
        )
        self.assertIn(
            "Phase 7.7.1.1 Final Dashboard Visual Micro-polish & Freeze Gate",
            phases,
        )
        self.assertIn(
            "Phase 7.7.1.2 RAG Evidence Layout Consistency & Final Freeze Recheck",
            phases,
        )
        self.assertIn(
            "Phase 7.7.1.3 Final Display Consistency Fix & Dashboard Freeze Approval Prep",
            phases,
        )
        self.assertFalse(any(phase.startswith("Phase 7.7.1.4") for phase in phases))
        self.assertEqual(
            project["capability_checkpoint"],
            "Phase 7.6.3 Agent Orchestrator Evaluation + Checkpoint Consistency Fix",
        )
        self.assertEqual(
            project["current_packaging_stage"],
            "Phase 7.7.1.3 Final Display Consistency Fix & Dashboard Freeze Approval Prep",
        )
        self.assertEqual(project["current_phase"], project["current_packaging_stage"])
        self.assertIn("deterministic rule-based Tool Router", project["boundary_note"])
        self.assertIn("lightweight single-turn AI Analyst Orchestrator", project["boundary_note"])
        self.assertIn("not a full Agent", project["boundary_note"])
        self.assertIn("no multi-turn memory", project["boundary_note"])
        self.assertIn("LangChain", project["boundary_note"])
        self.assertIn("LangGraph", project["boundary_note"])

    def test_retrieval_success_case_display_rows_exclude_full_top_results(self):
        from src.dashboard_data import load_retrieval_metrics

        retrieval = load_retrieval_metrics()
        display_rows = retrieval["success_case_display_rows"]

        self.assertTrue(display_rows)
        required_columns = {
            "query_id",
            "query",
            "collection_name",
            "precision_at_3",
            "precision_at_5",
            "hit_at_5",
            "mrr",
            "expected_sentiment",
        }
        self.assertTrue(required_columns.issubset(display_rows[0]))
        self.assertNotIn("top_results", display_rows[0])

    def test_real_retrieval_case_payloads_are_arrow_safe_after_normalization(self):
        from src.dashboard_data import load_dashboard_snapshot, normalize_dataframe_for_streamlit

        retrieval = load_dashboard_snapshot()["retrieval"]
        frames = [
            pd.DataFrame(retrieval["success_cases"]),
            pd.DataFrame(retrieval["low_score_cases"]),
        ]

        for dataframe in frames:
            normalized = normalize_dataframe_for_streamlit(dataframe)
            pa.Table.from_pandas(normalized, preserve_index=False)


if __name__ == "__main__":
    unittest.main()
