from __future__ import annotations

import importlib
import json
import sys
import unittest
from pathlib import Path


SENSITIVE_MARKERS = ["sk-", "Bearer ", "Authorization", "OPENAI_API_KEY=", "LLM_API_KEY="]


def stringify_payload(payload) -> str:
    return json.dumps(payload, ensure_ascii=False, default=str)


class AgentToolsTests(unittest.TestCase):
    def test_agent_tools_imports_without_streamlit_or_external_api_modules(self):
        sys.modules.pop("src.agent_tools", None)
        before_modules = set(sys.modules)
        module = importlib.import_module("src.agent_tools")
        imported_modules = set(sys.modules) - before_modules

        self.assertTrue(hasattr(module, "get_project_overview_tool"))
        self.assertNotIn("streamlit", imported_modules)
        self.assertNotIn("openai", imported_modules)
        self.assertNotIn("chromadb", imported_modules)

    def test_project_overview_tool_returns_structured_dict(self):
        from src.agent_tools import get_project_overview_tool

        payload = get_project_overview_tool()

        self.assertEqual(payload["tool_name"], "get_project_overview_tool")
        self.assertIn(payload["status"], {"ok", "warning"})
        self.assertIn("cleaned_review_count", payload["data"])
        self.assertIn("sentiment_distribution", payload["data"])
        self.assertIn("source_files", payload)

    def test_model_performance_tool_documents_distilbert_and_minilm_boundaries(self):
        from src.agent_tools import get_model_performance_tool

        payload = get_model_performance_tool()
        payload_text = stringify_payload(payload)

        self.assertIn("DistilBERT true fine-tuning", payload_text)
        self.assertIn("MiniLM embedding", payload_text)
        self.assertIn("not fine-tuning", payload_text)
        self.assertIn("cannot replace", payload_text)

    def test_negative_topics_tool_returns_exploratory_warning_and_limits_top_n(self):
        from src.agent_tools import get_negative_topics_tool

        payload = get_negative_topics_tool(top_n=999)

        self.assertIn(payload["status"], {"ok", "warning"})
        self.assertLessEqual(len(payload["data"]["top_topics"]), payload["data"]["k"])
        self.assertIn("exploratory", stringify_payload(payload))
        self.assertIn("not a human-labeled gold taxonomy", stringify_payload(payload))

    def test_retrieval_evaluation_tool_returns_weak_supervision_warning(self):
        from src.agent_tools import get_retrieval_evaluation_tool

        payload = get_retrieval_evaluation_tool()

        self.assertIn(payload["status"], {"ok", "warning"})
        self.assertIn("metrics_by_collection", payload["data"])
        self.assertIn("weakly supervised", stringify_payload(payload))
        self.assertIn("not a human-labeled gold relevance benchmark", stringify_payload(payload))

    def test_quality_safety_tool_returns_lightweight_guard_warning(self):
        from src.agent_tools import get_quality_safety_tool

        payload = get_quality_safety_tool()

        self.assertIn(payload["status"], {"ok", "warning"})
        self.assertIn("summary_quality_guard", payload["data"])
        self.assertIn("real_api_smoke_validation", payload["data"])
        self.assertIn("lightweight engineering guard", stringify_payload(payload))

    def test_project_limitations_tool_documents_non_agent_boundaries(self):
        from src.agent_tools import DEFAULT_CHECKPOINT, get_project_limitations_tool

        payload = get_project_limitations_tool()
        payload_text = stringify_payload(payload)

        self.assertEqual(
            DEFAULT_CHECKPOINT,
            "Phase 7.6.3 Agent Orchestrator Evaluation + Checkpoint Consistency Fix",
        )
        self.assertIn(DEFAULT_CHECKPOINT, payload_text)
        self.assertNotIn(
            "Phase 7.5.3 is a local rule-based Tool Router tuning checkpoint",
            payload_text,
        )
        self.assertIn("not a production system", payload_text)
        self.assertIn("not a full Agent", payload_text)
        self.assertIn("not cloud deployed", payload_text)
        self.assertIn("not LangChain / LangGraph", payload_text)

    def test_tool_payloads_do_not_contain_secret_markers(self):
        from src.agent_tools import (
            get_model_performance_tool,
            get_negative_topics_tool,
            get_project_limitations_tool,
            get_project_overview_tool,
            get_quality_safety_tool,
            get_retrieval_evaluation_tool,
        )

        payloads = [
            get_project_overview_tool(),
            get_model_performance_tool(),
            get_negative_topics_tool(),
            get_retrieval_evaluation_tool(),
            get_quality_safety_tool(),
            get_project_limitations_tool(),
        ]
        payload_text = stringify_payload(payloads)

        for marker in SENSITIVE_MARKERS:
            self.assertNotIn(marker, payload_text)

    def test_search_reviews_tool_validates_collection_and_top_k_without_chroma(self):
        from src.agent_tools import search_reviews_tool

        payload = search_reviews_tool("driver complaint", collection_name="not_allowed", top_k=999)

        self.assertEqual(payload["status"], "error")
        self.assertEqual(payload["data"]["top_k"], 10)
        self.assertIn("allowed_collections", payload["data"])

    def test_source_does_not_import_streamlit_langchain_or_langgraph(self):
        source = Path("src/agent_tools.py").read_text(encoding="utf-8")

        self.assertNotIn("import streamlit", source)
        lowered = source.lower()
        self.assertNotIn("import langchain", lowered)
        self.assertNotIn("from langchain", lowered)
        self.assertNotIn("import langgraph", lowered)
        self.assertNotIn("from langgraph", lowered)


if __name__ == "__main__":
    unittest.main()
