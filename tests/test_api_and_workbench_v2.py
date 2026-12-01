from __future__ import annotations

import json
import py_compile
import tempfile
import unittest
from pathlib import Path

from fastapi.testclient import TestClient

from api.main import API_VERSION, create_app
from src.observability import TraceLogger


def _fake_retrieval(query: str, *, collection_name="ola_all_reviews", top_k=5, strategy="hybrid_rerank_filter", filters=None):
    return {
        "query": query,
        "collection_name": collection_name,
        "strategy": strategy,
        "top_k": top_k,
        "applied_filters": filters or {},
        "filter_inference": {"filters": {}, "inferred_sentiment": None, "reason": "test", "warnings": []},
        "reranker_applied": strategy in {"hybrid_rerank", "hybrid_rerank_filter"},
        "reranker_model": "cross-encoder/ms-marco-MiniLM-L-6-v2" if "rerank" in strategy else None,
        "candidate_counts": {"dense": 2, "bm25": 2, "fused": 2},
        "timings_ms": {"total_ms": 12.5},
        "warnings": [],
        "results": [
            {
                "review_id": "api-rev-1",
                "review_description": f"Matched review for {query}",
                "rating": 1,
                "sentiment_label": "negative",
                "topic_name": "Topic 1: ride / driver / drivers",
                "similarity": 0.91,
                "rerank_score": 0.96,
            }
        ][:top_k],
    }


def _parse_sse_stream(raw_text: str) -> list[tuple[str, dict]]:
    events: list[tuple[str, dict]] = []
    cur_event = "message"
    for block in raw_text.strip().split("\n\n"):
        if not block.strip():
            continue
        ev_name = cur_event
        data_lines: list[str] = []
        for line in block.splitlines():
            if line.startswith("event:"):
                ev_name = line.split(":", 1)[1].strip()
            elif line.startswith("data:"):
                data_lines.append(line.split(":", 1)[1].strip())
        if data_lines:
            events.append((ev_name, json.loads("\n".join(data_lines))))
    return events


class FastAPIAndWorkbenchV2Tests(unittest.TestCase):
    def test_health_retrieve_chat_and_trace_endpoints(self):
        with tempfile.TemporaryDirectory() as tmp:
            logger = TraceLogger(Path(tmp) / "live_traces.jsonl")
            app = create_app(
                retrieval_fn=_fake_retrieval,
                trace_logger=logger,
                eval_trace_log_path=Path(tmp) / "missing_eval.jsonl",
            )
            client = TestClient(app)

            health = client.get("/health")
            self.assertEqual(health.status_code, 200)
            self.assertEqual(health.json()["version"], API_VERSION)
            self.assertEqual(health.json()["status"], "ok")

            ret = client.post(
                "/api/v1/retrieve",
                json={
                    "query": "driver cancelled my ride",
                    "collection_name": "ola_all_reviews",
                    "top_k": 3,
                    "strategy": "hybrid_rerank_filter",
                },
            )
            self.assertEqual(ret.status_code, 200)
            self.assertEqual(ret.json()["results"][0]["review_id"], "api-rev-1")
            self.assertTrue(ret.json()["reranker_applied"])

            chat = client.post(
                "/api/v1/chat",
                json={
                    "query": "对比司机取消订单和支付退款两类投诉的占比与证据",
                    "thread_id": "test-thread-1",
                    "mode": "deterministic_mock",
                    "allow_external_api": False,
                },
            )
            self.assertEqual(chat.status_code, 200)
            body = chat.json()
            self.assertEqual(body["framework"], "langgraph")
            self.assertFalse(body["external_api_called"])
            self.assertGreaterEqual(len(body["tool_calls_trace"]), 3)
            self.assertTrue(body["guard_verdict"]["passed"])

            traces = client.get("/api/v1/traces/summary?source=live")
            self.assertEqual(traces.status_code, 200)
            self.assertEqual(traces.json()["summary"]["total_traces"], 1)

    def test_sse_chat_stream_emits_lifecycle_nodes_chunks_and_final_payload(self):
        with tempfile.TemporaryDirectory() as tmp:
            logger = TraceLogger(Path(tmp) / "stream_traces.jsonl")
            app = create_app(
                retrieval_fn=_fake_retrieval,
                trace_logger=logger,
                eval_trace_log_path=Path(tmp) / "missing_eval.jsonl",
            )
            client = TestClient(app)

            resp = client.post(
                "/api/v1/chat/stream",
                json={
                    "query": "Summarize driver cancellation complaints",
                    "thread_id": "sse-thread-1",
                    "mode": "deterministic_mock",
                    "allow_external_api": False,
                },
            )
            self.assertEqual(resp.status_code, 200)
            self.assertIn("text/event-stream", resp.headers.get("content-type", ""))

            parsed = _parse_sse_stream(resp.text)
            event_names = [name for name, _ in parsed]
            self.assertEqual(event_names[0], "trace_start")
            self.assertIn("node_update", event_names)
            self.assertIn("answer_chunk", event_names)
            self.assertIn("final", event_names)
            self.assertEqual(event_names[-1], "done")

            nodes_seen = [data["node"] for name, data in parsed if name == "node_update"]
            self.assertIn("plan_and_select_tools", nodes_seen)
            self.assertIn("execute_tools", nodes_seen)
            self.assertIn("grounding_guard", nodes_seen)
            self.assertIn("finalize_response", nodes_seen)

            final_data = next(data for name, data in parsed if name == "final")
            self.assertFalse(final_data["external_api_called"])
            self.assertTrue(final_data["guard_verdict"]["passed"])
            self.assertEqual(len(logger.read_traces()), 1)

    def test_eval_v2_summary_and_analytics_overview_endpoints(self):
        with tempfile.TemporaryDirectory() as tmp:
            app = create_app(
                retrieval_fn=_fake_retrieval,
                trace_logger=TraceLogger(Path(tmp) / "t.jsonl"),
            )
            client = TestClient(app)

            ev = client.get("/api/v1/eval/summary")
            self.assertEqual(ev.status_code, 200)
            self.assertIn("v2_1_retrieval_ablation", ev.json())
            self.assertIn("v2_3_agent_e2e", ev.json())

            ev_alias = client.get("/api/v1/eval/v2-summary")
            self.assertEqual(ev_alias.status_code, 200)

            ov = client.get("/api/v1/analytics/overview")
            self.assertEqual(ov.status_code, 200)
            self.assertIn("model_performance", ov.json())

    def test_docker_files_and_v2_workbench_compile_and_keep_safe_defaults(self):
        py_compile.compile("api/main.py", doraise=True)
        py_compile.compile("app/streamlit_v2_workbench.py", doraise=True)

        wb_src = Path("app/streamlit_v2_workbench.py").read_text(encoding="utf-8")
        for internal_tag in ("V2.0", "V2.1", "V2.2", "V2.3", "V2.4"):
            self.assertNotIn(internal_tag, wb_src)

        dockerfile = Path("Dockerfile").read_text(encoding="utf-8")
        compose = Path("docker-compose.yml").read_text(encoding="utf-8")
        dockerignore = Path(".dockerignore").read_text(encoding="utf-8")

        self.assertIn('"uvicorn", "api.main:app"', dockerfile)
        self.assertIn("streamlit_v2_workbench.py", compose)
        self.assertIn("OLA_API_BASE_URL=http://api:8000", compose)
        self.assertIn(".env", dockerignore)
        self.assertIn("data/raw/", dockerignore)
        self.assertIn("vectorstore/", dockerignore)


if __name__ == "__main__":
    unittest.main()
