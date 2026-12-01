from __future__ import annotations

import json
import sys
import uuid
from copy import deepcopy
from pathlib import Path
from typing import Any, Callable, Iterator, Literal

import anyio
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.agent_tools import ALL_REVIEWS_COLLECTION, NEGATIVE_REVIEWS_COLLECTION
from src.config import CHROMA_DIR, REPORTS_DIR
from src.dashboard_data import (
    load_model_performance,
    load_sentiment_overview,
    load_topic_summary,
    safe_read_json,
)
from src.evaluate_agent_e2e import V2_E2E_RESULTS_JSON_PATH, V2_E2E_TRACE_LOG_PATH
from src.evaluate_retrieval_v2 import V2_ABLATION_RESULTS_JSON_PATH
from src.hybrid_retriever import RETRIEVAL_STRATEGIES, retrieve_reviews_v2
from src.langgraph_analyst import DEFAULT_MAX_RETRIES, LangGraphAIAnalyst, redact_sensitive_text
from src.observability import DEFAULT_TRACE_LOG_PATH, TraceLogger, summarize_traces


API_VERSION = "2.0.0"


class RetrieveRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=500)
    collection_name: Literal["ola_all_reviews", "ola_negative_reviews"] = ALL_REVIEWS_COLLECTION
    top_k: int = Field(default=5, ge=1, le=10)
    strategy: Literal["dense", "hybrid", "hybrid_rerank", "hybrid_rerank_filter"] = "hybrid_rerank_filter"
    filters: dict[str, Any] | None = None


class ChatRequest(BaseModel):
    query: str = Field(default="", max_length=1000)
    thread_id: str = Field(default="api-session", min_length=1, max_length=120)
    collection_name: Literal["ola_all_reviews", "ola_negative_reviews"] = ALL_REVIEWS_COLLECTION
    top_k: int = Field(default=5, ge=1, le=10)
    mode: Literal["deterministic_mock", "api"] = "deterministic_mock"
    allow_external_api: bool = False
    retrieval_strategy: Literal["dense", "hybrid", "hybrid_rerank", "hybrid_rerank_filter"] = (
        "hybrid_rerank_filter"
    )
    max_retries: int = Field(default=DEFAULT_MAX_RETRIES, ge=0, le=3)


def _format_sse(event: str, data: dict[str, Any]) -> str:
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False, default=str)}\n\n"


def _chunk_text(text: str, chunk_size: int = 36) -> list[str]:
    if not text:
        return []
    return [text[idx : idx + chunk_size] for idx in range(0, len(text), chunk_size)]


def create_app(
    *,
    analyst: LangGraphAIAnalyst | None = None,
    retrieval_fn: Callable[..., dict[str, Any]] | None = None,
    trace_logger: TraceLogger | None = None,
    eval_trace_log_path: Path = V2_E2E_TRACE_LOG_PATH,
    ablation_json_path: Path = V2_ABLATION_RESULTS_JSON_PATH,
    e2e_json_path: Path = V2_E2E_RESULTS_JSON_PATH,
) -> FastAPI:
    app = FastAPI(
        title="Ola Customer Experience AI Analysis Platform API",
        version=API_VERSION,
        description=(
            "FastAPI + SSE streaming service wrapping Hybrid Retrieval (BM25 + Dense RRF + "
            "Cross-Encoder Reranker + Metadata Filter), LangGraph Stateful Multi-Step Agent, "
            "and E2E Evaluation & JSONL Trace Observability."
        ),
    )
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["http://127.0.0.1:8601", "http://localhost:8601", "http://127.0.0.1:8602", "http://localhost:8602"],
        allow_credentials=False,
        allow_methods=["GET", "POST"],
        allow_headers=["*"],
    )

    active_logger = trace_logger or TraceLogger(DEFAULT_TRACE_LOG_PATH)
    active_retrieval = retrieval_fn or retrieve_reviews_v2
    active_analyst = analyst or LangGraphAIAnalyst(
        retrieval_fn=active_retrieval,
        trace_logger=active_logger,
    )

    @app.get("/health")
    async def health() -> dict[str, Any]:
        live_traces = active_logger.read_traces()
        return {
            "status": "ok",
            "service": "ola-review-ai-platform-api",
            "version": API_VERSION,
            "vectorstore_available": CHROMA_DIR.exists(),
            "retrieval_strategies": list(RETRIEVAL_STRATEGIES),
            "default_mode": "deterministic_mock",
            "live_trace_count": len(live_traces),
        }

    @app.post("/api/v1/retrieve")
    async def retrieve_endpoint(request: RetrieveRequest) -> dict[str, Any]:
        try:
            payload = await anyio.to_thread.run_sync(
                lambda: active_retrieval(
                    request.query,
                    collection_name=request.collection_name,
                    top_k=request.top_k,
                    strategy=request.strategy,
                    filters=request.filters,
                )
            )
            return payload
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(
                status_code=503,
                detail=f"Retrieval unavailable locally: {redact_sensitive_text(exc)}",
            ) from exc

    @app.post("/api/v1/chat")
    async def chat_endpoint(request: ChatRequest) -> dict[str, Any]:
        try:
            return await anyio.to_thread.run_sync(
                lambda: active_analyst.run(
                    request.query,
                    thread_id=request.thread_id,
                    collection_name=request.collection_name,
                    top_k=request.top_k,
                    mode=request.mode,
                    allow_external_api=request.allow_external_api,
                    retrieval_strategy=request.retrieval_strategy,
                    max_retries=request.max_retries,
                )
            )
        except Exception as exc:
            raise HTTPException(
                status_code=500,
                detail=f"Agent execution failed safely: {redact_sensitive_text(exc)}",
            ) from exc

    @app.post("/api/v1/chat/stream")
    async def chat_stream_endpoint(request: ChatRequest) -> StreamingResponse:
        def _event_generator() -> Iterator[str]:
            config = {"configurable": {"thread_id": request.thread_id}}
            prev_snapshot = active_analyst.graph.get_state(config)
            prev_turn = 0
            if prev_snapshot and prev_snapshot.values:
                prev_turn = int(prev_snapshot.values.get("turn_index", 0))

            trace_id = f"lg-{uuid.uuid4().hex[:12]}"
            turn_index = prev_turn + 1
            yield _format_sse(
                "trace_start",
                {
                    "trace_id": trace_id,
                    "thread_id": request.thread_id,
                    "turn_index": turn_index,
                    "mode": request.mode,
                    "retrieval_strategy": request.retrieval_strategy,
                },
            )

            initial_input = {
                "trace_id": trace_id,
                "thread_id": request.thread_id,
                "turn_index": turn_index,
                "user_query": request.query,
                "collection_name": request.collection_name,
                "top_k": request.top_k,
                "mode": request.mode,
                "allow_external_api": request.allow_external_api,
                "retrieval_strategy": request.retrieval_strategy,
                "max_retries": request.max_retries,
                "retry_count": 0,
                "planned_tool_calls": [],
                "tool_calls_trace": [],
                "tool_outputs": {},
                "retrieved_evidence": [],
                "draft_response": {},
                "guard_verdict": {},
                "self_corrected": False,
                "external_api_called": False,
                "token_usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
                "node_timings_ms": {},
                "warnings": [],
                "limitations": [],
            }

            final_payload: dict[str, Any] | None = None
            try:
                for chunk in active_analyst.graph.stream(
                    initial_input,
                    config=config,
                    stream_mode="updates",
                ):
                    for node_name, node_update in chunk.items():
                        update_dict = node_update if isinstance(node_update, dict) else {}
                        timings = update_dict.get("node_timings_ms") or {}
                        event_summary: dict[str, Any] = {
                            "node": node_name,
                            "duration_ms": timings.get(node_name),
                        }
                        if node_name == "plan_and_select_tools":
                            event_summary["planned_tools"] = [
                                item.get("tool_name") for item in update_dict.get("planned_tool_calls", [])
                            ]
                        elif node_name == "execute_tools":
                            event_summary["tool_count"] = len(update_dict.get("tool_calls_trace", []))
                            event_summary["evidence_count"] = len(update_dict.get("retrieved_evidence", []))
                        elif node_name == "grounding_guard":
                            verdict = update_dict.get("guard_verdict") or {}
                            event_summary["guard_passed"] = verdict.get("passed")
                            event_summary["issues_count"] = len(verdict.get("issues", []))
                        elif node_name == "revise_answer":
                            event_summary["retry_count"] = update_dict.get("retry_count")
                        elif node_name == "finalize_response":
                            final_payload = deepcopy(update_dict.get("final_response"))

                        yield _format_sse("node_update", event_summary)

                if final_payload is not None:
                    active_logger.log_result(
                        final_payload,
                        retrieval_strategy=request.retrieval_strategy,
                        model_name=request.mode,
                    )
                    for idx, piece in enumerate(_chunk_text(str(final_payload.get("answer", ""))), start=1):
                        yield _format_sse("answer_chunk", {"index": idx, "delta": piece})
                    yield _format_sse("final", final_payload)
                yield _format_sse("done", {"status": "completed", "trace_id": trace_id})
            except Exception as exc:
                yield _format_sse(
                    "error",
                    {"trace_id": trace_id, "detail": redact_sensitive_text(exc)},
                )

        return StreamingResponse(
            _event_generator(),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    @app.get("/api/v1/analytics/overview")
    async def analytics_overview() -> dict[str, Any]:
        return await anyio.to_thread.run_sync(
            lambda: {
                "sentiment": load_sentiment_overview(),
                "model_performance": load_model_performance(),
                "topics": {
                    k: v
                    for k, v in load_topic_summary().items()
                    if k != "topics"
                }
                | {
                    "topics": [
                        {
                            key: item.get(key)
                            for key in ("topic_id", "topic_display_name", "topic_size", "topic_share", "top_keywords")
                        }
                        for item in load_topic_summary().get("topics", [])
                    ]
                },
            }
        )

    @app.get("/api/v1/eval/summary")
    @app.get("/api/v1/eval/v2-summary")
    async def eval_v2_summary() -> dict[str, Any]:
        ablation = safe_read_json(ablation_json_path)
        e2e = safe_read_json(e2e_json_path)
        ablation_data = ablation["data"] or {}
        e2e_data = e2e["data"] or {}
        return {
            "v2_1_retrieval_ablation": {
                "phase": ablation_data.get("phase"),
                "collection_name": ablation_data.get("collection_name"),
                "query_count": ablation_data.get("query_count"),
                "evaluation_mode": ablation_data.get("evaluation_mode"),
                "reranker_model": ablation_data.get("reranker_model"),
                "summary_by_strategy": ablation_data.get("summary_by_strategy", {}),
                "deltas_vs_dense": ablation_data.get("deltas_vs_dense", {}),
            },
            "v2_3_agent_e2e": {
                k: e2e_data.get(k)
                for k in (
                    "phase",
                    "mode",
                    "retrieval_strategy",
                    "total_cases",
                    "overall_pass_rate",
                    "tool_selection_accuracy",
                    "multi_step_task_success_rate",
                    "multi_turn_memory_resolution_rate",
                    "citation_validity_rate",
                    "deterministic_faithfulness_rate",
                    "refusal_accuracy",
                    "self_correction_recovery_rate",
                    "external_api_called_count",
                    "sensitive_leakage_count",
                    "llm_judge_executed",
                    "per_category",
                    "trace_summary",
                )
            },
            "warnings": list(ablation["warnings"]) + list(e2e["warnings"]),
        }

    @app.get("/api/v1/traces/summary")
    async def traces_summary(
        source: Literal["live", "eval", "all"] = Query(default="all"),
        limit: int = Query(default=20, ge=1, le=100),
    ) -> dict[str, Any]:
        records = []
        if source in {"live", "all"}:
            records.extend(active_logger.read_traces())
        if source in {"eval", "all"} and Path(eval_trace_log_path).exists():
            records.extend(TraceLogger(eval_trace_log_path).read_traces())
        summary = summarize_traces(records)
        recent = [rec.model_dump() for rec in records[-limit:]]
        return {
            "source": source,
            "summary": summary,
            "recent_traces": recent,
        }

    return app


app = create_app()
