from __future__ import annotations

import json
import math
import statistics
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

try:
    from .config import ROOT_DIR
except ImportError:
    from config import ROOT_DIR


DEFAULT_TRACE_LOG_PATH = ROOT_DIR / "logs" / "agent_traces.jsonl"

# Indicative USD pricing per 1M tokens (transparent local estimate, not provider billing invoice)
MODEL_PRICING_PER_1M_USD: dict[str, tuple[float, float]] = {
    "mock": (0.0, 0.0),
    "deterministic_mock": (0.0, 0.0),
    "deepseek-chat": (0.27, 1.10),
    "deepseek-v4-pro": (0.27, 1.10),
    "deepseek-reasoner": (0.55, 2.19),
    "gpt-4o-mini": (0.15, 0.60),
    "gpt-4o": (2.50, 10.00),
}


class TraceRecord(BaseModel):
    model_config = ConfigDict(protected_namespaces=())

    trace_id: str
    thread_id: str
    turn_index: int = 1
    timestamp_utc: str = Field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat(timespec="seconds")
    )
    agent_type: str
    framework: str = "langgraph"
    mode: str = "deterministic_mock"
    model_name: str = "deterministic_mock"
    retrieval_strategy: str = "hybrid_rerank_filter"
    query: str
    resolved_query: str = ""
    tool_count: int = 0
    tool_names: list[str] = Field(default_factory=list)
    tool_calls_trace: list[dict[str, Any]] = Field(default_factory=list)
    evidence_count: int = 0
    evidence_score_stats: dict[str, float | None] = Field(default_factory=dict)
    guard_passed: bool = True
    retry_count: int = 0
    self_corrected: bool = False
    external_api_called: bool = False
    node_timings_ms: dict[str, float] = Field(default_factory=dict)
    total_ms: float = 0.0
    token_usage: dict[str, int] = Field(
        default_factory=lambda: {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
    )
    estimated_cost_usd: float = 0.0
    warnings_count: int = 0
    warnings: list[str] = Field(default_factory=list)
    status: str = "ok"


def estimate_token_cost_usd(
    token_usage: dict[str, int] | None,
    *,
    model_name: str = "deterministic_mock",
    external_api_called: bool = False,
) -> float:
    if not external_api_called or not token_usage:
        return 0.0
    prompt_tokens = int(token_usage.get("prompt_tokens", 0) or 0)
    completion_tokens = int(token_usage.get("completion_tokens", 0) or 0)
    lowered = str(model_name or "").lower()
    in_rate, out_rate = MODEL_PRICING_PER_1M_USD.get(lowered, (0.30, 1.20))
    cost = (prompt_tokens / 1_000_000.0) * in_rate + (completion_tokens / 1_000_000.0) * out_rate
    return round(cost, 8)


def compute_evidence_score_stats(evidence: list[dict[str, Any]]) -> dict[str, float | None]:
    scores: list[float] = []
    for item in evidence:
        val = item.get("rerank_score")
        if val is None:
            val = item.get("similarity")
        if val is None:
            val = item.get("rrf_score")
        if isinstance(val, (int, float)):
            scores.append(float(val))
    if not scores:
        return {"min": None, "mean": None, "max": None}
    return {
        "min": round(min(scores), 4),
        "mean": round(statistics.mean(scores), 4),
        "max": round(max(scores), 4),
    }


def build_trace_record(
    agent_result: dict[str, Any],
    *,
    retrieval_strategy: str = "hybrid_rerank_filter",
    model_name: str = "deterministic_mock",
) -> TraceRecord:
    tool_trace = list(agent_result.get("tool_calls_trace", []))
    evidence = list(agent_result.get("evidence", []))
    timings = dict(agent_result.get("node_timings_ms", {}))
    token_usage = dict(
        agent_result.get("token_usage")
        or {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
    )
    external_api = bool(agent_result.get("external_api_called", False))
    warnings = [str(w) for w in agent_result.get("warnings", [])]
    guard_passed = bool((agent_result.get("guard_verdict") or {}).get("passed", True))
    status = "ok" if guard_passed else "warning"

    return TraceRecord(
        trace_id=str(agent_result.get("trace_id", "")),
        thread_id=str(agent_result.get("thread_id", "")),
        turn_index=int(agent_result.get("turn_index", 1)),
        agent_type=str(agent_result.get("agent_type", "langgraph_stateful_multi_step_analyst")),
        framework=str(agent_result.get("framework", "langgraph")),
        mode=str(agent_result.get("mode", "deterministic_mock")),
        model_name=model_name if external_api else "deterministic_mock",
        retrieval_strategy=retrieval_strategy,
        query=str(agent_result.get("query", "")),
        resolved_query=str(agent_result.get("resolved_query", "")),
        tool_count=len(tool_trace),
        tool_names=[str(item.get("tool_name", "")) for item in tool_trace],
        tool_calls_trace=[
            {
                "step": item.get("step"),
                "tool_name": item.get("tool_name"),
                "status": item.get("status"),
                "result_count": item.get("result_count"),
                "duration_ms": item.get("duration_ms"),
            }
            for item in tool_trace
        ],
        evidence_count=len(evidence),
        evidence_score_stats=compute_evidence_score_stats(evidence),
        guard_passed=guard_passed,
        retry_count=int(agent_result.get("retry_count", 0)),
        self_corrected=bool(agent_result.get("self_corrected", False)),
        external_api_called=external_api,
        node_timings_ms=timings,
        total_ms=float(timings.get("total_ms", 0.0)),
        token_usage=token_usage,
        estimated_cost_usd=estimate_token_cost_usd(
            token_usage,
            model_name=model_name,
            external_api_called=external_api,
        ),
        warnings_count=len(warnings),
        warnings=warnings,
        status=status,
    )


def _percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = (len(ordered) - 1) * (pct / 100.0)
    lo = int(math.floor(idx))
    hi = int(math.ceil(idx))
    if lo == hi:
        return round(float(ordered[lo]), 2)
    frac = idx - lo
    return round(float(ordered[lo] * (1.0 - frac) + ordered[hi] * frac), 2)


def summarize_traces(records: list[TraceRecord | dict[str, Any]]) -> dict[str, Any]:
    parsed = [
        rec if isinstance(rec, TraceRecord) else TraceRecord.model_validate(rec)
        for rec in records
    ]
    if not parsed:
        return {
            "total_traces": 0,
            "guard_pass_rate": 0.0,
            "self_correction_rate": 0.0,
            "avg_tool_calls": 0.0,
            "avg_evidence_count": 0.0,
            "latency_p50_ms": 0.0,
            "latency_p95_ms": 0.0,
            "latency_mean_ms": 0.0,
            "external_api_calls": 0,
            "total_tokens": 0,
            "estimated_total_cost_usd": 0.0,
            "tool_usage_counts": {},
        }

    latencies = [r.total_ms for r in parsed]
    tool_counts: dict[str, int] = {}
    for rec in parsed:
        for tname in rec.tool_names:
            tool_counts[tname] = tool_counts.get(tname, 0) + 1

    n = len(parsed)
    return {
        "total_traces": n,
        "guard_pass_rate": round(sum(1 for r in parsed if r.guard_passed) / n, 4),
        "self_correction_rate": round(sum(1 for r in parsed if r.self_corrected) / n, 4),
        "avg_tool_calls": round(sum(r.tool_count for r in parsed) / n, 2),
        "avg_evidence_count": round(sum(r.evidence_count for r in parsed) / n, 2),
        "latency_p50_ms": _percentile(latencies, 50),
        "latency_p95_ms": _percentile(latencies, 95),
        "latency_mean_ms": round(statistics.mean(latencies), 2),
        "external_api_calls": sum(1 for r in parsed if r.external_api_called),
        "total_tokens": sum(int(r.token_usage.get("total_tokens", 0)) for r in parsed),
        "estimated_total_cost_usd": round(sum(r.estimated_cost_usd for r in parsed), 8),
        "tool_usage_counts": dict(sorted(tool_counts.items())),
    }


class TraceLogger:
    """Thread-safe JSONL trace writer and reader for local Agent observability."""

    def __init__(self, log_path: str | Path = DEFAULT_TRACE_LOG_PATH) -> None:
        self.log_path = Path(log_path)
        self._lock = threading.Lock()

    def log_result(
        self,
        agent_result: dict[str, Any],
        *,
        retrieval_strategy: str = "hybrid_rerank_filter",
        model_name: str = "deterministic_mock",
    ) -> TraceRecord:
        record = build_trace_record(
            agent_result,
            retrieval_strategy=retrieval_strategy,
            model_name=model_name,
        )
        line = json.dumps(record.model_dump(), ensure_ascii=False)
        with self._lock:
            self.log_path.parent.mkdir(parents=True, exist_ok=True)
            with self.log_path.open("a", encoding="utf-8") as handle:
                handle.write(line + "\n")
        return record

    def read_traces(self, limit: int | None = None) -> list[TraceRecord]:
        if not self.log_path.exists():
            return []
        records: list[TraceRecord] = []
        with self.log_path.open("r", encoding="utf-8") as handle:
            for line in handle:
                stripped = line.strip()
                if not stripped:
                    continue
                records.append(TraceRecord.model_validate(json.loads(stripped)))
        if limit is not None and limit > 0:
            return records[-limit:]
        return records

    def summarize(self) -> dict[str, Any]:
        return summarize_traces(self.read_traces())
