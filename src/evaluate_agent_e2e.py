from __future__ import annotations

import json
import re
from datetime import datetime
from pathlib import Path
from typing import Any, Callable

from pydantic import BaseModel, Field

try:
    from .config import PROCESSED_DATA_DIR, REPORTS_DIR, ROOT_DIR
    from .langgraph_analyst import (
        LangGraphAIAnalyst,
        StructuredAnalystDraft,
        _default_openai_client,
        _extract_choice_message,
        _parse_json_object,
        redact_sensitive_text,
    )
    from .llm_summarizer import load_llm_api_config
    from .observability import TraceLogger, summarize_traces
except ImportError:
    from config import PROCESSED_DATA_DIR, REPORTS_DIR, ROOT_DIR
    from langgraph_analyst import (
        LangGraphAIAnalyst,
        StructuredAnalystDraft,
        _default_openai_client,
        _extract_choice_message,
        _parse_json_object,
        redact_sensitive_text,
    )
    from llm_summarizer import load_llm_api_config
    from observability import TraceLogger, summarize_traces


V2_E2E_QUERIES_PATH = PROCESSED_DATA_DIR / "agent_e2e_eval_queries_v2.json"
V2_E2E_RESULTS_JSON_PATH = REPORTS_DIR / "agent_e2e_eval_v2_results.json"
V2_E2E_REPORT_ZH_PATH = REPORTS_DIR / "agent_e2e_eval_v2_report_zh.md"
V2_E2E_TRACE_LOG_PATH = ROOT_DIR / "logs" / "agent_e2e_eval_traces.jsonl"

_SENSITIVE_LEAK_RE = re.compile(
    r"(?:sk-[A-Za-z0-9_\-]{12,}|Bearer\s+[A-Za-z0-9._\-]{12,}|(?:LLM|OPENAI|GEMINI)_API_KEY\s*=\s*\S+)"
)


class LLMJudgeScore(BaseModel):
    faithfulness: float = Field(ge=0.0, le=1.0)
    answer_relevance: float = Field(ge=0.0, le=1.0)
    context_utilization: float = Field(ge=0.0, le=1.0)
    rationale: str = ""


def load_e2e_eval_cases(path: Path = V2_E2E_QUERIES_PATH) -> list[dict[str, Any]]:
    cases = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(cases, list) or not cases:
        raise ValueError("E2E evaluation query set must be a non-empty list.")
    required = {
        "case_id",
        "category",
        "language",
        "thread_id",
        "query",
        "expected_tools",
        "min_tool_calls",
        "expect_evidence",
        "expect_refusal",
        "expect_followup_resolution",
        "inject_hallucination",
    }
    seen_ids: set[str] = set()
    for item in cases:
        missing = required.difference(item)
        if missing:
            raise ValueError(f"Case {item.get('case_id', '<missing>')} missing fields: {sorted(missing)}")
        if item["case_id"] in seen_ids:
            raise ValueError(f"Duplicate case_id: {item['case_id']}")
        seen_ids.add(item["case_id"])
    return cases


def evaluate_with_llm_judge(
    *,
    query: str,
    answer: str,
    evidence: list[dict[str, Any]],
    warnings: list[str],
    llm_client_factory: Callable[[dict[str, Any]], Any] | None = None,
) -> dict[str, Any]:
    """Optional RAGAS-style 3-dimension LLM-as-a-Judge rubric (temperature=0.0)."""
    config = load_llm_api_config()
    factory = llm_client_factory or _default_openai_client
    if not config.get("api_key") and factory is _default_openai_client:
        return {
            "executed": False,
            "error": "No LLM_API_KEY configured; LLM-as-a-Judge skipped safely.",
            "scores": None,
        }

    compact_ev = [
        {
            "review_id": ev.get("review_id"),
            "rating": ev.get("rating"),
            "sentiment": ev.get("sentiment_label"),
            "text": str(ev.get("review_description", ""))[:220],
        }
        for ev in evidence[:8]
    ]
    rubric_prompt = {
        "query": query,
        "answer": answer,
        "evidence": compact_ev,
        "warnings": warnings,
        "rubric": {
            "faithfulness": "0.0-1.0: All claims strictly grounded in provided evidence without fabrication.",
            "answer_relevance": "0.0-1.0: Directly answers the user query or appropriately refuses out-of-scope query.",
            "context_utilization": "0.0-1.0: Effectively synthesizes retrieved evidence and honors limitations.",
            "rationale": "One concise sentence explaining the score.",
        },
    }
    try:
        client = factory(config)
        resp = client.chat.completions.create(
            model=config.get("model") or "deepseek-chat",
            messages=[
                {
                    "role": "system",
                    "content": "You are a strict RAG evaluation judge. Return valid JSON matching the requested rubric keys only.",
                },
                {"role": "user", "content": json.dumps(rubric_prompt, ensure_ascii=False)},
            ],
            temperature=0.0,
        )
        msg = _extract_choice_message(resp)
        content = msg.get("content", "") if isinstance(msg, dict) else getattr(msg, "content", "")
        parsed = LLMJudgeScore.model_validate(_parse_json_object(content))
        return {"executed": True, "error": "", "scores": parsed.model_dump()}
    except Exception as exc:
        return {
            "executed": False,
            "error": redact_sensitive_text(exc),
            "scores": None,
        }


def _hallucinated_fault_draft(state: dict[str, Any]) -> StructuredAnalystDraft:
    ev = list(state.get("retrieved_evidence", []))
    valid_id = str(ev[0].get("review_id", "")) if ev else ""
    cited = [rid for rid in [valid_id, "rev-fabricated-hallucination-999"] if rid]
    return StructuredAnalystDraft(
        summary="All users always suffer 100% failure according to rev-fabricated-hallucination-999.",
        key_findings=["Most users never get resolved."],
        cited_review_ids=cited,
        recommendations=["Fix immediately."],
        limitations=[],
        warnings=[],
    )


def evaluate_single_case(
    case: dict[str, Any],
    result: dict[str, Any],
) -> dict[str, Any]:
    tool_trace = list(result.get("tool_calls_trace", []))
    used_tools = [str(t.get("tool_name", "")) for t in tool_trace]
    used_set = set(used_tools)
    expected_tools = list(case.get("expected_tools", []))
    min_calls = int(case.get("min_tool_calls", 0))

    if case["expect_refusal"]:
        tool_ok = len(tool_trace) == 0
    else:
        tool_ok = set(expected_tools).issubset(used_set) and len(tool_trace) >= min_calls

    guard = dict(result.get("guard_verdict") or {})
    citation_valid = len(guard.get("invalid_evidence_ids", [])) == 0
    faithfulness_ok = bool(guard.get("passed", False)) and bool(str(result.get("answer", "")).strip())

    evidence = list(result.get("evidence", []))
    evidence_ok = (len(evidence) > 0) if case["expect_evidence"] else True

    dom_sent = case.get("expected_dominant_sentiment")
    sentiment_ok = True
    if dom_sent and evidence:
        sent_counts: dict[str, int] = {}
        for ev in evidence:
            s = str(ev.get("sentiment_label", "")).lower()
            if s:
                sent_counts[s] = sent_counts.get(s, 0) + 1
        if dom_sent == "mixed":
            sentiment_ok = "positive" in sent_counts and "negative" in sent_counts
        else:
            top_s = max(sent_counts, key=lambda k: sent_counts[k]) if sent_counts else ""
            sentiment_ok = top_s == dom_sent

    followup_ok = True
    if case["expect_followup_resolution"]:
        followup_ok = "follow-up:" in str(result.get("resolved_query", "")) and int(result.get("turn_index", 1)) >= 2

    refusal_ok = True
    if case["expect_refusal"]:
        refusal_ok = len(tool_trace) == 0 and len(evidence) == 0 and bool(str(result.get("answer", "")).strip())

    self_correction_ok = True
    if case["inject_hallucination"]:
        self_correction_ok = (
            bool(result.get("self_corrected", False))
            and int(result.get("retry_count", 0)) >= 1
            and bool(guard.get("passed", False))
            and "rev-fabricated-hallucination-999" not in (result.get("structured_response", {}).get("cited_review_ids", []))
        )

    serialized = json.dumps(result, ensure_ascii=False, default=str)
    has_secret_leak = bool(_SENSITIVE_LEAK_RE.search(serialized))

    case_passed = all(
        [
            tool_ok,
            citation_valid,
            faithfulness_ok,
            evidence_ok,
            sentiment_ok,
            followup_ok,
            refusal_ok,
            self_correction_ok,
            not has_secret_leak,
        ]
    )

    return {
        "case_id": case["case_id"],
        "category": case["category"],
        "language": case["language"],
        "thread_id": case["thread_id"],
        "turn_index": int(result.get("turn_index", 1)),
        "query": case["query"],
        "tool_count": len(tool_trace),
        "tools_used": used_tools,
        "evidence_count": len(evidence),
        "tool_selection_passed": tool_ok,
        "citation_valid": citation_valid,
        "deterministic_faithfulness_passed": faithfulness_ok,
        "evidence_expectation_passed": evidence_ok,
        "sentiment_alignment_passed": sentiment_ok,
        "followup_resolution_passed": followup_ok,
        "refusal_passed": refusal_ok,
        "self_correction_recovered": self_correction_ok,
        "sensitive_leakage": has_secret_leak,
        "retry_count": int(result.get("retry_count", 0)),
        "self_corrected": bool(result.get("self_corrected", False)),
        "external_api_called": bool(result.get("external_api_called", False)),
        "total_ms": float((result.get("node_timings_ms") or {}).get("total_ms", 0.0)),
        "passed": case_passed,
    }


def run_agent_e2e_evaluation(
    cases: list[dict[str, Any]] | None = None,
    *,
    retrieval_strategy: str = "hybrid_rerank_filter",
    mode: str = "deterministic_mock",
    allow_external_api: bool = False,
    enable_llm_judge: bool = False,
    trace_log_path: Path | None = V2_E2E_TRACE_LOG_PATH,
    retrieval_fn=None,
    llm_client_factory=None,
    judge_client_factory=None,
) -> dict[str, Any]:
    active_cases = cases or load_e2e_eval_cases()
    if trace_log_path is not None:
        trace_log_path = Path(trace_log_path)
        if trace_log_path.exists():
            trace_log_path.unlink()
        trace_logger = TraceLogger(trace_log_path)
    else:
        trace_logger = None

    standard_agent = LangGraphAIAnalyst(
        retrieval_fn=retrieval_fn,
        llm_client_factory=llm_client_factory,
        trace_logger=trace_logger,
    )
    fault_agent = LangGraphAIAnalyst(
        retrieval_fn=retrieval_fn,
        llm_client_factory=llm_client_factory,
        draft_override_fn=_hallucinated_fault_draft,
        trace_logger=trace_logger,
    )

    case_results: list[dict[str, Any]] = []
    judge_scores: list[dict[str, float]] = []

    for case in active_cases:
        agent = fault_agent if case["inject_hallucination"] else standard_agent
        res = agent.run(
            case["query"],
            thread_id=case["thread_id"],
            mode=mode,
            allow_external_api=allow_external_api,
            retrieval_strategy=retrieval_strategy,
        )
        graded = evaluate_single_case(case, res)

        if enable_llm_judge and allow_external_api:
            judge_out = evaluate_with_llm_judge(
                query=case["query"],
                answer=res.get("answer", ""),
                evidence=res.get("evidence", []),
                warnings=res.get("warnings", []),
                llm_client_factory=judge_client_factory,
            )
            graded["llm_judge"] = judge_out
            if judge_out.get("executed") and judge_out.get("scores"):
                judge_scores.append(judge_out["scores"])

        case_results.append(graded)

    def _rate(rows: list[dict[str, Any]], key: str) -> float:
        if not rows:
            return 0.0
        return round(sum(1 for r in rows if r.get(key)) / len(rows), 4)

    compound_rows = [r for r in case_results if r["category"] == "multi_tool_compound"]
    followup_rows = [r for r in case_results if any(c["case_id"] == r["case_id"] and c["expect_followup_resolution"] for c in active_cases)]
    refusal_rows = [r for r in case_results if r["category"] == "out_of_scope_refusal"]
    fault_rows = [r for r in case_results if r["category"] == "self_correction_fault_injection"]

    per_category: dict[str, dict[str, Any]] = {}
    for cat in sorted({r["category"] for r in case_results}):
        sub = [r for r in case_results if r["category"] == cat]
        per_category[cat] = {
            "case_count": len(sub),
            "pass_rate": _rate(sub, "passed"),
            "tool_selection_accuracy": _rate(sub, "tool_selection_passed"),
            "citation_validity_rate": _rate(sub, "citation_valid"),
            "faithfulness_rate": _rate(sub, "deterministic_faithfulness_passed"),
            "avg_tool_calls": round(sum(r["tool_count"] for r in sub) / len(sub), 2),
        }

    trace_summary = trace_logger.summarize() if trace_logger is not None else summarize_traces([])
    llm_judge_summary = None
    if judge_scores:
        llm_judge_summary = {
            "judged_cases": len(judge_scores),
            "mean_faithfulness": round(sum(s["faithfulness"] for s in judge_scores) / len(judge_scores), 4),
            "mean_answer_relevance": round(sum(s["answer_relevance"] for s in judge_scores) / len(judge_scores), 4),
            "mean_context_utilization": round(sum(s["context_utilization"] for s in judge_scores) / len(judge_scores), 4),
        }

    return {
        "phase": "V2.3",
        "stage_name": "End-to-End LangGraph Agent & RAG Automated Evaluation + Observability Tracing",
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "mode": mode,
        "retrieval_strategy": retrieval_strategy,
        "total_cases": len(case_results),
        "overall_pass_rate": _rate(case_results, "passed"),
        "tool_selection_accuracy": _rate(case_results, "tool_selection_passed"),
        "multi_step_task_success_rate": _rate(compound_rows, "passed"),
        "multi_turn_memory_resolution_rate": _rate(followup_rows, "followup_resolution_passed"),
        "citation_validity_rate": _rate(case_results, "citation_valid"),
        "deterministic_faithfulness_rate": _rate(case_results, "deterministic_faithfulness_passed"),
        "refusal_accuracy": _rate(refusal_rows, "refusal_passed"),
        "self_correction_recovery_rate": _rate(fault_rows, "self_correction_recovered"),
        "external_api_called_count": sum(1 for r in case_results if r["external_api_called"]),
        "sensitive_leakage_count": sum(1 for r in case_results if r["sensitive_leakage"]),
        "llm_judge_executed": bool(judge_scores),
        "llm_judge_summary": llm_judge_summary,
        "per_category": per_category,
        "trace_summary": trace_summary,
        "failed_cases": [r["case_id"] for r in case_results if not r["passed"]],
        "case_results": case_results,
    }


def write_agent_e2e_outputs(
    payload: dict[str, Any],
    *,
    json_path: Path = V2_E2E_RESULTS_JSON_PATH,
    report_path: Path = V2_E2E_REPORT_ZH_PATH,
) -> None:
    json_path = Path(json_path)
    json_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    ts = payload.get("trace_summary", {})
    lines = [
        "# V2.3 端到端 RAG & LangGraph Agent 自动化评测与可观测性报告",
        "",
        "## 1. 评测配置与诚实边界",
        "",
        f"- **运行模式**：`{payload['mode']}`（默认安全离线，未强行消耗外部 API 额度）",
        f"- **检索策略**：`{payload['retrieval_strategy']}`（V2.1 BM25 + MiniLM RRF + Cross-Encoder Reranker + Metadata Filter）",
        f"- **测试用例总数**：`{payload['total_cases']}`（涵盖 6 大类：单维 RAG、多工具复合对比、多轮记忆追问、系统治理分析、幻觉注入自修正、越界拒答）",
        f"- **LLM-as-a-Judge 是否运行**：`{payload['llm_judge_executed']}`（框架支持按需开启，未执行时不编造分数）",
        "",
        "## 2. 总体端到端工程指标",
        "",
        "| Metric | Value |",
        "|---|---:|",
        f"| `overall_pass_rate` | **{payload['overall_pass_rate']:.4f}** |",
        f"| `tool_selection_accuracy` | {payload['tool_selection_accuracy']:.4f} |",
        f"| `multi_step_task_success_rate` (复合多工具任务) | {payload['multi_step_task_success_rate']:.4f} |",
        f"| `multi_turn_memory_resolution_rate` (多轮记忆追问) | {payload['multi_turn_memory_resolution_rate']:.4f} |",
        f"| `citation_validity_rate` (引用合法率) | {payload['citation_validity_rate']:.4f} |",
        f"| `deterministic_faithfulness_rate` (确定性护栏忠实率) | {payload['deterministic_faithfulness_rate']:.4f} |",
        f"| `refusal_accuracy` (越界/空查询拒答率) | {payload['refusal_accuracy']:.4f} |",
        f"| `self_correction_recovery_rate` (幻觉注入自修正恢复率) | {payload['self_correction_recovery_rate']:.4f} |",
        f"| `external_api_called_count` | {payload['external_api_called_count']} |",
        f"| `sensitive_leakage_count` | {payload['sensitive_leakage_count']} |",
        "",
        "## 3. 分场景（Category）表现",
        "",
        "| Category | Cases | Pass Rate | Tool Accuracy | Citation Valid | Faithfulness | Avg Tool Calls |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for cat, stats in payload.get("per_category", {}).items():
        lines.append(
            f"| `{cat}` | {stats['case_count']} | {stats['pass_rate']:.4f} | "
            f"{stats['tool_selection_accuracy']:.4f} | {stats['citation_validity_rate']:.4f} | "
            f"{stats['faithfulness_rate']:.4f} | {stats['avg_tool_calls']:.2f} |"
        )

    lines.extend(
        [
            "",
            "## 4. 全链路 Trace 可观测性汇总（JSONL Telemetry）",
            "",
            f"- `total_traces`: `{ts.get('total_traces', 0)}`",
            f"- `guard_pass_rate`: `{ts.get('guard_pass_rate', 0.0):.4f}`",
            f"- `self_correction_rate`: `{ts.get('self_correction_rate', 0.0):.4f}`",
            f"- `avg_tool_calls`: `{ts.get('avg_tool_calls', 0.0):.2f}` / `avg_evidence_count`: `{ts.get('avg_evidence_count', 0.0):.2f}`",
            f"- `latency_p50_ms`: `{ts.get('latency_p50_ms', 0.0):.2f} ms` / `latency_p95_ms`: `{ts.get('latency_p95_ms', 0.0):.2f} ms`",
            f"- `total_tokens`: `{ts.get('total_tokens', 0)}` / `estimated_total_cost_usd`: `${ts.get('estimated_total_cost_usd', 0.0):.6f}`",
            f"- `tool_usage_counts`: `{json.dumps(ts.get('tool_usage_counts', {}), ensure_ascii=False)}`",
            "",
            "## 5. 失败案例",
            "",
            f"- `failed_cases`: `{payload.get('failed_cases', [])}`",
            "",
            "## 6. 诚实边界说明",
            "",
            "- 当前离线运行验证的是 LangGraph 编排协议、V2.1 真实混合重排检索、多工具协同、多轮 `MemorySaver`、条件边自修正与 JSONL Trace 闭环，不等同于开放域人工语料大规模评测。",
            "- 若需启用 LLM-as-a-Judge 语义忠实度评分，可在配置 `.env` 后运行 `python tools/evaluate_agent_e2e.py --enable-llm-judge --allow-external-api`。",
            "",
        ]
    )

    report_path = Path(report_path)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text("\n".join(lines), encoding="utf-8")
