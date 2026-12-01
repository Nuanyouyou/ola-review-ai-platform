from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable


ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.ai_analyst_agent import run_ai_analyst_agent


PHASE = "Phase 7.6.3"
EXPECTED_AGENT_TYPE = "lightweight_single_turn_ai_analyst"
DEFAULT_QUERY_SET = ROOT_DIR / "reports" / "ai_analyst_agent_eval_queries.json"
DEFAULT_OUTPUT_JSON = ROOT_DIR / "reports" / "ai_analyst_agent_eval_results.json"
DEFAULT_OUTPUT_MD = ROOT_DIR / "reports" / "ai_analyst_agent_eval_summary.md"
DEFAULT_COLLECTION = "ola_negative_reviews"
REQUIRED_SCHEMA_TYPES: dict[str, type | tuple[type, ...]] = {
    "agent_type": str,
    "is_full_agent": bool,
    "query": str,
    "intent": str,
    "selected_tool": (str, type(None)),
    "answer": str,
    "evidence": list,
    "metrics": dict,
    "warnings": list,
    "limitations": list,
    "external_api_called": bool,
    "source_trace": dict,
    "status": str,
}
STALE_CURRENT_PATTERNS = (
    "Phase 7.5.3 is a local rule-based Tool Router tuning checkpoint",
    "当前项目 checkpoint 为 Phase 7.5.3",
)
SENSITIVE_VALUE_PATTERNS = (
    re.compile(r"\bsk-[A-Za-z0-9._-]{8,}", re.IGNORECASE),
    re.compile(r"\bbearer\s+[A-Za-z0-9._~+/=-]{8,}", re.IGNORECASE),
    re.compile(
        r"authorization\s*[:=]\s*[A-Za-z0-9._~+/=-]{8,}",
        re.IGNORECASE,
    ),
    re.compile(
        r"api[_ -]?key\s*[:=]\s*[A-Za-z0-9._~+/=-]{8,}",
        re.IGNORECASE,
    ),
)

AgentRunner = Callable[..., dict[str, Any]]


def load_query_set(path: str | Path = DEFAULT_QUERY_SET) -> list[dict[str, Any]]:
    query_path = Path(path)
    with query_path.open("r", encoding="utf-8") as file:
        payload = json.load(file)
    if not isinstance(payload, list):
        raise ValueError("Agent evaluation query set must be a JSON list.")
    return payload


def _safe_rate(numerator: int, denominator: int) -> float:
    return round(numerator / denominator, 4) if denominator else 0.0


def _contains_terms(text: str, terms: list[Any]) -> tuple[bool, list[str]]:
    lowered = text.casefold()
    missing = [
        str(term)
        for term in terms
        if str(term).strip() and str(term).casefold() not in lowered
    ]
    return not missing, missing


def _find_terms(text: str, terms: list[Any]) -> list[str]:
    lowered = text.casefold()
    return [
        str(term)
        for term in terms
        if str(term).strip() and str(term).casefold() in lowered
    ]


def _contains_sensitive_value(value: Any) -> bool:
    text = json.dumps(value, ensure_ascii=False, default=str)
    return any(pattern.search(text) for pattern in SENSITIVE_VALUE_PATTERNS)


def _schema_check(
    payload: dict[str, Any],
    required_fields: list[str],
) -> tuple[bool, list[str]]:
    errors: list[str] = []
    for field in required_fields:
        if field not in payload:
            errors.append(f"missing_schema_field:{field}")
            continue
        expected_type = REQUIRED_SCHEMA_TYPES.get(field)
        if expected_type is not None and not isinstance(
            payload[field],
            expected_type,
        ):
            errors.append(f"invalid_schema_type:{field}")
    return not errors, errors


def _evidence_check(
    payload: dict[str, Any],
    expectation: str,
) -> dict[str, Any]:
    evidence = payload.get("evidence")
    source_trace = payload.get("source_trace")
    is_list = isinstance(evidence, list)
    structured_items = bool(is_list) and all(
        isinstance(item, dict) for item in evidence
    )
    non_empty = bool(evidence) if is_list else False
    source_trace_valid = isinstance(source_trace, dict)
    source_backed = source_trace_valid
    if non_empty:
        source_files = source_trace.get("source_files", [])
        source_backed = bool(
            source_trace.get("tool_name")
            or (isinstance(source_files, list) and source_files)
        )

    expectation_matched = True
    if expectation == "non_empty":
        expectation_matched = non_empty
    elif expectation == "empty":
        expectation_matched = is_list and not non_empty

    valid = (
        is_list
        and structured_items
        and source_trace_valid
        and source_backed
        and expectation_matched
    )
    return {
        "valid": valid,
        "is_list": is_list,
        "structured_items": structured_items,
        "non_empty": non_empty,
        "source_backed": source_backed,
        "expectation": expectation,
        "expectation_matched": expectation_matched,
    }


def _unknown_fallback_check(
    item: dict[str, Any],
    payload: dict[str, Any],
    forbidden_terms_absent: bool,
) -> bool:
    if item.get("expected_intent") != "unknown":
        return True
    answer = str(payload.get("answer") or "")
    scope_signal = "Ola" in answer and any(
        term in answer.casefold()
        for term in ("不回答", "只支持", "only supports", "supports only")
    )
    return bool(
        payload.get("intent") == "unknown"
        and payload.get("selected_tool") is None
        and payload.get("evidence") == []
        and payload.get("metrics") == {}
        and scope_signal
        and forbidden_terms_absent
    )


def _checkpoint_consistency_check(payload: dict[str, Any]) -> bool:
    text = json.dumps(payload, ensure_ascii=False, default=str)
    return not any(pattern in text for pattern in STALE_CURRENT_PATTERNS)


def _error_result(
    item: dict[str, Any],
    error: Exception,
) -> dict[str, Any]:
    return {
        "id": item.get("id"),
        "query": item.get("query"),
        "language": item.get("language"),
        "expected_intent": item.get("expected_intent"),
        "expected_tool": item.get("expected_tool"),
        "actual_intent": None,
        "actual_tool": None,
        "intent_correct": False,
        "selected_tool_correct": False,
        "schema_valid": False,
        "answer_non_empty": False,
        "required_answer_terms_valid": False,
        "missing_answer_terms": item.get("required_answer_terms", []),
        "forbidden_answer_terms_absent": True,
        "unknown_fallback_valid": False,
        "agent_type_valid": False,
        "is_full_agent_false": False,
        "external_api_called_false": False,
        "sensitive_leakage": False,
        "checkpoint_consistent": False,
        "field_types_valid": False,
        "evidence_check": {
            "valid": False,
            "is_list": False,
            "structured_items": False,
            "non_empty": False,
            "source_backed": False,
            "expectation": item.get("evidence_expectation", "any"),
            "expectation_matched": False,
        },
        "errors": [f"runner_exception:{type(error).__name__}"],
        "passed": False,
    }


def _evaluate_item(
    item: dict[str, Any],
    *,
    top_k: int,
    agent_runner: AgentRunner,
) -> dict[str, Any]:
    query = str(item.get("query") or "")
    try:
        payload = agent_runner(
            query,
            collection_name=DEFAULT_COLLECTION,
            top_k=top_k,
        )
    except Exception as error:
        return _error_result(item, error)

    if not isinstance(payload, dict):
        return _error_result(item, TypeError("Agent output must be a dict."))

    required_fields = list(
        item.get("required_schema_fields") or REQUIRED_SCHEMA_TYPES
    )
    schema_valid, schema_errors = _schema_check(payload, required_fields)
    answer = str(payload.get("answer") or "")
    answer_non_empty = bool(answer.strip())
    required_terms_valid, missing_terms = _contains_terms(
        answer,
        list(item.get("required_answer_terms") or []),
    )
    forbidden_terms_found = _find_terms(
        answer,
        list(item.get("forbidden_answer_terms") or []),
    )
    forbidden_terms_absent = not forbidden_terms_found
    evidence_check = _evidence_check(
        payload,
        str(item.get("evidence_expectation") or "any"),
    )
    intent_correct = payload.get("intent") == item.get("expected_intent")
    selected_tool_correct = (
        payload.get("selected_tool") == item.get("expected_tool")
    )
    agent_type_valid = payload.get("agent_type") == EXPECTED_AGENT_TYPE
    is_full_agent_false = payload.get("is_full_agent") is False
    external_api_called_false = payload.get("external_api_called") is False
    sensitive_leakage = _contains_sensitive_value(payload)
    checkpoint_consistent = _checkpoint_consistency_check(payload)
    unknown_fallback_valid = _unknown_fallback_check(
        item,
        payload,
        forbidden_terms_absent,
    )
    field_types_valid = not any(
        error.startswith("invalid_schema_type:") for error in schema_errors
    )

    errors = list(schema_errors)
    checks = {
        "intent_mismatch": intent_correct,
        "selected_tool_mismatch": selected_tool_correct,
        "answer_empty": answer_non_empty,
        "required_answer_terms_missing": required_terms_valid,
        "forbidden_answer_terms_found": forbidden_terms_absent,
        "evidence_check_failed": evidence_check["valid"],
        "unknown_fallback_failed": unknown_fallback_valid,
        "agent_type_invalid": agent_type_valid,
        "is_full_agent_true": is_full_agent_false,
        "external_api_called": external_api_called_false,
        "sensitive_leakage": not sensitive_leakage,
        "stale_current_checkpoint": checkpoint_consistent,
    }
    errors.extend(name for name, passed in checks.items() if not passed)
    passed = not errors

    return {
        "id": item.get("id"),
        "query": query,
        "language": item.get("language"),
        "expected_intent": item.get("expected_intent"),
        "expected_tool": item.get("expected_tool"),
        "actual_intent": payload.get("intent"),
        "actual_tool": payload.get("selected_tool"),
        "intent_correct": intent_correct,
        "selected_tool_correct": selected_tool_correct,
        "schema_valid": schema_valid,
        "answer_non_empty": answer_non_empty,
        "required_answer_terms_valid": required_terms_valid,
        "missing_answer_terms": missing_terms,
        "forbidden_answer_terms_absent": forbidden_terms_absent,
        "unknown_fallback_valid": unknown_fallback_valid,
        "agent_type_valid": agent_type_valid,
        "is_full_agent_false": is_full_agent_false,
        "external_api_called_false": external_api_called_false,
        "sensitive_leakage": sensitive_leakage,
        "checkpoint_consistent": checkpoint_consistent,
        "field_types_valid": field_types_valid,
        "evidence_check": evidence_check,
        "errors": errors,
        "passed": passed,
    }


def _group_metrics(
    results: list[dict[str, Any]],
    key: str,
) -> dict[str, dict[str, Any]]:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for result in results:
        grouped[str(result.get(key) or "unknown")].append(result)

    metrics: dict[str, dict[str, Any]] = {}
    for name, rows in sorted(grouped.items()):
        count = len(rows)
        metrics[name] = {
            "total": count,
            "intent_accuracy": _safe_rate(
                sum(bool(row["intent_correct"]) for row in rows),
                count,
            ),
            "selected_tool_accuracy": _safe_rate(
                sum(bool(row["selected_tool_correct"]) for row in rows),
                count,
            ),
            "schema_validity_rate": _safe_rate(
                sum(bool(row["schema_valid"]) for row in rows),
                count,
            ),
            "answer_non_empty_rate": _safe_rate(
                sum(bool(row["answer_non_empty"]) for row in rows),
                count,
            ),
            "pass_rate": _safe_rate(
                sum(bool(row["passed"]) for row in rows),
                count,
            ),
        }
    return metrics


def evaluate_queries(
    queries: list[dict[str, Any]],
    *,
    top_k: int = 3,
    agent_runner: AgentRunner = run_ai_analyst_agent,
) -> dict[str, Any]:
    results = [
        _evaluate_item(item, top_k=top_k, agent_runner=agent_runner)
        for item in queries
    ]
    total = len(results)
    unknown_results = [
        row for row in results if row["expected_intent"] == "unknown"
    ]
    evidence_rows = [row["evidence_check"] for row in results]
    intent_coverage = Counter(
        str(item.get("expected_intent")) for item in queries
    )
    language_coverage = Counter(str(item.get("language")) for item in queries)
    error_cases = [
        {
            "id": row["id"],
            "query": row["query"],
            "expected_intent": row["expected_intent"],
            "actual_intent": row["actual_intent"],
            "expected_tool": row["expected_tool"],
            "actual_tool": row["actual_tool"],
            "errors": row["errors"],
            "missing_answer_terms": row["missing_answer_terms"],
        }
        for row in results
        if not row["passed"]
    ]

    return {
        "phase": PHASE,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "evaluation_scope": (
            "Fixed bilingual query set for the local lightweight single-turn "
            "AI Analyst Orchestrator; not an open-domain Agent benchmark."
        ),
        "collection_name": DEFAULT_COLLECTION,
        "top_k": top_k,
        "total_queries": total,
        "intent_coverage": dict(sorted(intent_coverage.items())),
        "language_coverage": dict(sorted(language_coverage.items())),
        "intent_accuracy": _safe_rate(
            sum(bool(row["intent_correct"]) for row in results),
            total,
        ),
        "selected_tool_accuracy": _safe_rate(
            sum(bool(row["selected_tool_correct"]) for row in results),
            total,
        ),
        "schema_validity_rate": _safe_rate(
            sum(bool(row["schema_valid"]) for row in results),
            total,
        ),
        "answer_non_empty_rate": _safe_rate(
            sum(bool(row["answer_non_empty"]) for row in results),
            total,
        ),
        "required_answer_terms_rate": _safe_rate(
            sum(bool(row["required_answer_terms_valid"]) for row in results),
            total,
        ),
        "unknown_fallback_accuracy": _safe_rate(
            sum(bool(row["unknown_fallback_valid"]) for row in unknown_results),
            len(unknown_results),
        ),
        "external_api_called_count": sum(
            not bool(row["external_api_called_false"]) for row in results
        ),
        "is_full_agent_true_count": sum(
            not bool(row["is_full_agent_false"]) for row in results
        ),
        "sensitive_leakage_count": sum(
            bool(row["sensitive_leakage"]) for row in results
        ),
        "checkpoint_consistency_rate": _safe_rate(
            sum(bool(row["checkpoint_consistent"]) for row in results),
            total,
        ),
        "evidence_checks": {
            "valid_rate": _safe_rate(
                sum(bool(row["valid"]) for row in evidence_rows),
                total,
            ),
            "structured_items_rate": _safe_rate(
                sum(bool(row["structured_items"]) for row in evidence_rows),
                total,
            ),
            "source_backed_rate": _safe_rate(
                sum(bool(row["source_backed"]) for row in evidence_rows),
                total,
            ),
            "expectation_match_rate": _safe_rate(
                sum(bool(row["expectation_matched"]) for row in evidence_rows),
                total,
            ),
            "semantic_relevance_evaluated": False,
        },
        "field_type_checks": {
            "valid_rate": _safe_rate(
                sum(bool(row["field_types_valid"]) for row in results),
                total,
            ),
            "checked_fields": [
                "evidence",
                "metrics",
                "warnings",
                "limitations",
                "source_trace",
            ],
        },
        "per_intent": _group_metrics(results, "expected_intent"),
        "per_language": _group_metrics(results, "language"),
        "error_cases": error_cases,
        "results": results,
        "limitations": [
            "This evaluation uses a fixed 32-query set and is not an open-domain benchmark.",
            "Evidence checks validate structure and source trace, not human-judged semantic relevance.",
            "The Orchestrator remains local, single-turn, rule-based, and not a full Agent.",
        ],
    }


def _format_rate(value: Any) -> str:
    try:
        return f"{float(value):.4f}"
    except (TypeError, ValueError):
        return "N/A"


def _markdown_table(
    title: str,
    grouped: dict[str, dict[str, Any]],
) -> list[str]:
    lines = [
        f"## {title}",
        "",
        "| Group | Queries | Intent Accuracy | Tool Accuracy | Schema Validity | Answer Non-empty | Pass Rate |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for name, metrics in grouped.items():
        lines.append(
            f"| {name} | {metrics['total']} | "
            f"{_format_rate(metrics['intent_accuracy'])} | "
            f"{_format_rate(metrics['selected_tool_accuracy'])} | "
            f"{_format_rate(metrics['schema_validity_rate'])} | "
            f"{_format_rate(metrics['answer_non_empty_rate'])} | "
            f"{_format_rate(metrics['pass_rate'])} |"
        )
    lines.append("")
    return lines


def render_markdown_summary(summary: dict[str, Any]) -> str:
    lines = [
        "# AI Analyst Agent Orchestrator Evaluation Summary",
        "",
        f"- Phase: `{summary['phase']}`",
        f"- Created at: `{summary['created_at']}`",
        f"- Collection: `{summary['collection_name']}`",
        f"- top_k: `{summary['top_k']}`",
        "",
        "## Evaluation Goal",
        "",
        "评估本地 lightweight single-turn AI Analyst Orchestrator 在固定中英文 query set 上的输出协议、路由一致性、结构化 evidence、安全边界和 unknown fallback。",
        "",
        "## Query Set Size",
        "",
        f"- Total queries: `{summary['total_queries']}`",
        f"- Language coverage: `{json.dumps(summary['language_coverage'], ensure_ascii=False)}`",
        "",
        "## Intent Coverage",
        "",
        f"`{json.dumps(summary['intent_coverage'], ensure_ascii=False)}`",
        "",
        "## Overall Metrics",
        "",
        f"- intent_accuracy: `{_format_rate(summary['intent_accuracy'])}`",
        f"- selected_tool_accuracy: `{_format_rate(summary['selected_tool_accuracy'])}`",
        f"- schema_validity_rate: `{_format_rate(summary['schema_validity_rate'])}`",
        f"- answer_non_empty_rate: `{_format_rate(summary['answer_non_empty_rate'])}`",
        f"- required_answer_terms_rate: `{_format_rate(summary['required_answer_terms_rate'])}`",
        f"- checkpoint_consistency_rate: `{_format_rate(summary['checkpoint_consistency_rate'])}`",
        "",
    ]
    lines.extend(_markdown_table("Per-intent Metrics", summary["per_intent"]))
    lines.extend(
        _markdown_table("Chinese vs English Metrics", summary["per_language"])
    )
    lines.extend(
        [
            "## Schema Validity",
            "",
            f"- schema_validity_rate: `{_format_rate(summary['schema_validity_rate'])}`",
            f"- field_type_valid_rate: `{_format_rate(summary['field_type_checks']['valid_rate'])}`",
            "",
            "## Answer Non-empty Rate",
            "",
            f"- answer_non_empty_rate: `{_format_rate(summary['answer_non_empty_rate'])}`",
            "",
            "## Evidence / Metrics / Warnings / Limitations Checks",
            "",
            f"- evidence_valid_rate: `{_format_rate(summary['evidence_checks']['valid_rate'])}`",
            f"- evidence_structured_items_rate: `{_format_rate(summary['evidence_checks']['structured_items_rate'])}`",
            f"- evidence_source_backed_rate: `{_format_rate(summary['evidence_checks']['source_backed_rate'])}`",
            f"- evidence_expectation_match_rate: `{_format_rate(summary['evidence_checks']['expectation_match_rate'])}`",
            "- Semantic relevance evaluated: `False`",
            "- `metrics`、`warnings`、`limitations`、`source_trace` 均执行字段类型检查。",
            "",
            "## Unknown Fallback",
            "",
            f"- unknown_fallback_accuracy: `{_format_rate(summary['unknown_fallback_accuracy'])}`",
            "",
            "## External API Safety",
            "",
            f"- external_api_called_count: `{summary['external_api_called_count']}`",
            f"- is_full_agent_true_count: `{summary['is_full_agent_true_count']}`",
            "",
            "## Sensitive Leakage Check",
            "",
            f"- sensitive_leakage_count: `{summary['sensitive_leakage_count']}`",
            "- 检查仅识别疑似真实 credential value，不把正常的安全边界术语说明计为泄漏。",
            "",
            "## Error Cases",
            "",
        ]
    )
    if summary["error_cases"]:
        for case in summary["error_cases"]:
            lines.append(
                f"- `{case['id']}`: expected `{case['expected_intent']}` / "
                f"`{case['expected_tool']}`, got `{case['actual_intent']}` / "
                f"`{case['actual_tool']}`; errors={case['errors']}; "
                f"missing_terms={case['missing_answer_terms']}"
            )
    else:
        lines.append("- None.")
    lines.extend(
        [
            "",
            "## Current Limitations",
            "",
        ]
    )
    lines.extend(f"- {item}" for item in summary["limitations"])
    lines.extend(
        [
            "",
            "## Recommended Next Step",
            "",
            "- 如果 error cases 为空，可进入 Phase 7.7 Dashboard polish / screenshots update。",
            "- 如果存在稳定复现的输出问题，先进入 Phase 7.6.4 Agent Output Fix。",
            "- 暂不升级多轮 Agent，也不为了框架展示引入额外 orchestration framework。",
            "",
        ]
    )
    return "\n".join(lines)


def write_outputs(
    summary: dict[str, Any],
    *,
    output_json: str | Path = DEFAULT_OUTPUT_JSON,
    output_md: str | Path = DEFAULT_OUTPUT_MD,
) -> None:
    json_path = Path(output_json)
    markdown_path = Path(output_md)
    json_path.parent.mkdir(parents=True, exist_ok=True)
    markdown_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    markdown_path.write_text(
        render_markdown_summary(summary),
        encoding="utf-8",
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate the local lightweight AI Analyst Orchestrator.",
    )
    parser.add_argument(
        "--query-set",
        type=Path,
        default=DEFAULT_QUERY_SET,
    )
    parser.add_argument("--top-k", type=int, default=3)
    parser.add_argument(
        "--output-json",
        type=Path,
        default=DEFAULT_OUTPUT_JSON,
    )
    parser.add_argument(
        "--output-md",
        type=Path,
        default=DEFAULT_OUTPUT_MD,
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    queries = load_query_set(args.query_set)
    summary = evaluate_queries(queries, top_k=args.top_k)
    write_outputs(
        summary,
        output_json=args.output_json,
        output_md=args.output_md,
    )
    print(
        json.dumps(
            {
                "phase": summary["phase"],
                "total_queries": summary["total_queries"],
                "intent_accuracy": summary["intent_accuracy"],
                "selected_tool_accuracy": summary["selected_tool_accuracy"],
                "schema_validity_rate": summary["schema_validity_rate"],
                "answer_non_empty_rate": summary["answer_non_empty_rate"],
                "unknown_fallback_accuracy": summary[
                    "unknown_fallback_accuracy"
                ],
                "external_api_called_count": summary[
                    "external_api_called_count"
                ],
                "is_full_agent_true_count": summary[
                    "is_full_agent_true_count"
                ],
                "sensitive_leakage_count": summary[
                    "sensitive_leakage_count"
                ],
                "error_case_count": len(summary["error_cases"]),
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
