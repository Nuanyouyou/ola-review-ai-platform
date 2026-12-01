from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any


ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.tool_router import TOOL_BY_INTENT, classify_intent, route_query


PHASE = "Phase 7.5.3"
BASELINE_INTENT_ACCURACY = 0.9167
BASELINE_SELECTED_TOOL_ACCURACY = 0.9167
BASELINE_ERROR_CASE_IDS = {
    "overview_en_003",
    "quality_zh_002",
    "quality_zh_003",
    "quality_en_003",
}
DEFAULT_QUERY_SET_PATH = ROOT_DIR / "reports" / "tool_router_eval_queries.json"
DEFAULT_OUTPUT_JSON_PATH = ROOT_DIR / "reports" / "tool_router_eval_results.json"
DEFAULT_OUTPUT_MD_PATH = ROOT_DIR / "reports" / "tool_router_eval_summary.md"
SUPPORTED_MODES = {"intent-only", "route-smoke"}
ROUTE_SMOKE_SAFE_INTENTS = {
    "project_overview",
    "model_performance",
    "negative_topics",
    "quality_safety",
    "limitations",
    "unknown",
}
SENSITIVE_MARKERS = ("api_key", "authorization", "bearer", "s" + "k-")


def configure_stdout() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")


def load_query_set(path: str | Path = DEFAULT_QUERY_SET_PATH) -> list[dict[str, Any]]:
    query_path = Path(path)
    with query_path.open("r", encoding="utf-8") as file:
        payload = json.load(file)
    if not isinstance(payload, list):
        raise ValueError("Tool Router evaluation query set must be a JSON list.")
    return payload


def expected_tool_for_intent(intent: str) -> str | None:
    return TOOL_BY_INTENT.get(intent)


def detect_sensitive_leakage(payload: Any) -> bool:
    text = json.dumps(payload, ensure_ascii=False, default=str).lower()
    return any(marker in text for marker in SENSITIVE_MARKERS)


def safe_divide(numerator: int, denominator: int) -> float:
    return round(numerator / denominator, 4) if denominator else 0.0


def build_result_row(item: dict[str, Any]) -> dict[str, Any]:
    intent_payload = classify_intent(item.get("query", ""))
    predicted_intent = intent_payload["intent"]
    predicted_tool = expected_tool_for_intent(predicted_intent)
    expected_intent = item.get("expected_intent")
    expected_tool = item.get("expected_tool") or None

    return {
        "id": item.get("id"),
        "query": item.get("query", ""),
        "language": item.get("language"),
        "expected_intent": expected_intent,
        "predicted_intent": predicted_intent,
        "intent_correct": predicted_intent == expected_intent,
        "expected_tool": expected_tool,
        "predicted_tool": predicted_tool,
        "selected_tool_correct": predicted_tool == expected_tool,
        "confidence": intent_payload.get("confidence", 0.0),
        "matched_keywords": intent_payload.get("matched_keywords", []),
        "reason": intent_payload.get("reason", ""),
        "external_api_called": False,
    }


def should_route_smoke(row: dict[str, Any], seen_by_intent: set[str]) -> bool:
    intent = str(row.get("predicted_intent") or "")
    if intent not in ROUTE_SMOKE_SAFE_INTENTS:
        return False
    if intent in seen_by_intent:
        return False
    return True


def run_route_smoke(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    smoke_results: list[dict[str, Any]] = []
    seen_by_intent: set[str] = set()
    for row in rows:
        if not should_route_smoke(row, seen_by_intent):
            continue
        seen_by_intent.add(str(row["predicted_intent"]))
        try:
            routed = route_query(row["query"])
            smoke_results.append(
                {
                    "id": row["id"],
                    "query": row["query"],
                    "predicted_intent": row["predicted_intent"],
                    "selected_tool": routed.get("selected_tool"),
                    "status": routed.get("status", "ok"),
                    "external_api_called": bool(routed.get("external_api_called", False)),
                    "warnings": routed.get("warnings", []),
                    "limitations": routed.get("limitations", []),
                }
            )
        except Exception as exc:
            smoke_results.append(
                {
                    "id": row["id"],
                    "query": row["query"],
                    "predicted_intent": row["predicted_intent"],
                    "selected_tool": row.get("predicted_tool"),
                    "status": "error",
                    "external_api_called": False,
                    "warnings": [f"route-smoke failed locally: {exc}"],
                    "limitations": ["The evaluator captured the failure without calling external services."],
                }
            )
    return smoke_results


def aggregate_by(rows: list[dict[str, Any]], key: str) -> dict[str, dict[str, Any]]:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[str(row.get(key, "unknown"))].append(row)

    output: dict[str, dict[str, Any]] = {}
    for group_name, group_rows in sorted(grouped.items()):
        total = len(group_rows)
        intent_correct = sum(1 for row in group_rows if row["intent_correct"])
        tool_correct = sum(1 for row in group_rows if row["selected_tool_correct"])
        output[group_name] = {
            "total": total,
            "intent_correct": intent_correct,
            "intent_accuracy": safe_divide(intent_correct, total),
            "selected_tool_correct": tool_correct,
            "selected_tool_accuracy": safe_divide(tool_correct, total),
        }
    return output


def evaluate_queries(queries: list[dict[str, Any]], mode: str = "intent-only") -> dict[str, Any]:
    if mode not in SUPPORTED_MODES:
        raise ValueError(f"Unsupported mode: {mode}")

    rows = [build_result_row(item) for item in queries]
    total = len(rows)
    intent_correct = sum(1 for row in rows if row["intent_correct"])
    selected_tool_correct = sum(1 for row in rows if row["selected_tool_correct"])
    unknown_rows = [row for row in rows if row["expected_intent"] == "unknown"]
    unknown_correct = sum(
        1
        for row in unknown_rows
        if row["predicted_intent"] == "unknown" and row["predicted_tool"] is None
    )
    error_cases = [
        {
            "id": row["id"],
            "query": row["query"],
            "language": row["language"],
            "expected_intent": row["expected_intent"],
            "predicted_intent": row["predicted_intent"],
            "expected_tool": row["expected_tool"],
            "predicted_tool": row["predicted_tool"],
            "matched_keywords": row["matched_keywords"],
            "reason": row["reason"],
        }
        for row in rows
        if not row["intent_correct"] or not row["selected_tool_correct"]
    ]

    route_smoke_results = run_route_smoke(rows) if mode == "route-smoke" else []
    external_api_called_count = sum(1 for row in rows if row["external_api_called"])
    external_api_called_count += sum(1 for row in route_smoke_results if row["external_api_called"])
    leakage_count = sum(1 for row in rows if detect_sensitive_leakage(row))
    leakage_count += sum(1 for row in route_smoke_results if detect_sensitive_leakage(row))

    intent_counts = Counter(row["expected_intent"] for row in rows)
    language_counts = Counter(row["language"] for row in rows)
    current_error_ids = {str(case["id"]) for case in error_cases}
    intent_accuracy = safe_divide(intent_correct, total)
    selected_tool_accuracy = safe_divide(selected_tool_correct, total)
    return {
        "phase": PHASE,
        "mode": mode,
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "query_set_path": str(DEFAULT_QUERY_SET_PATH.relative_to(ROOT_DIR)),
        "total_queries": total,
        "intent_coverage": dict(sorted(intent_counts.items())),
        "language_coverage": dict(sorted(language_counts.items())),
        "before_intent_accuracy": BASELINE_INTENT_ACCURACY,
        "after_intent_accuracy": intent_accuracy,
        "before_selected_tool_accuracy": BASELINE_SELECTED_TOOL_ACCURACY,
        "after_selected_tool_accuracy": selected_tool_accuracy,
        "intent_accuracy": intent_accuracy,
        "selected_tool_accuracy": selected_tool_accuracy,
        "unknown_fallback_accuracy": safe_divide(unknown_correct, len(unknown_rows)),
        "external_api_called_count": external_api_called_count,
        "sensitive_leakage_count": leakage_count,
        "resolved_baseline_error_case_ids": sorted(
            BASELINE_ERROR_CASE_IDS - current_error_ids
        ),
        "remaining_error_case_ids": sorted(current_error_ids),
        "per_intent": aggregate_by(rows, "expected_intent"),
        "per_language": aggregate_by(rows, "language"),
        "error_cases": error_cases,
        "route_smoke_results": route_smoke_results,
        "limitations": [
            "This is a fixed query set evaluation for the rule-based Tool Router, not a human-labeled gold benchmark.",
            "intent-only mode does not execute retrieval or RAG tools.",
            "route-smoke mode samples only lightweight intents and keeps external_api_called false.",
            "Phase 7.5.3 uses narrow deterministic context rules and does not add semantic routing.",
        ],
        "results": rows,
    }


def format_metric(value: Any) -> str:
    if isinstance(value, float):
        return f"{value:.4f}"
    return str(value)


def append_metric_table(lines: list[str], title: str, payload: dict[str, dict[str, Any]]) -> None:
    lines.extend(
        [
            f"## {title}",
            "",
            "| group | total | intent_accuracy | selected_tool_accuracy |",
            "|---|---:|---:|---:|",
        ]
    )
    for group_name, metrics in payload.items():
        lines.append(
            "| {group} | {total} | {intent_accuracy} | {tool_accuracy} |".format(
                group=group_name,
                total=metrics["total"],
                intent_accuracy=format_metric(metrics["intent_accuracy"]),
                tool_accuracy=format_metric(metrics["selected_tool_accuracy"]),
            )
        )
    lines.append("")


def build_markdown_summary(summary: dict[str, Any]) -> str:
    lines = [
        "# Tool Router Evaluation Summary（Phase 7.5.3）",
        "",
        "## 评估目标",
        "",
        "使用 Phase 7.5.2 的固定中英文 query set，验证 Phase 7.5.3 小范围上下文消歧修复后的 rule-based Tool Router。评估关注 `intent`、`selected_tool`、`unknown` fallback 和本地安全边界。",
        "",
        "## Query Set",
        "",
        f"- mode: `{summary['mode']}`",
        f"- total_queries: `{summary['total_queries']}`",
        f"- query_set_path: `{summary['query_set_path']}`",
        f"- intent_coverage: `{summary['intent_coverage']}`",
        f"- language_coverage: `{summary['language_coverage']}`",
        "",
        "## 修复前后对比",
        "",
        "| metric | Phase 7.5.2 before | Phase 7.5.3 after |",
        "|---|---:|---:|",
        f"| intent_accuracy | {format_metric(summary['before_intent_accuracy'])} | {format_metric(summary['after_intent_accuracy'])} |",
        f"| selected_tool_accuracy | {format_metric(summary['before_selected_tool_accuracy'])} | {format_metric(summary['after_selected_tool_accuracy'])} |",
        "",
        f"- resolved_baseline_error_case_ids: `{summary['resolved_baseline_error_case_ids']}`",
        f"- remaining_error_case_ids: `{summary['remaining_error_case_ids']}`",
        "",
        "## 当前总体指标",
        "",
        f"- intent_accuracy: `{format_metric(summary['intent_accuracy'])}`",
        f"- selected_tool_accuracy: `{format_metric(summary['selected_tool_accuracy'])}`",
        f"- unknown_fallback_accuracy: `{format_metric(summary['unknown_fallback_accuracy'])}`",
        f"- external_api_called_count: `{summary['external_api_called_count']}`",
        f"- sensitive_leakage_count: `{summary['sensitive_leakage_count']}`",
        "",
    ]
    append_metric_table(lines, "Per Intent Metrics", summary["per_intent"])
    append_metric_table(lines, "Chinese vs English Metrics", summary["per_language"])

    lines.extend(
        [
            "## Unknown Fallback",
            "",
            "`unknown` query 应返回 `intent=unknown` 和 `selected_tool=null`，避免天气、股票、订餐等项目外问题被强制路由。",
            "",
            "## External API Safety",
            "",
            "Evaluator 不调用外部 LLM 服务。`intent-only` 仅调用 `classify_intent()`；`route-smoke` 只抽样轻量本地工具，并记录 `external_api_called`。",
            "",
            "## Sensitive Leakage Check",
            "",
            "每条结果 payload 都会扫描常见 credential-like markers；发布前要求该计数保持为 0。",
            "",
            "## Error Cases",
            "",
        ]
    )
    if summary["error_cases"]:
        lines.extend(
            [
                "| id | language | expected_intent | predicted_intent | expected_tool | predicted_tool | matched_keywords |",
                "|---|---|---|---|---|---|---|",
            ]
        )
        for case in summary["error_cases"]:
            lines.append(
                "| {id} | {language} | {expected_intent} | {predicted_intent} | {expected_tool} | {predicted_tool} | {matched_keywords} |".format(
                    id=case["id"],
                    language=case["language"],
                    expected_intent=case["expected_intent"],
                    predicted_intent=case["predicted_intent"],
                    expected_tool=case["expected_tool"],
                    predicted_tool=case["predicted_tool"],
                    matched_keywords=", ".join(str(item) for item in case["matched_keywords"]),
                )
            )
    else:
        lines.append("- No error cases in this run.")
    lines.append("")

    if summary["route_smoke_results"]:
        lines.extend(
            [
                "## Route Smoke Results",
                "",
                "| id | predicted_intent | selected_tool | status | external_api_called |",
                "|---|---|---|---|---|",
            ]
        )
        for item in summary["route_smoke_results"]:
            lines.append(
                f"| {item['id']} | {item['predicted_intent']} | {item['selected_tool']} | {item['status']} | {item['external_api_called']} |"
            )
        lines.append("")

    lines.extend(
        [
            "## Current Limitations",
            "",
            "- 本评估是固定 query set evaluation，不是人工标注 gold benchmark。",
            "- query set 规模有限，不能证明开放域路由鲁棒性。",
            "- Phase 7.5.3 仍是 deterministic rule-based routing，不是 LLM semantic routing。",
            "- `route-smoke` 设计上避开 retrieval 和 RAG 重型调用。",
            "",
            "## Recommended Next Step",
            "",
            "- 如果仍有 error cases，后续先进入 Phase 7.5.4 做定向修复。",
            "- 如果固定 query set 表现稳定，再评估 Phase 7.6 最小 AI Analyst Orchestrator 是否有真实展示价值。",
            "- LangChain / LangGraph 仅在确实需要 state management 或复杂 tool orchestration 时再考虑。",
            "",
        ]
    )
    return "\n".join(lines)


def write_outputs(
    summary: dict[str, Any],
    *,
    output_json: str | Path = DEFAULT_OUTPUT_JSON_PATH,
    output_md: str | Path = DEFAULT_OUTPUT_MD_PATH,
) -> None:
    json_path = Path(output_json)
    md_path = Path(output_md)
    json_path.parent.mkdir(parents=True, exist_ok=True)
    md_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    md_path.write_text(build_markdown_summary(summary), encoding="utf-8")


def display_path(path: str | Path) -> str:
    candidate = Path(path)
    try:
        return candidate.resolve().relative_to(ROOT_DIR).as_posix()
    except ValueError:
        return candidate.as_posix()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate the Ola rule-based Tool Router.")
    parser.add_argument("--query-set", default=str(DEFAULT_QUERY_SET_PATH), help="Path to query set JSON.")
    parser.add_argument("--mode", choices=sorted(SUPPORTED_MODES), default="intent-only", help="Evaluation mode.")
    parser.add_argument("--output-json", default=str(DEFAULT_OUTPUT_JSON_PATH), help="Output JSON path.")
    parser.add_argument("--output-md", default=str(DEFAULT_OUTPUT_MD_PATH), help="Output Markdown path.")
    return parser.parse_args()


def main() -> None:
    configure_stdout()
    args = parse_args()
    queries = load_query_set(args.query_set)
    summary = evaluate_queries(queries, mode=args.mode)
    summary["query_set_path"] = display_path(args.query_set)
    write_outputs(summary, output_json=args.output_json, output_md=args.output_md)
    print(
        json.dumps(
            {
                "phase": summary["phase"],
                "mode": summary["mode"],
                "total_queries": summary["total_queries"],
                "before_intent_accuracy": summary["before_intent_accuracy"],
                "after_intent_accuracy": summary["after_intent_accuracy"],
                "intent_accuracy": summary["intent_accuracy"],
                "before_selected_tool_accuracy": summary[
                    "before_selected_tool_accuracy"
                ],
                "after_selected_tool_accuracy": summary[
                    "after_selected_tool_accuracy"
                ],
                "selected_tool_accuracy": summary["selected_tool_accuracy"],
                "unknown_fallback_accuracy": summary["unknown_fallback_accuracy"],
                "external_api_called_count": summary["external_api_called_count"],
                "sensitive_leakage_count": summary["sensitive_leakage_count"],
                "resolved_baseline_error_case_ids": summary[
                    "resolved_baseline_error_case_ids"
                ],
                "remaining_error_case_ids": summary["remaining_error_case_ids"],
                "error_case_count": len(summary["error_cases"]),
                "output_json": str(Path(args.output_json)),
                "output_md": str(Path(args.output_md)),
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
