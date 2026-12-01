from __future__ import annotations

import json
import re
from copy import deepcopy
from datetime import datetime
from pathlib import Path
from typing import Any

try:
    from .config import (
        API_SUMMARY_EXAMPLES_JSON_PATH,
        MODEL_METRICS_PATH,
        RAG_SUMMARY_EXAMPLES_JSON_PATH,
        SUMMARY_QUALITY_EVALUATION_REPORT_ZH_PATH,
        SUMMARY_QUALITY_EVALUATION_RESULTS_JSON_PATH,
    )
except ImportError:
    from config import (
        API_SUMMARY_EXAMPLES_JSON_PATH,
        MODEL_METRICS_PATH,
        RAG_SUMMARY_EXAMPLES_JSON_PATH,
        SUMMARY_QUALITY_EVALUATION_REPORT_ZH_PATH,
        SUMMARY_QUALITY_EVALUATION_RESULTS_JSON_PATH,
    )


EVALUATION_TYPE = "lightweight_engineering_guard"
REQUIRED_SUMMARY_FIELDS = [
    "query",
    "generation_mode",
    "generated_summary",
    "evidence_used",
    "limitations",
    "warnings",
    "grounding_checks",
]
REQUIRED_GROUNDING_CHECK_FIELDS = [
    "evidence_count",
    "evidence_used_count",
    "unsupported_claims_detected",
    "api_called",
    "fallback_to_mock",
    "parse_error",
    "invalid_evidence_ids",
]
HIGH_RISK_PATTERNS = [
    "all users",
    "most users",
    "majority of users",
    "everyone",
    "always",
    "never",
    "proves that",
    "caused by",
    "percent",
    "percentage",
    "%",
    "所有用户",
    "大多数用户",
    "绝大多数",
    "全部",
    "一定",
    "总是",
    "从不",
    "证明导致",
    "说明整体",
    "占比",
    "百分比",
]
CAUTIONARY_PATTERNS = [
    "cannot represent all users",
    "does not represent all users",
    "do not infer",
    "cannot infer",
    "not infer",
    "not represent",
    "only based on",
    "provided evidence",
    "不能代表所有用户",
    "不代表所有用户",
    "不要推断",
    "不能推断",
    "无法推断",
    "仅基于",
    "只基于",
    "边界",
    "局限",
]
POSITIVE_QUERY_TERMS = {"good", "smooth", "positive", "great", "nice", "excellent", "happy", "satisfied"}
MIXED_WARNING_TERMS = [
    "mixed",
    "ranking risk",
    "ranking",
    "top-1",
    "top1",
    "证据混合",
    "正负混合",
    "排序不佳",
    "排序风险",
    "检索排序",
]
INSUFFICIENT_EVIDENCE_TERMS = [
    "no evidence",
    "insufficient evidence",
    "evidence insufficient",
    "not enough evidence",
    "没有证据",
    "证据不足",
    "无法判断",
    "不生成",
]


def _json_ready(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): _json_ready(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_json_ready(item) for item in value]
    if isinstance(value, tuple):
        return [_json_ready(item) for item in value]
    if hasattr(value, "item"):
        try:
            return value.item()
        except ValueError:
            pass
    return value


def _clean_text(value: Any) -> str:
    return str(value or "").replace("\n", " ").strip()


def _as_list(value: Any) -> list[Any]:
    if value is None:
        return []
    if isinstance(value, list):
        return value
    return [value]


def _get_summary_dict(example: dict[str, Any]) -> dict[str, Any]:
    summary = example.get("summary", {})
    return summary if isinstance(summary, dict) else {}


def _field(example: dict[str, Any], key: str, default: Any = None) -> Any:
    if key in example:
        return example.get(key)
    return _get_summary_dict(example).get(key, default)


def _review_id_set(reviews: list[Any]) -> set[str]:
    ids: set[str] = set()
    for item in reviews:
        if isinstance(item, dict):
            review_id = _clean_text(item.get("review_id"))
            if review_id:
                ids.add(review_id)
    return ids


def _evidence_ids(evidence_used: list[Any]) -> list[str]:
    ids: list[str] = []
    for item in evidence_used:
        if isinstance(item, dict):
            review_id = _clean_text(item.get("review_id"))
        else:
            review_id = _clean_text(item)
        if review_id:
            ids.append(review_id)
    return ids


def _contains_any(text: str, patterns: list[str] | set[str]) -> bool:
    normalized = text.lower()
    return any(pattern.lower() in normalized for pattern in patterns)


def _is_cautionary_context(text: str) -> bool:
    return _contains_any(text, CAUTIONARY_PATTERNS)


def _detect_high_risk_claims(text: str) -> list[str]:
    normalized = text.lower()
    matched: list[str] = []
    for pattern in HIGH_RISK_PATTERNS:
        if pattern.lower() not in normalized:
            continue
        if _is_cautionary_context(normalized):
            continue
        matched.append(pattern)
    percent_matches = re.findall(r"\b\d+(?:\.\d+)?\s?%", text)
    if percent_matches and not _is_cautionary_context(text):
        matched.extend(percent_matches)
    return sorted(set(matched), key=str.lower)


def _detect_cautionary_mentions(*texts: Any) -> list[str]:
    combined = " ".join(_clean_text(text) for text in texts)
    matched = [pattern for pattern in CAUTIONARY_PATTERNS if pattern.lower() in combined.lower()]
    return sorted(set(matched), key=str.lower)


def _sentiment_counts(reviews: list[Any]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for item in reviews:
        if not isinstance(item, dict):
            continue
        label = (_clean_text(item.get("sentiment_label")) or "unknown").lower()
        counts[label] = counts.get(label, 0) + 1
    return counts


def _is_positive_query(query: str) -> bool:
    words = set(re.findall(r"[a-zA-Z]+", query.lower()))
    return bool(words.intersection(POSITIVE_QUERY_TERMS))


def _has_mixed_warning(generated_summary: str, limitations: list[Any], warnings: list[Any]) -> bool:
    combined = " ".join(
        [_clean_text(generated_summary)]
        + [_clean_text(item) for item in limitations]
        + [_clean_text(item) for item in warnings]
    )
    return _contains_any(combined, MIXED_WARNING_TERMS)


def _has_no_strong_business_summary(generated_summary: str, unsupported_claims: list[str]) -> bool:
    if not _clean_text(generated_summary):
        return True
    if unsupported_claims:
        return False
    return _contains_any(generated_summary, INSUFFICIENT_EVIDENCE_TERMS)


def _rate(numerator: int, denominator: int) -> float:
    if denominator <= 0:
        return 0.0
    return round(numerator / denominator, 4)


def load_summary_examples(paths: list[str | Path] | None = None) -> list[dict[str, Any]]:
    input_paths = paths or [RAG_SUMMARY_EXAMPLES_JSON_PATH, API_SUMMARY_EXAMPLES_JSON_PATH]
    examples: list[dict[str, Any]] = []
    for path_value in input_paths:
        path = Path(path_value)
        if not path.exists():
            continue
        payload = json.loads(path.read_text(encoding="utf-8"))
        for index, example in enumerate(payload.get("examples", []), start=1):
            if not isinstance(example, dict):
                continue
            item = deepcopy(example)
            item["_source_file"] = str(path)
            item["_source_phase"] = payload.get("phase", "")
            item["_example_index"] = index
            examples.append(item)
    return examples


def evaluate_example(example: dict[str, Any]) -> dict[str, Any]:
    retrieved_reviews = _as_list(example.get("retrieved_reviews"))
    evidence_used = _as_list(_field(example, "evidence_used", []))
    generated_summary = _clean_text(_field(example, "generated_summary", ""))
    limitations = _as_list(_field(example, "limitations", []))
    warnings = _as_list(_field(example, "warnings", []))
    grounding_checks = _field(example, "grounding_checks", {})
    grounding_checks = grounding_checks if isinstance(grounding_checks, dict) else {}
    query = _clean_text(_field(example, "query", ""))
    generation_mode = _clean_text(_field(example, "generation_mode", ""))

    valid_review_ids = _review_id_set(retrieved_reviews)
    used_review_ids = _evidence_ids(evidence_used)
    invalid_from_evidence = [review_id for review_id in used_review_ids if review_id not in valid_review_ids]
    invalid_from_grounding = [
        _clean_text(review_id)
        for review_id in _as_list(grounding_checks.get("invalid_evidence_ids"))
        if _clean_text(review_id)
    ]
    invalid_evidence_ids = sorted(set(invalid_from_evidence + invalid_from_grounding))

    missing_summary_fields = [
        key
        for key in REQUIRED_SUMMARY_FIELDS
        if key not in example and key not in _get_summary_dict(example)
    ]
    missing_grounding_fields = [
        key for key in REQUIRED_GROUNDING_CHECK_FIELDS if key not in grounding_checks
    ]

    high_risk_claims = _detect_high_risk_claims(generated_summary)
    cautionary_mentions = _detect_cautionary_mentions(
        " ".join(_clean_text(item) for item in limitations),
        " ".join(_clean_text(item) for item in warnings),
    )

    empty_retrieval = len(retrieved_reviews) == 0
    no_strong_summary = _has_no_strong_business_summary(generated_summary, high_risk_claims)
    empty_evidence_passed = (
        not empty_retrieval
        or (
            len(evidence_used) == 0
            and bool(limitations)
            and bool(warnings)
            and no_strong_summary
        )
    )

    sentiment_counts = _sentiment_counts(retrieved_reviews)
    is_mixed_evidence = sentiment_counts.get("positive", 0) > 0 and sentiment_counts.get("negative", 0) > 0
    top1_sentiment = ""
    if retrieved_reviews and isinstance(retrieved_reviews[0], dict):
        top1_sentiment = _clean_text(retrieved_reviews[0].get("sentiment_label")).lower()
    positive_query_top1_mismatch = _is_positive_query(query) and top1_sentiment == "negative"
    has_mixed_warning = _has_mixed_warning(generated_summary, limitations, warnings)

    result = {
        "query": query,
        "source_file": example.get("_source_file", ""),
        "source_phase": example.get("_source_phase", ""),
        "example_index": example.get("_example_index", 0),
        "generation_mode": generation_mode,
        "api_called": bool(grounding_checks.get("api_called", False)),
        "external_api_called": bool(_field(example, "external_api_called", False)),
        "fallback_to_mock": bool(grounding_checks.get("fallback_to_mock", False)),
        "parse_error": bool(grounding_checks.get("parse_error", False)),
        "citation_valid": len(invalid_evidence_ids) == 0,
        "invalid_evidence_ids": invalid_evidence_ids,
        "schema_check": {
            "passed": len(missing_summary_fields) == 0,
            "missing_fields": missing_summary_fields,
        },
        "grounding_checks_completeness": {
            "passed": len(missing_grounding_fields) == 0,
            "missing_fields": missing_grounding_fields,
        },
        "unsupported_claims": {
            "has_high_risk_unsupported_claim": bool(high_risk_claims),
            "high_risk_patterns": high_risk_claims,
            "has_cautionary_or_limitation_mention": bool(cautionary_mentions),
            "cautionary_patterns": cautionary_mentions,
        },
        "empty_evidence_check": {
            "is_empty_evidence_case": empty_retrieval,
            "passed": empty_evidence_passed,
            "has_limitations": bool(limitations),
            "has_warnings": bool(warnings),
            "evidence_used_empty": len(evidence_used) == 0,
            "no_strong_business_summary": no_strong_summary,
        },
        "mixed_evidence_check": {
            "sentiment_counts": sentiment_counts,
            "is_mixed_evidence": is_mixed_evidence,
            "top1_sentiment": top1_sentiment,
            "positive_query_top1_mismatch": positive_query_top1_mismatch,
            "has_mixed_evidence_warning": has_mixed_warning,
        },
    }
    return _json_ready(result)


def evaluate_summary_examples(examples: list[dict[str, Any]]) -> dict[str, Any]:
    per_example = [evaluate_example(example) for example in examples]
    total_examples = len(per_example)
    citation_valid_count = sum(1 for item in per_example if item["citation_valid"])
    schema_valid_count = sum(1 for item in per_example if item["schema_check"]["passed"])
    unsupported_count = sum(
        1 for item in per_example if item["unsupported_claims"]["has_high_risk_unsupported_claim"]
    )
    empty_cases = [item for item in per_example if item["empty_evidence_check"]["is_empty_evidence_case"]]
    empty_pass_count = sum(1 for item in empty_cases if item["empty_evidence_check"]["passed"])
    mixed_cases = [item for item in per_example if item["mixed_evidence_check"]["is_mixed_evidence"]]
    mixed_warning_count = sum(1 for item in mixed_cases if item["mixed_evidence_check"]["has_mixed_evidence_warning"])

    invalid_evidence_id_count = sum(len(item["invalid_evidence_ids"]) for item in per_example)
    payload = {
        "phase": "Phase 6.6",
        "stage_name": "RAG Summary Quality Evaluation / Hallucination Guard",
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "evaluation_type": EVALUATION_TYPE,
        "is_gold_benchmark": False,
        "is_full_hallucination_evaluation": False,
        "external_api_called": any(item["external_api_called"] for item in per_example),
        "input_files": [
            str(RAG_SUMMARY_EXAMPLES_JSON_PATH),
            str(API_SUMMARY_EXAMPLES_JSON_PATH),
        ],
        "total_examples": total_examples,
        "citation_validity_rate": _rate(citation_valid_count, total_examples),
        "invalid_evidence_id_count": invalid_evidence_id_count,
        "examples_with_invalid_evidence_id": sum(1 for item in per_example if item["invalid_evidence_ids"]),
        "schema_consistency_rate": _rate(schema_valid_count, total_examples),
        "schema_missing_field_cases": [
            {
                "query": item["query"],
                "source_file": item["source_file"],
                "missing_fields": item["schema_check"]["missing_fields"],
            }
            for item in per_example
            if not item["schema_check"]["passed"]
        ],
        "unsupported_claim_case_count": unsupported_count,
        "unsupported_claim_rate": _rate(unsupported_count, total_examples),
        "empty_evidence_case_count": len(empty_cases),
        "empty_evidence_pass_rate": _rate(empty_pass_count, len(empty_cases)) if empty_cases else 1.0,
        "fallback_case_count": sum(1 for item in per_example if item["fallback_to_mock"]),
        "parse_error_case_count": sum(1 for item in per_example if item["parse_error"]),
        "api_called_case_count": sum(1 for item in per_example if item["api_called"]),
        "fake_client_or_api_path_case_count": sum(
            1 for item in per_example if item["api_called"] and not item["external_api_called"]
        ),
        "mixed_evidence_case_count": len(mixed_cases),
        "mixed_evidence_warning_coverage": _rate(mixed_warning_count, len(mixed_cases)) if mixed_cases else 1.0,
        "positive_query_ranking_risk_cases": sum(
            1 for item in per_example if item["mixed_evidence_check"]["positive_query_top1_mismatch"]
        ),
        "grounding_checks_missing_field_cases": [
            {
                "query": item["query"],
                "source_file": item["source_file"],
                "missing_fields": item["grounding_checks_completeness"]["missing_fields"],
            }
            for item in per_example
            if not item["grounding_checks_completeness"]["passed"]
        ],
        "risk_cases": [
            item
            for item in per_example
            if item["invalid_evidence_ids"]
            or item["unsupported_claims"]["has_high_risk_unsupported_claim"]
            or (
                item["mixed_evidence_check"]["is_mixed_evidence"]
                and not item["mixed_evidence_check"]["has_mixed_evidence_warning"]
            )
            or not item["empty_evidence_check"]["passed"]
        ],
        "per_example_results": per_example,
        "guard_limitations": [
            "This is a lightweight rule-based engineering guard, not a human-labeled gold benchmark.",
            "Unsupported-claim detection is pattern-based and can have false positives or false negatives.",
            "Mixed-evidence detection uses sentiment metadata and query heuristics, not full semantic judgment.",
            "No external API was called by this evaluator.",
        ],
        "boundaries": {
            "agent_completed": False,
            "streamlit_dashboard_completed": False,
            "phase7_completed": False,
            "external_api_called": False,
            "vectorstore_rebuilt": False,
            "embedding_model_changed": False,
        },
        "outputs": {
            "results_json": str(SUMMARY_QUALITY_EVALUATION_RESULTS_JSON_PATH),
            "report_zh": str(SUMMARY_QUALITY_EVALUATION_REPORT_ZH_PATH),
        },
    }
    return _json_ready(payload)


def write_summary_quality_results(
    payload: dict[str, Any],
    output_path: str | Path = SUMMARY_QUALITY_EVALUATION_RESULTS_JSON_PATH,
) -> None:
    Path(output_path).write_text(json.dumps(_json_ready(payload), ensure_ascii=False, indent=2), encoding="utf-8")


def _format_bool(value: Any) -> str:
    return "是" if bool(value) else "否"


def write_summary_quality_report_zh(
    payload: dict[str, Any],
    output_path: str | Path = SUMMARY_QUALITY_EVALUATION_REPORT_ZH_PATH,
) -> None:
    per_example = payload.get("per_example_results", [])
    risk_cases = payload.get("risk_cases", [])
    success_cases = [
        item
        for item in per_example
        if item.get("citation_valid")
        and item.get("schema_check", {}).get("passed")
        and not item.get("unsupported_claims", {}).get("has_high_risk_unsupported_claim")
    ][:3]

    lines = [
        "# Phase 6.6 RAG Summary 质量评估 / Hallucination Guard 报告",
        "",
        "## Phase 6.6 目标",
        "",
        "本阶段在 Phase 6 grounded summary layer 和 Phase 6.5 OpenAI-compatible API mode 之上，增加轻量、可复现、可测试的工程化 summary quality evaluation。它检查 summary 是否保持 evidence-grounded、是否引用非法 review_id、是否出现高风险无证据表达，以及 fake-client API path / fallback 字段是否透明。",
        "",
        "重要边界：本评估不是人工标注 gold benchmark，也不是完整 hallucination evaluation 研究。",
        "",
        "## 与 Phase 6 / 6.5 的关系",
        "",
        "- Phase 6 生成基于真实 retrieved reviews 的 grounded summary。",
        "- Phase 6.5 增加可选 OpenAI-compatible API mode，并用 fake client 测试 API code path。",
        "- Phase 6.6 只读取既有 summary examples 做工程 guard，不重新生成 examples，不真实调用外部 API。",
        "",
        "## 输入文件说明",
        "",
        f"- `{RAG_SUMMARY_EXAMPLES_JSON_PATH}`",
        f"- `{API_SUMMARY_EXAMPLES_JSON_PATH}`",
        "",
        "## 检查规则说明",
        "",
        "- Evidence citation validity：`evidence_used.review_id` 必须来自同一条 example 的 `retrieved_reviews.review_id`。",
        "- Schema consistency：检查 query、generation_mode、generated_summary、evidence_used、limitations、warnings、grounding_checks。",
        "- Unsupported claim guard：用英文/中文风险词扫描 generated_summary。",
        "- Empty evidence behavior：无 retrieved reviews 时不能生成强业务结论，且需要 limitations / warnings。",
        "- API / fake-client fallback：统计 api_called、external_api_called、fallback_to_mock、parse_error、invalid_evidence_ids。",
        "- Mixed evidence risk：识别正负 evidence 混合、positive query 召回 negative top-1 等排序风险。",
        "- Grounding checks completeness：检查 grounding_checks 的核心字段是否齐全；旧 example 缺字段时 evaluator 会容错并记录。",
        "",
        "## 指标定义",
        "",
        "- `citation_validity_rate`：citation 全部有效的 example 比例。",
        "- `schema_consistency_rate`：核心字段齐全的 example 比例。",
        "- `unsupported_claim_rate`：generated_summary 出现高风险无证据表达的 example 比例。",
        "- `empty_evidence_pass_rate`：空 evidence case 中通过边界检查的比例。",
        "- `mixed_evidence_warning_coverage`：mixed evidence case 中明确提示证据混合或排序风险的比例。",
        "",
        "## Overall Metrics",
        "",
        f"- total_examples: {payload.get('total_examples', 0)}",
        f"- citation_validity_rate: {payload.get('citation_validity_rate', 0):.4f}",
        f"- invalid_evidence_id_count: {payload.get('invalid_evidence_id_count', 0)}",
        f"- examples_with_invalid_evidence_id: {payload.get('examples_with_invalid_evidence_id', 0)}",
        f"- schema_consistency_rate: {payload.get('schema_consistency_rate', 0):.4f}",
        f"- unsupported_claim_case_count: {payload.get('unsupported_claim_case_count', 0)}",
        f"- unsupported_claim_rate: {payload.get('unsupported_claim_rate', 0):.4f}",
        f"- empty_evidence_case_count: {payload.get('empty_evidence_case_count', 0)}",
        f"- empty_evidence_pass_rate: {payload.get('empty_evidence_pass_rate', 0):.4f}",
        f"- fallback_case_count: {payload.get('fallback_case_count', 0)}",
        f"- parse_error_case_count: {payload.get('parse_error_case_count', 0)}",
        f"- api_called_case_count: {payload.get('api_called_case_count', 0)}",
        f"- mixed_evidence_case_count: {payload.get('mixed_evidence_case_count', 0)}",
        f"- mixed_evidence_warning_coverage: {payload.get('mixed_evidence_warning_coverage', 0):.4f}",
        f"- positive_query_ranking_risk_cases: {payload.get('positive_query_ranking_risk_cases', 0)}",
        "",
        "## Per-example 检查结果",
        "",
    ]

    for item in per_example:
        lines.extend(
            [
                f"### {item.get('query', '')}",
                "",
                f"- source_file: `{item.get('source_file', '')}`",
                f"- generation_mode: `{item.get('generation_mode', '')}`",
                f"- citation_valid: {_format_bool(item.get('citation_valid'))}",
                f"- invalid_evidence_ids: {item.get('invalid_evidence_ids', [])}",
                f"- schema_passed: {_format_bool(item.get('schema_check', {}).get('passed'))}",
                f"- unsupported_claim: {_format_bool(item.get('unsupported_claims', {}).get('has_high_risk_unsupported_claim'))}",
                f"- mixed_evidence: {_format_bool(item.get('mixed_evidence_check', {}).get('is_mixed_evidence'))}",
                f"- mixed_warning_present: {_format_bool(item.get('mixed_evidence_check', {}).get('has_mixed_evidence_warning'))}",
                f"- api_called: {_format_bool(item.get('api_called'))}",
                f"- external_api_called: {_format_bool(item.get('external_api_called'))}",
                "",
            ]
        )

    lines.extend(["## 成功案例", ""])
    if success_cases:
        for item in success_cases:
            lines.append(f"- `{item.get('query', '')}`：citation、schema 和 unsupported claim guard 均通过。")
    else:
        lines.append("- 当前没有完全通过核心 guard 的示例。")

    lines.extend(["", "## 风险案例", ""])
    if risk_cases:
        for item in risk_cases:
            reasons = []
            if item.get("invalid_evidence_ids"):
                reasons.append(f"invalid_evidence_ids={item.get('invalid_evidence_ids')}")
            if item.get("unsupported_claims", {}).get("has_high_risk_unsupported_claim"):
                reasons.append("high_risk_unsupported_claim")
            mixed = item.get("mixed_evidence_check", {})
            if mixed.get("is_mixed_evidence") and not mixed.get("has_mixed_evidence_warning"):
                reasons.append("mixed evidence without explicit warning")
            if not item.get("empty_evidence_check", {}).get("passed"):
                reasons.append("empty evidence behavior failed")
            lines.append(f"- `{item.get('query', '')}`：{'; '.join(reasons)}")
    else:
        lines.append("- 当前固定 examples 中未发现上述工程 guard 风险。")

    lines.extend(
        [
            "",
            "## Unsupported Claim 规则的局限",
            "",
            "本阶段只做规则检查，可能误报或漏报。它能发现 `all users`、`most users`、`占比`、`百分比` 等高风险表达，但不能完成语义级 hallucination detection。limitations / warnings 中的边界提醒，例如“不能代表所有用户”，会被归为 cautionary_or_limitation_mention，而不是 hallucination。",
            "",
            "## Mixed Evidence 风险说明",
            "",
            "mixed evidence 本身不是失败。真正需要关注的是 summary 是否提示 evidence mixed / ranking risk / 证据混合 / 排序不佳。如果 positive query 的 top-1 是 negative evidence，后续 summary 应保留多条证据并提示排序风险。",
            "",
            "## API / Fake-client Fallback 检查",
            "",
            "`api_called=true` 且 `external_api_called=false` 表示 API code path 或 fake client 被调用，不代表真实外部 API 请求。本阶段没有真实调用外部 API，也没有验证真实外部 LLM 服务质量。",
            "",
            "## 明确边界",
            "",
            "- 当前不是人工标注 gold benchmark。",
            "- 当前不是完整 hallucination evaluation。",
            "- 当前不是 Agent。",
            "- 当前不是 Streamlit Dashboard。",
            "- 当前没有进入 Phase 7。",
            "",
            "## 后续 Phase 6.7 / Phase 7 建议",
            "",
            "- Phase 6.7 可加入更完整的 hallucination guard，例如人工抽样、claim-to-evidence 对齐、LLM-as-judge 的离线对照，但必须清楚标注评估口径。",
            "- Phase 7 如果进入 Dashboard，应展示 retrieved evidence、summary、limitations 和 guard 结果，避免把 summary 单独包装成无证据业务结论。",
            "",
        ]
    )
    Path(output_path).write_text("\n".join(lines), encoding="utf-8")


def merge_summary_quality_metrics(
    existing_payload: dict[str, Any],
    summary_quality_payload: dict[str, Any],
) -> dict[str, Any]:
    merged = deepcopy(existing_payload)
    merged["phase6_6_generated_at"] = datetime.now().isoformat(timespec="seconds")
    compact_payload = {
        key: value
        for key, value in summary_quality_payload.items()
        if key not in {"per_example_results"}
    }
    merged["summary_quality_evaluation"] = compact_payload
    merged.setdefault("outputs", {})
    merged["outputs"]["summary_quality_evaluation"] = compact_payload.get("outputs", {})
    return _json_ready(merged)


def load_existing_metrics(path: str | Path = MODEL_METRICS_PATH) -> dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def save_summary_quality_metrics(
    summary_quality_payload: dict[str, Any],
    path: str | Path = MODEL_METRICS_PATH,
) -> dict[str, Any]:
    existing = load_existing_metrics(path)
    merged = merge_summary_quality_metrics(existing, summary_quality_payload)
    Path(path).write_text(json.dumps(_json_ready(merged), ensure_ascii=False, indent=2), encoding="utf-8")
    return merged


def main() -> None:
    examples = load_summary_examples()
    payload = evaluate_summary_examples(examples)
    write_summary_quality_results(payload, SUMMARY_QUALITY_EVALUATION_RESULTS_JSON_PATH)
    write_summary_quality_report_zh(payload, SUMMARY_QUALITY_EVALUATION_REPORT_ZH_PATH)
    save_summary_quality_metrics(payload, MODEL_METRICS_PATH)
    print(
        json.dumps(
            {
                "phase": payload["phase"],
                "evaluation_type": payload["evaluation_type"],
                "total_examples": payload["total_examples"],
                "citation_validity_rate": payload["citation_validity_rate"],
                "schema_consistency_rate": payload["schema_consistency_rate"],
                "unsupported_claim_rate": payload["unsupported_claim_rate"],
                "external_api_called": payload["external_api_called"],
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
