from __future__ import annotations

import json
import re
from copy import deepcopy
from datetime import datetime
from pathlib import Path
from typing import Any, Callable

try:
    from .build_vectorstore import ALL_REVIEWS_COLLECTION
    from .config import (
        MODEL_METRICS_PATH,
        REAL_API_SUMMARY_EXAMPLES_JSON_PATH,
        REAL_API_SUMMARY_VALIDATION_REPORT_ZH_PATH,
        ROOT_DIR,
    )
    from .evaluate_summary_quality import evaluate_example, evaluate_summary_examples
    from .llm_summarizer import (
        build_grounded_prompt_messages,
        call_openai_compatible_api,
        load_existing_metrics,
        load_llm_api_config,
        parse_api_summary_response,
        summarize_reviews,
    )
    from .rag_engine import query_reviews
except ImportError:
    from build_vectorstore import ALL_REVIEWS_COLLECTION
    from config import (
        MODEL_METRICS_PATH,
        REAL_API_SUMMARY_EXAMPLES_JSON_PATH,
        REAL_API_SUMMARY_VALIDATION_REPORT_ZH_PATH,
        ROOT_DIR,
    )
    from evaluate_summary_quality import evaluate_example, evaluate_summary_examples
    from llm_summarizer import (
        build_grounded_prompt_messages,
        call_openai_compatible_api,
        load_existing_metrics,
        load_llm_api_config,
        parse_api_summary_response,
        summarize_reviews,
    )
    from rag_engine import query_reviews


REAL_API_EXAMPLE_QUERIES = [
    {"query": "driver cancelled my ride", "collection_name": ALL_REVIEWS_COLLECTION, "top_k": 5},
    {"query": "refund payment issue extra charge", "collection_name": ALL_REVIEWS_COLLECTION, "top_k": 5},
    {"query": "good smooth ride experience", "collection_name": ALL_REVIEWS_COLLECTION, "top_k": 5},
]
SECRET_PLACEHOLDER = "[REDACTED]"
ModelListFn = Callable[[dict[str, Any]], list[str]]
MinimalChatCheckFn = Callable[[dict[str, Any]], dict[str, Any]]
RetrievalFn = Callable[..., list[dict[str, Any]]]
SummarizerFn = Callable[..., dict[str, Any]]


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


def provider_label(config: dict[str, Any]) -> str:
    base_url = _clean_text(config.get("base_url")).lower()
    if "deepseek" in base_url:
        return "deepseek"
    return _clean_text(config.get("provider")) or "openai_compatible"


def redact_sensitive_text(text: Any, secrets: list[str] | None = None) -> str:
    value = str(text or "")
    for secret in secrets or []:
        secret_text = str(secret or "")
        if secret_text:
            value = value.replace(secret_text, SECRET_PLACEHOLDER)
    value = re.sub(r"(?i)(api[_-]?key|authorization|bearer)\s*[:=]\s*[^,\s\]\)}]+", r"\1=" + SECRET_PLACEHOLDER, value)
    return value


def redacts_secrets(payload: Any, secrets: list[str] | None = None) -> bool:
    encoded = json.dumps(_json_ready(payload), ensure_ascii=False)
    return all(str(secret or "") not in encoded for secret in secrets or [] if str(secret or ""))


def public_api_config(config: dict[str, Any], env_file_exists: bool) -> dict[str, Any]:
    return {
        "provider": provider_label(config),
        "base_url": _clean_text(config.get("base_url")),
        "model": _clean_text(config.get("model")),
        "temperature": config.get("temperature"),
        "timeout_seconds": config.get("timeout_seconds"),
        "max_retries": config.get("max_retries"),
        "api_key_present": bool(config.get("api_key")),
        "env_file_present": bool(env_file_exists),
    }


def list_openai_compatible_models(config: dict[str, Any]) -> list[str]:
    from openai import OpenAI

    client_kwargs: dict[str, Any] = {
        "api_key": config.get("api_key"),
        "timeout": config.get("timeout_seconds", 30),
        "max_retries": config.get("max_retries", 2),
    }
    if config.get("base_url"):
        client_kwargs["base_url"] = config["base_url"]
    client = OpenAI(**client_kwargs)
    response = client.models.list()
    model_items = getattr(response, "data", response)
    model_ids: list[str] = []
    for item in model_items:
        model_id = getattr(item, "id", None)
        if model_id is None and isinstance(item, dict):
            model_id = item.get("id")
        if model_id:
            model_ids.append(str(model_id))
    return model_ids


def minimal_chat_connectivity_check(config: dict[str, Any]) -> dict[str, Any]:
    messages = [
        {"role": "system", "content": "Return strict JSON only."},
        {"role": "user", "content": 'Return exactly {"ok": true} as JSON.'},
    ]
    raw_response = call_openai_compatible_api(messages, config)
    parsed = parse_api_summary_response(raw_response)
    return {"success": bool(parsed), "parse_success": isinstance(parsed, dict)}


def run_connectivity_preflight(
    config: dict[str, Any],
    *,
    env_file_exists: bool,
    model_list_fn: ModelListFn | None = None,
    minimal_chat_check_fn: MinimalChatCheckFn | None = None,
) -> dict[str, Any]:
    secrets = [config.get("api_key", "")]
    model = _clean_text(config.get("model"))
    preflight = {
        **public_api_config(config, env_file_exists),
        "can_run_examples": False,
        "models_check": {
            "attempted": False,
            "success": False,
            "model_available": False,
            "available_model_ids": [],
            "error": "",
        },
        "minimal_chat_check": {
            "attempted": False,
            "success": False,
            "parse_success": False,
            "error": "",
        },
        "warnings": [],
        "errors": [],
    }

    if not env_file_exists:
        preflight["errors"].append(".env was not found in the project root; real API validation was not run.")
    if not config.get("api_key"):
        preflight["errors"].append("API key is missing; only api_key_present=false is recorded.")
    if not config.get("base_url"):
        preflight["errors"].append("LLM_BASE_URL is missing.")
    if not model:
        preflight["errors"].append("LLM_MODEL is missing.")
    if preflight["errors"]:
        return _json_ready(preflight)

    active_model_list_fn = model_list_fn or list_openai_compatible_models
    preflight["models_check"]["attempted"] = True
    try:
        model_ids = active_model_list_fn(config)
        preflight["models_check"]["success"] = True
        preflight["models_check"]["available_model_ids"] = model_ids
        preflight["models_check"]["model_available"] = model in set(model_ids)
        if not preflight["models_check"]["model_available"]:
            preflight["errors"].append(
                f"Configured model `{model}` was not returned by /models. Please adjust LLM_MODEL in .env; no automatic model change was made."
            )
            return _json_ready(preflight)
        preflight["can_run_examples"] = True
        return _json_ready(preflight)
    except Exception as exc:
        preflight["models_check"]["error"] = redact_sensitive_text(exc, secrets)
        preflight["warnings"].append("/models check failed; trying one minimal chat completion connectivity check.")

    active_minimal_chat_check_fn = minimal_chat_check_fn or minimal_chat_connectivity_check
    preflight["minimal_chat_check"]["attempted"] = True
    try:
        minimal_result = active_minimal_chat_check_fn(config)
        preflight["minimal_chat_check"].update(
            {
                "success": bool(minimal_result.get("success")),
                "parse_success": bool(minimal_result.get("parse_success", minimal_result.get("success"))),
            }
        )
        if preflight["minimal_chat_check"]["success"]:
            preflight["can_run_examples"] = True
        else:
            preflight["errors"].append("Minimal chat completion connectivity check failed.")
    except Exception as exc:
        preflight["minimal_chat_check"]["error"] = redact_sensitive_text(exc, secrets)
        preflight["errors"].append("Minimal chat completion connectivity check failed.")
    return _json_ready(preflight)


def _summary_field(summary: dict[str, Any], key: str, default: Any = None) -> Any:
    return summary.get(key, default)


def build_real_api_summary_example(
    query_item: dict[str, Any],
    config: dict[str, Any],
    *,
    retrieval_fn: RetrievalFn = query_reviews,
    summarizer_fn: SummarizerFn = summarize_reviews,
) -> dict[str, Any]:
    query = query_item["query"]
    collection_name = query_item.get("collection_name", ALL_REVIEWS_COLLECTION)
    top_k = int(query_item.get("top_k", 5))
    retrieved_reviews = retrieval_fn(query, collection_name=collection_name, top_k=top_k)
    summary = summarizer_fn(query, retrieved_reviews, mode="api", api_source=provider_label(config))
    grounding_checks = _summary_field(summary, "grounding_checks", {}) or {}
    external_api_called = bool(
        _summary_field(summary, "external_api_called", False)
        or grounding_checks.get("api_called", False)
    )
    public_config = public_api_config(config, env_file_exists=True)
    example = {
        "query": query,
        "collection_name": collection_name,
        "top_k": top_k,
        **public_config,
        "external_api_called": external_api_called,
        "generation_mode": _summary_field(summary, "generation_mode", "api"),
        "retrieved_reviews": retrieved_reviews,
        "generated_summary": _summary_field(summary, "generated_summary", ""),
        "evidence_used": _summary_field(summary, "evidence_used", []),
        "limitations": _summary_field(summary, "limitations", []),
        "warnings": _summary_field(summary, "warnings", []),
        "grounding_checks": grounding_checks,
    }
    example["quality_guard_result"] = evaluate_example(example)
    return _json_ready(example)


def build_real_api_payload(
    *,
    examples: list[dict[str, Any]],
    preflight: dict[str, Any],
    config: dict[str, Any],
) -> dict[str, Any]:
    quality_payload = evaluate_summary_examples(examples)
    public_config = public_api_config(config, env_file_exists=bool(preflight.get("env_file_present")))
    payload = {
        "phase": "Phase 6.7",
        "stage_name": "Real External LLM API Small-sample Validation",
        "revision": "Phase 6.7.1",
        "prompt_guard_revision": {
            "mixed_evidence_warning_required": True,
            "ranking_risk_warning_required": True,
            "scope": "API prompt only; mock mode logic unchanged.",
        },
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "provider": public_config["provider"],
        "base_url": public_config["base_url"],
        "model": public_config["model"],
        "temperature": public_config["temperature"],
        "timeout_seconds": public_config["timeout_seconds"],
        "max_retries": public_config["max_retries"],
        "api_key_present": public_config["api_key_present"],
        "external_api_called": any(example.get("external_api_called", False) for example in examples),
        "num_queries": len(examples),
        "requested_queries": [item["query"] for item in REAL_API_EXAMPLE_QUERIES],
        "is_full_benchmark": False,
        "is_open_domain_rag_benchmark": False,
        "is_agent": False,
        "is_streamlit_dashboard": False,
        "preflight": preflight,
        "examples": examples,
        "quality_guard_summary": {
            key: quality_payload.get(key)
            for key in [
                "total_examples",
                "citation_validity_rate",
                "invalid_evidence_id_count",
                "schema_consistency_rate",
                "unsupported_claim_case_count",
                "unsupported_claim_rate",
                "fallback_case_count",
                "parse_error_case_count",
                "mixed_evidence_case_count",
                "mixed_evidence_warning_coverage",
                "positive_query_ranking_risk_cases",
            ]
        },
        "boundaries": {
            "agent_completed": False,
            "streamlit_dashboard_completed": False,
            "phase7_completed": False,
            "vectorstore_rebuilt": False,
            "embedding_model_changed": False,
            "raw_data_modified": False,
        },
        "outputs": {
            "real_api_examples_json": str(REAL_API_SUMMARY_EXAMPLES_JSON_PATH),
            "real_api_validation_report_zh": str(REAL_API_SUMMARY_VALIDATION_REPORT_ZH_PATH),
        },
        "notes": [
            "This is a 3-query real external API smoke validation, not a full benchmark.",
            "Phase 6.7.1 tightened the API prompt so mixed evidence and ranking risk should be explicit in warnings or limitations.",
            "API keys, key prefixes, key lengths, request headers, and local secret file contents are not saved.",
        ],
    }
    return _json_ready(payload)


def write_real_api_summary_examples(
    payload: dict[str, Any],
    output_path: str | Path = REAL_API_SUMMARY_EXAMPLES_JSON_PATH,
) -> None:
    Path(output_path).write_text(json.dumps(_json_ready(payload), ensure_ascii=False, indent=2), encoding="utf-8")


def _short_text(text: Any, limit: int = 180) -> str:
    value = _clean_text(text)
    return value if len(value) <= limit else value[: limit - 3] + "..."


def write_real_api_summary_validation_report_zh(
    payload: dict[str, Any],
    output_path: str | Path = REAL_API_SUMMARY_VALIDATION_REPORT_ZH_PATH,
) -> None:
    preflight = payload.get("preflight", {})
    quality = payload.get("quality_guard_summary", {})
    lines = [
        "# Phase 6.7 真实外部 LLM API 小样例验证报告",
        "",
        "## Phase 6.7 目标",
        "",
        "本阶段在 Phase 6.5 OpenAI-compatible API mode 和 Phase 6.6 summary quality guard 的基础上，使用本地 `.env` 中配置的 DeepSeek API 做 3 条固定 query 的真实外部 API 小样例验证。",
        "",
        "Phase 6.7.1 收尾修正只优化 API prompt：当 retrieved evidence 同时包含 positive / negative sentiment，或 top-1 sentiment 与 query intent 不一致时，要求模型在 `warnings` 或 `limitations` 中明确提示 mixed evidence / 正负混合证据 / ranking risk / top-1 不代表整个 top-k / 需要谨慎解释。",
        "",
        "## DeepSeek OpenAI-compatible 配置说明",
        "",
        f"- provider: `{payload.get('provider', '')}`",
        f"- base_url: `{payload.get('base_url', '')}`",
        f"- model: `{payload.get('model', '')}`",
        f"- temperature: {payload.get('temperature', '')}",
        f"- timeout_seconds: {payload.get('timeout_seconds', '')}",
        f"- max_retries: {payload.get('max_retries', '')}",
        f"- api_key_present: {payload.get('api_key_present', False)}",
        "",
        "说明：报告不包含 API Key、key 前缀、key 长度、请求 headers 或 `.env` 内容。",
        "",
        "## API Connectivity Check",
        "",
        f"- env_file_present: {preflight.get('env_file_present', False)}",
        f"- models_check_attempted: {preflight.get('models_check', {}).get('attempted', False)}",
        f"- models_check_success: {preflight.get('models_check', {}).get('success', False)}",
        f"- configured_model_available: {preflight.get('models_check', {}).get('model_available', False)}",
        f"- minimal_chat_check_attempted: {preflight.get('minimal_chat_check', {}).get('attempted', False)}",
        f"- minimal_chat_check_success: {preflight.get('minimal_chat_check', {}).get('success', False)}",
        f"- can_run_examples: {preflight.get('can_run_examples', False)}",
        "",
        "## 测试 Query 列表",
        "",
    ]
    for query in payload.get("requested_queries", []):
        lines.append(f"- `{query}`")

    lines.extend(["", "## Overall Quality Guard 结果", ""])
    for key, value in quality.items():
        lines.append(f"- {key}: {value}")

    lines.extend(["", "## 每条 Query 的真实 API Summary", ""])
    for index, example in enumerate(payload.get("examples", []), start=1):
        grounding = example.get("grounding_checks", {})
        quality_guard = example.get("quality_guard_result", {})
        lines.extend(
            [
                f"### {index}. {example.get('query', '')}",
                "",
                f"- collection_name: `{example.get('collection_name', '')}`",
                f"- top_k: {example.get('top_k', '')}",
                f"- generation_mode: `{example.get('generation_mode', '')}`",
                f"- external_api_called: {example.get('external_api_called', False)}",
                f"- parse_error: {grounding.get('parse_error', False)}",
                f"- fallback_to_mock: {grounding.get('fallback_to_mock', False)}",
                f"- invalid_evidence_ids: {grounding.get('invalid_evidence_ids', [])}",
                "",
                "#### Retrieved Evidence 概览",
                "",
            ]
        )
        for review in example.get("retrieved_reviews", [])[:5]:
            lines.append(
                f"- review_id={review.get('review_id', '')}, rating={review.get('rating', '')}, "
                f"sentiment={review.get('sentiment_label', '')}: {_short_text(review.get('review_description'))}"
            )
        lines.extend(
            [
                "",
                "#### 真实 API Summary",
                "",
                example.get("generated_summary", "") or "无 generated_summary。",
                "",
                "#### Grounding / Quality Guard",
                "",
                f"- citation_valid: {quality_guard.get('citation_valid', False)}",
                f"- unsupported_claim: {quality_guard.get('unsupported_claims', {}).get('has_high_risk_unsupported_claim', False)}",
                f"- mixed_evidence: {quality_guard.get('mixed_evidence_check', {}).get('is_mixed_evidence', False)}",
                f"- mixed_warning_present: {quality_guard.get('mixed_evidence_check', {}).get('has_mixed_evidence_warning', False)}",
                "",
                "#### Limitations / Warnings",
                "",
            ]
        )
        for item in example.get("limitations", []):
            lines.append(f"- limitation: {item}")
        for item in example.get("warnings", []):
            lines.append(f"- warning: {item}")
        lines.append("")

    lines.extend(["## 失败或 Warning", ""])
    warnings = list(preflight.get("warnings", []))
    errors = list(preflight.get("errors", []))
    if warnings or errors:
        for item in warnings:
            lines.append(f"- warning: {item}")
        for item in errors:
            lines.append(f"- error: {item}")
    else:
        lines.append("- 本次 preflight 未记录 connectivity warning/error。")

    lines.extend(
        [
            "",
            "## 当前局限",
            "",
            "- 本阶段只是 3 条小样例真实 API 验证。",
            "- 本阶段不是全面人工评测。",
            "- 本阶段不是完整 hallucination benchmark。",
            "- 本阶段不是 Agent。",
            "- 本阶段不是 Streamlit Dashboard。",
            "- 本阶段不是开放域 RAG benchmark。",
            "- 真实 API 输出质量仍受检索结果、评论文本质量、模型当前服务状态和 JSON 输出稳定性影响。",
            "",
        ]
    )
    Path(output_path).write_text("\n".join(lines), encoding="utf-8")


def merge_real_api_summary_metrics(
    existing_payload: dict[str, Any],
    real_api_payload: dict[str, Any],
) -> dict[str, Any]:
    merged = deepcopy(existing_payload)
    compact = {
        key: value
        for key, value in real_api_payload.items()
        if key not in {"examples"}
    }
    merged["phase6_7_generated_at"] = datetime.now().isoformat(timespec="seconds")
    merged["real_api_summary_validation"] = compact
    merged.setdefault("outputs", {})
    merged["outputs"]["real_api_summary_validation"] = compact.get("outputs", {})
    return _json_ready(merged)


def save_real_api_summary_metrics(
    real_api_payload: dict[str, Any],
    path: str | Path = MODEL_METRICS_PATH,
) -> dict[str, Any]:
    existing = load_existing_metrics(path)
    merged = merge_real_api_summary_metrics(existing, real_api_payload)
    Path(path).write_text(json.dumps(_json_ready(merged), ensure_ascii=False, indent=2), encoding="utf-8")
    return merged


def run_real_api_summary_examples(
    *,
    query_items: list[dict[str, Any]] | None = None,
    env_path: str | Path | None = None,
    model_list_fn: ModelListFn | None = None,
    minimal_chat_check_fn: MinimalChatCheckFn | None = None,
    retrieval_fn: RetrievalFn = query_reviews,
    summarizer_fn: SummarizerFn = summarize_reviews,
) -> dict[str, Any]:
    config = load_llm_api_config()
    active_env_path = Path(env_path) if env_path is not None else ROOT_DIR / ".env"
    preflight = run_connectivity_preflight(
        config,
        env_file_exists=active_env_path.exists(),
        model_list_fn=model_list_fn,
        minimal_chat_check_fn=minimal_chat_check_fn,
    )
    examples: list[dict[str, Any]] = []
    if preflight.get("can_run_examples"):
        for item in query_items or REAL_API_EXAMPLE_QUERIES:
            examples.append(
                build_real_api_summary_example(
                    item,
                    config,
                    retrieval_fn=retrieval_fn,
                    summarizer_fn=summarizer_fn,
                )
            )
    payload = build_real_api_payload(examples=examples, preflight=preflight, config=config)
    write_real_api_summary_examples(payload, REAL_API_SUMMARY_EXAMPLES_JSON_PATH)
    write_real_api_summary_validation_report_zh(payload, REAL_API_SUMMARY_VALIDATION_REPORT_ZH_PATH)
    save_real_api_summary_metrics(payload, MODEL_METRICS_PATH)
    return payload


def main() -> None:
    payload = run_real_api_summary_examples()
    print(
        json.dumps(
            {
                "phase": payload["phase"],
                "provider": payload["provider"],
                "model": payload["model"],
                "api_key_present": payload["api_key_present"],
                "external_api_called": payload["external_api_called"],
                "num_queries": payload["num_queries"],
                "can_run_examples": payload["preflight"].get("can_run_examples", False),
                "outputs": payload["outputs"],
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
