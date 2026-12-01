from __future__ import annotations

import json
import os
from copy import deepcopy
from datetime import datetime
from pathlib import Path
from typing import Any, Callable

try:
    from .config import (
        DEFAULT_LLM_PROVIDER,
        DEFAULT_LLM_PROVIDER_ENV,
        DEFAULT_LLM_MAX_RETRIES,
        DEFAULT_LLM_TEMPERATURE,
        DEFAULT_LLM_TIMEOUT_SECONDS,
        LLM_API_KEY_ENV,
        LLM_BASE_URL_ENV,
        LLM_MAX_RETRIES_ENV,
        LLM_MODEL_ENV,
        LLM_PROVIDER_ENV,
        LLM_SUMMARY_REPORT_ZH_PATH,
        LLM_TEMPERATURE_ENV,
        LLM_TIMEOUT_SECONDS_ENV,
        MODEL_METRICS_PATH,
        OPENAI_API_KEY_ENV,
        OPENAI_BASE_URL_ENV,
    )
except ImportError:
    from config import (
        DEFAULT_LLM_PROVIDER,
        DEFAULT_LLM_PROVIDER_ENV,
        DEFAULT_LLM_MAX_RETRIES,
        DEFAULT_LLM_TEMPERATURE,
        DEFAULT_LLM_TIMEOUT_SECONDS,
        LLM_API_KEY_ENV,
        LLM_BASE_URL_ENV,
        LLM_MAX_RETRIES_ENV,
        LLM_MODEL_ENV,
        LLM_PROVIDER_ENV,
        LLM_SUMMARY_REPORT_ZH_PATH,
        LLM_TEMPERATURE_ENV,
        LLM_TIMEOUT_SECONDS_ENV,
        MODEL_METRICS_PATH,
        OPENAI_API_KEY_ENV,
        OPENAI_BASE_URL_ENV,
    )


SUMMARY_EVIDENCE_FIELDS = [
    "review_id",
    "review_description",
    "rating",
    "sentiment_label",
    "review_date",
    "topic_id",
    "topic_name",
    "similarity",
    "distance",
]
DEFAULT_MAX_EVIDENCE = 5
SUPPORTED_MODES = {"mock", "api", "auto"}
UNKNOWN_TOPIC_LABELS = {"", "unknown", "unknown topic", "none", "null", "nan"}
APISummaryClient = Callable[[list[dict[str, str]], dict[str, Any]], str | dict[str, Any]]
UNSUPPORTED_CLAIM_PATTERNS = [
    "all users",
    "most users",
    "every user",
    "全部用户",
    "所有用户",
    "大多数用户",
    "总体占比",
    "整体占比",
    "证明导致",
    "直接导致",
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


def prepare_evidence(retrieved_reviews: list[dict[str, Any]] | None, max_evidence: int = DEFAULT_MAX_EVIDENCE) -> list[dict[str, Any]]:
    evidence: list[dict[str, Any]] = []
    seen_review_ids: set[str] = set()
    for review in retrieved_reviews or []:
        if not isinstance(review, dict):
            continue
        review_id = _clean_text(review.get("review_id"))
        description = _clean_text(review.get("review_description"))
        if not review_id or not description or review_id in seen_review_ids:
            continue
        evidence_item = {field: _json_ready(review.get(field, "")) for field in SUMMARY_EVIDENCE_FIELDS}
        evidence_item["review_id"] = review_id
        evidence_item["review_description"] = description
        evidence.append(evidence_item)
        seen_review_ids.add(review_id)
        if len(evidence) >= max_evidence:
            break
    return evidence


def build_grounded_prompt_messages(
    query: str,
    retrieved_reviews: list[dict[str, Any]] | None,
    max_evidence: int = DEFAULT_MAX_EVIDENCE,
) -> list[dict[str, str]]:
    evidence = prepare_evidence(retrieved_reviews, max_evidence=max_evidence)
    evidence_json = json.dumps(evidence, ensure_ascii=False, indent=2)
    return [
        {
            "role": "system",
            "content": (
                "You are a grounded user-review analyst. "
                "Only use provided evidence. 不要编造评论、比例、数量、因果判断或业务结论。 "
                "不要编造评论。不要编造全局比例。不要编造业务数量。不要编造因果关系。 "
                "If evidence is insufficient, say so in limitations. "
                "evidence_used.review_id must be selected only from provided reviews. "
                "If provided evidence contains mixed evidence or both positive and negative sentiment, "
                "or if the top-1 sentiment may not match the query intent, explicitly add a warning or "
                "limitation about mixed evidence, 正负混合证据, ranking risk, and that top-1 may not "
                "represent the whole top-k. "
                "Mention when sentiment labels may conflict with review text and tell the reader to "
                "interpret the summary cautiously. "
                "Return strict JSON only."
            ),
        },
        {
            "role": "user",
            "content": (
                f"Business question: {query}\n\n"
                "Retrieved review evidence follows. Use review_id, rating, sentiment_label, topic_name, "
                "and review_description when summarizing.\n"
                f"{evidence_json}\n\n"
                "Return strict JSON with keys: generated_summary, evidence_used, limitations, warnings. "
                "Each evidence_used item must include review_id from the provided evidence only."
            ),
        },
    ]


def _float_env(name: str, default: float) -> float:
    try:
        return float(os.getenv(name, ""))
    except ValueError:
        return default


def _int_env(name: str, default: int) -> int:
    try:
        return int(os.getenv(name, ""))
    except ValueError:
        return default


def load_llm_api_config() -> dict[str, Any]:
    if os.environ:
        try:
            from dotenv import load_dotenv

            load_dotenv()
        except ImportError:
            pass

    api_key = os.getenv(LLM_API_KEY_ENV) or os.getenv(OPENAI_API_KEY_ENV) or ""
    base_url = os.getenv(LLM_BASE_URL_ENV) or os.getenv(OPENAI_BASE_URL_ENV) or ""
    model = os.getenv(LLM_MODEL_ENV) or ""
    provider = os.getenv(LLM_PROVIDER_ENV) or os.getenv(DEFAULT_LLM_PROVIDER_ENV) or DEFAULT_LLM_PROVIDER
    return {
        "api_key": api_key,
        "base_url": base_url,
        "model": model,
        "provider": provider,
        "temperature": _float_env(LLM_TEMPERATURE_ENV, DEFAULT_LLM_TEMPERATURE),
        "timeout_seconds": _float_env(LLM_TIMEOUT_SECONDS_ENV, DEFAULT_LLM_TIMEOUT_SECONDS),
        "max_retries": _int_env(LLM_MAX_RETRIES_ENV, DEFAULT_LLM_MAX_RETRIES),
    }


def parse_api_summary_response(raw_response: str | dict[str, Any]) -> dict[str, Any]:
    if isinstance(raw_response, dict):
        return raw_response
    text = str(raw_response or "").strip()
    if text.startswith("```"):
        lines = text.splitlines()
        if lines and lines[0].strip().startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip().startswith("```"):
            lines = lines[:-1]
        text = "\n".join(lines).strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        start = text.find("{")
        end = text.rfind("}")
        if start >= 0 and end > start:
            return json.loads(text[start : end + 1])
        raise


def call_openai_compatible_api(messages: list[dict[str, str]], config: dict[str, Any]) -> str:
    try:
        from openai import OpenAI
    except ImportError as exc:
        raise RuntimeError("Missing locked dependency openai==1.45.0 from requirements.txt.") from exc

    client_kwargs = {
        "api_key": config["api_key"],
        "timeout": config.get("timeout_seconds", DEFAULT_LLM_TIMEOUT_SECONDS),
        "max_retries": config.get("max_retries", DEFAULT_LLM_MAX_RETRIES),
    }
    if config.get("base_url"):
        client_kwargs["base_url"] = config["base_url"]
    client = OpenAI(**client_kwargs)
    response = client.chat.completions.create(
        model=config.get("model") or "gpt-4o-mini",
        messages=messages,
        temperature=config.get("temperature", DEFAULT_LLM_TEMPERATURE),
        response_format={"type": "json_object"},
    )
    return response.choices[0].message.content or ""


def _sentiment_counts(evidence: list[dict[str, Any]]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for item in evidence:
        label = (_clean_text(item.get("sentiment_label")) or "unknown").lower()
        counts[label] = counts.get(label, 0) + 1
    return counts


def _topic_counts(evidence: list[dict[str, Any]]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for item in evidence:
        topic = _clean_text(item.get("topic_name"))
        if topic.lower() in UNKNOWN_TOPIC_LABELS:
            continue
        counts[topic] = counts.get(topic, 0) + 1
    return counts


def _top_count_label(counts: dict[str, int]) -> str:
    if not counts:
        return "unknown"
    return sorted(counts.items(), key=lambda item: (-item[1], item[0]))[0][0]


def _short_review_text(text: Any, limit: int = 140) -> str:
    value = _clean_text(text)
    return value if len(value) <= limit else value[: limit - 3] + "..."


def _select_representative_evidence(
    evidence: list[dict[str, Any]],
    target_sentiment: str | None = None,
) -> dict[str, Any]:
    if not evidence:
        return {}
    if target_sentiment:
        normalized_target = target_sentiment.lower()
        for item in evidence:
            if _clean_text(item.get("sentiment_label")).lower() == normalized_target:
                return item
    return evidence[0]


def _determine_summary_tone(sentiment_counts: dict[str, int]) -> tuple[str, str | None]:
    positive_count = sentiment_counts.get("positive", 0)
    negative_count = sentiment_counts.get("negative", 0)
    neutral_count = sentiment_counts.get("neutral", 0)
    total = sum(sentiment_counts.values())
    unknown_count = total - positive_count - negative_count - neutral_count

    if unknown_count > 0 and unknown_count >= positive_count + negative_count:
        return "unclear", None
    if neutral_count > max(positive_count, negative_count) and positive_count != negative_count:
        return "unclear", None
    if positive_count > negative_count:
        return "positive", "positive"
    if negative_count > positive_count:
        return "negative", "negative"
    if positive_count == negative_count and positive_count > 0:
        return "mixed", None
    return "unclear", None


def _format_topic_clause(topic_label: str, tone: str) -> str:
    if topic_label == "unknown":
        return "本次 evidence 没有稳定 topic metadata"
    if tone == "positive":
        return f"主要围绕 {topic_label}"
    if tone == "negative":
        return f"最常见的证据主题是 {topic_label}"
    if tone == "mixed":
        return f"涉及的主要 topic 是 {topic_label}"
    return f"可用 topic metadata 主要指向 {topic_label}"


def _build_mock_summary(query: str, evidence: list[dict[str, Any]], retrieved_count: int) -> str:
    if not evidence:
        return ""

    sentiment_counts = _sentiment_counts(evidence)
    topic_counts = _topic_counts(evidence)
    top_topic = _top_count_label(topic_counts)
    negative_count = sentiment_counts.get("negative", 0)
    positive_count = sentiment_counts.get("positive", 0)
    tone, target_sentiment = _determine_summary_tone(sentiment_counts)
    representative = _select_representative_evidence(evidence, target_sentiment)
    topic_clause = _format_topic_clause(top_topic, tone)
    representative_line = (
        f"review_id={representative.get('review_id')}, rating={representative.get('rating')}, "
        f"sentiment={representative.get('sentiment_label')}, topic={representative.get('topic_name')}: "
        f"{_short_review_text(representative.get('review_description'))}"
    )

    lines = [
        f"基于本次检索到的 top-{retrieved_count} 评论，其中 {len(evidence)} 条被用于 mock summary。",
        f"用户问题：{query}",
    ]
    if tone == "positive":
        lines.append(f"体验亮点：在本次 evidence 中有 {positive_count} 条 positive 评论，{topic_clause}。")
    elif tone == "negative":
        lines.append(
            f"主要抱怨点：在本次 evidence 中有 {negative_count} 条 negative 评论，{topic_clause}。"
        )
    elif tone == "mixed":
        lines.append(
            f"证据呈现正负混合：本次 evidence 中 positive 与 negative 各 {positive_count} 条，存在排序不佳风险；{topic_clause}。"
        )
    else:
        lines.append(f"本次 evidence 信号不够集中：sentiment 分布为 {sentiment_counts}；{topic_clause}。")
    lines.extend(
        [
            f"代表性证据：{representative_line}",
            "谨慎建议：后续分析应保留多条检索证据，并结合 sentiment、rating、topic 与 similarity 共同判断。",
            "注意：以上只概括本次检索返回的评论，不代表全量用户的比例或因果结论。",
        ]
    )
    return "\n".join(lines)


def _base_limitations(evidence: list[dict[str, Any]], retrieved_count: int) -> list[str]:
    if not evidence:
        return [
            "没有检索到可用评论证据，因此不生成用户体验业务结论。",
            "当前输出只能说明 evidence 不足，不能推断全量用户问题。",
        ]
    return [
        f"总结仅基于本次检索到的 top-{retrieved_count} 评论证据，不代表全量数据分布。",
        "mock mode 使用规则模板，不等于真实 LLM API 的自然语言推理效果。",
        "当前没有人工 gold relevance 标注，检索排序不佳时 summary 也会受到影响。",
    ]


def _base_grounding_checks(
    *,
    retrieved_count: int,
    evidence_used_count: int,
    generated_summary: str = "",
    api_called: bool = False,
    fallback_to_mock: bool = False,
    parse_error: bool = False,
    invalid_evidence_ids: list[str] | None = None,
) -> dict[str, Any]:
    invalid_evidence_ids = invalid_evidence_ids or []
    return {
        "evidence_count": retrieved_count,
        "evidence_used_count": evidence_used_count,
        "unsupported_claims_detected": _detect_unsupported_claims(generated_summary),
        "api_called": api_called,
        "fallback_to_mock": fallback_to_mock,
        "parse_error": parse_error,
        "invalid_evidence_ids": invalid_evidence_ids,
    }


def _detect_unsupported_claims(text: str) -> bool:
    normalized = str(text or "").lower()
    return any(pattern.lower() in normalized for pattern in UNSUPPORTED_CLAIM_PATTERNS)


def _mock_result(
    *,
    query: str,
    retrieved_count: int,
    evidence: list[dict[str, Any]],
    warnings: list[str] | None = None,
    fallback_to_mock: bool = False,
    parse_error: bool = False,
    api_called: bool = False,
    invalid_evidence_ids: list[str] | None = None,
) -> dict[str, Any]:
    generated_summary = _build_mock_summary(query, evidence, retrieved_count)
    result = {
        "query": query,
        "generation_mode": "mock",
        "generated_summary": generated_summary,
        "evidence_used": evidence,
        "limitations": _base_limitations(evidence, retrieved_count),
        "warnings": warnings
        or [
            "mock mode: rule-based grounded summary; no external LLM API was called.",
        ],
        "grounding_checks": _base_grounding_checks(
            retrieved_count=retrieved_count,
            evidence_used_count=len(evidence),
            generated_summary=generated_summary,
            api_called=api_called,
            fallback_to_mock=fallback_to_mock,
            parse_error=parse_error,
            invalid_evidence_ids=invalid_evidence_ids,
        ),
    }
    return _json_ready(result)


def _list_text(value: Any) -> list[str]:
    if value is None:
        return []
    if isinstance(value, list):
        return [_clean_text(item) for item in value if _clean_text(item)]
    if isinstance(value, str):
        return [value] if value.strip() else []
    return [_clean_text(value)]


def _sanitize_api_evidence(
    api_evidence: Any,
    evidence_by_id: dict[str, dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[str]]:
    evidence_used: list[dict[str, Any]] = []
    invalid_evidence_ids: list[str] = []
    seen_ids: set[str] = set()
    if not isinstance(api_evidence, list):
        return evidence_used, invalid_evidence_ids
    for item in api_evidence:
        review_id = _clean_text(item.get("review_id") if isinstance(item, dict) else item)
        if not review_id or review_id in seen_ids:
            continue
        seen_ids.add(review_id)
        if review_id not in evidence_by_id:
            invalid_evidence_ids.append(review_id)
            continue
        evidence_used.append(evidence_by_id[review_id])
    return evidence_used, invalid_evidence_ids


def _build_api_result(
    *,
    query: str,
    retrieved_count: int,
    evidence: list[dict[str, Any]],
    api_payload: dict[str, Any],
    api_source: str,
    external_api_called: bool,
) -> dict[str, Any]:
    evidence_by_id = {item["review_id"]: item for item in evidence}
    evidence_used, invalid_evidence_ids = _sanitize_api_evidence(api_payload.get("evidence_used", []), evidence_by_id)
    generated_summary = _clean_text(api_payload.get("generated_summary") or api_payload.get("summary"))
    limitations = _list_text(api_payload.get("limitations")) or _base_limitations(evidence_used, retrieved_count)
    warnings = _list_text(api_payload.get("warnings"))
    if invalid_evidence_ids:
        warnings.append(f"Invalid evidence review_id removed: {', '.join(invalid_evidence_ids)}")
    if _detect_unsupported_claims(generated_summary):
        warnings.append("Potential unsupported absolute claim detected; please review evidence grounding.")
    result = {
        "query": query,
        "generation_mode": "api",
        "generated_summary": generated_summary,
        "evidence_used": evidence_used,
        "limitations": limitations,
        "warnings": warnings,
        "api_source": api_source,
        "external_api_called": external_api_called,
        "grounding_checks": _base_grounding_checks(
            retrieved_count=retrieved_count,
            evidence_used_count=len(evidence_used),
            generated_summary=generated_summary,
            api_called=True,
            fallback_to_mock=False,
            parse_error=False,
            invalid_evidence_ids=invalid_evidence_ids,
        ),
    }
    return _json_ready(result)


def summarize_reviews(
    query: str,
    retrieved_reviews: list[dict[str, Any]] | None,
    mode: str = "mock",
    max_evidence: int = DEFAULT_MAX_EVIDENCE,
    api_client: APISummaryClient | None = None,
    api_source: str = "openai_compatible",
) -> dict[str, Any]:
    normalized_mode = (mode or "mock").lower()
    if normalized_mode not in SUPPORTED_MODES:
        normalized_mode = "mock"

    retrieved_count = len(retrieved_reviews or [])
    evidence = prepare_evidence(retrieved_reviews, max_evidence=max_evidence)
    mock_warnings = [
        "mock mode: rule-based grounded summary; no external LLM API was called.",
    ]

    if normalized_mode == "api":
        if not evidence:
            return _mock_result(
                query=query,
                retrieved_count=retrieved_count,
                evidence=evidence,
                warnings=mock_warnings + ["API mode skipped because no evidence was retrieved."],
                fallback_to_mock=True,
            )
        config = load_llm_api_config()
        if api_client is None and not config.get("api_key"):
            return _mock_result(
                query=query,
                retrieved_count=retrieved_count,
                evidence=evidence,
                warnings=mock_warnings + ["API mode requested but no API key was found; using mock mode."],
                fallback_to_mock=True,
            )
        messages = build_grounded_prompt_messages(query, evidence, max_evidence=max_evidence)
        external_api_called = api_client is None
        active_api_client = api_client or call_openai_compatible_api
        try:
            raw_response = active_api_client(messages, config)
            api_payload = parse_api_summary_response(raw_response)
        except Exception as exc:
            return _mock_result(
                query=query,
                retrieved_count=retrieved_count,
                evidence=evidence,
                warnings=mock_warnings + [f"API response parse/call failed; fallback to mock mode: {exc}"],
                fallback_to_mock=True,
                parse_error=True,
                api_called=True,
            )
        return _build_api_result(
            query=query,
            retrieved_count=retrieved_count,
            evidence=evidence,
            api_payload=api_payload,
            api_source=api_source,
            external_api_called=external_api_called,
        )
    elif normalized_mode == "auto":
        mock_warnings.append("auto mode resolves to mock in Phase 6.5 to keep the project reproducible and offline.")

    return _mock_result(query=query, retrieved_count=retrieved_count, evidence=evidence, warnings=mock_warnings)


def _format_review_line(review: dict[str, Any]) -> str:
    similarity = review.get("similarity")
    similarity_text = f"{similarity:.4f}" if isinstance(similarity, (float, int)) else ""
    return (
        f"- review_id={review.get('review_id', '')}, rating={review.get('rating', '')}, "
        f"sentiment={review.get('sentiment_label', '')}, topic={review.get('topic_name', '')}, "
        f"similarity={similarity_text}: {_short_review_text(review.get('review_description'), limit=180)}"
    )


def write_llm_summary_report_zh(payload: dict[str, Any], output_path: str | Path = LLM_SUMMARY_REPORT_ZH_PATH) -> None:
    examples = payload.get("examples", [])
    lines = [
        "# Phase 6 Grounded RAG Summary Layer 报告",
        "",
        "## Phase 6 目标",
        "",
        "当前完成的是 grounded summary layer：用户输入业务问题后，系统先检索真实 Ola 用户评论，再基于 retrieved evidence 生成受证据约束的总结。",
        "",
        "## Phase 6 与 Phase 5 / Phase 5.5 的关系",
        "",
        "- Phase 5 提供 Chroma 向量检索层和 `query_reviews()`。",
        "- Phase 5.5 评估 retrieval quality，并指出 top-1 排序不稳时需要保留多条证据。",
        "- Phase 6 在检索结果之上做 grounded summary，不重新构建 vectorstore，不更换 embedding model。",
        "",
        "## 为什么先做 grounded summary，而不是 Agent / Dashboard",
        "",
        "先把 evidence grounding 做扎实，可以避免在 Agent 或 Dashboard 之前把 LLM 输出包装成无法追溯的业务结论。",
        "本阶段不实现 Agent，不实现 Streamlit Dashboard，也不声明完整 RAG 问答系统已完成。",
        "",
        "## mock mode 设计",
        "",
        "- 默认 `generation_mode=\"mock\"`。",
        "- 不读取真实 API Key，不联网，不调用外部 API。",
        "- 使用规则模板总结本次检索到的评论。",
        "- mock mode 不等于真实 LLM API 效果，不应包装成真实 LLM 结果。",
        "",
        "## Phase 6.1 mixed evidence / positive query 小修",
        "",
        "- mock summary 不再只要 evidence 中出现 negative 就输出“主要抱怨点”。",
        "- 当前逻辑会先统计 evidence sentiment 分布，再按 majority sentiment 决定主语气。",
        "- positive evidence 多于 negative 时输出“体验亮点”或正向反馈。",
        "- negative evidence 多于 positive 时输出“主要抱怨点”。",
        "- positive 与 negative 数量相等时标记“证据呈现正负混合”和排序不佳风险。",
        "- 代表性证据会优先匹配主导 sentiment；topic 统计会跳过空 topic 和 unknown topic。",
        "- positive query 仍可能召回 negative top result，这说明 retrieval ranking 会影响 summary。",
        "- 后续可通过 reranker、metadata filter、sentiment-aware filtering 改善。",
        "",
        "## Phase 6.5 OpenAI-compatible API Mode",
        "",
        "- API mode 是可选能力，不是默认必需能力。",
        "- 默认仍然是 mock，保证没有 API Key 时项目可运行、可测试、可复现。",
        "- 本阶段没有真实外部 API 调用。",
        "- fake client 用于测试 API path，并明确标记 `api_source=\"fake_client\"`、`external_api_called=false`。",
        "- API response 需要返回结构化 JSON；系统会做 JSON parsing。",
        "- JSON parse 失败会写入 warning，并 fallback 到 mock mode。",
        "- `evidence_used.review_id` 会被 grounding guard 校验，不能引用 provided reviews 中不存在的 review_id。",
        "- 完整 hallucination evaluation 留到 Phase 6.6。",
        "- 当前不是完整 Agent。",
        "- 当前不是 Streamlit Dashboard。",
        "",
        "## Prompt / Rule-based Summary 约束",
        "",
        "- 只能基于 provided evidence。",
        "- 不要编造评论、比例、数量、因果判断或业务结论。",
        "- 如果 evidence 不足，必须写入 limitations。",
        "- 如果提到数量，只能说“在本次检索到的 top-k 评论中”。",
        "",
        "## 示例 Query 与 Grounded Summary",
        "",
    ]

    for index, example in enumerate(examples, start=1):
        summary = example.get("summary", {})
        lines.extend(
            [
                f"### 示例 {index}: {example.get('query', '')}",
                "",
                f"- collection_name: `{example.get('collection_name', '')}`",
                f"- top_k: {example.get('top_k', '')}",
                f"- generation_mode: `{example.get('generation_mode', summary.get('generation_mode', ''))}`",
                "",
                "#### Retrieved Evidence",
                "",
            ]
        )
        for review in example.get("retrieved_reviews", [])[:5]:
            lines.append(_format_review_line(review))
        lines.extend(["", "#### Generated Summary", ""])
        generated_summary = example.get("generated_summary") or summary.get("generated_summary", "")
        lines.append(generated_summary or "无：evidence 不足。")
        lines.extend(["", "#### Evidence Grounding", ""])
        grounding_checks = example.get("grounding_checks") or summary.get("grounding_checks", {})
        for key, value in grounding_checks.items():
            lines.append(f"- {key}: {value}")
        lines.extend(["", "#### Limitations", ""])
        for limitation in example.get("limitations", summary.get("limitations", [])):
            lines.append(f"- {limitation}")
        lines.append("")

    lines.extend(
        [
            "## Evidence 不足或排序不佳案例",
            "",
            "Phase 5.5 已发现 `q11_good_ride_experience`、`q02_rude_driver_behavior`、`q07_app_not_opening`、`q18_cancellation_booking_failure` 等 query 存在低 Precision 或排序不佳风险。",
            "因此 Phase 6 summary 不能只依赖 top-1，而应保留 top-k 多条证据，并在 limitations 中说明检索排序会影响总结。",
            "",
            "## 当前局限",
            "",
            "- 当前是 mock / rule-based summary，不是真实 LLM API 结果。",
            "- 当前没有完成完整 Agent。",
            "- 当前不是 Streamlit Dashboard。",
            "- 当前没有完成 Phase 7。",
            "- 当前总结质量受检索结果和评论文本质量限制。",
            "",
            "## 后续 Phase 7 / Agent 建议",
            "",
            "- 后续 Phase 7 可以在 Dashboard 中展示 evidence 与 summary，但不能隐藏 evidence。",
            "- 后续 Agent 阶段应复用本层输出结构，而不是让 Agent 直接编造业务结论。",
            "- 可考虑 reranker、hybrid search、query expansion、metadata filter 改善 evidence quality。",
            "",
            "## 明确边界声明",
            "",
            "- 当前完成的是 grounded summary layer。",
            "- 当前不是完整 Agent。",
            "- 当前不是 Streamlit Dashboard。",
            "- mock mode 不等于真实 LLM API 效果。",
            "- 不应把 mock summary 包装成真实 LLM 结果。",
            "",
        ]
    )
    Path(output_path).write_text("\n".join(lines), encoding="utf-8")


def merge_grounded_summary_metrics(existing_payload: dict[str, Any], phase6_payload: dict[str, Any]) -> dict[str, Any]:
    merged = deepcopy(existing_payload)
    merged["phase6_generated_at"] = datetime.now().isoformat(timespec="seconds")
    merged["grounded_rag_summary_layer"] = phase6_payload
    merged.setdefault("outputs", {})
    merged["outputs"]["grounded_rag_summary_layer"] = phase6_payload.get("outputs", {})
    return merged


def merge_openai_compatible_api_metrics(
    existing_payload: dict[str, Any],
    api_mode_payload: dict[str, Any],
) -> dict[str, Any]:
    merged = deepcopy(existing_payload)
    merged["phase6_5_generated_at"] = datetime.now().isoformat(timespec="seconds")
    merged["openai_compatible_api_mode"] = api_mode_payload
    merged.setdefault("outputs", {})
    merged["outputs"]["openai_compatible_api_mode"] = api_mode_payload.get("outputs", {})
    return merged


def load_existing_metrics(path: str | Path = MODEL_METRICS_PATH) -> dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def save_grounded_summary_metrics(phase6_payload: dict[str, Any], path: str | Path = MODEL_METRICS_PATH) -> dict[str, Any]:
    existing = load_existing_metrics(path)
    merged = merge_grounded_summary_metrics(existing, phase6_payload)
    Path(path).write_text(json.dumps(_json_ready(merged), ensure_ascii=False, indent=2), encoding="utf-8")
    return merged


def save_openai_compatible_api_metrics(
    api_mode_payload: dict[str, Any],
    path: str | Path = MODEL_METRICS_PATH,
) -> dict[str, Any]:
    existing = load_existing_metrics(path)
    merged = merge_openai_compatible_api_metrics(existing, api_mode_payload)
    Path(path).write_text(json.dumps(_json_ready(merged), ensure_ascii=False, indent=2), encoding="utf-8")
    return merged
