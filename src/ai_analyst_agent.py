from __future__ import annotations

import ast
import re
from typing import Any

from .tool_router import route_query


AGENT_TYPE = "lightweight_single_turn_ai_analyst"
DEFAULT_COLLECTION = "ola_negative_reviews"
ROUTER_TRACE = "src.tool_router.route_query"
SENSITIVE_PATTERNS = (
    re.compile(r"\bsk-[A-Za-z0-9._-]+", re.IGNORECASE),
    re.compile(r"\bbearer\s+[^\s,;]+", re.IGNORECASE),
    re.compile(r"(authorization\s*[:=]\s*)[^\s,;]+", re.IGNORECASE),
    re.compile(r"(api[_-]?key\s*[:=]\s*)[^\s,;]+", re.IGNORECASE),
)


def _as_dict(value: Any) -> dict[str, Any]:
    return value if isinstance(value, dict) else {}


def _as_list(value: Any) -> list[Any]:
    return list(value) if isinstance(value, (list, tuple)) else []


def _unique_text(values: list[Any]) -> list[str]:
    result: list[str] = []
    for value in values:
        text = str(value).strip()
        if text and text not in result:
            result.append(text)
    return result


def _normalize_evidence_items(values: list[Any]) -> list[dict[str, Any]]:
    result: list[dict[str, Any]] = []
    for value in values:
        if isinstance(value, dict):
            result.append(value)
            continue
        if isinstance(value, str):
            try:
                parsed = ast.literal_eval(value)
            except (SyntaxError, ValueError):
                parsed = None
            if isinstance(parsed, dict):
                result.append(parsed)
                continue
        result.append({"raw_text": str(value)})
    return result


def _sanitize_text(value: str) -> str:
    text = value
    for pattern in SENSITIVE_PATTERNS:
        text = pattern.sub("[REDACTED]", text)
    return text


def _sanitize_value(value: Any) -> Any:
    if isinstance(value, str):
        return _sanitize_text(value)
    if isinstance(value, list):
        return [_sanitize_value(item) for item in value]
    if isinstance(value, tuple):
        return [_sanitize_value(item) for item in value]
    if isinstance(value, dict):
        return {
            _sanitize_text(str(key)): _sanitize_value(item)
            for key, item in value.items()
        }
    return value


def _format_metric(value: Any) -> str:
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return f"{float(value):.4f}"
    return "未提供"


def _source_trace(
    router_result: dict[str, Any],
    tool_result: dict[str, Any],
) -> dict[str, Any]:
    return {
        "router": ROUTER_TRACE,
        "intent": router_result.get("intent", "unknown"),
        "tool_name": router_result.get("selected_tool"),
        "tool_status": tool_result.get(
            "status",
            router_result.get("status", "unknown"),
        ),
        "source_files": _as_list(tool_result.get("source_files")),
    }


def _base_response(
    *,
    query: str,
    intent: str = "unknown",
    selected_tool: str | None = None,
    answer: str,
    evidence: list[Any] | None = None,
    metrics: dict[str, Any] | None = None,
    warnings: list[str] | None = None,
    limitations: list[str] | None = None,
    source_trace: dict[str, Any] | None = None,
    status: str = "ok",
) -> dict[str, Any]:
    return {
        "agent_type": AGENT_TYPE,
        "is_full_agent": False,
        "query": _sanitize_text(query),
        "intent": intent,
        "selected_tool": selected_tool,
        "answer": _sanitize_text(answer),
        "evidence": _sanitize_value(list(evidence or [])),
        "metrics": _sanitize_value(dict(metrics or {})),
        "warnings": _sanitize_value(list(warnings or [])),
        "limitations": _sanitize_value(list(limitations or [])),
        "external_api_called": False,
        "source_trace": _sanitize_value(
            dict(source_trace or {"router": ROUTER_TRACE})
        ),
        "status": status,
    }


def _model_value(models: dict[str, Any], key: str) -> Any:
    return _as_dict(models.get(key)).get("macro_f1")


def _compose_project_overview(data: dict[str, Any]) -> tuple[str, list[Any], dict[str, Any]]:
    checkpoint = data.get("current_checkpoint") or "当前 checkpoint 未提供"
    review_count = data.get("cleaned_review_count")
    capabilities = _as_list(data.get("completed_capabilities"))
    capability_text = "、".join(str(item) for item in capabilities[:5])
    if capability_text:
        capability_text = f" 已完成能力包括：{capability_text} 等。"
    answer = (
        f"当前项目 checkpoint 为 {checkpoint}，已清洗评论数为 {review_count or 0}。"
        f"{capability_text}"
        "当前仍是本地展示版，不是生产系统、不是完整 Agent，也没有云部署。"
    )
    metrics = {
        "cleaned_review_count": review_count,
        "sentiment_distribution": _as_list(data.get("sentiment_distribution")),
        "sentiment_counts": _as_dict(data.get("sentiment_counts")),
    }
    return answer, [], metrics


def _compose_model_performance(data: dict[str, Any]) -> tuple[str, list[Any], dict[str, Any]]:
    models = _as_dict(data.get("models"))
    tfidf = _model_value(models, "tfidf_random_forest")
    minilm = _model_value(models, "minilm_embedding_logistic_regression")
    distilbert = _model_value(models, "distilbert_true_fine_tuning")
    binary = _model_value(models, "negative_vs_positive_binary")
    answer = (
        "当前三分类实验按 Macro F1 比较："
        f"TF-IDF + Random Forest 为 {_format_metric(tfidf)}，"
        f"MiniLM embedding + Logistic Regression 为 {_format_metric(minilm)}，"
        f"DistilBERT true fine-tuning 为 {_format_metric(distilbert)}。"
        f"Negative vs Positive 二分类对照为 {_format_metric(binary)}，"
        "但该实验移除了 neutral，不能替代三分类结果。"
        "MiniLM 阶段是 embedding classification，不是 BERT fine-tuning。"
    )
    metrics = {
        "selection_metric": data.get("selection_metric", "Macro F1"),
        "models": models,
        "neutral_bottleneck_note": data.get("neutral_bottleneck_note", ""),
    }
    return answer, [], metrics


def _compose_negative_topics(data: dict[str, Any]) -> tuple[str, list[Any], dict[str, Any]]:
    topics = _as_list(data.get("top_topics"))
    evidence: list[Any] = []
    topic_labels: list[str] = []
    for item in topics:
        topic = _as_dict(item)
        name = topic.get("topic_display_name") or topic.get("topic_name") or "未命名主题"
        size = topic.get("topic_size")
        share = topic.get("topic_share")
        detail = str(name)
        if size is not None:
            detail += f"（{size} 条"
            if isinstance(share, (int, float)):
                detail += f"，占比 {float(share):.2%}"
            detail += "）"
        topic_labels.append(detail)
        evidence.extend(
            _normalize_evidence_items(
                _as_list(topic.get("representative_reviews"))
            )
        )

    if topic_labels:
        answer = "当前负面主题包括：" + "；".join(topic_labels) + "。"
    else:
        answer = "当前工具没有返回可用的负面主题数据，无法形成具体主题结论。"
    answer += " 主题聚类属于探索性分析，不是人工标注的 gold taxonomy。"
    metrics = {
        "negative_reviews_count": data.get("negative_reviews_count"),
        "k": data.get("k"),
        "top_n": data.get("top_n", len(topics)),
        "top_topics": topics,
    }
    return answer, evidence, metrics


def _compose_retrieval(data: dict[str, Any]) -> tuple[str, list[Any], dict[str, Any]]:
    evidence = _as_list(data.get("retrieved_evidence"))
    collection_name = data.get("collection_name") or "未提供"
    top_k = data.get("top_k")
    result_count = data.get("result_count")
    if result_count is None:
        result_count = len(evidence)
    if evidence:
        answer = (
            f"本次在 {collection_name} 中检索到 {result_count} 条相关评论"
            f"（top_k={top_k}）。具体内容保留在 evidence 中，"
            "检索结果本身不等于最终业务结论。"
        )
    else:
        answer = (
            f"本次在 {collection_name} 中没有获得可用 evidence，"
            "因此不能形成具体投诉结论。"
        )
    metrics = {
        "collection_name": collection_name,
        "top_k": top_k,
        "result_count": result_count,
    }
    return answer, evidence, metrics


def _compose_rag_summary(data: dict[str, Any]) -> tuple[str, list[Any], dict[str, Any]]:
    summary = _as_dict(data.get("summary"))
    generated_summary = summary.get("generated_summary") or data.get("generated_summary")
    evidence = (
        _as_list(data.get("evidence_used"))
        or _as_list(summary.get("evidence_used"))
        or _as_list(data.get("retrieved_reviews"))
    )
    grounding_checks = (
        _as_dict(data.get("grounding_checks"))
        or _as_dict(summary.get("grounding_checks"))
    )
    if generated_summary and evidence:
        answer = (
            f"{generated_summary} "
            "以上内容仅基于本次 evidence；本阶段默认使用 mock mode，"
            "external_api_called=False。"
        )
    elif generated_summary:
        answer = (
            "工具返回了总结文本，但没有获得可核对的 evidence，"
            "因此不能把该文本作为已验证结论。"
        )
    else:
        answer = (
            "当前没有获得可用的 grounded summary 或 evidence，"
            "因此不能生成具体投诉结论。"
        )
    metrics = {
        "collection_name": data.get("collection_name"),
        "top_k": data.get("top_k"),
        "grounding_checks": grounding_checks,
        "generation_mode": "mock",
    }
    return answer, evidence, metrics


def _compose_quality_safety(data: dict[str, Any]) -> tuple[str, list[Any], dict[str, Any]]:
    guard = _as_dict(data.get("summary_quality_guard"))
    smoke = _as_dict(data.get("real_api_smoke_validation"))
    answer = (
        "当前轻量工程护栏指标为："
        f"citation_validity_rate={_format_metric(guard.get('citation_validity_rate'))}，"
        f"schema_consistency_rate={_format_metric(guard.get('schema_consistency_rate'))}，"
        f"unsupported_claim_rate={_format_metric(guard.get('unsupported_claim_rate'))}。"
        "历史真实 API 检查仅是 3-query smoke validation，"
        "当前 quality guard 不是完整 hallucination benchmark，也不替代人工评估。"
    )
    metrics = {
        "summary_quality_guard": guard,
        "summary_quality_evaluation_type": data.get("summary_quality_evaluation_type"),
        "real_api_smoke_validation": smoke,
    }
    return answer, [], metrics


def _compose_limitations(data: dict[str, Any]) -> tuple[str, list[Any], dict[str, Any]]:
    boundaries = _as_list(data.get("boundaries"))
    answer = (
        "当前项目是本地 Streamlit Dashboard / RAG Demo，不是生产系统，"
        "不是完整 Agent，没有使用 LangChain / LangGraph，也没有云部署。"
        "Tool Router 是 rule-based；mock mode 是默认安全模式。"
        "检索评估是 weakly supervised，DeepSeek 历史验证仅为 3-query smoke validation。"
    )
    if boundaries:
        answer += " 工具返回的详细边界已完整保留在 metrics.boundaries。"
    return answer, [], {"boundaries": boundaries}


def _compose_unknown() -> tuple[str, list[Any], dict[str, Any]]:
    answer = (
        "当前只支持 Ola 项目相关问题，包括项目概览、模型表现、负面主题、"
        "评论检索、基于 evidence 的 RAG 总结、质量安全和项目边界。"
        "不回答天气、股票、订票等项目外问题。"
    )
    return answer, [], {}


def compose_agent_response(router_result: dict[str, Any]) -> dict[str, Any]:
    router_result = _as_dict(router_result)
    tool_result = _as_dict(router_result.get("tool_result"))
    data = _as_dict(tool_result.get("data"))
    query = str(router_result.get("query") or "")
    intent = str(router_result.get("intent") or "unknown")
    selected_tool = router_result.get("selected_tool")
    warnings = _unique_text(
        _as_list(router_result.get("warnings"))
        + _as_list(tool_result.get("warnings"))
    )
    limitations = _unique_text(
        _as_list(router_result.get("limitations"))
        + _as_list(tool_result.get("limitations"))
    )
    status = str(
        router_result.get("status")
        or tool_result.get("status")
        or ("warning" if warnings else "ok")
    )

    composers = {
        "project_overview": _compose_project_overview,
        "model_performance": _compose_model_performance,
        "negative_topics": _compose_negative_topics,
        "retrieval_search": _compose_retrieval,
        "rag_summary": _compose_rag_summary,
        "quality_safety": _compose_quality_safety,
        "limitations": _compose_limitations,
    }
    if intent == "unknown" or intent not in composers:
        answer, evidence, metrics = _compose_unknown()
    else:
        answer, evidence, metrics = composers[intent](data)

    if status == "error" and not data:
        answer = (
            "本地工具未成功执行，当前无法生成具体分析结论。"
            "请查看 warnings 和 limitations；没有调用外部 API。"
        )

    return _base_response(
        query=query,
        intent=intent,
        selected_tool=selected_tool,
        answer=answer,
        evidence=evidence,
        metrics=metrics,
        warnings=warnings,
        limitations=limitations,
        source_trace=_source_trace(router_result, tool_result),
        status=status,
    )


def run_ai_analyst_agent(
    query: str,
    collection_name: str = DEFAULT_COLLECTION,
    top_k: int = 5,
) -> dict[str, Any]:
    normalized_query = str(query or "").strip()
    if not normalized_query:
        return _base_response(
            query=str(query or ""),
            answer="请输入 Ola 项目相关问题后再开始分析。",
            warnings=["输入不能为空，未调用 Tool Router。"],
            limitations=["当前仅支持单轮、本地、可解释的项目分析。"],
            status="warning",
        )

    try:
        router_result = route_query(
            query,
            collection_name=collection_name,
            top_k=top_k,
        )
    except Exception:
        return _base_response(
            query=str(query),
            answer="工具路由执行失败，当前无法生成分析结果；没有调用外部 API。",
            warnings=["Tool Router 执行异常，详细异常未写入用户输出。"],
            limitations=["未生成替代数据，也未编造 evidence。"],
            status="error",
        )

    return compose_agent_response(router_result)
