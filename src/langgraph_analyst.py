from __future__ import annotations

import json
import operator
import re
import time
import uuid
from copy import deepcopy
from typing import Annotated, Any, Callable, TypedDict

from pydantic import BaseModel, Field

try:
    from langgraph.checkpoint.memory import MemorySaver
    from langgraph.graph import END, START, StateGraph
except ImportError as exc:  # pragma: no cover - verified by unit tests
    raise RuntimeError(
        "Missing dependency `langgraph`. Install pinned requirements (`pip install langgraph==1.2.24`)."
    ) from exc

try:
    from .agent_tools import (
        ALL_REVIEWS_COLLECTION,
        ALLOWED_COLLECTIONS,
        NEGATIVE_REVIEWS_COLLECTION,
        get_model_performance_tool,
        get_negative_topics_tool,
        get_project_limitations_tool,
        get_project_overview_tool,
        get_quality_safety_tool,
        get_retrieval_evaluation_tool,
    )
    from .evaluate_summary_quality import _detect_high_risk_claims
    from .hybrid_retriever import RETRIEVAL_STRATEGIES, retrieve_reviews_v2
    from .llm_summarizer import load_llm_api_config
    from .tool_router import classify_intent
except ImportError:
    from agent_tools import (
        ALL_REVIEWS_COLLECTION,
        ALLOWED_COLLECTIONS,
        NEGATIVE_REVIEWS_COLLECTION,
        get_model_performance_tool,
        get_negative_topics_tool,
        get_project_limitations_tool,
        get_project_overview_tool,
        get_quality_safety_tool,
        get_retrieval_evaluation_tool,
    )
    from evaluate_summary_quality import _detect_high_risk_claims
    from hybrid_retriever import RETRIEVAL_STRATEGIES, retrieve_reviews_v2
    from llm_summarizer import load_llm_api_config
    from tool_router import classify_intent


AGENT_TYPE = "langgraph_stateful_multi_step_analyst"
DEFAULT_MAX_RETRIES = 2
SECRET_REDACTION_PATTERNS = (
    re.compile(r"sk-[A-Za-z0-9_\-]{8,}"),
    re.compile(r"(?i)(authorization\s*[:=]\s*bearer\s+)\S+"),
    re.compile(r"(?i)(bearer\s+)[A-Za-z0-9._\-]{8,}"),
    re.compile(r"(?i)((?:llm|openai|gemini)_api_key\s*[:=]\s*)\S+"),
)


class ToolCallSpec(BaseModel):
    tool_name: str
    arguments: dict[str, Any] = Field(default_factory=dict)
    rationale: str = ""


class StructuredAnalystDraft(BaseModel):
    summary: str = ""
    key_findings: list[str] = Field(default_factory=list)
    cited_review_ids: list[str] = Field(default_factory=list)
    recommendations: list[str] = Field(default_factory=list)
    limitations: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)


class GroundingGuardVerdict(BaseModel):
    passed: bool
    invalid_evidence_ids: list[str] = Field(default_factory=list)
    unsupported_claim_patterns: list[str] = Field(default_factory=list)
    missing_mixed_evidence_warning: bool = False
    empty_answer: bool = False
    issues: list[str] = Field(default_factory=list)


class AnalystGraphState(TypedDict, total=False):
    messages: Annotated[list[dict[str, Any]], operator.add]
    trace_id: str
    thread_id: str
    turn_index: int
    user_query: str
    resolved_query: str
    collection_name: str
    top_k: int
    mode: str
    allow_external_api: bool
    retrieval_strategy: str
    max_retries: int
    retry_count: int
    planned_tool_calls: list[dict[str, Any]]
    tool_calls_trace: list[dict[str, Any]]
    tool_outputs: dict[str, Any]
    retrieved_evidence: list[dict[str, Any]]
    draft_response: dict[str, Any]
    guard_verdict: dict[str, Any]
    self_corrected: bool
    external_api_called: bool
    token_usage: dict[str, int]
    node_timings_ms: dict[str, float]
    warnings: list[str]
    limitations: list[str]
    final_response: dict[str, Any]


OPENAI_TOOL_SCHEMAS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "search_reviews_v2",
            "description": (
                "Retrieve real Ola customer reviews using V2.1 Hybrid Retrieval "
                "(BM25 + MiniLM Dense RRF + Cross-Encoder Reranker + Metadata Filter)."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "Search query describing the review aspect."},
                    "collection_name": {
                        "type": "string",
                        "enum": [ALL_REVIEWS_COLLECTION, NEGATIVE_REVIEWS_COLLECTION],
                        "default": ALL_REVIEWS_COLLECTION,
                    },
                    "top_k": {"type": "integer", "minimum": 1, "maximum": 10, "default": 5},
                    "strategy": {
                        "type": "string",
                        "enum": list(RETRIEVAL_STRATEGIES),
                        "default": "hybrid_rerank_filter",
                    },
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_negative_topics",
            "description": "Fetch KMeans (k=7) negative review topic cluster distribution and keywords.",
            "parameters": {
                "type": "object",
                "properties": {
                    "top_n": {"type": "integer", "minimum": 1, "maximum": 10, "default": 7},
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_model_performance",
            "description": "Fetch 3-class (TF-IDF, MiniLM+LR, DistilBERT fine-tuning) and binary Macro F1 metrics.",
            "parameters": {"type": "object", "properties": {}},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_project_overview",
            "description": "Fetch dataset size, sentiment distribution, and project capability overview.",
            "parameters": {"type": "object", "properties": {}},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_retrieval_evaluation",
            "description": "Fetch retrieval evaluation metrics across collections and scopes.",
            "parameters": {"type": "object", "properties": {}},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_quality_safety",
            "description": "Fetch Summary Quality Guard and historical 3-query real API smoke metrics.",
            "parameters": {"type": "object", "properties": {}},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_project_limitations",
            "description": "Fetch explicit engineering boundaries and current system limitations.",
            "parameters": {"type": "object", "properties": {}},
        },
    },
]

_ASPECT_SPECS: list[tuple[str, tuple[str, ...], str]] = [
    (
        "driver_cancellation",
        ("司机取消", "取消订单", "driver cancel", "cancellation", "cancel ride", "cancelled"),
        "driver cancelled my ride",
    ),
    (
        "refund_payment",
        ("退款", "扣费", "多收", "支付", "账单", "refund", "payment", "extra charge", "fare", "wallet"),
        "refund payment issue extra charge",
    ),
    (
        "app_login_bug",
        ("登录", "闪退", "卡死", "打不开", "login", "sign in", "otp", "not opening", "freeze", "crash"),
        "app login not working error",
    ),
    (
        "customer_support",
        ("客服", "无响应", "联系不上", "customer support", "customer care", "no response"),
        "customer support no response problem",
    ),
    (
        "driver_behavior",
        ("态度", "粗鲁", "礼貌", "醉酒", "rude", "polite", "drunk", "behavior", "behaviour"),
        "rude driver behavior",
    ),
    (
        "positive_experience",
        ("好评", "正向", "体验好", "顺畅", "满意", "good ride", "smooth ride", "positive"),
        "good smooth ride experience",
    ),
]

_FOLLOWUP_MARKERS = (
    "刚才",
    "上面",
    "之前",
    "其中",
    "这些",
    "那些",
    "进一步",
    "继续",
    "展开",
    "具体有哪些",
    "what about",
    "from those",
    "those reviews",
    "previously",
    "follow up",
    "elaborate",
    "more details",
)

_COMPARE_MARKERS = (
    "对比",
    "比较",
    "分别",
    "以及",
    "同时",
    "优先级",
    "compare",
    "versus",
    "vs",
    "both",
    "prioritize",
    "priority",
)

_MIXED_WARNING_CUES = (
    "mixed",
    "conflicting",
    "正负混合",
    "混合证据",
    "情绪混合",
    "ranking risk",
    "排序风险",
    "谨慎解释",
)


def redact_sensitive_text(text: Any) -> str:
    value = str(text or "")
    for pattern in SECRET_REDACTION_PATTERNS:
        value = pattern.sub(lambda m: (m.group(1) if m.lastindex else "") + "[REDACTED]", value)
    return value


def _dedupe_strings(items: list[str]) -> list[str]:
    seen: set[str] = set()
    ordered: list[str] = []
    for item in items:
        cleaned = redact_sensitive_text(item).strip()
        if cleaned and cleaned not in seen:
            seen.add(cleaned)
            ordered.append(cleaned)
    return ordered


def resolve_followup_query(user_query: str, messages: list[dict[str, Any]]) -> tuple[str, bool]:
    """Resolve multi-turn follow-up queries using prior thread messages stored in MemorySaver."""
    cleaned = str(user_query or "").strip()
    lowered = cleaned.lower()
    if not messages:
        return cleaned, False

    has_followup_cue = any(marker in lowered for marker in _FOLLOWUP_MARKERS)
    if not has_followup_cue:
        return cleaned, False

    prior_user_queries = [
        str(msg.get("content", "")).strip()
        for msg in messages
        if msg.get("role") == "user" and str(msg.get("content", "")).strip()
    ]
    if not prior_user_queries:
        return cleaned, False

    last_user_query = prior_user_queries[-1]
    if last_user_query.lower() == lowered:
        return cleaned, False
    return f"{last_user_query} | follow-up: {cleaned}", True


def _detect_aspects(text: str) -> list[tuple[str, str]]:
    lowered = text.lower()
    found: list[tuple[str, str]] = []
    for aspect_name, keywords, canonical_query in _ASPECT_SPECS:
        if any(kw in lowered for kw in keywords):
            found.append((aspect_name, canonical_query))
    return found


def plan_deterministic_tools(
    resolved_query: str,
    *,
    collection_name: str,
    top_k: int,
    retrieval_strategy: str,
) -> list[ToolCallSpec]:
    """Deterministic planner supporting both single-intent and compound multi-tool queries."""
    lowered = resolved_query.lower()
    aspects = _detect_aspects(resolved_query)
    is_compound = any(marker in lowered for marker in _COMPARE_MARKERS) or len(aspects) >= 2
    plans: list[ToolCallSpec] = []

    # Compound / multi-aspect analytical comparison -> invoke multiple tools in ONE turn!
    if is_compound and len(aspects) >= 2:
        plans.append(
            ToolCallSpec(
                tool_name="get_negative_topics",
                arguments={"top_n": 7},
                rationale="Provide aggregate negative topic share context for multi-aspect comparison.",
            )
        )
        for aspect_name, canonical_query in aspects[:3]:
            target_coll = (
                ALL_REVIEWS_COLLECTION
                if aspect_name == "positive_experience"
                else collection_name
            )
            plans.append(
                ToolCallSpec(
                    tool_name="search_reviews_v2",
                    arguments={
                        "query": canonical_query,
                        "collection_name": target_coll,
                        "top_k": min(top_k, 4),
                        "strategy": retrieval_strategy,
                    },
                    rationale=f"Retrieve grounded customer reviews for aspect `{aspect_name}`.",
                )
            )
        if any(tok in lowered for tok in ("模型", "model", "macro f1", "distilbert")):
            plans.append(
                ToolCallSpec(
                    tool_name="get_model_performance",
                    arguments={},
                    rationale="Include model performance context requested in compound query.",
                )
            )
        return plans

    # Single-turn follow-up or direct aspect retrieval
    classified = classify_intent(resolved_query)
    intent = str(classified.get("intent", "unknown")) if isinstance(classified, dict) else str(classified)

    if intent == "unknown":
        # Check if an explicit Ola aspect was referenced in a follow-up turn
        if aspects:
            aspect_name, canonical_query = aspects[0]
            plans.append(
                ToolCallSpec(
                    tool_name="search_reviews_v2",
                    arguments={
                        "query": canonical_query if len(resolved_query) > 80 else resolved_query,
                        "collection_name": ALL_REVIEWS_COLLECTION
                        if aspect_name == "positive_experience"
                        else collection_name,
                        "top_k": top_k,
                        "strategy": retrieval_strategy,
                    },
                    rationale=f"Follow-up retrieval for detected aspect `{aspect_name}`.",
                )
            )
            return plans
        return []

    if intent == "project_overview":
        plans.append(ToolCallSpec(tool_name="get_project_overview", arguments={}, rationale="Project overview requested."))
    elif intent == "model_performance":
        plans.append(ToolCallSpec(tool_name="get_model_performance", arguments={}, rationale="Model metrics requested."))
    elif intent == "negative_topics":
        plans.append(ToolCallSpec(tool_name="get_negative_topics", arguments={"top_n": 7}, rationale="Negative topic distribution requested."))
        if aspects:
            plans.append(
                ToolCallSpec(
                    tool_name="search_reviews_v2",
                    arguments={
                        "query": aspects[0][1],
                        "collection_name": collection_name,
                        "top_k": min(top_k, 5),
                        "strategy": retrieval_strategy,
                    },
                    rationale=f"Augment topic summary with V2.1 retrieved evidence for `{aspects[0][0]}`.",
                )
            )
    elif intent == "quality_safety":
        plans.append(ToolCallSpec(tool_name="get_quality_safety", arguments={}, rationale="Quality & safety guard metrics requested."))
    elif intent == "limitations":
        plans.append(ToolCallSpec(tool_name="get_project_limitations", arguments={}, rationale="Project boundaries requested."))
    elif intent in {"retrieval_search", "rag_summary"}:
        if any(tok in lowered for tok in ("占比", "主题", "分布", "share", "topic")):
            plans.append(
                ToolCallSpec(
                    tool_name="get_negative_topics",
                    arguments={"top_n": 7},
                    rationale="Add negative topic cluster proportions alongside review retrieval.",
                )
            )
        search_query = aspects[0][1] if (aspects and any("\u4e00" <= ch <= "\u9fff" for ch in resolved_query)) else resolved_query
        plans.append(
            ToolCallSpec(
                tool_name="search_reviews_v2",
                arguments={
                    "query": search_query,
                    "collection_name": ALL_REVIEWS_COLLECTION
                    if (aspects and aspects[0][0] == "positive_experience")
                    else collection_name,
                    "top_k": top_k,
                    "strategy": retrieval_strategy,
                },
                rationale="Retrieve grounded review evidence via V2.1 Hybrid+Rerank pipeline.",
            )
        )

    return plans


def _extract_usage(response: Any) -> dict[str, int]:
    usage = getattr(response, "usage", None)
    if usage is None and isinstance(response, dict):
        usage = response.get("usage")
    if usage is None:
        return {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
    if isinstance(usage, dict):
        p = int(usage.get("prompt_tokens", 0) or 0)
        c = int(usage.get("completion_tokens", 0) or 0)
        t = int(usage.get("total_tokens", p + c) or (p + c))
        return {"prompt_tokens": p, "completion_tokens": c, "total_tokens": t}
    p = int(getattr(usage, "prompt_tokens", 0) or 0)
    c = int(getattr(usage, "completion_tokens", 0) or 0)
    t = int(getattr(usage, "total_tokens", p + c) or (p + c))
    return {"prompt_tokens": p, "completion_tokens": c, "total_tokens": t}


def _merge_usage(left: dict[str, int], right: dict[str, int]) -> dict[str, int]:
    return {
        "prompt_tokens": int(left.get("prompt_tokens", 0)) + int(right.get("prompt_tokens", 0)),
        "completion_tokens": int(left.get("completion_tokens", 0)) + int(right.get("completion_tokens", 0)),
        "total_tokens": int(left.get("total_tokens", 0)) + int(right.get("total_tokens", 0)),
    }


def _default_openai_client(config: dict[str, Any]):
    from openai import OpenAI

    kwargs: dict[str, Any] = {
        "api_key": config.get("api_key"),
        "timeout": config.get("timeout_seconds", 30.0),
        "max_retries": config.get("max_retries", 2),
    }
    if config.get("base_url"):
        kwargs["base_url"] = config["base_url"]
    return OpenAI(**kwargs)


def _extract_choice_message(response: Any) -> Any:
    if isinstance(response, dict):
        return (response.get("choices") or [{}])[0].get("message", {})
    return response.choices[0].message


def _parse_json_object(raw_text: str) -> dict[str, Any]:
    cleaned = str(raw_text or "").strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", cleaned, flags=re.I | re.S).strip()
    return json.loads(cleaned)


def evaluate_draft_grounding(
    draft: StructuredAnalystDraft,
    retrieved_evidence: list[dict[str, Any]],
) -> GroundingGuardVerdict:
    """Deterministic anti-hallucination & citation verification node for LangGraph."""
    valid_ids = {str(item.get("review_id", "")) for item in retrieved_evidence if item.get("review_id")}
    invalid_ids = [rid for rid in draft.cited_review_ids if str(rid) not in valid_ids]

    text_to_check = "\n".join([draft.summary] + list(draft.key_findings))
    high_risk_patterns = list(_detect_high_risk_claims(text_to_check))

    sentiments = {
        str(item.get("sentiment_label", "")).lower()
        for item in retrieved_evidence
        if item.get("sentiment_label")
    }
    is_mixed = "positive" in sentiments and "negative" in sentiments
    caution_blob = "\n".join(list(draft.warnings) + list(draft.limitations) + [draft.summary]).lower()
    missing_mixed_warning = is_mixed and not any(cue in caution_blob for cue in _MIXED_WARNING_CUES)

    empty_answer = not bool(draft.summary.strip())
    issues: list[str] = []
    if empty_answer:
        issues.append("Draft summary is empty.")
    if invalid_ids:
        issues.append(f"Fabricated or unretrieved cited_review_ids detected: {invalid_ids}")
    if high_risk_patterns:
        issues.append(f"High-risk unsupported overgeneralization detected: {high_risk_patterns}")
    if missing_mixed_warning:
        issues.append("Retrieved evidence mixes positive and negative reviews without explicit mixed-evidence warning.")

    return GroundingGuardVerdict(
        passed=not bool(issues),
        invalid_evidence_ids=invalid_ids,
        unsupported_claim_patterns=high_risk_patterns,
        missing_mixed_evidence_warning=missing_mixed_warning,
        empty_answer=empty_answer,
        issues=issues,
    )


def _deterministic_synthesize(
    *,
    resolved_query: str,
    tool_outputs: dict[str, Any],
    retrieved_evidence: list[dict[str, Any]],
    tool_calls_trace: list[dict[str, Any]],
    followup_resolved: bool,
) -> StructuredAnalystDraft:
    findings: list[str] = []
    recommendations: list[str] = []
    limitations: list[str] = [
        "本回答严格受限于当前检索到的真实评论证据与项目聚合指标，不推断未观测到的全量因果或比例。",
    ]
    warnings: list[str] = []

    if followup_resolved:
        findings.append("已结合多轮会话记忆（MemorySaver）延续上一轮上下文，仅基于本轮检索到的真实证据补充分析。")

    if "get_project_overview" in tool_outputs:
        ov = tool_outputs["get_project_overview"].get("data", {})
        findings.append(
            f"项目包含 {ov.get('cleaned_review_count', 3578)} 条清洗后英文评论，"
            f"当前演进涵盖多范式情感建模、V2.1 混合检索重排与 V2.2 LangGraph 有状态多步分析。"
        )

    if "get_model_performance" in tool_outputs:
        mp = tool_outputs["get_model_performance"].get("data", {}).get("models", {})
        distil = mp.get("distilbert_true_fine_tuning", {}).get("macro_f1", 0.6485)
        minilm = mp.get("minilm_embedding_logistic_regression", {}).get("macro_f1", 0.6163)
        tfidf = mp.get("tfidf_random_forest", {}).get("macro_f1", 0.6073)
        binary = mp.get("negative_vs_positive_binary", {}).get("macro_f1", 0.9215)
        findings.append(
            f"三分类按 Macro F1 排序：DistilBERT 自定义 PyTorch 真微调 ({distil:.4f}) > "
            f"MiniLM Embedding + LR ({minilm:.4f}，非微调) > TF-IDF RF ({tfidf:.4f})；"
            f"剔除模糊 neutral 类的二分类对照 Macro F1 为 {binary:.4f}。"
        )

    if "get_negative_topics" in tool_outputs:
        topics = tool_outputs["get_negative_topics"].get("data", {}).get("top_topics", [])
        if topics:
            top_bits = [
                f"{t.get('topic_display_name', t.get('topic_name'))} ({t.get('topic_size')} 条, share={float(t.get('topic_share', 0)):.4f})"
                for t in topics[:4]
            ]
            findings.append("探索性 KMeans (k=7) 负面主题前四簇：" + "；".join(top_bits) + "。")
            warnings.append("主题统计来自探索性无监督聚类，不等同于人工标注 Gold 业务分类。")

    if "get_retrieval_evaluation" in tool_outputs:
        re_data = tool_outputs["get_retrieval_evaluation"].get("data", {}).get("metrics_by_collection", {})
        all_m = re_data.get("ola_all_reviews", {}).get("all_queries", {})
        if all_m:
            findings.append(
                f"V1.0 弱监督检索基线（ola_all_reviews）：P@3={all_m.get('precision_at_3', 0):.4f}, "
                f"P@5={all_m.get('precision_at_5', 0):.4f}, MRR={all_m.get('mrr', 0):.4f}。"
            )

    if "get_quality_safety" in tool_outputs:
        qs = tool_outputs["get_quality_safety"].get("data", {})
        guard_m = qs.get("summary_quality_guard", {})
        if guard_m:
            findings.append(
                f"Summary Quality Guard：citation_validity={guard_m.get('citation_validity_rate', 1.0):.4f}, "
                f"schema_consistency={guard_m.get('schema_consistency_rate', 1.0):.4f}, "
                f"unsupported_claim={guard_m.get('unsupported_claim_rate', 0.0):.4f}。"
            )

    if "get_project_limitations" in tool_outputs:
        bounds = tool_outputs["get_project_limitations"].get("data", {}).get("boundaries", [])
        findings.append(f"已确认 {len(bounds)} 项核心能力边界：本地可审计分析工作台，非生产部署或无监督自治系统。")

    # Summarize retrieved evidence grouped by search call (supports multi-aspect comparison!)
    search_traces = [tr for tr in tool_calls_trace if tr.get("tool_name") == "search_reviews_v2"]
    cited_ids: list[str] = []
    if retrieved_evidence:
        sent_counts: dict[str, int] = {}
        for ev in retrieved_evidence:
            s = str(ev.get("sentiment_label", "unknown") or "unknown").lower()
            sent_counts[s] = sent_counts.get(s, 0) + 1
            rid = str(ev.get("review_id", ""))
            if rid and rid not in cited_ids and len(cited_ids) < 6:
                cited_ids.append(rid)

        if len(search_traces) >= 2:
            aspect_summaries = [
                f"`{tr['arguments'].get('query', '')}` 召回 {tr.get('result_count', 0)} 条证据"
                for tr in search_traces
            ]
            findings.append(
                f"本次多步骤分析并行/串联检索了 {len(search_traces)} 个维度（"
                + "；".join(aspect_summaries)
                + f"），去重后共获得 {len(retrieved_evidence)} 条真实评论证据（情感分布：{sent_counts}）。"
            )
            recommendations.extend(
                [
                    "产品建议：优先针对高频重复出现的取消订单与扣费/退款闭环建立透明申诉与自动核验流程。",
                    "运营建议：对高投诉主题结合评分与 App 版本维度做定向抽检，并持续人工复核检索证据。",
                ]
            )
        else:
            findings.append(
                f"在本次检索到的 top-{len(retrieved_evidence)} 条评论证据中，情感分布为 {sent_counts}，"
                f"引用证据 ID：{', '.join(cited_ids[:5])}。"
            )
            recommendations.append("建议结合多条检索证据与评分/主题字段交叉判断，不依赖单条评论下结论。")

        if "positive" in sent_counts and "negative" in sent_counts:
            warnings.append(
                "检索证据呈现正负混合（mixed evidence），存在排序风险（ranking risk），请谨慎解释并核对原始评论。"
            )
    elif search_traces:
        findings.append("本次检索未返回可用评论证据，无法基于评论得出具体业务结论。")
        warnings.append("检索证据为空（empty evidence），已拒绝编造结论。")

    if not findings:
        summary = "已完成本地工具调用，但未提取到足够结构化发现。"
    else:
        summary = " ".join(findings[:3])

    return StructuredAnalystDraft(
        summary=summary,
        key_findings=findings,
        cited_review_ids=cited_ids,
        recommendations=recommendations,
        limitations=_dedupe_strings(limitations),
        warnings=_dedupe_strings(warnings),
    )


def _deterministic_revise_draft(
    draft: StructuredAnalystDraft,
    verdict: GroundingGuardVerdict,
    retrieved_evidence: list[dict[str, Any]],
) -> StructuredAnalystDraft:
    """Self-correction pass removing fabricated IDs, unsupported claims, and adding mixed-evidence warnings."""
    valid_ids = [str(item.get("review_id", "")) for item in retrieved_evidence if item.get("review_id")]
    valid_set = set(valid_ids)

    revised_cited = [rid for rid in draft.cited_review_ids if str(rid) in valid_set]
    if not revised_cited and valid_ids:
        revised_cited = valid_ids[: min(3, len(valid_ids))]

    def _neutralize_claims(text: str) -> str:
        cleaned = str(text or "")
        for pattern in verdict.unsupported_claim_patterns:
            cleaned = re.sub(re.escape(pattern), "in the retrieved top-k evidence", cleaned, flags=re.I)
        return cleaned

    revised_summary = _neutralize_claims(draft.summary).strip()
    if not revised_summary:
        revised_summary = (
            f"在本次检索到的 {len(retrieved_evidence)} 条评论证据范围内，已基于有效证据重新整理结论。"
            if retrieved_evidence
            else "当前缺少可用评论证据，无法得出超出证据范围的结论。"
        )
    revised_findings = [_neutralize_claims(f) for f in draft.key_findings]
    revised_warnings = list(draft.warnings)
    revised_limitations = list(draft.limitations)

    if verdict.invalid_evidence_ids:
        revised_warnings.append(
            f"Self-correction removed unretrieved cited_review_ids: {verdict.invalid_evidence_ids}."
        )
    if verdict.unsupported_claim_patterns:
        revised_warnings.append(
            "Self-correction toned down unsupported overgeneralization claims to stay within top-k evidence."
        )
    if verdict.missing_mixed_evidence_warning:
        revised_warnings.append(
            "Mixed evidence detected (positive and negative reviews present); interpret cautiously due to ranking risk."
        )

    return StructuredAnalystDraft(
        summary=revised_summary,
        key_findings=revised_findings,
        cited_review_ids=revised_cited,
        recommendations=list(draft.recommendations),
        limitations=_dedupe_strings(revised_limitations),
        warnings=_dedupe_strings(revised_warnings),
    )


class LangGraphAIAnalyst:
    """V2.2 Stateful Multi-Step AI Analyst built on LangGraph StateGraph + MemorySaver."""

    def __init__(
        self,
        *,
        checkpointer: Any | None = None,
        llm_client_factory: Callable[[dict[str, Any]], Any] | None = None,
        retrieval_fn: Callable[..., dict[str, Any]] | None = None,
        tool_overrides: dict[str, Callable[..., dict[str, Any]]] | None = None,
        draft_override_fn: Callable[[AnalystGraphState], StructuredAnalystDraft] | None = None,
        trace_logger: Any | None = None,
    ) -> None:
        self.checkpointer = checkpointer or MemorySaver()
        self.llm_client_factory = llm_client_factory or _default_openai_client
        self.retrieval_fn = retrieval_fn or retrieve_reviews_v2
        self.tool_overrides = dict(tool_overrides or {})
        self.draft_override_fn = draft_override_fn
        self.trace_logger = trace_logger
        self.graph = self._build_graph()

    def _build_graph(self):
        builder = StateGraph(AnalystGraphState)
        builder.add_node("plan_and_select_tools", self._node_plan_and_select_tools)
        builder.add_node("execute_tools", self._node_execute_tools)
        builder.add_node("synthesize_answer", self._node_synthesize_answer)
        builder.add_node("grounding_guard", self._node_grounding_guard)
        builder.add_node("revise_answer", self._node_revise_answer)
        builder.add_node("finalize_response", self._node_finalize_response)

        builder.add_edge(START, "plan_and_select_tools")
        builder.add_conditional_edges(
            "plan_and_select_tools",
            self._route_after_plan,
            {
                "execute_tools": "execute_tools",
                "finalize_response": "finalize_response",
            },
        )
        builder.add_edge("execute_tools", "synthesize_answer")
        builder.add_edge("synthesize_answer", "grounding_guard")
        builder.add_conditional_edges(
            "grounding_guard",
            self._route_after_guard,
            {
                "revise_answer": "revise_answer",
                "finalize_response": "finalize_response",
            },
        )
        builder.add_edge("revise_answer", "grounding_guard")
        builder.add_edge("finalize_response", END)
        return builder.compile(checkpointer=self.checkpointer)

    @staticmethod
    def _route_after_plan(state: AnalystGraphState) -> str:
        if state.get("planned_tool_calls"):
            return "execute_tools"
        return "finalize_response"

    @staticmethod
    def _route_after_guard(state: AnalystGraphState) -> str:
        verdict = state.get("guard_verdict", {})
        retry_count = int(state.get("retry_count", 0))
        max_retries = int(state.get("max_retries", DEFAULT_MAX_RETRIES))
        if not verdict.get("passed", True) and retry_count < max_retries:
            return "revise_answer"
        return "finalize_response"

    def _can_use_api(self, state: AnalystGraphState) -> tuple[bool, dict[str, Any]]:
        if state.get("mode") != "api" or not state.get("allow_external_api", False):
            return False, {}
        config = load_llm_api_config()
        if not config.get("api_key") and self.llm_client_factory is _default_openai_client:
            return False, config
        return True, config

    def _node_plan_and_select_tools(self, state: AnalystGraphState) -> dict[str, Any]:
        t0 = time.perf_counter()
        user_query = str(state.get("user_query", "") or "").strip()
        prior_messages = list(state.get("messages", []))
        resolved_query, followup_resolved = resolve_followup_query(user_query, prior_messages)
        collection_name = state.get("collection_name", ALL_REVIEWS_COLLECTION)
        if collection_name not in ALLOWED_COLLECTIONS:
            collection_name = ALL_REVIEWS_COLLECTION
        top_k = max(1, min(10, int(state.get("top_k", 5))))
        strategy = state.get("retrieval_strategy", "hybrid_rerank_filter")
        if strategy not in RETRIEVAL_STRATEGIES:
            strategy = "hybrid_rerank_filter"

        warnings = list(state.get("warnings", []))
        token_usage = dict(state.get("token_usage") or {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0})
        external_api_called = bool(state.get("external_api_called", False))
        planned: list[ToolCallSpec] = []

        if not user_query:
            warnings.append("Empty query received; no tools planned.")
        else:
            can_api, config = self._can_use_api(state)
            if state.get("mode") == "api" and not can_api:
                warnings.append(
                    "API mode requested without explicit allow_external_api=True or configured API key; "
                    "fell back safely to deterministic_mock planner."
                )

            if can_api:
                try:
                    client = self.llm_client_factory(config)
                    chat_messages = [
                        {
                            "role": "system",
                            "content": (
                                "You are the Ola Customer Experience AI Analyst planner. "
                                "Select one or more local tools to answer Ola review analytics questions. "
                                "For out-of-scope questions (weather, stocks, flights), call NO tools."
                            ),
                        }
                    ]
                    for msg in prior_messages[-4:]:
                        chat_messages.append({"role": msg.get("role", "user"), "content": str(msg.get("content", ""))})
                    chat_messages.append({"role": "user", "content": resolved_query})

                    response = client.chat.completions.create(
                        model=config.get("model") or "deepseek-chat",
                        messages=chat_messages,
                        tools=OPENAI_TOOL_SCHEMAS,
                        tool_choice="auto",
                        temperature=0.0,
                    )
                    external_api_called = True
                    token_usage = _merge_usage(token_usage, _extract_usage(response))
                    message = _extract_choice_message(response)
                    raw_tool_calls = (
                        message.get("tool_calls")
                        if isinstance(message, dict)
                        else getattr(message, "tool_calls", None)
                    ) or []
                    for tc in raw_tool_calls:
                        fn = tc.get("function", {}) if isinstance(tc, dict) else getattr(tc, "function", None)
                        fn_name = fn.get("name", "") if isinstance(fn, dict) else getattr(fn, "name", "")
                        fn_args_raw = fn.get("arguments", "{}") if isinstance(fn, dict) else getattr(fn, "arguments", "{}")
                        fn_args = json.loads(fn_args_raw) if isinstance(fn_args_raw, str) else dict(fn_args_raw or {})
                        if fn_name:
                            planned.append(
                                ToolCallSpec(
                                    tool_name=str(fn_name),
                                    arguments=fn_args,
                                    rationale="Selected via native LLM Function Calling.",
                                )
                            )
                except Exception as exc:
                    warnings.append(
                        f"API tool planning failed ({redact_sensitive_text(exc)}); fell back to deterministic planner."
                    )
                    planned = plan_deterministic_tools(
                        resolved_query,
                        collection_name=collection_name,
                        top_k=top_k,
                        retrieval_strategy=strategy,
                    )
            else:
                planned = plan_deterministic_tools(
                    resolved_query,
                    collection_name=collection_name,
                    top_k=top_k,
                    retrieval_strategy=strategy,
                )

        timings = dict(state.get("node_timings_ms", {}))
        timings["plan_and_select_tools"] = round((time.perf_counter() - t0) * 1000.0, 2)
        return {
            "resolved_query": resolved_query,
            "collection_name": collection_name,
            "top_k": top_k,
            "retrieval_strategy": strategy,
            "planned_tool_calls": [spec.model_dump() for spec in planned],
            "external_api_called": external_api_called,
            "token_usage": token_usage,
            "warnings": _dedupe_strings(warnings),
            "node_timings_ms": timings,
            "messages": [{"role": "user", "content": user_query, "resolved_followup": followup_resolved}],
        }

    def _invoke_single_tool(self, tool_name: str, args: dict[str, Any], state: AnalystGraphState) -> dict[str, Any]:
        if tool_name in self.tool_overrides:
            return self.tool_overrides[tool_name](**args)

        if tool_name == "search_reviews_v2":
            q = str(args.get("query") or state.get("resolved_query") or "")
            coll = str(args.get("collection_name") or state.get("collection_name") or ALL_REVIEWS_COLLECTION)
            if coll not in ALLOWED_COLLECTIONS:
                coll = ALL_REVIEWS_COLLECTION
            k = max(1, min(10, int(args.get("top_k", state.get("top_k", 5)))))
            strat = str(args.get("strategy") or state.get("retrieval_strategy") or "hybrid_rerank_filter")
            if strat not in RETRIEVAL_STRATEGIES:
                strat = "hybrid_rerank_filter"
            return self.retrieval_fn(q, collection_name=coll, top_k=k, strategy=strat)

        dispatch = {
            "get_negative_topics": lambda: get_negative_topics_tool(top_n=int(args.get("top_n", 7))),
            "get_model_performance": get_model_performance_tool,
            "get_project_overview": get_project_overview_tool,
            "get_retrieval_evaluation": get_retrieval_evaluation_tool,
            "get_quality_safety": get_quality_safety_tool,
            "get_project_limitations": get_project_limitations_tool,
        }
        if tool_name not in dispatch:
            return {"status": "error", "warnings": [f"Unknown tool `{tool_name}` ignored."], "data": {}}
        return dispatch[tool_name]()

    def _node_execute_tools(self, state: AnalystGraphState) -> dict[str, Any]:
        t0 = time.perf_counter()
        planned = list(state.get("planned_tool_calls", []))
        tool_calls_trace: list[dict[str, Any]] = []
        tool_outputs: dict[str, Any] = {}
        retrieved_evidence: list[dict[str, Any]] = []
        seen_rids: set[str] = set()
        warnings = list(state.get("warnings", []))
        limitations = list(state.get("limitations", []))

        for idx, spec in enumerate(planned, start=1):
            tool_name = str(spec.get("tool_name", ""))
            args = dict(spec.get("arguments", {}))
            ts = time.perf_counter()
            try:
                result = self._invoke_single_tool(tool_name, args, state)
                status = str(result.get("status", "ok"))
                warnings.extend(str(w) for w in result.get("warnings", []))
                limitations.extend(str(lim) for lim in result.get("limitations", []))

                result_count = 0
                if tool_name == "search_reviews_v2":
                    items = list(result.get("results", []))
                    result_count = len(items)
                    for item in items:
                        rid = str(item.get("review_id", ""))
                        if rid and rid not in seen_rids:
                            seen_rids.add(rid)
                            enriched = dict(item)
                            enriched["matched_subquery"] = args.get("query", "")
                            retrieved_evidence.append(enriched)
                    tool_outputs.setdefault("search_reviews_v2", []).append(result)
                else:
                    tool_outputs[tool_name] = result
                    result_count = len(result.get("data", {})) if isinstance(result.get("data"), dict) else 1

                tool_calls_trace.append(
                    {
                        "step": idx,
                        "tool_name": tool_name,
                        "arguments": args,
                        "rationale": spec.get("rationale", ""),
                        "status": status,
                        "result_count": result_count,
                        "duration_ms": round((time.perf_counter() - ts) * 1000.0, 2),
                    }
                )
            except Exception as exc:
                safe_err = redact_sensitive_text(exc)
                warnings.append(f"Tool `{tool_name}` failed safely: {safe_err}")
                tool_calls_trace.append(
                    {
                        "step": idx,
                        "tool_name": tool_name,
                        "arguments": args,
                        "rationale": spec.get("rationale", ""),
                        "status": "warning",
                        "result_count": 0,
                        "error": safe_err,
                        "duration_ms": round((time.perf_counter() - ts) * 1000.0, 2),
                    }
                )

        timings = dict(state.get("node_timings_ms", {}))
        timings["execute_tools"] = round((time.perf_counter() - t0) * 1000.0, 2)
        return {
            "tool_calls_trace": tool_calls_trace,
            "tool_outputs": tool_outputs,
            "retrieved_evidence": retrieved_evidence,
            "warnings": _dedupe_strings(warnings),
            "limitations": _dedupe_strings(limitations),
            "node_timings_ms": timings,
        }

    def _node_synthesize_answer(self, state: AnalystGraphState) -> dict[str, Any]:
        t0 = time.perf_counter()
        warnings = list(state.get("warnings", []))
        token_usage = dict(state.get("token_usage") or {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0})
        external_api_called = bool(state.get("external_api_called", False))

        if self.draft_override_fn is not None:
            draft = self.draft_override_fn(state)
        else:
            can_api, config = self._can_use_api(state)
            draft = None
            if can_api:
                try:
                    client = self.llm_client_factory(config)
                    compact_evidence = [
                        {
                            "review_id": ev.get("review_id"),
                            "rating": ev.get("rating"),
                            "sentiment_label": ev.get("sentiment_label"),
                            "topic_name": ev.get("topic_name"),
                            "review_description": str(ev.get("review_description", ""))[:260],
                        }
                        for ev in state.get("retrieved_evidence", [])[:10]
                    ]
                    prompt_payload = {
                        "query": state.get("resolved_query"),
                        "tool_outputs_keys": list(state.get("tool_outputs", {}).keys()),
                        "retrieved_evidence": compact_evidence,
                        "required_json_schema": {
                            "summary": "string",
                            "key_findings": ["string"],
                            "cited_review_ids": ["exact review_id from retrieved_evidence"],
                            "recommendations": ["string"],
                            "limitations": ["string"],
                            "warnings": ["string"],
                        },
                    }
                    response = client.chat.completions.create(
                        model=config.get("model") or "deepseek-chat",
                        messages=[
                            {
                                "role": "system",
                                "content": (
                                    "You must answer ONLY based on the provided tool outputs and retrieved_evidence. "
                                    "Never fabricate review_ids or claim population-wide proportions. "
                                    "If evidence mixes positive and negative sentiments, explicitly add a mixed-evidence warning. "
                                    "Return strict JSON only."
                                ),
                            },
                            {"role": "user", "content": json.dumps(prompt_payload, ensure_ascii=False)},
                        ],
                        temperature=0.0,
                    )
                    external_api_called = True
                    token_usage = _merge_usage(token_usage, _extract_usage(response))
                    message = _extract_choice_message(response)
                    content = message.get("content", "") if isinstance(message, dict) else getattr(message, "content", "")
                    draft = StructuredAnalystDraft.model_validate(_parse_json_object(content))
                except Exception as exc:
                    warnings.append(
                        f"API synthesis failed or invalid JSON ({redact_sensitive_text(exc)}); fell back to deterministic synthesis."
                    )

            if draft is None:
                followup_resolved = any(
                    msg.get("resolved_followup") for msg in state.get("messages", [])[-1:]
                )
                draft = _deterministic_synthesize(
                    resolved_query=str(state.get("resolved_query", "")),
                    tool_outputs=dict(state.get("tool_outputs", {})),
                    retrieved_evidence=list(state.get("retrieved_evidence", [])),
                    tool_calls_trace=list(state.get("tool_calls_trace", [])),
                    followup_resolved=followup_resolved,
                )

        timings = dict(state.get("node_timings_ms", {}))
        timings["synthesize_answer"] = round((time.perf_counter() - t0) * 1000.0, 2)
        return {
            "draft_response": draft.model_dump(),
            "external_api_called": external_api_called,
            "token_usage": token_usage,
            "warnings": _dedupe_strings(warnings),
            "node_timings_ms": timings,
        }

    def _node_grounding_guard(self, state: AnalystGraphState) -> dict[str, Any]:
        t0 = time.perf_counter()
        draft = StructuredAnalystDraft.model_validate(state.get("draft_response") or {})
        verdict = evaluate_draft_grounding(draft, list(state.get("retrieved_evidence", [])))
        timings = dict(state.get("node_timings_ms", {}))
        timings["grounding_guard"] = round(
            timings.get("grounding_guard", 0.0) + (time.perf_counter() - t0) * 1000.0, 2
        )
        return {
            "guard_verdict": verdict.model_dump(),
            "node_timings_ms": timings,
        }

    def _node_revise_answer(self, state: AnalystGraphState) -> dict[str, Any]:
        t0 = time.perf_counter()
        draft = StructuredAnalystDraft.model_validate(state.get("draft_response") or {})
        verdict = GroundingGuardVerdict.model_validate(state.get("guard_verdict") or {"passed": False})
        revised = _deterministic_revise_draft(draft, verdict, list(state.get("retrieved_evidence", [])))
        timings = dict(state.get("node_timings_ms", {}))
        timings["revise_answer"] = round(
            timings.get("revise_answer", 0.0) + (time.perf_counter() - t0) * 1000.0, 2
        )
        return {
            "draft_response": revised.model_dump(),
            "retry_count": int(state.get("retry_count", 0)) + 1,
            "self_corrected": True,
            "node_timings_ms": timings,
        }

    def _node_finalize_response(self, state: AnalystGraphState) -> dict[str, Any]:
        t0 = time.perf_counter()
        planned = list(state.get("planned_tool_calls", []))
        warnings = list(state.get("warnings", []))
        limitations = list(state.get("limitations", []))

        if not planned:
            answer = (
                "当前问题超出了 Ola 网约车用户评论分析范围（不回答天气、股票、订票等无关问题）。"
                "你可以询问项目概览、模型对比、负面主题、多维度投诉对比、V2.1 混合检索或质量安全边界。"
            )
            draft = StructuredAnalystDraft(
                summary=answer,
                limitations=["仅支持 Ola 评论分析相关本地工具与检索任务。"],
                warnings=["Out-of-scope or empty query: no tools were executed."],
            )
            verdict = GroundingGuardVerdict(passed=True).model_dump()
        else:
            draft = StructuredAnalystDraft.model_validate(state.get("draft_response") or {})
            answer = draft.summary
            verdict = dict(state.get("guard_verdict") or GroundingGuardVerdict(passed=True).model_dump())

        warnings.extend(draft.warnings)
        limitations.extend(draft.limitations)
        timings = dict(state.get("node_timings_ms", {}))
        timings["finalize_response"] = round((time.perf_counter() - t0) * 1000.0, 2)
        timings["total_ms"] = round(sum(v for k, v in timings.items() if k != "total_ms"), 2)

        final_payload = {
            "agent_type": AGENT_TYPE,
            "framework": "langgraph",
            "is_stateful_agent": True,
            "trace_id": state.get("trace_id", ""),
            "thread_id": state.get("thread_id", ""),
            "turn_index": int(state.get("turn_index", 1)),
            "mode": state.get("mode", "deterministic_mock"),
            "query": state.get("user_query", ""),
            "resolved_query": state.get("resolved_query", state.get("user_query", "")),
            "answer": answer,
            "structured_response": draft.model_dump(),
            "evidence": list(state.get("retrieved_evidence", [])),
            "tool_calls_trace": list(state.get("tool_calls_trace", [])),
            "guard_verdict": verdict,
            "retry_count": int(state.get("retry_count", 0)),
            "self_corrected": bool(state.get("self_corrected", False)),
            "external_api_called": bool(state.get("external_api_called", False)),
            "token_usage": dict(
                state.get("token_usage") or {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
            ),
            "node_timings_ms": timings,
            "warnings": _dedupe_strings(warnings),
            "limitations": _dedupe_strings(limitations),
        }
        return {
            "final_response": final_payload,
            "node_timings_ms": timings,
            "messages": [{"role": "assistant", "content": answer[:300]}],
        }

    def run(
        self,
        query: str,
        *,
        thread_id: str = "default-session",
        collection_name: str = ALL_REVIEWS_COLLECTION,
        top_k: int = 5,
        mode: str = "deterministic_mock",
        allow_external_api: bool = False,
        retrieval_strategy: str = "hybrid_rerank_filter",
        max_retries: int = DEFAULT_MAX_RETRIES,
    ) -> dict[str, Any]:
        config = {"configurable": {"thread_id": thread_id}}
        prev_snapshot = self.graph.get_state(config)
        prev_turn = 0
        if prev_snapshot and prev_snapshot.values:
            prev_turn = int(prev_snapshot.values.get("turn_index", 0))

        initial_input: AnalystGraphState = {
            "trace_id": f"lg-{uuid.uuid4().hex[:12]}",
            "thread_id": thread_id,
            "turn_index": prev_turn + 1,
            "user_query": query,
            "collection_name": collection_name,
            "top_k": top_k,
            "mode": mode,
            "allow_external_api": allow_external_api,
            "retrieval_strategy": retrieval_strategy,
            "max_retries": max(0, min(3, int(max_retries))),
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
        result_state = self.graph.invoke(initial_input, config=config)
        final_payload = deepcopy(result_state["final_response"])
        if self.trace_logger is not None:
            self.trace_logger.log_result(
                final_payload,
                retrieval_strategy=retrieval_strategy,
                model_name=mode,
            )
        return final_payload


_DEFAULT_AGENT: LangGraphAIAnalyst | None = None


def run_langgraph_analyst(
    query: str,
    *,
    thread_id: str = "default-session",
    collection_name: str = ALL_REVIEWS_COLLECTION,
    top_k: int = 5,
    mode: str = "deterministic_mock",
    allow_external_api: bool = False,
    retrieval_strategy: str = "hybrid_rerank_filter",
    max_retries: int = DEFAULT_MAX_RETRIES,
) -> dict[str, Any]:
    global _DEFAULT_AGENT
    if _DEFAULT_AGENT is None:
        _DEFAULT_AGENT = LangGraphAIAnalyst()
    return _DEFAULT_AGENT.run(
        query,
        thread_id=thread_id,
        collection_name=collection_name,
        top_k=top_k,
        mode=mode,
        allow_external_api=allow_external_api,
        retrieval_strategy=retrieval_strategy,
        max_retries=max_retries,
    )
