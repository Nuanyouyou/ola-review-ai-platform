from __future__ import annotations

from typing import Any

from . import agent_tools


INTENT_KEYWORDS: dict[str, list[str]] = {
    "project_overview": [
        "overview",
        "project",
        "status",
        "current stage",
        "当前",
        "当前项目",
        "项目状态",
        "阶段",
        "当前阶段",
        "项目",
        "总览",
        "概览",
        "状态",
    ],
    "model_performance": [
        "model",
        "performance",
        "compare",
        "tf-idf",
        "minilm",
        "distilbert",
        "accuracy",
        "f1",
        "macro f1",
        "metric",
        "模型",
        "模型表现",
        "表现",
        "指标",
        "模型",
        "指标",
        "准确率",
    ],
    "negative_topics": [
        "topic",
        "topics",
        "cluster",
        "complaint",
        "complaints",
        "negative",
        "负面",
        "负面主题",
        "投诉",
        "抱怨",
        "主题",
        "负面",
        "抱怨",
        "投诉",
        "主题",
        "聚类",
    ],
    "retrieval_search": [
        "search",
        "retrieve",
        "retrieval",
        "evidence",
        "similar",
        "find related",
        "related reviews",
        "检索",
        "找一些",
        "查找",
        "相关的评论",
        "相关评论",
        "司机取消",
        "取消订单",
        "相关评论",
        "检索",
        "证据",
    ],
    "rag_summary": [
        "summarize",
        "summary",
        "rag",
        "grounded",
        "总结",
        "基于",
        "归纳",
        "总结",
        "归纳",
    ],
    "quality_safety": [
        "quality",
        "safety",
        "hallucination",
        "guard",
        "citation",
        "质量",
        "安全",
        "护栏",
        "检查",
        "幻觉",
        "质量",
        "安全",
        "幻觉",
        "引用",
    ],
    "limitations": [
        "limitation",
        "limitations",
        "boundary",
        "boundaries",
        "full agent",
        "agent?",
        "not completed",
        "边界",
        "完整 agent",
        "是不是完整",
        "未完成",
        "限制",
        "局限",
        "未完成",
        "不能",
        "局限",
        "边界",
    ],
}
INTENT_PRIORITY = [
    "rag_summary",
    "retrieval_search",
    "quality_safety",
    "limitations",
    "model_performance",
    "negative_topics",
    "project_overview",
]
TOOL_BY_INTENT: dict[str, str] = {
    "project_overview": "get_project_overview_tool",
    "model_performance": "get_model_performance_tool",
    "negative_topics": "get_negative_topics_tool",
    "retrieval_search": "search_reviews_tool",
    "rag_summary": "generate_grounded_summary_tool",
    "quality_safety": "get_quality_safety_tool",
    "limitations": "get_project_limitations_tool",
}
QUALITY_CONTEXT_TERMS = (
    "quality",
    "safety",
    "hallucination",
    "guard",
    "citation",
    "validity",
    "质量",
    "安全",
    "幻觉",
    "护栏",
    "引用",
    "有效率",
)
PROJECT_OVERVIEW_CONTEXT_TERMS = (
    "project status",
    "current checkpoint",
    "current stage",
    "project overview",
    "项目状态",
    "当前阶段",
    "做到哪一步",
    "项目总览",
    "项目概览",
)


def _normalize_query(query: str) -> str:
    return " ".join(str(query or "").lower().split())


def _clamp_top_k(top_k: int | str | None) -> int:
    try:
        value = int(top_k) if top_k is not None else 5
    except (TypeError, ValueError):
        value = 5
    return max(1, min(10, value))


def _is_allowed_collection(collection_name: str) -> bool:
    return collection_name in agent_tools.ALLOWED_COLLECTIONS


def _context_override(normalized_query: str) -> dict[str, Any] | None:
    quality_matches = [
        term for term in QUALITY_CONTEXT_TERMS if term in normalized_query
    ]
    if quality_matches:
        return {
            "intent": "quality_safety",
            "confidence": 0.95,
            "matched_keywords": quality_matches,
            "reason": "Explicit quality or safety context overrides generic summary and evidence terms.",
        }

    project_matches = [
        term for term in PROJECT_OVERVIEW_CONTEXT_TERMS if term in normalized_query
    ]
    has_current_project_status = (
        "project" in normalized_query and "current status" in normalized_query
    )
    if project_matches or has_current_project_status:
        matched_keywords = project_matches or ["project", "current status"]
        return {
            "intent": "project_overview",
            "confidence": 0.95,
            "matched_keywords": matched_keywords,
            "reason": "Explicit project checkpoint context overrides generic summary terms.",
        }

    return None


def classify_intent(query: str) -> dict[str, Any]:
    normalized_query = _normalize_query(query)
    if not normalized_query:
        return {
            "intent": "unknown",
            "confidence": 0.0,
            "matched_keywords": [],
            "reason": "Empty query.",
        }

    context_override = _context_override(normalized_query)
    if context_override is not None:
        return context_override

    matches_by_intent: dict[str, list[str]] = {}
    for intent, keywords in INTENT_KEYWORDS.items():
        matches = [keyword for keyword in keywords if keyword.lower() in normalized_query]
        if matches:
            matches_by_intent[intent] = matches

    if not matches_by_intent:
        return {
            "intent": "unknown",
            "confidence": 0.0,
            "matched_keywords": [],
            "reason": "No supported intent keyword matched.",
        }

    best_intent = max(
        matches_by_intent,
        key=lambda intent: (
            -INTENT_PRIORITY.index(intent) if intent in INTENT_PRIORITY else -999,
            len(matches_by_intent[intent]),
        ),
    )
    matched_keywords = matches_by_intent[best_intent]
    confidence = min(0.95, 0.35 + 0.15 * len(matched_keywords))
    return {
        "intent": best_intent,
        "confidence": round(confidence, 2),
        "matched_keywords": matched_keywords,
        "reason": f"Matched {best_intent} keywords: {', '.join(matched_keywords)}.",
    }


def route_query(
    query: str,
    *,
    collection_name: str = agent_tools.NEGATIVE_REVIEWS_COLLECTION,
    top_k: int = 5,
) -> dict[str, Any]:
    intent_payload = classify_intent(query)
    intent = intent_payload["intent"]
    normalized_top_k = _clamp_top_k(top_k)
    base_payload: dict[str, Any] = {
        "query": query,
        "intent": intent,
        "confidence": intent_payload["confidence"],
        "matched_keywords": intent_payload["matched_keywords"],
        "selected_tool": None,
        "tool_result": {},
        "warnings": [],
        "limitations": [],
        "external_api_called": False,
    }

    if intent == "unknown":
        base_payload["warnings"] = ["Unknown intent. No tool was called."]
        base_payload["limitations"] = ["Try asking about project overview, model performance, topics, retrieval, RAG summary, quality, or limitations."]
        return base_payload

    tool_name = TOOL_BY_INTENT[intent]
    tool_fn = getattr(agent_tools, tool_name)
    base_payload["selected_tool"] = tool_name

    try:
        if intent in {"retrieval_search", "rag_summary"} and not _is_allowed_collection(collection_name):
            tool_result = tool_fn(query, collection_name=collection_name, top_k=normalized_top_k)
            base_payload["status"] = "error"
        elif intent in {"retrieval_search", "rag_summary"}:
            tool_result = tool_fn(query, collection_name=collection_name, top_k=normalized_top_k)
        elif intent == "negative_topics":
            tool_result = tool_fn(top_n=normalized_top_k)
        else:
            tool_result = tool_fn()
    except Exception as exc:
        tool_result = {
            "tool_name": tool_name,
            "status": "error",
            "data": {},
            "warnings": [f"Tool execution failed: {exc}"],
            "limitations": ["Router caught the exception and did not call external APIs."],
            "source_files": [],
        }
        base_payload["status"] = "error"

    base_payload["tool_result"] = tool_result
    base_payload["warnings"] = list(tool_result.get("warnings", []))
    base_payload["limitations"] = list(tool_result.get("limitations", []))
    base_payload["external_api_called"] = False
    if "status" not in base_payload and tool_result.get("status") == "error":
        base_payload["status"] = "error"
    elif "status" not in base_payload:
        base_payload["status"] = tool_result.get("status", "ok")
    return base_payload


def list_available_tools() -> list[dict[str, Any]]:
    return [
        {
            "intent": "project_overview",
            "tool_name": "get_project_overview_tool",
            "description": "Return project checkpoint, review counts, sentiment distribution, capabilities, and limitations.",
        },
        {
            "intent": "model_performance",
            "tool_name": "get_model_performance_tool",
            "description": "Return sentiment model Macro F1 metrics and modeling boundaries.",
        },
        {
            "intent": "negative_topics",
            "tool_name": "get_negative_topics_tool",
            "description": "Return negative topic clustering summary and exploratory taxonomy warning.",
        },
        {
            "intent": "retrieval_search",
            "tool_name": "search_reviews_tool",
            "description": "Explicitly retrieve review evidence from an allowed Chroma collection.",
        },
        {
            "intent": "rag_summary",
            "tool_name": "generate_grounded_summary_tool",
            "description": "Explicitly run mock grounded RAG summary with retrieved evidence.",
        },
        {
            "intent": "quality_safety",
            "tool_name": "get_quality_safety_tool",
            "description": "Return quality guard and real API smoke validation boundaries.",
        },
        {
            "intent": "limitations",
            "tool_name": "get_project_limitations_tool",
            "description": "Return current project boundaries and release limitations.",
        },
    ]
