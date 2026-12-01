from __future__ import annotations

from typing import Any

from .dashboard_data import (
    load_dashboard_snapshot,
    load_model_performance,
    load_real_api_validation,
    load_retrieval_metrics,
    load_sentiment_overview,
    load_summary_quality_metrics,
    load_topic_summary,
)


ALL_REVIEWS_COLLECTION = "ola_all_reviews"
NEGATIVE_REVIEWS_COLLECTION = "ola_negative_reviews"
ALLOWED_COLLECTIONS = {ALL_REVIEWS_COLLECTION, NEGATIVE_REVIEWS_COLLECTION}
DEFAULT_CHECKPOINT = (
    "Phase 7.6.3 Agent Orchestrator Evaluation + Checkpoint Consistency Fix"
)


def _tool_payload(
    tool_name: str,
    *,
    status: str = "ok",
    data: dict[str, Any] | None = None,
    warnings: list[str] | None = None,
    limitations: list[str] | None = None,
    source_files: list[str] | None = None,
) -> dict[str, Any]:
    return {
        "tool_name": tool_name,
        "status": status,
        "data": data or {},
        "warnings": warnings or [],
        "limitations": limitations or [],
        "source_files": source_files or [],
    }


def _status_from_warnings(warnings: list[str]) -> str:
    return "warning" if warnings else "ok"


def _safe_limit(value: int | str | None, *, default: int, minimum: int, maximum: int) -> int:
    try:
        parsed = int(value) if value is not None else default
    except (TypeError, ValueError):
        parsed = default
    return max(minimum, min(maximum, parsed))


def _validate_collection(collection_name: str) -> tuple[bool, str]:
    if collection_name in ALLOWED_COLLECTIONS:
        return True, collection_name
    return False, collection_name


def _collect_warnings(*payloads: dict[str, Any]) -> list[str]:
    warnings: list[str] = []
    for payload in payloads:
        warnings.extend(str(item) for item in payload.get("warnings", []))
    return warnings


def get_project_overview_tool() -> dict[str, Any]:
    sentiment = load_sentiment_overview()
    snapshot = load_dashboard_snapshot()
    warnings = _collect_warnings(sentiment, snapshot)
    project = snapshot.get("project", {})
    limitation_payload = get_project_limitations_tool()
    completed_phases = list(project.get("completed_phases", []))
    for phase in [
        "Phase 7.4 portfolio-ready checkpoint packaging",
        "Phase 7.4.1 GitHub release safety and final display check",
        "Phase 7.5.0 Minimal Tool Router Backend",
        "Phase 7.5.1 Streamlit AI Analyst / Tool Router Demo tab",
        "Phase 7.5.1.1 Chinese localization and terminology cleanup",
        "Phase 7.5.2 Tool Router Evaluation",
        "Phase 7.5.3 Router Keyword Tuning / Error Fix",
        "Phase 7.6.0 AI Analyst Agent Orchestrator Feasibility Review",
        "Phase 7.6.1 Lightweight Single-turn AI Analyst Orchestrator Backend",
        "Phase 7.6.2 Streamlit AI Analyst Orchestrator Integration",
        "Phase 7.6.3 Agent Orchestrator Evaluation + Checkpoint Consistency Fix",
    ]:
        if phase not in completed_phases:
            completed_phases.append(phase)

    return _tool_payload(
        "get_project_overview_tool",
        status=_status_from_warnings(warnings),
        data={
            "current_checkpoint": DEFAULT_CHECKPOINT,
            "cleaned_review_count": sentiment.get("total_reviews", 0),
            "sentiment_distribution": sentiment.get("sentiment_distribution", []),
            "sentiment_counts": sentiment.get("sentiment_counts", {}),
            "completed_capabilities": [
                "data cleaning",
                "3-class sentiment labeling",
                "TF-IDF baseline",
                "MiniLM embedding classification",
                "DistilBERT true fine-tuning",
                "negative vs positive binary comparison",
                "negative topic clustering",
                "Chroma retrieval",
                "weakly supervised retrieval evaluation",
                "grounded RAG summary",
                "summary quality guard",
                "local Streamlit Dashboard",
                "minimal rule-based Tool Router backend",
                "Streamlit AI Analyst / Tool Router Demo tab",
                "fixed Tool Router evaluation query set and local evaluation report",
                "targeted Tool Router context disambiguation with regression tests",
                "lightweight single-turn AI Analyst Orchestrator backend",
                "Streamlit AI Analyst Orchestrator integration",
                "fixed AI Analyst Orchestrator evaluation query set and reports",
            ],
            "completed_phases": completed_phases,
            "current_limitations": limitation_payload.get("data", {}).get("boundaries", []),
        },
        warnings=warnings,
        limitations=limitation_payload["limitations"],
        source_files=["src/dashboard_data.py", "PROJECT_STATE.md", "README.md"],
    )


def get_model_performance_tool() -> dict[str, Any]:
    payload = load_model_performance()
    warnings = list(payload.get("warnings", []))
    rows = payload.get("rows", [])
    by_model = {row.get("model"): row for row in rows}

    return _tool_payload(
        "get_model_performance_tool",
        status=_status_from_warnings(warnings),
        data={
            "selection_metric": payload.get("selection_metric", "Macro F1"),
            "models": {
                "tfidf_random_forest": by_model.get("TF-IDF Random Forest", {}),
                "minilm_embedding_logistic_regression": by_model.get(
                    "MiniLM embedding + Logistic Regression", {}
                ),
                "distilbert_true_fine_tuning": by_model.get("DistilBERT true fine-tuning", {}),
                "negative_vs_positive_binary": by_model.get(
                    "Negative vs Positive TF-IDF + Logistic Regression", {}
                ),
            },
            "neutral_bottleneck_note": payload.get("neutral_bottleneck_note", ""),
            "method_boundaries": [
                "MiniLM embedding classification is not fine-tuning.",
                "DistilBERT true fine-tuning is the transformer fine-tuning phase.",
                "The negative vs positive binary score cannot replace the 3-class sentiment result because neutral is removed.",
            ],
        },
        warnings=warnings,
        limitations=[
            "Macro F1 is prioritized because the neutral class is small and ambiguous.",
            "Binary classification is a control experiment, not the final 3-class metric.",
        ],
        source_files=["models/model_metrics.json", "src/dashboard_data.py"],
    )


def get_negative_topics_tool(top_n: int = 5) -> dict[str, Any]:
    payload = load_topic_summary()
    warnings = list(payload.get("warnings", []))
    top_n = _safe_limit(top_n, default=5, minimum=1, maximum=10)
    topics = payload.get("topics", [])[:top_n]

    return _tool_payload(
        "get_negative_topics_tool",
        status=_status_from_warnings(warnings),
        data={
            "negative_reviews_count": payload.get("negative_review_count", 0),
            "k": payload.get("kmeans_k", 0),
            "top_n": top_n,
            "top_topics": [
                {
                    "topic_id": topic.get("topic_id"),
                    "topic_name": topic.get("topic_name"),
                    "topic_display_name": topic.get("topic_display_name"),
                    "topic_size": topic.get("topic_size"),
                    "topic_share": topic.get("topic_share"),
                    "top_keywords": topic.get("top_keywords"),
                    "representative_reviews": topic.get("representative_reviews", [])[:3],
                }
                for topic in topics
            ],
        },
        warnings=warnings + ["Topic clustering is exploratory, not a human-labeled gold taxonomy."],
        limitations=["Topic names come from clustering keywords and may contain noisy or mixed-language tokens."],
        source_files=["data/processed/topic_summary.csv", "src/dashboard_data.py"],
    )


def get_retrieval_evaluation_tool() -> dict[str, Any]:
    payload = load_retrieval_metrics()
    warnings = list(payload.get("warnings", []))

    return _tool_payload(
        "get_retrieval_evaluation_tool",
        status=_status_from_warnings(warnings),
        data={
            "metrics_by_collection": payload.get("metrics_by_collection", {}),
            "evaluated_collections": payload.get("evaluated_collections", []),
            "evaluation_note": payload.get("evaluation_note", ""),
            "suitable_subset_note": (
                "ola_negative_reviews suitable / complaint-only metrics only apply to complaint-oriented queries."
            ),
        },
        warnings=warnings
        + ["Retrieval evaluation is weakly supervised, not a human-labeled gold relevance benchmark."],
        limitations=[
            "High suitable-subset scores should not be interpreted as open-domain retrieval reliability.",
            "Top-k evidence should be inspected before making business claims.",
        ],
        source_files=["models/model_metrics.json", "reports/retrieval_evaluation_results.json"],
    )


def get_quality_safety_tool() -> dict[str, Any]:
    quality = load_summary_quality_metrics()
    real_api = load_real_api_validation()
    warnings = _collect_warnings(quality, real_api)

    return _tool_payload(
        "get_quality_safety_tool",
        status=_status_from_warnings(warnings),
        data={
            "summary_quality_guard": quality.get("metrics", {}),
            "summary_quality_evaluation_type": quality.get("evaluation_type"),
            "real_api_smoke_validation": {
                "phase": real_api.get("phase"),
                "provider": real_api.get("provider"),
                "model": real_api.get("model"),
                "num_queries": real_api.get("num_queries"),
                "external_api_called": real_api.get("external_api_called"),
                "quality_guard_summary": real_api.get("quality_guard_summary", {}),
                "validation_note": real_api.get("validation_note"),
            },
        },
        warnings=warnings
        + [
            "Summary quality guard is a lightweight engineering guard, not a full hallucination benchmark.",
            "DeepSeek validation is a 3-query smoke validation, not a complete RAG benchmark.",
        ],
        limitations=[
            "Quality checks are rule-based and do not replace human evaluation.",
            "Real API validation is historical small-sample evidence only.",
        ],
        source_files=[
            "reports/summary_quality_evaluation_results.json",
            "reports/real_api_summary_examples.json",
            "src/dashboard_data.py",
        ],
    )


def search_reviews_tool(
    query: str,
    collection_name: str = NEGATIVE_REVIEWS_COLLECTION,
    top_k: int = 5,
) -> dict[str, Any]:
    top_k = _safe_limit(top_k, default=5, minimum=1, maximum=10)
    is_valid_collection, requested_collection = _validate_collection(collection_name)
    if not is_valid_collection:
        return _tool_payload(
            "search_reviews_tool",
            status="error",
            data={
                "query": query,
                "collection_name": requested_collection,
                "top_k": top_k,
                "retrieved_evidence": [],
                "allowed_collections": sorted(ALLOWED_COLLECTIONS),
            },
            warnings=["Invalid collection_name. Use ola_all_reviews or ola_negative_reviews."],
            limitations=["No retrieval was attempted because collection validation failed."],
            source_files=["src/rag_engine.py"],
        )

    try:
        from .rag_engine import query_reviews

        results = query_reviews(query, collection_name=collection_name, top_k=top_k)
        return _tool_payload(
            "search_reviews_tool",
            data={
                "query": query,
                "collection_name": collection_name,
                "top_k": top_k,
                "retrieved_evidence": results,
                "result_count": len(results),
            },
            limitations=["Retrieval returns top-k similar reviews, not a final business conclusion."],
            source_files=["src/rag_engine.py", "vectorstore/chroma"],
        )
    except Exception as exc:
        return _tool_payload(
            "search_reviews_tool",
            status="warning",
            data={
                "query": query,
                "collection_name": collection_name,
                "top_k": top_k,
                "retrieved_evidence": [],
                "result_count": 0,
            },
            warnings=[f"Retrieval could not run locally: {exc}"],
            limitations=[
                "Vectorstore or local embedding dependencies may be missing.",
                "No external API was called and no evidence was fabricated.",
            ],
            source_files=["src/rag_engine.py", "vectorstore/chroma"],
        )


def generate_grounded_summary_tool(
    query: str,
    collection_name: str = NEGATIVE_REVIEWS_COLLECTION,
    top_k: int = 5,
) -> dict[str, Any]:
    top_k = _safe_limit(top_k, default=5, minimum=1, maximum=10)
    is_valid_collection, requested_collection = _validate_collection(collection_name)
    if not is_valid_collection:
        return _tool_payload(
            "generate_grounded_summary_tool",
            status="error",
            data={
                "query": query,
                "collection_name": requested_collection,
                "top_k": top_k,
                "summary": {},
                "external_api_called": False,
                "allowed_collections": sorted(ALLOWED_COLLECTIONS),
            },
            warnings=["Invalid collection_name. Use ola_all_reviews or ola_negative_reviews."],
            limitations=["No RAG summary was attempted because collection validation failed."],
            source_files=["src/rag_pipeline.py"],
        )

    try:
        from .rag_pipeline import run_grounded_rag_summary

        result = run_grounded_rag_summary(
            query=query,
            collection_name=collection_name,
            top_k=top_k,
            generation_mode="mock",
        )
        summary = result.get("summary", {})
        return _tool_payload(
            "generate_grounded_summary_tool",
            data={
                "query": query,
                "collection_name": collection_name,
                "top_k": top_k,
                "summary": summary,
                "retrieved_reviews": result.get("retrieved_reviews", []),
                "evidence_used": summary.get("evidence_used", []),
                "limitations": summary.get("limitations", []),
                "warnings": summary.get("warnings", []),
                "grounding_checks": summary.get("grounding_checks", {}),
                "external_api_called": bool(summary.get("external_api_called", False)),
            },
            warnings=list(summary.get("warnings", [])),
            limitations=list(summary.get("limitations", []))
            + ["Tool Router summary uses mock mode by default and does not call external APIs."],
            source_files=["src/rag_pipeline.py", "src/llm_summarizer.py", "src/rag_engine.py"],
        )
    except Exception as exc:
        return _tool_payload(
            "generate_grounded_summary_tool",
            status="warning",
            data={
                "query": query,
                "collection_name": collection_name,
                "top_k": top_k,
                "summary": {},
                "retrieved_reviews": [],
                "evidence_used": [],
                "limitations": ["Vectorstore or local retrieval dependencies may be missing."],
                "warnings": [str(exc)],
                "grounding_checks": {"external_api_called": False},
                "external_api_called": False,
            },
            warnings=[f"Mock grounded summary could not run locally: {exc}"],
            limitations=[
                "No external API was called.",
                "No summary or review evidence was fabricated.",
            ],
            source_files=["src/rag_pipeline.py", "src/llm_summarizer.py", "src/rag_engine.py"],
        )


def get_project_limitations_tool() -> dict[str, Any]:
    return _tool_payload(
        "get_project_limitations_tool",
        data={
            "current_checkpoint": DEFAULT_CHECKPOINT,
            "boundaries": [
                "This is a local Streamlit Dashboard / RAG Demo checkpoint, not a production system.",
                "The project is not cloud deployed.",
                (
                    "The current checkpoint is Phase 7.6.3 Agent Orchestrator Evaluation + "
                    "Checkpoint Consistency Fix; it is not a full Agent upgrade."
                ),
                "The Tool Router is rule-based, not LangChain / LangGraph, and does not use LLM semantic routing.",
                "Mock mode is the default safe mode.",
                "API mode requires explicit user confirmation in the UI.",
                "DeepSeek validation is a 3-query smoke validation, not a complete benchmark.",
                "Retrieval evaluation is weakly supervised.",
                "Summary quality guard is a lightweight engineering guard.",
                "Public repository releases exclude selected local artifacts such as model weights, vectorstore files, raw data, local caches, and local credentials.",
            ]
        },
        limitations=[
            "Tool Router uses rule-based intent detection.",
            "Tool Router should not be described as a production-grade Agent.",
        ],
        source_files=["README.md", "PROJECT_STATE.md", "NEXT_PHASE_PLAN.md"],
    )
