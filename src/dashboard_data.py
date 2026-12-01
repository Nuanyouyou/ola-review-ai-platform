from __future__ import annotations

import ast
import json
from numbers import Number
from pathlib import Path
from typing import Any

import pandas as pd

try:
    from .config import (
        API_SUMMARY_EXAMPLES_JSON_PATH,
        LABELED_DATA_PATH,
        MODEL_METRICS_PATH,
        NEGATIVE_REVIEWS_WITH_TOPICS_PATH,
        REAL_API_SUMMARY_EXAMPLES_JSON_PATH,
        RETRIEVAL_EVALUATION_RESULTS_JSON_PATH,
        RAG_SUMMARY_EXAMPLES_JSON_PATH,
        SUMMARY_QUALITY_EVALUATION_RESULTS_JSON_PATH,
        TOPIC_SUMMARY_PATH,
    )
except ImportError:
    from config import (
        API_SUMMARY_EXAMPLES_JSON_PATH,
        LABELED_DATA_PATH,
        MODEL_METRICS_PATH,
        NEGATIVE_REVIEWS_WITH_TOPICS_PATH,
        REAL_API_SUMMARY_EXAMPLES_JSON_PATH,
        RETRIEVAL_EVALUATION_RESULTS_JSON_PATH,
        RAG_SUMMARY_EXAMPLES_JSON_PATH,
        SUMMARY_QUALITY_EVALUATION_RESULTS_JSON_PATH,
        TOPIC_SUMMARY_PATH,
    )


SENTIMENT_ORDER = ["negative", "neutral", "positive"]
CAPABILITY_CHECKPOINT = "Phase 7.6.3 Agent Orchestrator Evaluation + Checkpoint Consistency Fix"
CURRENT_PACKAGING_STAGE = (
    "Phase 7.7.1.3 Final Display Consistency Fix & Dashboard Freeze Approval Prep"
)
REQUIRED_PHASES = [
    "Phase 1 数据清洗与三分类标签",
    "Phase 2 TF-IDF baseline",
    "Phase 3 MiniLM embedding + Logistic Regression",
    "Phase 3.5 DistilBERT true fine-tuning",
    "Phase 3.6 negative vs positive 二分类对照",
    "Phase 4 negative topic clustering",
    "Phase 5 Chroma retrieval layer",
    "Phase 5.5 retrieval evaluation",
    "Phase 6 grounded summary layer",
    "Phase 6.1 mixed evidence mock summary fix",
    "Phase 6.5 OpenAI-compatible API mode",
    "Phase 6.6 summary quality guard",
    "Phase 6.7 real API small-sample validation",
    "Phase 6.7.1 mixed evidence prompt guard",
    "Phase 7 Streamlit Dashboard",
    "Phase 7.1 Dashboard smoke check and polish",
    "Phase 7.1.1 Dashboard DataFrame rendering bugfix",
    "Phase 7.2 Dashboard UI polish and display redesign",
    "Phase 7.3 Dashboard Product-style Redesign",
    "Phase 7.3.1 Dashboard runtime bugfix and layout tuning",
    "Phase 7.3.2 Dashboard nested expander bugfix and port update",
    "Phase 7.3.3 RAG Demo polish and evidence display cleanup",
    "Phase 7.4 Portfolio-ready checkpoint packaging",
    "Phase 7.4.1 GitHub release safety and final display check",
    "Phase 7.5.0 Minimal rule-based Tool Router backend",
    "Phase 7.5.1 Streamlit AI Analyst and Tool Router demo tab",
    "Phase 7.5.1.1 Dashboard terminology and readability cleanup",
    "Phase 7.5.2 Tool Router evaluation",
    "Phase 7.5.3 Router keyword tuning and error fix",
    "Phase 7.6.0 AI Analyst Agent Orchestrator feasibility review",
    "Phase 7.6.1 Lightweight single-turn AI Analyst Orchestrator backend",
    "Phase 7.6.2 Streamlit AI Analyst Orchestrator integration",
    CAPABILITY_CHECKPOINT,
    "Phase 7.7.0 Dashboard Truth Consistency & Release Readiness Gate",
    "Phase 7.7.1 Final Dashboard Polish + AI Analyst Layout Optimization + Final Screenshot Packaging",
    "Phase 7.7.1.1 Final Dashboard Visual Micro-polish & Freeze Gate",
    "Phase 7.7.1.2 RAG Evidence Layout Consistency & Final Freeze Recheck",
    CURRENT_PACKAGING_STAGE,
]
RETRIEVAL_CASE_DISPLAY_COLUMNS = [
    "query_id",
    "query",
    "collection_name",
    "precision_at_3",
    "precision_at_5",
    "hit_at_5",
    "mrr",
    "expected_sentiment",
]
NEUTRAL_BOTTLENECK_NOTE = (
    "neutral 类样本少且 rating=3 语义模糊，是三分类主要瓶颈；模型对比优先看 Macro F1，"
    "不要只看 Accuracy。"
)


def _warning(message: str, path: str | Path | None = None) -> str:
    return f"{message}: {path}" if path else message


def safe_read_json(path: str | Path) -> dict[str, Any]:
    file_path = Path(path)
    if not file_path.exists():
        return {"data": None, "warnings": [_warning("Missing JSON file", file_path)]}
    try:
        return {"data": json.loads(file_path.read_text(encoding="utf-8")), "warnings": []}
    except json.JSONDecodeError as exc:
        return {"data": None, "warnings": [_warning(f"JSON parse error: {exc}", file_path)]}
    except OSError as exc:
        return {"data": None, "warnings": [_warning(f"JSON read error: {exc}", file_path)]}


def safe_read_csv(path: str | Path) -> dict[str, Any]:
    file_path = Path(path)
    if not file_path.exists():
        return {"data": None, "warnings": [_warning("Missing CSV file", file_path)]}
    try:
        return {"data": pd.read_csv(file_path), "warnings": []}
    except (pd.errors.ParserError, UnicodeDecodeError, OSError) as exc:
        return {"data": None, "warnings": [_warning(f"CSV read error: {exc}", file_path)]}


def _float_or_none(value: Any) -> float | None:
    try:
        if value is None:
            return None
        return float(value)
    except (TypeError, ValueError):
        return None


def _json_ready(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): _json_ready(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_json_ready(item) for item in value]
    if hasattr(value, "item"):
        try:
            return value.item()
        except (TypeError, ValueError):
            pass
    return value


def _is_missing_display_value(value: Any) -> bool:
    if value is None:
        return True
    try:
        missing = pd.isna(value)
    except (TypeError, ValueError):
        return False
    if isinstance(missing, bool):
        return missing
    return False


def _stringify_display_value(value: Any) -> str:
    if _is_missing_display_value(value):
        return ""
    if isinstance(value, (dict, list, tuple, set)):
        try:
            return json.dumps(_json_ready(value), ensure_ascii=False, default=str)
        except (TypeError, ValueError):
            return str(value)
    try:
        return str(_json_ready(value))
    except Exception:
        return str(value)


def normalize_dataframe_for_streamlit(dataframe: pd.DataFrame | list[dict[str, Any]] | dict[str, Any]) -> pd.DataFrame:
    if isinstance(dataframe, dict):
        dataframe = pd.DataFrame([dataframe])
    elif isinstance(dataframe, list):
        dataframe = pd.DataFrame(dataframe)
    elif dataframe is None:
        dataframe = pd.DataFrame()

    normalized = dataframe.copy()
    for column in normalized.columns:
        series = normalized[column]
        if pd.api.types.is_numeric_dtype(series):
            continue

        values = list(series)
        non_missing_values = [value for value in values if not _is_missing_display_value(value)]
        all_numeric_scalars = bool(non_missing_values) and all(
            isinstance(value, Number) and not isinstance(value, bool) for value in non_missing_values
        )
        if all_numeric_scalars:
            normalized[column] = pd.to_numeric(series, errors="coerce")
        else:
            normalized[column] = series.map(_stringify_display_value).astype("string")

    return normalized


def _load_metrics() -> tuple[dict[str, Any], list[str]]:
    result = safe_read_json(MODEL_METRICS_PATH)
    return result["data"] or {}, list(result["warnings"])


def _compact_warning_payload(warnings: list[str]) -> dict[str, Any]:
    return {"warnings": warnings}


def load_sentiment_overview(path: str | Path = LABELED_DATA_PATH) -> dict[str, Any]:
    result = safe_read_csv(path)
    warnings = list(result["warnings"])
    dataframe = result["data"]
    if dataframe is None:
        return {
            "total_reviews": 0,
            "sentiment_counts": {label: 0 for label in SENTIMENT_ORDER},
            "sentiment_distribution": [],
            "neutral_bottleneck_note": NEUTRAL_BOTTLENECK_NOTE,
            "warnings": warnings,
        }

    counts = dataframe["sentiment_label"].value_counts().to_dict() if "sentiment_label" in dataframe else {}
    ordered_counts = {label: int(counts.get(label, 0)) for label in SENTIMENT_ORDER}
    total = int(len(dataframe))
    distribution = [
        {
            "sentiment": label,
            "count": count,
            "share": round(count / total, 4) if total else 0.0,
        }
        for label, count in ordered_counts.items()
    ]
    return {
        "total_reviews": total,
        "sentiment_counts": ordered_counts,
        "sentiment_distribution": distribution,
        "neutral_bottleneck_note": NEUTRAL_BOTTLENECK_NOTE,
        "warnings": warnings,
    }


def _best_binary_macro_f1(metrics: dict[str, Any]) -> float | None:
    binary_payload = metrics.get("binary_sentiment_experiment", {})
    best_model = binary_payload.get("best_model", {})
    if isinstance(best_model, dict) and best_model.get("macro_f1") is not None:
        return _float_or_none(best_model.get("macro_f1"))
    models = binary_payload.get("models", {})
    candidates: list[float] = []
    if isinstance(models, dict):
        for model_payload in models.values():
            if isinstance(model_payload, dict):
                score = _float_or_none(model_payload.get("macro_f1"))
                if score is not None:
                    candidates.append(score)
    return max(candidates) if candidates else 0.9215


def load_model_performance(path: str | Path = MODEL_METRICS_PATH) -> dict[str, Any]:
    metrics_result = safe_read_json(path)
    metrics = metrics_result["data"] or {}
    warnings = list(metrics_result["warnings"])

    best_model = metrics.get("best_model", {})
    rows = [
        {
            "phase": "Phase 2",
            "model": "TF-IDF Random Forest",
            "macro_f1": _float_or_none(best_model.get("macro_f1")) or 0.6073,
            "method_note": "TF-IDF baseline; best Phase 2 model selected by Macro F1.",
        },
        {
            "phase": "Phase 3",
            "model": "MiniLM embedding + Logistic Regression",
            "macro_f1": _float_or_none(
                metrics.get("embedding_models", {})
                .get("sentence_bert_logistic_regression", {})
                .get("macro_f1")
            )
            or 0.6163,
            "method_note": "MiniLM / Sentence-BERT embedding classification with Logistic Regression.",
        },
        {
            "phase": "Phase 3.5",
            "model": "DistilBERT true fine-tuning",
            "macro_f1": _float_or_none(
                metrics.get("finetuned_models", {}).get("distilbert", {}).get("macro_f1")
            )
            or 0.6485,
            "method_note": "DistilBERT true fine-tuning with a custom PyTorch training loop.",
        },
        {
            "phase": "Phase 3.6",
            "model": "Negative vs Positive TF-IDF + Logistic Regression",
            "macro_f1": _best_binary_macro_f1(metrics) or 0.9215,
            "method_note": "Binary negative vs positive control experiment; neutral removed.",
        },
    ]
    return {
        "rows": rows,
        "selection_metric": "Macro F1",
        "neutral_bottleneck_note": NEUTRAL_BOTTLENECK_NOTE,
        "warnings": warnings,
    }


def _parse_representative_reviews(value: Any) -> list[str]:
    if isinstance(value, list):
        return [str(item) for item in value]
    text = str(value or "").strip()
    if not text:
        return []
    try:
        parsed = ast.literal_eval(text)
        if isinstance(parsed, list):
            return [str(item) for item in parsed]
    except (ValueError, SyntaxError):
        pass
    return [part.strip() for part in text.split("||") if part.strip()] or [text]


def _looks_like_noisy_topic_name(topic_name: Any) -> bool:
    text = str(topic_name or "").strip()
    lowered = text.lower()
    if "hai /" in lowered:
        return True
    return any(ord(char) in {185, 190} for char in text)


def clean_topic_display_name(topic_id: Any, topic_name: Any) -> str:
    raw_name = str(topic_name or "").strip()
    try:
        topic_number = int(topic_id)
    except (TypeError, ValueError):
        topic_number = topic_id if topic_id not in (None, "") else "unknown"
    if _looks_like_noisy_topic_name(raw_name):
        return f"Topic {topic_number}: noisy / mixed-language complaints"
    return raw_name or f"Topic {topic_number}: unnamed topic"


def load_topic_summary(path: str | Path = TOPIC_SUMMARY_PATH) -> dict[str, Any]:
    result = safe_read_csv(path)
    dataframe = result["data"]
    warnings = list(result["warnings"])
    if dataframe is None:
        return {"negative_review_count": 0, "kmeans_k": 0, "topics": [], "warnings": warnings}

    topics: list[dict[str, Any]] = []
    for row in dataframe.to_dict(orient="records"):
        topic_id = int(row.get("topic_id", 0))
        topic_name = str(row.get("topic_name", ""))
        item = {
            "topic_id": topic_id,
            "topic_name": topic_name,
            "topic_original_name": topic_name,
            "topic_display_name": clean_topic_display_name(topic_id, topic_name),
            "topic_size": int(row.get("topic_size", 0)),
            "topic_share": _float_or_none(row.get("topic_share")) or 0.0,
            "top_keywords": str(row.get("top_keywords", "")),
            "representative_reviews": _parse_representative_reviews(row.get("representative_reviews")),
        }
        topics.append(item)
    return {
        "negative_review_count": 1888,
        "kmeans_k": len(topics),
        "topics": sorted(topics, key=lambda item: item["topic_size"], reverse=True),
        "taxonomy_note": "Topic clustering is exploratory analysis, not a human-labeled gold taxonomy.",
        "warnings": warnings,
    }


def load_retrieval_metrics(path: str | Path = MODEL_METRICS_PATH) -> dict[str, Any]:
    result = safe_read_json(path)
    metrics = result["data"] or {}
    warnings = list(result["warnings"])
    retrieval_payload = metrics.get("rag_retrieval_evaluation", {})
    success_cases = retrieval_payload.get("success_cases", [])
    low_score_cases = retrieval_payload.get("low_score_cases", [])
    return {
        "metrics_by_collection": retrieval_payload.get("metrics_by_collection", {}),
        "query_summaries": retrieval_payload.get("query_summaries", []),
        "success_cases": success_cases,
        "success_case_display_rows": [
            {column: case.get(column, "") for column in RETRIEVAL_CASE_DISPLAY_COLUMNS}
            for case in success_cases
        ],
        "low_score_cases": low_score_cases,
        "low_score_case_display_rows": [
            {column: case.get(column, "") for column in RETRIEVAL_CASE_DISPLAY_COLUMNS if column in case}
            for case in low_score_cases
        ],
        "evaluated_collections": retrieval_payload.get("evaluated_collections", []),
        "evaluation_note": (
            "This is weakly supervised retrieval evaluation based on expected sentiment/keywords/topic metadata; "
            "it is not a human-labeled gold relevance benchmark."
        ),
        "warnings": warnings,
    }


def load_summary_quality_metrics(path: str | Path = SUMMARY_QUALITY_EVALUATION_RESULTS_JSON_PATH) -> dict[str, Any]:
    result = safe_read_json(path)
    payload = result["data"] or {}
    metric_keys = [
        "total_examples",
        "citation_validity_rate",
        "schema_consistency_rate",
        "unsupported_claim_rate",
        "invalid_evidence_id_count",
        "parse_error_case_count",
        "fallback_case_count",
        "mixed_evidence_case_count",
        "mixed_evidence_warning_coverage",
        "positive_query_ranking_risk_cases",
    ]
    return {
        "evaluation_type": payload.get("evaluation_type", "lightweight_engineering_guard"),
        "is_gold_benchmark": bool(payload.get("is_gold_benchmark", False)),
        "is_full_hallucination_evaluation": bool(payload.get("is_full_hallucination_evaluation", False)),
        "metrics": {key: payload.get(key) for key in metric_keys if key in payload},
        "per_example_results": payload.get("per_example_results", []),
        "warnings": list(result["warnings"]),
    }


def load_real_api_validation(path: str | Path = REAL_API_SUMMARY_EXAMPLES_JSON_PATH) -> dict[str, Any]:
    result = safe_read_json(path)
    payload = result["data"] or {}
    return {
        "phase": payload.get("phase", "Phase 6.7"),
        "revision": payload.get("revision", ""),
        "provider": payload.get("provider", ""),
        "base_url": payload.get("base_url", ""),
        "model": payload.get("model", ""),
        "api_key_present": bool(payload.get("api_key_present", False)),
        "external_api_called": bool(payload.get("external_api_called", False)),
        "num_queries": int(payload.get("num_queries", 0) or 0),
        "requested_queries": payload.get("requested_queries", []),
        "quality_guard_summary": payload.get("quality_guard_summary", {}),
        "examples": payload.get("examples", []),
        "validation_note": (
            "Phase 6.7 is a 3-query real API smoke validation, not a broad RAG benchmark or manual evaluation."
        ),
        "warnings": list(result["warnings"]),
    }


def load_example_payloads() -> dict[str, Any]:
    rag = safe_read_json(RAG_SUMMARY_EXAMPLES_JSON_PATH)
    api = safe_read_json(API_SUMMARY_EXAMPLES_JSON_PATH)
    retrieval = safe_read_json(RETRIEVAL_EVALUATION_RESULTS_JSON_PATH)
    warnings = list(rag["warnings"]) + list(api["warnings"]) + list(retrieval["warnings"])
    return {
        "rag_summary_examples": (rag["data"] or {}).get("examples", []),
        "api_summary_examples": (api["data"] or {}).get("examples", []),
        "retrieval_results": retrieval["data"] or [],
        "warnings": warnings,
    }


def load_dashboard_snapshot() -> dict[str, Any]:
    snapshot = {
        "project": {
            "title": "Ola 用户体验智能分析平台",
            "completed_phases": REQUIRED_PHASES,
            "capability_checkpoint": CAPABILITY_CHECKPOINT,
            "current_packaging_stage": CURRENT_PACKAGING_STAGE,
            "current_phase": CURRENT_PACKAGING_STAGE,
            "boundary_note": (
                "Dashboard is a local interview/demo interface with a deterministic rule-based Tool Router and "
                "a lightweight single-turn AI Analyst Orchestrator. It is not a full Agent, cloud deployment, "
                "production system, or full manual benchmark; it has no multi-turn memory, planner, autonomous "
                "loop, LangChain, or LangGraph runtime."
            ),
        },
        "sentiment": load_sentiment_overview(),
        "model_performance": load_model_performance(),
        "topics": load_topic_summary(),
        "retrieval": load_retrieval_metrics(),
        "summary_quality": load_summary_quality_metrics(),
        "real_api_validation": load_real_api_validation(),
        "examples": load_example_payloads(),
    }
    warnings: list[str] = []
    for value in snapshot.values():
        if isinstance(value, dict):
            warnings.extend(value.get("warnings", []))
    snapshot["warnings"] = warnings
    return _json_ready(snapshot)
