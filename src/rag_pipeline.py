from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Any, Callable

try:
    from .build_vectorstore import ALL_REVIEWS_COLLECTION
    from .config import API_SUMMARY_EXAMPLES_JSON_PATH, LLM_SUMMARY_REPORT_ZH_PATH, RAG_SUMMARY_EXAMPLES_JSON_PATH
    from .llm_summarizer import (
        save_grounded_summary_metrics,
        save_openai_compatible_api_metrics,
        summarize_reviews,
        write_llm_summary_report_zh,
    )
    from .rag_engine import query_reviews
except ImportError:
    from build_vectorstore import ALL_REVIEWS_COLLECTION
    from config import API_SUMMARY_EXAMPLES_JSON_PATH, LLM_SUMMARY_REPORT_ZH_PATH, RAG_SUMMARY_EXAMPLES_JSON_PATH
    from llm_summarizer import (
        save_grounded_summary_metrics,
        save_openai_compatible_api_metrics,
        summarize_reviews,
        write_llm_summary_report_zh,
    )
    from rag_engine import query_reviews


RetrievalFn = Callable[..., list[dict[str, Any]]]
SummarizerFn = Callable[..., dict[str, Any]]

PHASE6_EXAMPLE_QUERIES = [
    {
        "query": "driver cancelled my ride",
        "collection_name": ALL_REVIEWS_COLLECTION,
        "top_k": 5,
        "scenario": "driver cancellation",
    },
    {
        "query": "refund payment issue extra charge",
        "collection_name": ALL_REVIEWS_COLLECTION,
        "top_k": 5,
        "scenario": "refund / payment",
    },
    {
        "query": "app login not working booking issue",
        "collection_name": ALL_REVIEWS_COLLECTION,
        "top_k": 5,
        "scenario": "app login / app not working",
    },
    {
        "query": "customer support no response",
        "collection_name": ALL_REVIEWS_COLLECTION,
        "top_k": 5,
        "scenario": "customer support",
    },
    {
        "query": "good smooth ride experience",
        "collection_name": ALL_REVIEWS_COLLECTION,
        "top_k": 5,
        "scenario": "positive experience",
    },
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


def run_grounded_rag_summary(
    query: str,
    collection_name: str = ALL_REVIEWS_COLLECTION,
    top_k: int = 5,
    filters: dict[str, Any] | None = None,
    generation_mode: str = "mock",
    retrieval_fn: RetrievalFn | None = None,
    summarizer_fn: SummarizerFn = summarize_reviews,
    summarizer_kwargs: dict[str, Any] | None = None,
) -> dict[str, Any]:
    active_retrieval_fn = retrieval_fn or query_reviews
    retrieved_reviews = active_retrieval_fn(query, collection_name=collection_name, top_k=top_k, filters=filters)
    summary = summarizer_fn(query, retrieved_reviews, mode=generation_mode, **(summarizer_kwargs or {}))
    result = {
        "query": query,
        "collection_name": collection_name,
        "top_k": top_k,
        "retrieved_reviews": retrieved_reviews,
        "summary": summary,
        "generation_mode": summary.get("generation_mode", generation_mode),
        "limitations": summary.get("limitations", []),
        "warnings": summary.get("warnings", []),
    }
    return _json_ready(result)


def flatten_summary_example(example: dict[str, Any]) -> dict[str, Any]:
    summary = example.get("summary", {})
    return {
        "query": example.get("query", ""),
        "collection_name": example.get("collection_name", ""),
        "top_k": example.get("top_k", 0),
        "retrieved_reviews": example.get("retrieved_reviews", []),
        "generated_summary": summary.get("generated_summary", ""),
        "evidence_used": summary.get("evidence_used", []),
        "limitations": summary.get("limitations", []),
        "warnings": summary.get("warnings", []),
        "grounding_checks": summary.get("grounding_checks", {}),
        "generation_mode": summary.get("generation_mode", example.get("generation_mode", "")),
        "api_source": summary.get("api_source", ""),
        "external_api_called": summary.get("external_api_called", False),
        "summary": summary,
    }


def build_grounded_summary_payload(examples: list[dict[str, Any]]) -> dict[str, Any]:
    flattened_examples = [flatten_summary_example(example) for example in examples]
    payload = {
        "phase": "Phase 6",
        "revision": "Phase 6.1",
        "stage_name": "Grounded RAG Summary Layer",
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "generation_mode": "mock",
        "api_called": False,
        "example_count": len(flattened_examples),
        "example_queries": [example.get("query", "") for example in flattened_examples],
        "examples": flattened_examples,
        "outputs": {
            "examples_json": str(RAG_SUMMARY_EXAMPLES_JSON_PATH),
            "report_zh": str(LLM_SUMMARY_REPORT_ZH_PATH),
        },
        "boundaries": {
            "agent_completed": False,
            "streamlit_dashboard_completed": False,
            "external_api_called": False,
            "vectorstore_rebuilt": False,
            "embedding_model_changed": False,
        },
        "summary_logic": {
            "sentiment_tone": "majority sentiment decides positive / negative / mixed / unclear wording",
            "representative_evidence": "representative review prefers the dominant sentiment before falling back to top-ranked evidence",
            "topic_metadata": "empty and unknown topic labels are ignored when selecting the main topic",
        },
    }
    return _json_ready(payload)


def write_rag_summary_examples(
    payload: dict[str, Any],
    output_path: str | Path = RAG_SUMMARY_EXAMPLES_JSON_PATH,
) -> None:
    Path(output_path).write_text(json.dumps(_json_ready(payload), ensure_ascii=False, indent=2), encoding="utf-8")


def write_api_summary_examples(
    payload: dict[str, Any],
    output_path: str | Path = API_SUMMARY_EXAMPLES_JSON_PATH,
) -> None:
    Path(output_path).write_text(json.dumps(_json_ready(payload), ensure_ascii=False, indent=2), encoding="utf-8")


def _build_fake_api_client(retrieved_reviews: list[dict[str, Any]]):
    def fake_api_client(messages: list[dict[str, str]], config: dict[str, Any]) -> str:
        evidence_ids = [str(review.get("review_id", "")) for review in retrieved_reviews[:2] if review.get("review_id")]
        return json.dumps(
            {
                "generated_summary": (
                    "Fake-client API summary based only on provided evidence: "
                    + ", ".join(evidence_ids)
                ),
                "evidence_used": [{"review_id": review_id} for review_id in evidence_ids],
                "limitations": [
                    "This is a fake-client API example for testing the OpenAI-compatible code path.",
                    "It is not an external API call result.",
                ],
                "warnings": ["fake_client output; external_api_called=false"],
            },
            ensure_ascii=False,
        )

    return fake_api_client


def build_api_summary_payload(examples: list[dict[str, Any]]) -> dict[str, Any]:
    flattened_examples = [flatten_summary_example(example) for example in examples]
    payload = {
        "phase": "Phase 6.5",
        "stage_name": "OpenAI-compatible API Mode",
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "default_mode": "mock",
        "generation_mode": "api",
        "api_mode_supported": True,
        "external_api_called": False,
        "fake_client_tested": True,
        "fallback_to_mock_supported": True,
        "example_count": len(flattened_examples),
        "examples": flattened_examples,
        "outputs": {
            "api_examples_json": str(API_SUMMARY_EXAMPLES_JSON_PATH),
            "report_zh": str(LLM_SUMMARY_REPORT_ZH_PATH),
        },
        "boundaries": {
            "agent_completed": False,
            "streamlit_dashboard_completed": False,
            "external_api_called": False,
            "vectorstore_rebuilt": False,
            "embedding_model_changed": False,
            "hallucination_evaluation_completed": False,
        },
    }
    return _json_ready(payload)


def run_phase6_examples(
    example_queries: list[dict[str, Any]] | None = None,
    generation_mode: str = "mock",
) -> dict[str, Any]:
    examples = []
    for item in example_queries or PHASE6_EXAMPLE_QUERIES:
        examples.append(
            run_grounded_rag_summary(
                item["query"],
                collection_name=item.get("collection_name", ALL_REVIEWS_COLLECTION),
                top_k=int(item.get("top_k", 5)),
                generation_mode=generation_mode,
            )
        )

    payload = build_grounded_summary_payload(examples)
    write_rag_summary_examples(payload, RAG_SUMMARY_EXAMPLES_JSON_PATH)
    write_llm_summary_report_zh(payload, LLM_SUMMARY_REPORT_ZH_PATH)
    save_grounded_summary_metrics(
        {
            key: value
            for key, value in payload.items()
            if key not in {"examples"}
        }
        | {
            "examples": [
                {
                    "query": example["query"],
                    "collection_name": example["collection_name"],
                    "top_k": example["top_k"],
                    "generation_mode": example["generation_mode"],
                    "grounding_checks": example["grounding_checks"],
                    "evidence_used_count": len(example["evidence_used"]),
                }
                for example in payload["examples"]
            ]
        }
    )
    return payload


def run_phase6_5_fake_api_examples(
    example_queries: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    examples = []
    for item in example_queries or PHASE6_EXAMPLE_QUERIES[:2]:
        retrieved_reviews = query_reviews(
            item["query"],
            collection_name=item.get("collection_name", ALL_REVIEWS_COLLECTION),
            top_k=int(item.get("top_k", 5)),
        )
        fake_client = _build_fake_api_client(retrieved_reviews)
        summary = summarize_reviews(
            item["query"],
            retrieved_reviews,
            mode="api",
            api_client=fake_client,
            api_source="fake_client",
        )
        examples.append(
            {
                "query": item["query"],
                "collection_name": item.get("collection_name", ALL_REVIEWS_COLLECTION),
                "top_k": int(item.get("top_k", 5)),
                "retrieved_reviews": retrieved_reviews,
                "summary": summary,
                "generation_mode": summary.get("generation_mode", "api"),
                "limitations": summary.get("limitations", []),
                "warnings": summary.get("warnings", []),
            }
        )

    payload = build_api_summary_payload(examples)
    write_api_summary_examples(payload, API_SUMMARY_EXAMPLES_JSON_PATH)
    save_openai_compatible_api_metrics(
        {
            "phase": "Phase 6.5",
            "default_mode": "mock",
            "api_mode_supported": True,
            "external_api_called": False,
            "fake_client_tested": True,
            "fallback_to_mock_supported": True,
            "outputs": payload["outputs"],
            "example_count": payload["example_count"],
            "examples": [
                {
                    "query": example["query"],
                    "collection_name": example["collection_name"],
                    "top_k": example["top_k"],
                    "generation_mode": example["generation_mode"],
                    "api_source": example.get("api_source", ""),
                    "external_api_called": example.get("external_api_called", False),
                    "grounding_checks": example["grounding_checks"],
                }
                for example in payload["examples"]
            ],
        }
    )
    return payload


def main() -> None:
    payload = run_phase6_examples()
    print(json.dumps({"phase": payload["phase"], "example_count": payload["example_count"]}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
