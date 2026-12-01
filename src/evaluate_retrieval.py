from __future__ import annotations

import csv
import json
import platform
from copy import deepcopy
from datetime import datetime
from pathlib import Path
from typing import Any

try:
    from .build_vectorstore import ALL_REVIEWS_COLLECTION, NEGATIVE_REVIEWS_COLLECTION
    from .config import (
        MODEL_METRICS_PATH,
        RETRIEVAL_EVAL_QUERIES_PATH,
        RETRIEVAL_EVALUATION_REPORT_ZH_PATH,
        RETRIEVAL_EVALUATION_RESULTS_CSV_PATH,
        RETRIEVAL_EVALUATION_RESULTS_JSON_PATH,
    )
    from .rag_engine import query_reviews
    from .train_baseline_models import _json_ready
except ImportError:
    from build_vectorstore import ALL_REVIEWS_COLLECTION, NEGATIVE_REVIEWS_COLLECTION
    from config import (
        MODEL_METRICS_PATH,
        RETRIEVAL_EVAL_QUERIES_PATH,
        RETRIEVAL_EVALUATION_REPORT_ZH_PATH,
        RETRIEVAL_EVALUATION_RESULTS_CSV_PATH,
        RETRIEVAL_EVALUATION_RESULTS_JSON_PATH,
    )
    from rag_engine import query_reviews
    from train_baseline_models import _json_ready


EVALUATED_COLLECTIONS = [ALL_REVIEWS_COLLECTION, NEGATIVE_REVIEWS_COLLECTION]
TOP_K = 5
DETAIL_OUTPUT_FIELDS = [
    "query_id",
    "query",
    "collection_name",
    "rank",
    "review_id",
    "review_description",
    "sentiment_label",
    "rating",
    "topic_id",
    "topic_name",
    "distance",
    "similarity",
    "expected_sentiment",
    "expected_keywords",
    "expected_topic_keywords",
    "is_relevant",
    "match_level",
    "relevance_reason",
]


def load_retrieval_eval_queries(path: Path = RETRIEVAL_EVAL_QUERIES_PATH) -> list[dict[str, Any]]:
    queries = json.loads(Path(path).read_text(encoding="utf-8"))
    if not 15 <= len(queries) <= 20:
        raise ValueError("Retrieval evaluation query set must contain 15 to 20 queries.")

    required_fields = {
        "query_id",
        "query",
        "expected_sentiment",
        "expected_keywords",
        "expected_topic_keywords",
        "applicable_collections",
    }
    seen_query_ids = set()
    for query in queries:
        missing_fields = required_fields.difference(query)
        if missing_fields:
            raise ValueError(f"Query {query.get('query_id', '<missing>')} missing fields: {sorted(missing_fields)}")
        if query["query_id"] in seen_query_ids:
            raise ValueError(f"Duplicate query_id: {query['query_id']}")
        seen_query_ids.add(query["query_id"])
        if not query["applicable_collections"]:
            raise ValueError(f"Query {query['query_id']} must declare applicable_collections.")
    return queries


def _normalize_text(value: Any) -> str:
    return str(value or "").lower()


def _matched_terms(terms: list[str], text: str) -> list[str]:
    return [term for term in terms if _normalize_text(term) and _normalize_text(term) in text]


def evaluate_result_relevance(
    query: dict[str, Any],
    result: dict[str, Any],
    collection_name: str,
) -> dict[str, Any]:
    applicable_collections = set(query.get("applicable_collections", []))
    if collection_name not in applicable_collections:
        return {
            "is_relevant": False,
            "match_level": "scope_mismatch",
            "relevance_reason": "collection scope mismatch: query is not intended for this collection",
        }

    expected_sentiment = query.get("expected_sentiment", "")
    actual_sentiment = result.get("sentiment_label", "")
    sentiment_match = bool(expected_sentiment) and actual_sentiment == expected_sentiment
    combined_text = " ".join(
        [
            _normalize_text(result.get("review_description", "")),
            _normalize_text(result.get("topic_name", "")),
            _normalize_text(result.get("topic_id", "")),
            _normalize_text(result.get("rating", "")),
            _normalize_text(result.get("sentiment_label", "")),
        ]
    )
    keyword_matches = _matched_terms(query.get("expected_keywords", []), combined_text)
    topic_matches = _matched_terms(query.get("expected_topic_keywords", []), combined_text)
    has_topic_or_keyword = bool(keyword_matches or topic_matches)

    if sentiment_match and has_topic_or_keyword:
        return {
            "is_relevant": True,
            "match_level": "strong_match",
            "relevance_reason": (
                "sentiment matched; "
                f"keyword_matches={keyword_matches}; topic_keyword_matches={topic_matches}"
            ),
        }
    if sentiment_match or has_topic_or_keyword:
        return {
            "is_relevant": False,
            "match_level": "weak_match",
            "relevance_reason": (
                f"sentiment_match={sentiment_match}; "
                f"keyword_matches={keyword_matches}; topic_keyword_matches={topic_matches}"
            ),
        }
    return {
        "is_relevant": False,
        "match_level": "not_relevant",
        "relevance_reason": "sentiment and topic/keyword evidence did not match expected weak labels",
    }


def filter_queries_for_metric_scope(
    queries: list[dict[str, Any]],
    collection_name: str,
    scope: str,
) -> list[dict[str, Any]]:
    if scope == "all":
        return list(queries)
    if scope == "suitable":
        return [query for query in queries if collection_name in query.get("applicable_collections", [])]
    if scope == "complaint_only":
        return [
            query
            for query in queries
            if collection_name in query.get("applicable_collections", [])
            and query.get("expected_sentiment") == "negative"
        ]
    raise ValueError(f"Unsupported metric scope: {scope}")


def _query_metric_rows(details: list[dict[str, Any]], query_id: str, collection_name: str) -> list[dict[str, Any]]:
    return sorted(
        [
            row
            for row in details
            if row.get("query_id") == query_id and row.get("collection_name") == collection_name
        ],
        key=lambda row: int(row.get("rank", 0)),
    )


def _per_query_metrics(rows: list[dict[str, Any]]) -> dict[str, float]:
    relevant_ranks = [int(row["rank"]) for row in rows if row.get("is_relevant")]
    first_relevant_rank = min(relevant_ranks) if relevant_ranks else 0
    return {
        "precision_at_3": sum(1 for rank in relevant_ranks if rank <= 3) / 3,
        "precision_at_5": sum(1 for rank in relevant_ranks if rank <= 5) / 5,
        "hit_at_5": 1.0 if first_relevant_rank and first_relevant_rank <= 5 else 0.0,
        "mrr": (1.0 / first_relevant_rank) if first_relevant_rank else 0.0,
    }


def summarize_collection_metrics(
    details: list[dict[str, Any]],
    queries: list[dict[str, Any]],
    collection_name: str,
    suitable_only: bool = False,
    scope: str | None = None,
) -> dict[str, Any]:
    metric_scope = scope or ("suitable" if suitable_only else "all")
    scoped_queries = filter_queries_for_metric_scope(queries, collection_name, metric_scope)
    if not scoped_queries:
        return {
            "query_count": 0,
            "precision_at_3": 0.0,
            "precision_at_5": 0.0,
            "hit_at_5": 0.0,
            "mrr": 0.0,
        }

    per_query_values = []
    for query in scoped_queries:
        rows = _query_metric_rows(details, query["query_id"], collection_name)
        per_query_values.append(_per_query_metrics(rows))

    return {
        "query_count": len(scoped_queries),
        "precision_at_3": sum(item["precision_at_3"] for item in per_query_values) / len(scoped_queries),
        "precision_at_5": sum(item["precision_at_5"] for item in per_query_values) / len(scoped_queries),
        "hit_at_5": sum(item["hit_at_5"] for item in per_query_values) / len(scoped_queries),
        "mrr": sum(item["mrr"] for item in per_query_values) / len(scoped_queries),
    }


def build_detail_row(
    query: dict[str, Any],
    result: dict[str, Any],
    collection_name: str,
    rank: int,
) -> dict[str, Any]:
    relevance = evaluate_result_relevance(query, result, collection_name)
    row = {
        "query_id": query["query_id"],
        "query": query["query"],
        "collection_name": collection_name,
        "rank": rank,
        "review_id": result.get("review_id", ""),
        "review_description": result.get("review_description", ""),
        "sentiment_label": result.get("sentiment_label", ""),
        "rating": result.get("rating", ""),
        "topic_id": result.get("topic_id", ""),
        "topic_name": result.get("topic_name", ""),
        "distance": result.get("distance"),
        "similarity": result.get("similarity"),
        "expected_sentiment": query.get("expected_sentiment", ""),
        "expected_keywords": query.get("expected_keywords", []),
        "expected_topic_keywords": query.get("expected_topic_keywords", []),
    }
    row.update(relevance)
    return row


def evaluate_queries(
    queries: list[dict[str, Any]],
    collections: list[str] | None = None,
    top_k: int = TOP_K,
) -> list[dict[str, Any]]:
    details = []
    for collection_name in collections or EVALUATED_COLLECTIONS:
        for query in queries:
            results = query_reviews(query["query"], collection_name=collection_name, top_k=top_k)
            for rank, result in enumerate(results, start=1):
                details.append(build_detail_row(query, result, collection_name, rank))
    return details


def build_query_summaries(details: list[dict[str, Any]], queries: list[dict[str, Any]]) -> list[dict[str, Any]]:
    summaries = []
    query_lookup = {query["query_id"]: query for query in queries}
    for collection_name in EVALUATED_COLLECTIONS:
        for query in queries:
            rows = _query_metric_rows(details, query["query_id"], collection_name)
            metrics = _per_query_metrics(rows)
            is_applicable = collection_name in query.get("applicable_collections", [])
            failure_reason = ""
            if not is_applicable:
                failure_reason = "collection scope mismatch"
            elif metrics["hit_at_5"] == 0:
                match_levels = {row.get("match_level") for row in rows}
                if "weak_match" in match_levels:
                    failure_reason = "only weak matches found under strong-match relevance rule"
                else:
                    failure_reason = "no strong sentiment and topic/keyword match in top 5"
            summaries.append(
                {
                    "query_id": query["query_id"],
                    "query": query["query"],
                    "collection_name": collection_name,
                    "is_applicable": is_applicable,
                    "precision_at_3": metrics["precision_at_3"],
                    "precision_at_5": metrics["precision_at_5"],
                    "hit_at_5": metrics["hit_at_5"],
                    "mrr": metrics["mrr"],
                    "expected_sentiment": query_lookup[query["query_id"]].get("expected_sentiment"),
                    "top_results": rows[:TOP_K],
                    "failure_reason": failure_reason,
                }
            )
    return summaries


def build_success_and_low_score_cases(query_summaries: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    applicable = [summary for summary in query_summaries if summary["is_applicable"]]
    success_cases = sorted(
        [summary for summary in applicable if summary["hit_at_5"] >= 1.0],
        key=lambda item: (-item["mrr"], item["collection_name"], item["query_id"]),
    )[:6]
    low_score_cases = sorted(
        [summary for summary in applicable if summary["hit_at_5"] == 0.0],
        key=lambda item: (item["collection_name"], item["query_id"]),
    )[:8]
    return success_cases, low_score_cases


def build_evaluation_payload(
    details: list[dict[str, Any]],
    queries: list[dict[str, Any]],
) -> dict[str, Any]:
    metrics_by_collection = {}
    for collection_name in EVALUATED_COLLECTIONS:
        metrics_by_collection[collection_name] = {
            "all_queries": summarize_collection_metrics(details, queries, collection_name, scope="all"),
            "suitable_queries": summarize_collection_metrics(details, queries, collection_name, scope="suitable"),
        }
        if collection_name == NEGATIVE_REVIEWS_COLLECTION:
            metrics_by_collection[collection_name]["complaint_only_queries"] = summarize_collection_metrics(
                details,
                queries,
                collection_name,
                scope="complaint_only",
            )

    query_summaries = build_query_summaries(details, queries)
    success_cases, low_score_cases = build_success_and_low_score_cases(query_summaries)
    return {
        "phase": "Phase 5.5",
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "python_version": platform.python_version(),
        "evaluation_type": "weak_supervision_retrieval_evaluation",
        "relevance_rule": (
            "Precision@K, Hit@K, and MRR use strong_match as relevant. "
            "weak_match is retained for analysis but not counted as relevant."
        ),
        "query_count": len(queries),
        "evaluated_collections": list(EVALUATED_COLLECTIONS),
        "metrics_by_collection": metrics_by_collection,
        "query_summaries": query_summaries,
        "success_cases": success_cases,
        "low_score_cases": low_score_cases,
        "details": details,
        "outputs": {
            "query_set": str(RETRIEVAL_EVAL_QUERIES_PATH),
            "report_zh": str(RETRIEVAL_EVALUATION_REPORT_ZH_PATH),
            "results_json": str(RETRIEVAL_EVALUATION_RESULTS_JSON_PATH),
            "results_csv": str(RETRIEVAL_EVALUATION_RESULTS_CSV_PATH),
        },
        "scope_note": (
            "Retrieval evaluation only; no LLM answer generation, no complete RAG, "
            "no Prompt Engineering, no Agent, and no Streamlit Dashboard."
        ),
    }


def _format_metric_line(metrics: dict[str, Any]) -> str:
    return (
        f"query_count={metrics.get('query_count', 0)}, "
        f"Precision@3={metrics.get('precision_at_3', 0):.4f}, "
        f"Precision@5={metrics.get('precision_at_5', 0):.4f}, "
        f"Hit@5={metrics.get('hit_at_5', 0):.4f}, "
        f"MRR={metrics.get('mrr', 0):.4f}"
    )


def _short_review(text: Any, limit: int = 180) -> str:
    value = str(text or "").replace("\n", " ").strip()
    return value if len(value) <= limit else value[: limit - 3] + "..."


def write_retrieval_evaluation_report_zh(
    payload: dict[str, Any],
    output_path: Path = RETRIEVAL_EVALUATION_REPORT_ZH_PATH,
) -> None:
    lines = [
        "# Phase 5.5 RAG 检索质量评估报告",
        "",
        "## 阶段范围",
        "",
        "当前是弱监督 retrieval evaluation，用于检查 Chroma 检索层是否能召回相关真实评论。",
        "这不是人工标注 gold relevance benchmark，不能伪装成严格 IR 评估结论。",
        "Precision@K、Hit@K、MRR 以 strong match 作为 relevant；weak match 会保留用于误差分析，但不计入主要相关结果。",
        "",
        "- 当前没有完成 LLM answer generation。",
        "- 当前没有完成完整 RAG。",
        "- 当前没有完成 Agent。",
        "- 当前没有完成 Streamlit Dashboard。",
        "",
        "## 总体指标",
        "",
    ]

    for collection_name, collection_metrics in payload.get("metrics_by_collection", {}).items():
        lines.extend([f"### {collection_name}", ""])
        lines.append(f"- all queries overall metrics: {_format_metric_line(collection_metrics['all_queries'])}")
        lines.append(f"- suitable queries metrics: {_format_metric_line(collection_metrics['suitable_queries'])}")
        if "complaint_only_queries" in collection_metrics:
            lines.append(
                f"- complaint-only / negative-query subset metrics: "
                f"{_format_metric_line(collection_metrics['complaint_only_queries'])}"
            )
        lines.append("")

    lines.extend(
        [
            "## 高分结果的解释与局限",
            "",
            "`ola_negative_reviews` 在 suitable queries 和 complaint-only / negative-query subset 上达到 1.0000，说明当前负面投诉 query set 与 `ola_negative_reviews` 的 collection scope 高度一致：这些 query 大多直接围绕 driver cancellation、refund/payment、app login、customer support、worst app 等负面主题，且 collection 本身只包含 negative 评论。",
            "",
            "因此，这个高分结果更适合解释为：在当前固定 query set 与当前负面主题范围内，Chroma 检索层可以稳定召回相关真实评论。它不能代表开放域用户问题上的严格泛化能力，也不能说明后续任意用户问题都能被同等质量地召回。",
            "",
            "本评估仍然是弱监督 retrieval evaluation，不是人工标注 gold relevance benchmark。相关性判断依赖 `expected_sentiment`、关键词、topic keyword 和 metadata，可能高估简单关键词匹配 query，也可能低估语义相关但没有命中弱监督关键词的结果。",
            "",
        ]
    )

    lines.extend(["## 每个 Query 的 Top-k 摘要", ""])
    for summary in payload.get("query_summaries", []):
        applicability = "适用" if summary.get("is_applicable") else "collection scope mismatch"
        lines.extend(
            [
                f"### {summary['query_id']} | {summary['collection_name']}",
                "",
                f"- query: {summary['query']}",
                f"- applicability: {applicability}",
                (
                    f"- metrics: Precision@3={summary.get('precision_at_3', 0):.4f}, "
                    f"Precision@5={summary.get('precision_at_5', 0):.4f}, "
                    f"Hit@5={summary.get('hit_at_5', 0):.4f}, MRR={summary.get('mrr', 0):.4f}"
                ),
            ]
        )
        if summary.get("failure_reason"):
            lines.append(f"- failure_reason: {summary['failure_reason']}")
        for result in summary.get("top_results", [])[:TOP_K]:
            lines.append(
                f"  - rank={result.get('rank')}, review_id={result.get('review_id')}, "
                f"sentiment={result.get('sentiment_label')}, topic={result.get('topic_name')}, "
                f"match={result.get('match_level')}, relevant={result.get('is_relevant')}: "
                f"{_short_review(result.get('review_description'))}"
            )
        lines.append("")

    lines.extend(["## 成功案例", ""])
    for case in payload.get("success_cases", []):
        top_result = case.get("top_results", [{}])[0]
        lines.append(
            f"- {case['collection_name']} / {case['query_id']}：Top result 为 "
            f"{top_result.get('match_level')}，{_short_review(top_result.get('review_description'))}"
        )
    lines.append("")

    lines.extend(
        [
            "## 低 Precision / 排序不佳案例",
            "",
            "本节不只看 Hit@5=0。即使 Hit@5=1，如果 Precision@3 偏低、Top 1 不是 strong match，或前排混入明显 weak / scope mismatch，也说明排序质量仍有改进空间。",
            "",
            "- `q11_good_ride_experience`：在 `ola_all_reviews` 中 Hit@5=1，但 Precision@3=0.3333、MRR=0.3333。Top 1 和 Top 2 都是 negative / weak_match，例如 “Worst experience ride”，说明 positive query 容易被含有 `good` / `ride` / `experience` 的负面评论吸走；后续 RAG 不能只取 top-1，需要保留多条证据并检查 sentiment。",
            "- `q02_rude_driver_behavior`：在 `ola_all_reviews` 中 Hit@5=1 且 Top 1 相关，但 Precision@3=0.6667。rank=2 是 positive / weak_match 的 “Driver very polite...” 之类结果，说明 driver 主题下反向情感可能混入，需要 reranker 或 sentiment metadata filter 改善排序。",
            "- `q07_app_not_opening`：在 `ola_all_reviews` 中 Hit@5=1 且 Top 1 相关，但 Precision@3=0.6667。rank=2 是 neutral / weak_match，文本确实与 app opening 相关但 sentiment 不符合 expected negative；这提示 weak match 对业务解释仍有价值，但主要指标不能把它算作 strong evidence。",
            "- `q18_cancellation_booking_failure`：在两个 collection 中 Precision@3/5 都较高，但它体现了另一个排序风险：booking cancellation 与 driver cancellation 在语义空间中高度重叠，Top-k 多集中于 driver cancellation。后续如果用户问的是系统自动取消、booking failure 或 notification failure，仅靠 top-1 容易把问题解释窄，需要保留多条证据并考虑 query expansion / hybrid search / metadata filter。",
            "",
            "这些案例提示后续 Phase 6 如果进入真正 RAG，不能只依赖 top-1 评论生成结论；应保留多条证据，展示 rating、sentiment、topic metadata 和 similarity，并可考虑 reranker、hybrid search、query expansion、metadata filter 来改善证据排序。",
            "",
            "## Hit@5 失败 Query",
            "",
        ]
    )
    for case in payload.get("low_score_cases", []):
        lines.append(
            f"- {case['collection_name']} / {case['query_id']}：{case.get('failure_reason', '')}"
        )
    if not payload.get("low_score_cases"):
        lines.append("- suitable query 中没有 Hit@5=0 的低分案例。")
    lines.append("")

    lines.extend(
        [
            "## 失败原因分析",
            "",
            "- 评论文本很短时，embedding 可能只捕捉到泛化语义，无法稳定命中具体业务词。",
            "- 部分评论存在拼写、缩写、多语言和乱码 token，会影响关键词弱监督判断。",
            "- Phase 4 topic_name 来自探索性聚类关键词，不等于人工业务标签。",
            "- positive query 在 `ola_negative_reviews` 上属于 collection scope mismatch，不代表负面库整体失败。",
            "- weak match 表示召回结果可能有部分语义相关，但按本阶段 strong-match 主口径不计为 relevant。",
            "",
            "## 后续改进方向",
            "",
            "- reranker：在 Top-k 初召回后使用 cross-encoder 或轻量排序模型提升排序质量。",
            "- hybrid search：结合 BM25/关键词检索与 embedding 检索，改善短 query 和具体术语召回。",
            "- query expansion：为 fare/refund/cancellation 等业务概念补充同义词。",
            "- metadata filter：按 sentiment、topic_id、rating 或 collection scope 过滤，减少无关召回。",
        ]
    )

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_detail_outputs(
    details: list[dict[str, Any]],
    json_path: Path = RETRIEVAL_EVALUATION_RESULTS_JSON_PATH,
    csv_path: Path = RETRIEVAL_EVALUATION_RESULTS_CSV_PATH,
) -> None:
    json_path = Path(json_path)
    csv_path = Path(csv_path)
    json_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.write_text(json.dumps(_json_ready(details), ensure_ascii=False, indent=2), encoding="utf-8")

    with csv_path.open("w", encoding="utf-8", newline="") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=DETAIL_OUTPUT_FIELDS)
        writer.writeheader()
        for row in details:
            csv_row = {field: row.get(field, "") for field in DETAIL_OUTPUT_FIELDS}
            csv_row["expected_keywords"] = json.dumps(csv_row["expected_keywords"], ensure_ascii=False)
            csv_row["expected_topic_keywords"] = json.dumps(csv_row["expected_topic_keywords"], ensure_ascii=False)
            writer.writerow(csv_row)


def merge_retrieval_evaluation_metrics(
    existing_payload: dict[str, Any],
    evaluation_payload: dict[str, Any],
) -> dict[str, Any]:
    merged = deepcopy(existing_payload)
    merged["phase5_5_generated_at"] = datetime.now().isoformat(timespec="seconds")
    compact_payload = deepcopy(evaluation_payload)
    compact_payload.pop("details", None)
    merged["rag_retrieval_evaluation"] = compact_payload
    merged.setdefault("outputs", {})
    merged["outputs"]["rag_retrieval_evaluation"] = compact_payload.get("outputs", {})
    return merged


def save_evaluation_payload(payload: dict[str, Any], path: Path = MODEL_METRICS_PATH) -> dict[str, Any]:
    existing = json.loads(Path(path).read_text(encoding="utf-8"))
    merged = merge_retrieval_evaluation_metrics(existing, _json_ready(payload))
    Path(path).write_text(json.dumps(_json_ready(merged), ensure_ascii=False, indent=2), encoding="utf-8")
    return merged


def run_phase5_5_retrieval_evaluation() -> dict[str, Any]:
    queries = load_retrieval_eval_queries(RETRIEVAL_EVAL_QUERIES_PATH)
    details = evaluate_queries(queries, EVALUATED_COLLECTIONS, top_k=TOP_K)
    payload = build_evaluation_payload(details, queries)
    write_detail_outputs(details)
    write_retrieval_evaluation_report_zh(payload)
    save_evaluation_payload(payload)
    return payload


def main() -> None:
    payload = run_phase5_5_retrieval_evaluation()
    summary = {
        collection_name: {
            metric_name: {
                key: value
                for key, value in metrics.items()
                if key in {"query_count", "precision_at_3", "precision_at_5", "hit_at_5", "mrr"}
            }
            for metric_name, metrics in collection_metrics.items()
        }
        for collection_name, collection_metrics in payload["metrics_by_collection"].items()
    }
    print(json.dumps(_json_ready(summary), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
