from __future__ import annotations

import csv
import json
import math
import statistics
from datetime import datetime
from pathlib import Path
from typing import Any

try:
    from .build_vectorstore import ALL_REVIEWS_COLLECTION, NEGATIVE_REVIEWS_COLLECTION
    from .config import CHROMA_DIR, HF_CACHE_DIR, PROCESSED_DATA_DIR, REPORTS_DIR
    from .evaluate_retrieval import evaluate_result_relevance
    from .hybrid_retriever import RETRIEVAL_STRATEGIES, retrieve_reviews_v2
    from .reranker import DEFAULT_RERANKER_MODEL_NAME, ScoreFn
except ImportError:
    from build_vectorstore import ALL_REVIEWS_COLLECTION, NEGATIVE_REVIEWS_COLLECTION
    from config import CHROMA_DIR, HF_CACHE_DIR, PROCESSED_DATA_DIR, REPORTS_DIR
    from evaluate_retrieval import evaluate_result_relevance
    from hybrid_retriever import RETRIEVAL_STRATEGIES, retrieve_reviews_v2
    from reranker import DEFAULT_RERANKER_MODEL_NAME, ScoreFn


V2_ABLATION_QUERIES_PATH = PROCESSED_DATA_DIR / "retrieval_ablation_queries_v2.json"
V2_ABLATION_RESULTS_JSON_PATH = REPORTS_DIR / "retrieval_ablation_v2_results.json"
V2_ABLATION_REPORT_ZH_PATH = REPORTS_DIR / "retrieval_ablation_v2_report_zh.md"
V2_GOLD_ANNOTATION_POOL_CSV_PATH = REPORTS_DIR / "retrieval_gold_annotation_pool_v2.csv"
V2_GOLD_QRELS_JSON_PATH = PROCESSED_DATA_DIR / "retrieval_gold_qrels_v2.json"


def load_v2_ablation_queries(path: Path = V2_ABLATION_QUERIES_PATH) -> list[dict[str, Any]]:
    queries = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(queries, list) or not queries:
        raise ValueError("V2 ablation query set must be a non-empty list.")
    required = {
        "query_id",
        "query",
        "category",
        "expected_sentiment",
        "expected_keywords",
        "expected_topic_keywords",
        "applicable_collections",
    }
    seen_ids: set[str] = set()
    for item in queries:
        missing = required.difference(item)
        if missing:
            raise ValueError(f"Query {item.get('query_id', '<missing>')} missing fields: {sorted(missing)}")
        if item["query_id"] in seen_ids:
            raise ValueError(f"Duplicate query_id: {item['query_id']}")
        seen_ids.add(item["query_id"])
    return queries


def grade_result_relevance(
    query: dict[str, Any],
    result: dict[str, Any],
    collection_name: str,
    *,
    gold_qrels: dict[str, dict[str, int]] | None = None,
) -> dict[str, Any]:
    """Return 0/1/2 graded relevance + binary strong-match relevance + polarity check.

    If `gold_qrels` supplies a human-verified grade for `(query_id, review_id)`, it takes
    precedence and marks `label_source = "human_gold"`. Otherwise uses structured weak supervision
    (`label_source = "structured_weak_supervision"`), never conflating the two.
    """
    qid = str(query["query_id"])
    rid = str(result.get("review_id", ""))
    expected_sentiment = str(query.get("expected_sentiment", "") or "")
    actual_sentiment = str(result.get("sentiment_label", "") or "")
    polarity_match = bool(expected_sentiment) and actual_sentiment == expected_sentiment

    if gold_qrels is not None:
        if qid in gold_qrels and rid in gold_qrels[qid]:
            grade = int(gold_qrels[qid][rid])
            grade = max(0, min(2, grade))
            return {
                "grade": grade,
                "is_relevant": grade >= 2,
                "match_level": {2: "gold_highly_relevant", 1: "gold_partially_relevant", 0: "gold_not_relevant"}[grade],
                "polarity_match": polarity_match,
                "label_source": "human_gold",
                "relevance_reason": f"human-verified gold grade={grade}",
            }
        return {
            "grade": 0,
            "is_relevant": False,
            "match_level": "gold_unjudged",
            "polarity_match": polarity_match,
            "label_source": "human_gold_unjudged",
            "relevance_reason": "candidate not yet annotated in human gold qrels (treated as grade=0 under TREC convention)",
        }

    weak = evaluate_result_relevance(query, result, collection_name)
    match_level = weak["match_level"]
    if match_level == "strong_match":
        grade = 2
    elif match_level == "weak_match":
        grade = 1
    else:
        grade = 0
    return {
        "grade": grade,
        "is_relevant": bool(weak["is_relevant"]),
        "match_level": match_level,
        "polarity_match": polarity_match,
        "label_source": "structured_weak_supervision",
        "relevance_reason": weak["relevance_reason"],
    }


def compute_ndcg_at_k(grades: list[int], k: int = 5, *, ideal_grades: list[int] | None = None) -> float:
    """Compute NDCG@k with exponential gain `(2^grade - 1) / log2(rank + 1)`."""
    top_grades = [max(0, int(g)) for g in grades[:k]]
    if not top_grades:
        return 0.0
    dcg = sum(((2 ** g) - 1.0) / math.log2(rank + 1) for rank, g in enumerate(top_grades, start=1))
    if ideal_grades is None:
        # Ideal ranking assumes up to k highly relevant (grade=2) documents exist in corpus
        ideal = [2] * k
    else:
        ideal = sorted((max(0, int(g)) for g in ideal_grades), reverse=True)[:k]
    idcg = sum(((2 ** g) - 1.0) / math.log2(rank + 1) for rank, g in enumerate(ideal, start=1))
    if idcg <= 0.0:
        return 0.0
    return dcg / idcg


def compute_query_metrics(
    graded_rows: list[dict[str, Any]],
    *,
    ideal_grades: list[int] | None = None,
) -> dict[str, float]:
    ordered = sorted(graded_rows, key=lambda r: int(r["rank"]))
    rel_ranks = [int(r["rank"]) for r in ordered if r.get("is_relevant")]
    first_rel = min(rel_ranks) if rel_ranks else 0
    grades = [int(r.get("grade", 0)) for r in ordered]
    top5 = ordered[:5]
    polarity_matches = sum(1 for r in top5 if r.get("polarity_match"))
    top1_polarity_flip = 1.0 if (top5 and not top5[0].get("polarity_match")) else 0.0

    return {
        "precision_at_3": sum(1 for rank in rel_ranks if rank <= 3) / 3.0,
        "precision_at_5": sum(1 for rank in rel_ranks if rank <= 5) / 5.0,
        "hit_at_5": 1.0 if (first_rel and first_rel <= 5) else 0.0,
        "mrr": (1.0 / first_rel) if first_rel else 0.0,
        "ndcg_at_5": compute_ndcg_at_k(grades, k=5, ideal_grades=ideal_grades),
        "polarity_consistency_at_5": (polarity_matches / len(top5)) if top5 else 0.0,
        "top1_polarity_flip": top1_polarity_flip,
    }


def _percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = (len(ordered) - 1) * (pct / 100.0)
    lo = int(math.floor(idx))
    hi = int(math.ceil(idx))
    if lo == hi:
        return round(float(ordered[lo]), 2)
    frac = idx - lo
    return round(float(ordered[lo] * (1.0 - frac) + ordered[hi] * frac), 2)


def run_retrieval_ablation_v2(
    queries: list[dict[str, Any]] | None = None,
    *,
    collection_name: str = ALL_REVIEWS_COLLECTION,
    strategies: tuple[str, ...] = RETRIEVAL_STRATEGIES,
    top_k: int = 5,
    candidate_k: int = 20,
    reranker_model_name: str = DEFAULT_RERANKER_MODEL_NAME,
    persist_directory: Path = CHROMA_DIR,
    hf_cache_dir: Path = HF_CACHE_DIR,
    gold_qrels: dict[str, dict[str, int]] | None = None,
    dense_search_fn=None,
    bm25_search_fn=None,
    rerank_score_fn: ScoreFn | None = None,
) -> dict[str, Any]:
    """Run controlled ablation comparing Dense, Hybrid RRF, Hybrid+Rerank, and Hybrid+Rerank+Filter."""
    active_queries = queries or load_v2_ablation_queries()
    applicable_queries = [
        q for q in active_queries if collection_name in q.get("applicable_collections", [])
    ]

    strategy_summaries: dict[str, Any] = {}
    per_query_comparison: dict[str, dict[str, Any]] = {}
    pooled_candidates: dict[tuple[str, str], dict[str, Any]] = {}

    for strategy in strategies:
        query_metric_rows: list[dict[str, Any]] = []
        latencies_ms: list[float] = []
        reranker_applied_count = 0
        filter_applied_count = 0
        category_buckets: dict[str, list[dict[str, float]]] = {}

        for query in applicable_queries:
            qid = query["query_id"]
            ret_payload = retrieve_reviews_v2(
                query["query"],
                collection_name=collection_name,
                top_k=top_k,
                strategy=strategy,
                candidate_k=candidate_k,
                reranker_model_name=reranker_model_name,
                persist_directory=persist_directory,
                hf_cache_dir=hf_cache_dir,
                dense_search_fn=dense_search_fn,
                bm25_search_fn=bm25_search_fn,
                rerank_score_fn=rerank_score_fn,
            )
            lat_ms = float(ret_payload.get("timings_ms", {}).get("total_ms", 0.0))
            latencies_ms.append(lat_ms)
            if ret_payload.get("reranker_applied"):
                reranker_applied_count += 1
            if ret_payload.get("applied_filters"):
                filter_applied_count += 1

            graded_rows: list[dict[str, Any]] = []
            for rank, item in enumerate(ret_payload.get("results", [])[:top_k], start=1):
                grade_info = grade_result_relevance(
                    query,
                    item,
                    collection_name,
                    gold_qrels=gold_qrels,
                )
                row = {
                    "rank": rank,
                    "review_id": item.get("review_id", ""),
                    "sentiment_label": item.get("sentiment_label", ""),
                    "rating": item.get("rating", ""),
                    "topic_name": item.get("topic_name", ""),
                    **grade_info,
                }
                graded_rows.append(row)

                # TREC pooling across all strategies for human gold annotation export
                pool_key = (qid, str(item.get("review_id", "")))
                if pool_key not in pooled_candidates:
                    pooled_candidates[pool_key] = {
                        "query_id": qid,
                        "query": query["query"],
                        "category": query.get("category", ""),
                        "expected_sentiment": query.get("expected_sentiment", ""),
                        "review_id": str(item.get("review_id", "")),
                        "rating": item.get("rating", ""),
                        "sentiment_label": item.get("sentiment_label", ""),
                        "topic_name": item.get("topic_name", ""),
                        "review_description": str(item.get("review_description", "") or "").replace("\n", " ").strip(),
                        "retrieved_by_strategies": [strategy],
                        "weak_grade_reference": grade_info["grade"],
                        "human_relevance_grade": "",
                    }
                else:
                    if strategy not in pooled_candidates[pool_key]["retrieved_by_strategies"]:
                        pooled_candidates[pool_key]["retrieved_by_strategies"].append(strategy)

            ideal_grades = None
            if gold_qrels and qid in gold_qrels:
                ideal_grades = list(gold_qrels[qid].values())

            q_metrics = compute_query_metrics(graded_rows, ideal_grades=ideal_grades)
            category = query.get("category", "uncategorized")
            category_buckets.setdefault(category, []).append(q_metrics)

            query_metric_rows.append(
                {
                    "query_id": qid,
                    "query": query["query"],
                    "category": category,
                    "expected_sentiment": query.get("expected_sentiment", ""),
                    "applied_filters": ret_payload.get("applied_filters", {}),
                    "reranker_applied": bool(ret_payload.get("reranker_applied", False)),
                    "latency_ms": lat_ms,
                    "metrics": q_metrics,
                    "top1_sentiment": graded_rows[0]["sentiment_label"] if graded_rows else "",
                    "top1_grade": graded_rows[0]["grade"] if graded_rows else 0,
                }
            )

            per_query_comparison.setdefault(
                qid,
                {
                    "query_id": qid,
                    "query": query["query"],
                    "category": category,
                    "expected_sentiment": query.get("expected_sentiment", ""),
                    "strategies": {},
                },
            )["strategies"][strategy] = {
                **{k: round(v, 4) for k, v in q_metrics.items()},
                "latency_ms": round(lat_ms, 2),
                "top1_sentiment": graded_rows[0]["sentiment_label"] if graded_rows else "",
            }

        def _avg(metric_key: str) -> float:
            if not query_metric_rows:
                return 0.0
            return round(
                sum(row["metrics"][metric_key] for row in query_metric_rows) / len(query_metric_rows),
                4,
            )

        per_category_summary: dict[str, dict[str, float]] = {}
        for cat, rows in sorted(category_buckets.items()):
            per_category_summary[cat] = {
                "query_count": len(rows),
                "precision_at_3": round(sum(r["precision_at_3"] for r in rows) / len(rows), 4),
                "precision_at_5": round(sum(r["precision_at_5"] for r in rows) / len(rows), 4),
                "hit_at_5": round(sum(r["hit_at_5"] for r in rows) / len(rows), 4),
                "mrr": round(sum(r["mrr"] for r in rows) / len(rows), 4),
                "ndcg_at_5": round(sum(r["ndcg_at_5"] for r in rows) / len(rows), 4),
                "polarity_consistency_at_5": round(
                    sum(r["polarity_consistency_at_5"] for r in rows) / len(rows), 4
                ),
                "top1_polarity_flip_rate": round(
                    sum(r["top1_polarity_flip"] for r in rows) / len(rows), 4
                ),
            }

        strategy_summaries[strategy] = {
            "query_count": len(query_metric_rows),
            "precision_at_3": _avg("precision_at_3"),
            "precision_at_5": _avg("precision_at_5"),
            "hit_at_5": _avg("hit_at_5"),
            "mrr": _avg("mrr"),
            "ndcg_at_5": _avg("ndcg_at_5"),
            "polarity_consistency_at_5": _avg("polarity_consistency_at_5"),
            "top1_polarity_flip_rate": _avg("top1_polarity_flip"),
            "latency_p50_ms": _percentile(latencies_ms, 50),
            "latency_p95_ms": _percentile(latencies_ms, 95),
            "latency_mean_ms": round(statistics.mean(latencies_ms), 2) if latencies_ms else 0.0,
            "reranker_applied_queries": reranker_applied_count,
            "filter_applied_queries": filter_applied_count,
            "per_category": per_category_summary,
        }

    # Compute exact delta vs dense baseline
    deltas_vs_dense: dict[str, dict[str, float]] = {}
    if "dense" in strategy_summaries:
        base = strategy_summaries["dense"]
        metric_keys = [
            "precision_at_3",
            "precision_at_5",
            "hit_at_5",
            "mrr",
            "ndcg_at_5",
            "polarity_consistency_at_5",
            "top1_polarity_flip_rate",
        ]
        for strategy, summary in strategy_summaries.items():
            if strategy == "dense":
                continue
            deltas_vs_dense[strategy] = {
                key: round(summary[key] - base[key], 4) for key in metric_keys
            }

    evaluation_mode = "human_gold_qrels" if gold_qrels else "expanded_structured_weak_supervision"
    return {
        "phase": "V2.1",
        "stage_name": "Hybrid Retrieval (BM25 + Dense RRF) + Cross-Encoder Reranker + Query Metadata Filter Ablation",
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "collection_name": collection_name,
        "evaluation_mode": evaluation_mode,
        "is_human_gold_benchmark": bool(gold_qrels),
        "reranker_model": reranker_model_name,
        "top_k": top_k,
        "candidate_k": candidate_k,
        "query_count": len(applicable_queries),
        "strategies_evaluated": list(strategies),
        "summary_by_strategy": strategy_summaries,
        "deltas_vs_dense": deltas_vs_dense,
        "per_query_comparison": list(per_query_comparison.values()),
        "pooled_annotation_count": len(pooled_candidates),
        "_pooled_candidates": list(pooled_candidates.values()),
    }


def export_gold_annotation_pool_csv(
    pooled_candidates: list[dict[str, Any]],
    output_path: Path = V2_GOLD_ANNOTATION_POOL_CSV_PATH,
) -> Path:
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "query_id",
        "query",
        "category",
        "expected_sentiment",
        "review_id",
        "rating",
        "sentiment_label",
        "topic_name",
        "review_description",
        "retrieved_by_strategies",
        "weak_grade_reference",
        "human_relevance_grade",
    ]
    sorted_rows = sorted(
        pooled_candidates,
        key=lambda r: (r["query_id"], -len(r.get("retrieved_by_strategies", [])), r["review_id"]),
    )
    with output_path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in sorted_rows:
            out = dict(row)
            out["retrieved_by_strategies"] = ",".join(row.get("retrieved_by_strategies", []))
            writer.writerow(out)
    return output_path


def load_gold_qrels_from_csv(csv_path: Path = V2_GOLD_ANNOTATION_POOL_CSV_PATH) -> dict[str, dict[str, int]]:
    qrels: dict[str, dict[str, int]] = {}
    path = Path(csv_path)
    raw_bytes = path.read_bytes()
    text = None
    for encoding in ("utf-8-sig", "utf-8", "gb18030", "latin-1"):
        try:
            text = raw_bytes.decode(encoding)
            break
        except UnicodeDecodeError:
            continue
    if text is None:
        text = raw_bytes.decode("utf-8", errors="replace")

    import io

    for row in csv.DictReader(io.StringIO(text)):
        raw_grade = str(row.get("human_relevance_grade", "") or "").strip()
        if raw_grade not in {"0", "1", "2"}:
            continue
        qid = str(row.get("query_id", "") or "").strip()
        rid = str(row.get("review_id", "") or "").strip()
        if qid and rid:
            qrels.setdefault(qid, {})[rid] = int(raw_grade)
    return qrels


def write_ablation_outputs(
    payload: dict[str, Any],
    *,
    json_path: Path = V2_ABLATION_RESULTS_JSON_PATH,
    report_path: Path = V2_ABLATION_REPORT_ZH_PATH,
    pool_csv_path: Path | None = V2_GOLD_ANNOTATION_POOL_CSV_PATH,
) -> None:
    pooled = payload.get("_pooled_candidates", [])
    clean_payload = {k: v for k, v in payload.items() if k != "_pooled_candidates"}
    json_path = Path(json_path)
    json_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.write_text(json.dumps(clean_payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    if pool_csv_path is not None and pooled:
        export_gold_annotation_pool_csv(pooled, pool_csv_path)

    summaries = clean_payload["summary_by_strategy"]
    deltas = clean_payload.get("deltas_vs_dense", {})
    mode_note = (
        "人工标注 Gold Qrels 评估（Human Gold Benchmark）"
        if clean_payload.get("is_human_gold_benchmark")
        else "36 条扩充结构化弱监督消融评估（非人工 Gold Benchmark；已同步导出 TREC 候选池供人工核验）"
    )
    lines = [
        "# V2.1 RAG 检索架构升级消融实验报告",
        "",
        "## 1. 实验目标与口径声明",
        "",
        f"- **Collection**：`{clean_payload['collection_name']}`",
        f"- **Query 数量**：`{clean_payload['query_count']}`（涵盖 18 条 V1.0 基线查询 + 18 条 V2.1 词面精确/正向极性敏感/细粒度负向查询）",
        f"- **Reranker 模型**：`{clean_payload['reranker_model']}`（Stage-1 `candidate_k={clean_payload['candidate_k']}` -> Stage-2 `top_k={clean_payload['top_k']}`）",
        f"- **评估口径**：{mode_note}",
        f"- **TREC 人工标注候选池规模**：`{clean_payload['pooled_annotation_count']}` 条唯一 `(query_id, review_id)` 组合",
        "",
        "## 2. 四策略总体指标对比（Before vs After）",
        "",
        "| Strategy | P@3 | P@5 | Hit@5 | MRR | NDCG@5 | Polarity@5 | Top-1 Flip Rate | Latency P50 (ms) | Latency P95 (ms) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for strat in clean_payload["strategies_evaluated"]:
        s = summaries[strat]
        lines.append(
            f"| `{strat}` | {s['precision_at_3']:.4f} | {s['precision_at_5']:.4f} | "
            f"{s['hit_at_5']:.4f} | {s['mrr']:.4f} | {s['ndcg_at_5']:.4f} | "
            f"{s['polarity_consistency_at_5']:.4f} | {s['top1_polarity_flip_rate']:.4f} | "
            f"{s['latency_p50_ms']:.2f} | {s['latency_p95_ms']:.2f} |"
        )

    if deltas:
        lines.extend(
            [
                "",
                "## 3. 相对 V1.0 Dense Baseline 的变化量（Delta）",
                "",
                "| Strategy vs `dense` | Δ P@3 | Δ P@5 | Δ MRR | Δ NDCG@5 | Δ Polarity@5 | Δ Top-1 Flip Rate |",
                "|---|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for strat, d in deltas.items():
            lines.append(
                f"| `{strat}` | {d['precision_at_3']:+.4f} | {d['precision_at_5']:+.4f} | "
                f"{d['mrr']:+.4f} | {d['ndcg_at_5']:+.4f} | "
                f"{d['polarity_consistency_at_5']:+.4f} | {d['top1_polarity_flip_rate']:+.4f} |"
            )

    lines.extend(["", "## 4. 分场景（Category）表现拆解", ""])
    first_strat = clean_payload["strategies_evaluated"][0]
    categories = sorted(summaries[first_strat].get("per_category", {}).keys())
    for cat in categories:
        lines.extend(
            [
                f"### {cat}",
                "",
                "| Strategy | Queries | P@3 | P@5 | MRR | NDCG@5 | Polarity@5 | Top-1 Flip Rate |",
                "|---|---:|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for strat in clean_payload["strategies_evaluated"]:
            c = summaries[strat]["per_category"][cat]
            lines.append(
                f"| `{strat}` | {c['query_count']} | {c['precision_at_3']:.4f} | "
                f"{c['precision_at_5']:.4f} | {c['mrr']:.4f} | {c['ndcg_at_5']:.4f} | "
                f"{c['polarity_consistency_at_5']:.4f} | {c['top1_polarity_flip_rate']:.4f} |"
            )
        lines.append("")

    # Highlight key fixed bad cases
    improved_cases = []
    for row in clean_payload.get("per_query_comparison", []):
        st = row.get("strategies", {})
        if "dense" in st and "hybrid_rerank_filter" in st:
            d_ndcg = st["hybrid_rerank_filter"]["ndcg_at_5"] - st["dense"]["ndcg_at_5"]
            d_mrr = st["hybrid_rerank_filter"]["mrr"] - st["dense"]["mrr"]
            if d_ndcg > 0.01 or d_mrr > 0.01:
                improved_cases.append((d_ndcg + d_mrr, row))
    improved_cases.sort(key=lambda item: -item[0])

    lines.extend(["## 5. 代表性 Bad Case 修复对比（Dense -> Hybrid + Reranker + Filter）", ""])
    if improved_cases:
        lines.append("| Query ID | Query | Dense P@3 / MRR / NDCG@5 | V2.1 Full P@3 / MRR / NDCG@5 | Top-1 Polarity (`dense` -> `v2.1`) |")
        lines.append("|---|---|---|---|---|")
        for _, row in improved_cases[:10]:
            sd = row["strategies"]["dense"]
            sv = row["strategies"]["hybrid_rerank_filter"]
            lines.append(
                f"| `{row['query_id']}` | {row['query']} | "
                f"{sd['precision_at_3']:.4f} / {sd['mrr']:.4f} / {sd['ndcg_at_5']:.4f} | "
                f"{sv['precision_at_3']:.4f} / {sv['mrr']:.4f} / {sv['ndcg_at_5']:.4f} | "
                f"`{sd['top1_sentiment']}` -> `{sv['top1_sentiment']}` |"
            )
    else:
        lines.append("- 本次运行中未检测到高于阈值的单项改进记录。")

    lines.extend(
        [
            "",
            "## 6. 诚实边界与延迟权衡",
            "",
            "- Cross-Encoder 精排在 CPU 上会引入额外推理耗时（见上表 P50 / P95），工程上通过 `candidate_k=20` 控制重排规模，并在模型不可用时自动降级回 Stage-1 排序。",
            "- Query 元数据情感过滤采用保守确定性规则：仅当查询明确表达单一情感极性时才注入 `sentiment_label` 过滤；混合或中性查询自动跳过过滤，且过滤后候选不足 `top_k` 时自动回退无过滤检索。",
            "- 当前若未填充 `reports/retrieval_gold_annotation_pool_v2.csv` 的 `human_relevance_grade` 列，上述指标仍属扩充结构化弱监督消融结果；完成人工标注后运行 `python tools/evaluate_gold_qrels.py` 即可生成真正的人工 Gold Benchmark 报告。",
            "",
        ]
    )

    report_path = Path(report_path)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    payload = run_retrieval_ablation_v2()
    write_ablation_outputs(payload)
    print(
        json.dumps(
            {
                "phase": payload["phase"],
                "collection_name": payload["collection_name"],
                "query_count": payload["query_count"],
                "summary_by_strategy": {
                    k: {
                        mk: v[mk]
                        for mk in [
                            "precision_at_3",
                            "precision_at_5",
                            "hit_at_5",
                            "mrr",
                            "ndcg_at_5",
                            "polarity_consistency_at_5",
                            "top1_polarity_flip_rate",
                            "latency_p50_ms",
                            "latency_p95_ms",
                        ]
                    }
                    for k, v in payload["summary_by_strategy"].items()
                },
                "deltas_vs_dense": payload["deltas_vs_dense"],
                "pooled_annotation_count": payload["pooled_annotation_count"],
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
