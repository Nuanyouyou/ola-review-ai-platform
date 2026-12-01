from __future__ import annotations

import math
import re
import time
from collections import Counter
from pathlib import Path
from typing import Any, Callable

try:
    from .build_vectorstore import ALL_REVIEWS_COLLECTION, NEGATIVE_REVIEWS_COLLECTION
    from .config import CHROMA_DIR, HF_CACHE_DIR
    from .rag_engine import get_chroma_client, query_reviews
    from .reranker import DEFAULT_RERANKER_MODEL_NAME, ScoreFn, rerank_candidates
except ImportError:
    from build_vectorstore import ALL_REVIEWS_COLLECTION, NEGATIVE_REVIEWS_COLLECTION
    from config import CHROMA_DIR, HF_CACHE_DIR
    from rag_engine import get_chroma_client, query_reviews
    from reranker import DEFAULT_RERANKER_MODEL_NAME, ScoreFn, rerank_candidates


RETRIEVAL_STRATEGIES = (
    "dense",
    "hybrid",
    "hybrid_rerank",
    "hybrid_rerank_filter",
)
DEFAULT_RRF_K = 60

_TOKEN_RE = re.compile(r"[a-z0-9]+|[\u4e00-\u9fff]+")
_BM25_STOPWORDS = {
    "the",
    "a",
    "an",
    "is",
    "are",
    "was",
    "were",
    "be",
    "been",
    "to",
    "of",
    "in",
    "on",
    "at",
    "for",
    "with",
    "and",
    "or",
    "it",
    "this",
    "that",
    "my",
    "i",
    "me",
    "we",
    "they",
    "them",
    "from",
    "by",
    "as",
    "have",
    "has",
    "had",
    "do",
    "did",
    "am",
    "so",
    "very",
    "just",
    "its",
}

_NEGATIVE_PHRASES = (
    "not working",
    "not opening",
    "not able",
    "not received",
    "not good",
    "no response",
    "no refund",
    "extra charge",
    "extra fare",
    "extra money",
    "double fare",
    "charged extra",
    "charged twice",
    "bad experience",
    "worst experience",
    "bad service",
    "worst app",
    "poor service",
    "rude driver",
    "rude behavior",
    "rude behaviour",
    "driver cancelled",
    "driver canceled",
    "cancelled my ride",
    "canceled my ride",
    "cancellation fee",
    "booking failure",
    "payment failed",
    "failed transaction",
    "cannot login",
    "can't login",
    "unable to login",
    "cannot contact",
    "account blocked",
    "number blocked",
    "freezes phone",
    "app hangs",
    "app crash",
    "app crashes",
    "overcharge",
    "overcharged",
    "demanding extra",
    "refused destination",
    "drunk driver",
    "unsafe ride",
)

_NEGATIVE_TOKENS = {
    "worst",
    "bad",
    "poor",
    "rude",
    "cancel",
    "cancelled",
    "canceled",
    "cancellation",
    "refund",
    "complaint",
    "complaints",
    "problem",
    "problems",
    "issue",
    "issues",
    "error",
    "errors",
    "fail",
    "failed",
    "failure",
    "fraud",
    "scam",
    "cheating",
    "pathetic",
    "horrible",
    "terrible",
    "hopeless",
    "useless",
    "waste",
    "blocked",
    "unable",
    "freeze",
    "freezes",
    "hang",
    "hangs",
    "crash",
    "crashes",
    "missing",
    "drunk",
    "unsafe",
    "looting",
    "refused",
    "late",
    "frustrating",
    "overcharged",
    "overcharge",
    "unprofessional",
    "差评",
    "投诉",
    "退款",
    "扣费",
    "取消",
    "崩溃",
    "无法登录",
    "客服差",
}

_POSITIVE_PHRASES = (
    "good ride",
    "good experience",
    "good service",
    "good app",
    "smooth ride",
    "smooth booking",
    "easy booking",
    "easy app",
    "polite driver",
    "helpful driver",
    "nice trip",
    "nice app",
    "great service",
    "great experience",
    "best ride",
    "best app",
    "best service",
    "safe ride",
    "clean cab",
    "comfortable ride",
    "affordable cab",
    "reliable service",
    "on time",
    "positive experience",
    "positive feedback",
    "positive review",
)

_POSITIVE_TOKENS = {
    "good",
    "great",
    "best",
    "nice",
    "smooth",
    "polite",
    "helpful",
    "friendly",
    "excellent",
    "awesome",
    "super",
    "love",
    "happy",
    "satisfied",
    "comfortable",
    "clean",
    "reliable",
    "affordable",
    "easy",
    "quick",
    "safe",
    "pleasant",
    "好评",
    "满意",
    "体验好",
    "顺畅",
    "礼貌",
}

_NEGATION_TOKENS = {"not", "no", "never", "dont", "don't", "cant", "can't", "unable", "without", "non"}

_BM25_INDEX_CACHE: dict[tuple[str, str], "BM25Index"] = {}


def tokenize_for_bm25(text: Any) -> list[str]:
    """Deterministic tokenizer preserving negation, domain terms, and numbers."""
    raw = str(text or "").lower()
    tokens = _TOKEN_RE.findall(raw)
    cleaned: list[str] = []
    for token in tokens:
        if token in _BM25_STOPWORDS:
            continue
        if len(token) == 1 and not token.isdigit():
            continue
        cleaned.append(token)
    return cleaned


def _matches_filters(record: dict[str, Any], filters: dict[str, Any] | None) -> bool:
    if not filters:
        return True
    for key, expected in filters.items():
        actual = record.get(key)
        if isinstance(expected, (list, tuple, set)):
            if actual not in expected and str(actual) not in {str(v) for v in expected}:
                return False
        else:
            if actual != expected and str(actual) != str(expected):
                return False
    return True


class BM25Index:
    """Zero-dependency, deterministic Okapi BM25 lexical index for Ola reviews."""

    def __init__(
        self,
        records: list[dict[str, Any]],
        *,
        k1: float = 1.5,
        b: float = 0.75,
    ) -> None:
        self.k1 = float(k1)
        self.b = float(b)
        self.records: list[dict[str, Any]] = [dict(rec) for rec in records]
        self.doc_count = len(self.records)
        self._doc_term_freqs: list[Counter[str]] = []
        self._doc_lengths: list[int] = []
        self._inverted_index: dict[str, list[int]] = {}
        doc_freqs: Counter[str] = Counter()

        for doc_idx, record in enumerate(self.records):
            tokens = tokenize_for_bm25(record.get("review_description", ""))
            tf = Counter(tokens)
            self._doc_term_freqs.append(tf)
            self._doc_lengths.append(len(tokens))
            for term in tf:
                doc_freqs[term] += 1
                self._inverted_index.setdefault(term, []).append(doc_idx)

        self.avgdl = (sum(self._doc_lengths) / self.doc_count) if self.doc_count else 0.0
        self._idf: dict[str, float] = {}
        for term, df in doc_freqs.items():
            # Standard Lucene/BM25+ smoothed non-negative IDF
            self._idf[term] = math.log(1.0 + (self.doc_count - df + 0.5) / (df + 0.5))

    def search(
        self,
        query: str,
        *,
        top_k: int = 20,
        filters: dict[str, Any] | None = None,
    ) -> list[dict[str, Any]]:
        if not self.records or self.avgdl == 0.0:
            return []

        query_tokens = tokenize_for_bm25(query)
        if not query_tokens:
            return []

        candidate_doc_ids: set[int] = set()
        for token in query_tokens:
            candidate_doc_ids.update(self._inverted_index.get(token, ()))

        scored: list[tuple[float, int]] = []
        for doc_idx in candidate_doc_ids:
            record = self.records[doc_idx]
            if not _matches_filters(record, filters):
                continue
            tf_map = self._doc_term_freqs[doc_idx]
            doc_len = self._doc_lengths[doc_idx]
            score = 0.0
            for token in query_tokens:
                tf = tf_map.get(token, 0)
                if tf <= 0:
                    continue
                idf = self._idf.get(token, 0.0)
                denom = tf + self.k1 * (1.0 - self.b + self.b * (doc_len / self.avgdl))
                score += idf * ((tf * (self.k1 + 1.0)) / denom)
            if score > 0.0:
                scored.append((score, doc_idx))

        scored.sort(key=lambda pair: (-pair[0], str(self.records[pair[1]].get("review_id", ""))))
        results: list[dict[str, Any]] = []
        for rank, (score, doc_idx) in enumerate(scored[: max(1, int(top_k))], start=1):
            item = dict(self.records[doc_idx])
            item["bm25_score"] = round(float(score), 6)
            item["bm25_rank"] = rank
            results.append(item)
        return results


def reset_bm25_index_cache() -> None:
    _BM25_INDEX_CACHE.clear()


def load_collection_records_from_chroma(
    collection_name: str = ALL_REVIEWS_COLLECTION,
    persist_directory: Path = CHROMA_DIR,
) -> list[dict[str, Any]]:
    client = get_chroma_client(persist_directory)
    collection = client.get_collection(collection_name)
    payload = collection.get(include=["documents", "metadatas"])
    ids = payload.get("ids") or []
    documents = payload.get("documents") or []
    metadatas = payload.get("metadatas") or []

    records: list[dict[str, Any]] = []
    for index, document_id in enumerate(ids):
        metadata = metadatas[index] if index < len(metadatas) and metadatas[index] else {}
        records.append(
            {
                "review_id": metadata.get("review_id", document_id),
                "review_description": documents[index] if index < len(documents) else "",
                "rating": metadata.get("rating", ""),
                "sentiment_label": metadata.get("sentiment_label", ""),
                "review_date": metadata.get("review_date", ""),
                "country_code": metadata.get("country_code", ""),
                "appVersion": metadata.get("appVersion", ""),
                "thumbs_up": metadata.get("thumbs_up", ""),
                "topic_id": metadata.get("topic_id", ""),
                "topic_name": metadata.get("topic_name", ""),
            }
        )
    return records


def get_bm25_index(
    collection_name: str = ALL_REVIEWS_COLLECTION,
    persist_directory: Path = CHROMA_DIR,
) -> BM25Index:
    cache_key = (str(Path(persist_directory).resolve()), collection_name)
    if cache_key not in _BM25_INDEX_CACHE:
        records = load_collection_records_from_chroma(
            collection_name=collection_name,
            persist_directory=persist_directory,
        )
        _BM25_INDEX_CACHE[cache_key] = BM25Index(records)
    return _BM25_INDEX_CACHE[cache_key]


def infer_query_metadata_filters(
    query: str,
    collection_name: str = ALL_REVIEWS_COLLECTION,
) -> dict[str, Any]:
    """Infer high-confidence sentiment metadata filters from query wording.

    Conservative by design:
    - Never guesses filters when positive and negative cues conflict or are absent.
    - Never applies `sentiment_label="positive"` against `ola_negative_reviews`
      (which only stores negative reviews), instead emitting a scope warning.
    """
    lowered = str(query or "").strip().lower()
    tokens = set(_TOKEN_RE.findall(lowered))

    matched_neg_phrases = [p for p in _NEGATIVE_PHRASES if p in lowered]
    matched_pos_phrases = [p for p in _POSITIVE_PHRASES if p in lowered]
    matched_neg_tokens = sorted(tokens & _NEGATIVE_TOKENS)
    matched_pos_tokens = sorted(tokens & _POSITIVE_TOKENS)
    has_negation = bool(tokens & _NEGATION_TOKENS)

    neg_score = len(matched_neg_phrases) * 2 + len(matched_neg_tokens)
    pos_score = len(matched_pos_phrases) * 2 + len(matched_pos_tokens)
    if has_negation and pos_score > 0 and neg_score == 0:
        # e.g. "not good ride" -> treat as negative cue rather than positive
        neg_score += 2
        pos_score = 0

    inferred_sentiment: str | None = None
    reason = "no high-confidence sentiment filter inferred"
    warnings: list[str] = []

    if neg_score > 0 and pos_score == 0:
        inferred_sentiment = "negative"
        cues = matched_neg_phrases + matched_neg_tokens
        reason = f"negative query cues matched: {cues[:4]}"
    elif pos_score > 0 and neg_score == 0:
        inferred_sentiment = "positive"
        cues = matched_pos_phrases + matched_pos_tokens
        reason = f"positive query cues matched: {cues[:4]}"
    elif neg_score > 0 and pos_score > 0:
        # Explicit negative complaints mentioning "good" / "experience" (e.g. "not good service")
        if has_negation or neg_score >= pos_score + 2:
            inferred_sentiment = "negative"
            reason = "negative cues outweighed positive cues in mixed query wording"
        else:
            reason = "mixed positive and negative cues detected; skipped automatic sentiment filter"

    filters: dict[str, Any] = {}
    if inferred_sentiment == "positive" and collection_name == NEGATIVE_REVIEWS_COLLECTION:
        warnings.append(
            "Positive query intent detected against ola_negative_reviews; skipped positive filter "
            "because this collection contains only negative reviews."
        )
    elif inferred_sentiment is not None:
        filters["sentiment_label"] = inferred_sentiment

    return {
        "filters": filters,
        "inferred_sentiment": inferred_sentiment,
        "reason": reason,
        "warnings": warnings,
    }


def reciprocal_rank_fusion(
    dense_results: list[dict[str, Any]],
    bm25_results: list[dict[str, Any]],
    *,
    rrf_k: int = DEFAULT_RRF_K,
    dense_weight: float = 0.55,
    bm25_weight: float = 0.45,
    top_n: int = 20,
) -> list[dict[str, Any]]:
    """Fuse dense and BM25 ranked lists via weighted Reciprocal Rank Fusion (RRF)."""
    merged: dict[str, dict[str, Any]] = {}
    scores: dict[str, float] = {}

    for rank, item in enumerate(dense_results, start=1):
        rid = str(item.get("review_id", f"dense-{rank}"))
        entry = merged.setdefault(rid, dict(item))
        entry["dense_rank"] = rank
        entry["dense_similarity"] = item.get("similarity")
        entry.setdefault("retrieval_sources", [])
        if "dense" not in entry["retrieval_sources"]:
            entry["retrieval_sources"].append("dense")
        scores[rid] = scores.get(rid, 0.0) + (float(dense_weight) / (rrf_k + rank))

    for rank, item in enumerate(bm25_results, start=1):
        rid = str(item.get("review_id", f"bm25-{rank}"))
        if rid not in merged:
            entry = dict(item)
            entry.setdefault("distance", None)
            entry.setdefault("similarity", None)
            merged[rid] = entry
        else:
            entry = merged[rid]
        entry["bm25_rank"] = rank
        entry["bm25_score"] = item.get("bm25_score")
        entry.setdefault("retrieval_sources", [])
        if "bm25" not in entry["retrieval_sources"]:
            entry["retrieval_sources"].append("bm25")
        scores[rid] = scores.get(rid, 0.0) + (float(bm25_weight) / (rrf_k + rank))

    ranked_ids = sorted(
        scores.keys(),
        key=lambda rid: (
            -scores[rid],
            merged[rid].get("dense_rank", 10**6),
            merged[rid].get("bm25_rank", 10**6),
            rid,
        ),
    )

    fused: list[dict[str, Any]] = []
    for rid in ranked_ids[: max(1, int(top_n))]:
        entry = merged[rid]
        entry["rrf_score"] = round(float(scores[rid]), 6)
        fused.append(entry)
    return fused


DenseSearchFn = Callable[..., list[dict[str, Any]]]
BM25SearchFn = Callable[..., list[dict[str, Any]]]


def retrieve_reviews_v2(
    question: str,
    *,
    collection_name: str = ALL_REVIEWS_COLLECTION,
    top_k: int = 5,
    strategy: str = "hybrid_rerank_filter",
    filters: dict[str, Any] | None = None,
    candidate_k: int = 20,
    rrf_k: int = DEFAULT_RRF_K,
    dense_weight: float = 0.55,
    bm25_weight: float = 0.45,
    reranker_model_name: str = DEFAULT_RERANKER_MODEL_NAME,
    persist_directory: Path = CHROMA_DIR,
    hf_cache_dir: Path = HF_CACHE_DIR,
    dense_search_fn: DenseSearchFn | None = None,
    bm25_search_fn: BM25SearchFn | None = None,
    rerank_score_fn: ScoreFn | None = None,
) -> dict[str, Any]:
    """Unified V2.1 retrieval entrypoint supporting 4 ablation strategies.

    Strategies:
    - `dense`: V1.0 baseline (Chroma + MiniLM dense retrieval only)
    - `hybrid`: Dense + Okapi BM25 combined via weighted RRF
    - `hybrid_rerank`: Hybrid RRF top-`candidate_k` -> Cross-Encoder reranking -> `top_k`
    - `hybrid_rerank_filter`: Auto query metadata filtering + Hybrid RRF -> Cross-Encoder reranking -> `top_k`
    """
    if strategy not in RETRIEVAL_STRATEGIES:
        raise ValueError(
            f"Unsupported retrieval strategy `{strategy}`. Choose from {RETRIEVAL_STRATEGIES}."
        )

    top_k = max(1, int(top_k))
    stage1_k = max(top_k, int(candidate_k))
    t_total_start = time.perf_counter()
    warnings: list[str] = []

    effective_filters: dict[str, Any] = dict(filters or {})
    filter_inference: dict[str, Any] = {
        "filters": {},
        "inferred_sentiment": None,
        "reason": "auto metadata filtering disabled for this strategy",
        "warnings": [],
    }
    if strategy == "hybrid_rerank_filter":
        filter_inference = infer_query_metadata_filters(question, collection_name=collection_name)
        warnings.extend(filter_inference.get("warnings", []))
        for key, value in filter_inference.get("filters", {}).items():
            effective_filters.setdefault(key, value)

    active_filters = effective_filters or None

    def _run_dense(k_val: int, filt: dict[str, Any] | None) -> list[dict[str, Any]]:
        if dense_search_fn is not None:
            return dense_search_fn(
                question,
                collection_name=collection_name,
                top_k=k_val,
                filters=filt,
            )
        return query_reviews(
            question,
            collection_name=collection_name,
            top_k=k_val,
            filters=filt,
            persist_directory=persist_directory,
        )

    def _run_bm25(k_val: int, filt: dict[str, Any] | None) -> list[dict[str, Any]]:
        if bm25_search_fn is not None:
            return bm25_search_fn(
                question,
                collection_name=collection_name,
                top_k=k_val,
                filters=filt,
            )
        index = get_bm25_index(collection_name=collection_name, persist_directory=persist_directory)
        return index.search(question, top_k=k_val, filters=filt)

    timings_ms: dict[str, float] = {}

    if strategy == "dense":
        t0 = time.perf_counter()
        dense_hits = _run_dense(top_k, active_filters)
        timings_ms["dense_ms"] = round((time.perf_counter() - t0) * 1000.0, 2)
        timings_ms["total_ms"] = round((time.perf_counter() - t_total_start) * 1000.0, 2)
        return {
            "query": question,
            "collection_name": collection_name,
            "strategy": strategy,
            "top_k": top_k,
            "applied_filters": active_filters or {},
            "filter_inference": filter_inference,
            "reranker_applied": False,
            "reranker_model": None,
            "candidate_counts": {"dense": len(dense_hits), "bm25": 0, "fused": len(dense_hits)},
            "timings_ms": timings_ms,
            "warnings": warnings,
            "results": dense_hits[:top_k],
        }

    # Stage 1: Hybrid Dense + BM25 RRF
    t0 = time.perf_counter()
    dense_hits = _run_dense(stage1_k, active_filters)
    timings_ms["dense_ms"] = round((time.perf_counter() - t0) * 1000.0, 2)

    t1 = time.perf_counter()
    bm25_hits = _run_bm25(stage1_k, active_filters)
    timings_ms["bm25_ms"] = round((time.perf_counter() - t1) * 1000.0, 2)

    # Safe fallback if strict auto filter returned too few candidates
    if active_filters and (len(dense_hits) + len(bm25_hits)) < top_k and not filters:
        warnings.append(
            f"Auto filter {active_filters} returned fewer than top_k={top_k} candidates; "
            "retried without auto filter."
        )
        active_filters = None
        dense_hits = _run_dense(stage1_k, None)
        bm25_hits = _run_bm25(stage1_k, None)

    t2 = time.perf_counter()
    fused = reciprocal_rank_fusion(
        dense_hits,
        bm25_hits,
        rrf_k=rrf_k,
        dense_weight=dense_weight,
        bm25_weight=bm25_weight,
        top_n=stage1_k,
    )
    timings_ms["rrf_ms"] = round((time.perf_counter() - t2) * 1000.0, 2)

    if strategy == "hybrid":
        timings_ms["total_ms"] = round((time.perf_counter() - t_total_start) * 1000.0, 2)
        return {
            "query": question,
            "collection_name": collection_name,
            "strategy": strategy,
            "top_k": top_k,
            "applied_filters": active_filters or {},
            "filter_inference": filter_inference,
            "reranker_applied": False,
            "reranker_model": None,
            "candidate_counts": {
                "dense": len(dense_hits),
                "bm25": len(bm25_hits),
                "fused": len(fused),
            },
            "timings_ms": timings_ms,
            "warnings": warnings,
            "results": fused[:top_k],
        }

    # Stage 2: Cross-Encoder Reranking
    t3 = time.perf_counter()
    rerank_payload = rerank_candidates(
        question,
        fused,
        top_k=top_k,
        model_name=reranker_model_name,
        score_fn=rerank_score_fn,
        fallback_on_error=True,
        hf_cache_dir=hf_cache_dir,
    )
    timings_ms["rerank_ms"] = round((time.perf_counter() - t3) * 1000.0, 2)
    timings_ms["total_ms"] = round((time.perf_counter() - t_total_start) * 1000.0, 2)
    warnings.extend(rerank_payload.get("warnings", []))

    return {
        "query": question,
        "collection_name": collection_name,
        "strategy": strategy,
        "top_k": top_k,
        "applied_filters": active_filters or {},
        "filter_inference": filter_inference,
        "reranker_applied": bool(rerank_payload.get("reranker_applied", False)),
        "reranker_model": rerank_payload.get("reranker_model"),
        "candidate_counts": {
            "dense": len(dense_hits),
            "bm25": len(bm25_hits),
            "fused": len(fused),
        },
        "timings_ms": timings_ms,
        "warnings": warnings,
        "results": rerank_payload.get("results", [])[:top_k],
    }


def query_reviews_v2(
    question: str,
    collection_name: str = ALL_REVIEWS_COLLECTION,
    top_k: int = 5,
    strategy: str = "hybrid_rerank_filter",
    filters: dict[str, Any] | None = None,
    persist_directory: Path = CHROMA_DIR,
) -> list[dict[str, Any]]:
    """List-returning convenience wrapper matching `src.rag_engine.query_reviews` signature."""
    payload = retrieve_reviews_v2(
        question,
        collection_name=collection_name,
        top_k=top_k,
        strategy=strategy,
        filters=filters,
        persist_directory=persist_directory,
    )
    return payload["results"]
