from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Callable

try:
    from .config import HF_CACHE_DIR
except ImportError:
    from config import HF_CACHE_DIR


DEFAULT_RERANKER_MODEL_NAME = "cross-encoder/ms-marco-MiniLM-L-6-v2"

CrossEncoder = None
_RERANKER_MODEL = None
_RERANKER_MODEL_NAME = None

ScoreFn = Callable[[str, list[str]], list[float]]


def _sigmoid(value: float) -> float:
    import math

    if value >= 0:
        exp_neg = math.exp(-value)
        return 1.0 / (1.0 + exp_neg)
    exp_pos = math.exp(value)
    return exp_pos / (1.0 + exp_pos)


def reset_reranker_cache() -> None:
    global _RERANKER_MODEL, _RERANKER_MODEL_NAME
    _RERANKER_MODEL = None
    _RERANKER_MODEL_NAME = None


def resolve_cross_encoder_model_path(
    model_name: str = DEFAULT_RERANKER_MODEL_NAME,
    hf_cache_dir: Path = HF_CACHE_DIR,
) -> str:
    candidate = Path(model_name)
    if candidate.exists():
        return str(candidate)

    model_cache_dir = Path(hf_cache_dir) / "hub" / f"models--{model_name.replace('/', '--')}"
    refs_main_path = model_cache_dir / "refs" / "main"
    if not refs_main_path.exists():
        return model_name

    snapshot_hash = refs_main_path.read_text(encoding="utf-8").strip()
    snapshot_dir = model_cache_dir / "snapshots" / snapshot_hash
    if snapshot_dir.exists() and (snapshot_dir / "config.json").exists():
        return str(snapshot_dir)
    return model_name


def get_cross_encoder_model(
    model_name: str = DEFAULT_RERANKER_MODEL_NAME,
    hf_cache_dir: Path = HF_CACHE_DIR,
):
    global CrossEncoder, _RERANKER_MODEL, _RERANKER_MODEL_NAME
    if _RERANKER_MODEL is not None and _RERANKER_MODEL_NAME == model_name:
        return _RERANKER_MODEL

    os.environ.setdefault("HF_HOME", str(hf_cache_dir))
    os.environ.setdefault("SENTENCE_TRANSFORMERS_HOME", str(Path(hf_cache_dir) / "sentence_transformers"))

    if CrossEncoder is None:
        try:
            from sentence_transformers import CrossEncoder as loaded_cross_encoder
        except ImportError as exc:
            raise RuntimeError(
                "Missing locked dependency sentence-transformers==3.0.1 for CrossEncoder reranking."
            ) from exc
        CrossEncoder = loaded_cross_encoder

    resolved = resolve_cross_encoder_model_path(model_name, hf_cache_dir=hf_cache_dir)
    _RERANKER_MODEL = CrossEncoder(resolved, max_length=256)
    _RERANKER_MODEL_NAME = model_name
    return _RERANKER_MODEL


def score_query_document_pairs(
    query: str,
    documents: list[str],
    *,
    model_name: str = DEFAULT_RERANKER_MODEL_NAME,
    hf_cache_dir: Path = HF_CACHE_DIR,
    batch_size: int = 32,
) -> list[float]:
    if not documents:
        return []
    model = get_cross_encoder_model(model_name=model_name, hf_cache_dir=hf_cache_dir)
    pairs = [(query, doc) for doc in documents]
    raw_scores = model.predict(pairs, batch_size=batch_size, show_progress_bar=False)
    return [float(score) for score in raw_scores]


def rerank_candidates(
    query: str,
    candidates: list[dict[str, Any]],
    *,
    top_k: int = 5,
    model_name: str = DEFAULT_RERANKER_MODEL_NAME,
    score_fn: ScoreFn | None = None,
    fallback_on_error: bool = True,
    hf_cache_dir: Path = HF_CACHE_DIR,
) -> dict[str, Any]:
    """Rerank retrieved review candidates with a Cross-Encoder and safe fallback.

    Returns a structured dict containing:
    - results: top_k reranked candidate dicts (shallow copies with rerank metadata)
    - reranker_applied: bool
    - reranker_model: str
    - warnings: list[str]
    """
    if not candidates:
        return {
            "results": [],
            "reranker_applied": False,
            "reranker_model": model_name,
            "warnings": [],
        }

    top_k = max(1, int(top_k))
    documents = [str(item.get("review_description", "") or "") for item in candidates]

    try:
        if score_fn is not None:
            logits = [float(score) for score in score_fn(query, documents)]
        else:
            logits = score_query_document_pairs(
                query,
                documents,
                model_name=model_name,
                hf_cache_dir=hf_cache_dir,
            )
        if len(logits) != len(candidates):
            raise ValueError(
                f"Reranker returned {len(logits)} scores for {len(candidates)} candidates."
            )
    except Exception as exc:
        if not fallback_on_error:
            raise
        fallback_items = [dict(item) for item in candidates[:top_k]]
        return {
            "results": fallback_items,
            "reranker_applied": False,
            "reranker_model": model_name,
            "warnings": [
                f"Cross-Encoder reranker unavailable ({exc}); fell back to Stage-1 ranking."
            ],
        }

    scored: list[tuple[float, int, dict[str, Any]]] = []
    for original_idx, (item, logit) in enumerate(zip(candidates, logits)):
        enriched = dict(item)
        enriched["pre_rerank_rank"] = original_idx + 1
        enriched["rerank_logit"] = round(float(logit), 6)
        enriched["rerank_score"] = round(_sigmoid(float(logit)), 6)
        scored.append((float(logit), -original_idx, enriched))

    scored.sort(key=lambda entry: (entry[0], entry[1]), reverse=True)
    reranked = [entry[2] for entry in scored[:top_k]]
    return {
        "results": reranked,
        "reranker_applied": True,
        "reranker_model": model_name,
        "warnings": [],
    }
