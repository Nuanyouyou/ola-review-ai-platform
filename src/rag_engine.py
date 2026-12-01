from __future__ import annotations

import json
import os
from copy import deepcopy
from datetime import datetime
from pathlib import Path
from typing import Any

try:
    from .build_vectorstore import (
        ALL_REVIEWS_COLLECTION,
        EXAMPLE_QUERIES,
        METADATA_FIELDS,
        NEGATIVE_REVIEWS_COLLECTION,
        VECTORSTORE_EMBEDDING_SETTINGS,
        clean_metadata_value,
    )
    from .config import CHROMA_DIR, EMBEDDING_MODEL_NAME, HF_CACHE_DIR, MODEL_METRICS_PATH, RAG_RETRIEVAL_REPORT_ZH_PATH
    from .train_baseline_models import _json_ready
except ImportError:
    from build_vectorstore import (
        ALL_REVIEWS_COLLECTION,
        EXAMPLE_QUERIES,
        METADATA_FIELDS,
        NEGATIVE_REVIEWS_COLLECTION,
        VECTORSTORE_EMBEDDING_SETTINGS,
        clean_metadata_value,
    )
    from config import CHROMA_DIR, EMBEDDING_MODEL_NAME, HF_CACHE_DIR, MODEL_METRICS_PATH, RAG_RETRIEVAL_REPORT_ZH_PATH
    from train_baseline_models import _json_ready


SentenceTransformer = None
_QUERY_EMBEDDING_MODEL = None
_QUERY_EMBEDDING_MODEL_NAME = None


def build_where_filter(filters: dict[str, Any] | None) -> dict[str, Any] | None:
    if not filters:
        return None
    clauses = []
    for key, value in filters.items():
        if isinstance(value, (list, tuple, set)):
            cleaned_values = [clean_metadata_value(item) for item in value]
            clauses.append({key: {"$in": cleaned_values}})
        else:
            cleaned = clean_metadata_value(value)
            clauses.append({key: {"$eq": cleaned}})
    if len(clauses) == 1:
        return clauses[0]
    return {"$and": clauses}


def flatten_first_chroma_result(chroma_result: dict[str, Any], key: str) -> list[Any]:
    values = chroma_result.get(key) or [[]]
    if values and isinstance(values[0], list):
        return values[0]
    return values


def format_query_results(chroma_result: dict[str, Any]) -> list[dict[str, Any]]:
    ids = flatten_first_chroma_result(chroma_result, "ids")
    documents = flatten_first_chroma_result(chroma_result, "documents")
    metadatas = flatten_first_chroma_result(chroma_result, "metadatas")
    distances = flatten_first_chroma_result(chroma_result, "distances")
    results = []
    for index, document_id in enumerate(ids):
        metadata = metadatas[index] if index < len(metadatas) and metadatas[index] else {}
        distance = float(distances[index]) if index < len(distances) and distances[index] is not None else None
        item = {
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
            "distance": distance,
            "similarity": (1.0 - distance) if distance is not None else None,
        }
        results.append(item)
    return results


def get_chroma_client(persist_directory: Path = CHROMA_DIR):
    try:
        import chromadb
    except ImportError as exc:
        raise RuntimeError(
            "Missing locked dependency chromadb==0.5.5. "
            "Install chromadb==0.5.5 from requirements.txt before querying vectorstore."
        ) from exc
    return chromadb.PersistentClient(path=str(persist_directory))


def reset_query_embedding_model_cache() -> None:
    global _QUERY_EMBEDDING_MODEL, _QUERY_EMBEDDING_MODEL_NAME
    _QUERY_EMBEDDING_MODEL = None
    _QUERY_EMBEDDING_MODEL_NAME = None


def get_query_embedding_model(model_name: str = EMBEDDING_MODEL_NAME):
    global SentenceTransformer, _QUERY_EMBEDDING_MODEL, _QUERY_EMBEDDING_MODEL_NAME
    if _QUERY_EMBEDDING_MODEL is not None and _QUERY_EMBEDDING_MODEL_NAME == model_name:
        return _QUERY_EMBEDDING_MODEL

    os.environ.setdefault("HF_HOME", str(HF_CACHE_DIR))
    os.environ.setdefault("SENTENCE_TRANSFORMERS_HOME", str(HF_CACHE_DIR / "sentence_transformers"))

    if SentenceTransformer is None:
        try:
            from sentence_transformers import SentenceTransformer as loaded_sentence_transformer
        except ImportError as exc:
            raise RuntimeError(
                "Missing locked dependency sentence-transformers==3.0.1. "
                "Install locked requirements before querying vectorstore."
            ) from exc
        SentenceTransformer = loaded_sentence_transformer

    resolved_model_name = resolve_sentence_transformer_model_path(model_name)
    _QUERY_EMBEDDING_MODEL = SentenceTransformer(resolved_model_name)
    _QUERY_EMBEDDING_MODEL_NAME = model_name
    return _QUERY_EMBEDDING_MODEL


def resolve_sentence_transformer_model_path(model_name: str = EMBEDDING_MODEL_NAME) -> str:
    candidate = Path(model_name)
    if candidate.exists():
        return str(candidate)

    model_cache_dir = HF_CACHE_DIR / "hub" / f"models--{model_name.replace('/', '--')}"
    refs_main_path = model_cache_dir / "refs" / "main"
    if not refs_main_path.exists():
        return model_name

    snapshot_hash = refs_main_path.read_text(encoding="utf-8").strip()
    snapshot_dir = model_cache_dir / "snapshots" / snapshot_hash
    required_files = ["config.json", "modules.json"]
    if snapshot_dir.exists() and all((snapshot_dir / filename).exists() for filename in required_files):
        return str(snapshot_dir)
    return model_name


def encode_query(question: str) -> list[float]:
    model = get_query_embedding_model(EMBEDDING_MODEL_NAME)
    embedding = model.encode(
        [question],
        normalize_embeddings=VECTORSTORE_EMBEDDING_SETTINGS["normalize_embeddings"],
        show_progress_bar=False,
    )[0]
    return embedding.tolist() if hasattr(embedding, "tolist") else list(embedding)


def query_reviews(
    question: str,
    collection_name: str = ALL_REVIEWS_COLLECTION,
    top_k: int = 5,
    filters: dict[str, Any] | None = None,
    persist_directory: Path = CHROMA_DIR,
) -> list[dict[str, Any]]:
    client = get_chroma_client(persist_directory)
    collection = client.get_collection(collection_name)
    query_embedding = encode_query(question)
    where = build_where_filter(filters)
    query_kwargs = {
        "query_embeddings": [query_embedding],
        "n_results": top_k,
        "include": ["documents", "metadatas", "distances"],
    }
    if where:
        query_kwargs["where"] = where
    result = collection.query(**query_kwargs)
    return format_query_results(result)


def merge_retrieval_metrics(existing_payload: dict[str, Any], retrieval_payload: dict[str, Any]) -> dict[str, Any]:
    merged = deepcopy(existing_payload)
    merged["phase5_generated_at"] = datetime.now().isoformat(timespec="seconds")
    merged["rag_retrieval"] = retrieval_payload
    merged.setdefault("outputs", {})
    merged["outputs"]["rag_retrieval"] = retrieval_payload.get("outputs", {})
    return merged


def _format_result_line(result: dict[str, Any]) -> str:
    distance = result.get("distance")
    distance_text = f"{distance:.4f}" if isinstance(distance, (int, float)) else ""
    review_text = str(result.get("review_description", "")).replace("\n", " ")
    return (
        f"- review_id={result.get('review_id', '')}, "
        f"rating={result.get('rating', '')}, "
        f"sentiment={result.get('sentiment_label', '')}, "
        f"topic={result.get('topic_name', '')}, "
        f"distance={distance_text}: {review_text}"
    )


def write_retrieval_report_zh(payload: dict[str, Any], output_path=RAG_RETRIEVAL_REPORT_ZH_PATH) -> None:
    lines = [
        "# Phase 5 RAG 检索层报告",
        "",
        "## 阶段范围",
        "",
        "本阶段只做向量数据库与评论检索层，不做 LLM 总结、Agent、Streamlit、RAG 评估或 Prompt Engineering。",
        "检索函数只返回真实用户评论，不生成最终回答。",
        "",
        "## 数据来源与 Collection 设计",
        "",
        f"- persist_directory: {payload['persist_directory']}",
        f"- embedding_model_name: {payload['embedding_model_name']}",
        f"- normalize_embeddings: {payload['embedding_settings']['normalize_embeddings']}",
        "",
    ]
    for collection_name, values in payload["collections"].items():
        lines.extend(
            [
                f"### {collection_name}",
                "",
                f"- data_source: {values['data_source']}",
                f"- document_count: {values['document_count']}",
                f"- metadata_fields: {', '.join(values.get('metadata_fields', METADATA_FIELDS))}",
                *(
                    [
                        "- ola_all_reviews 已补充 negative 评论的 topic metadata。",
                        f"- topic_metadata_source: {values.get('topic_metadata_source', '')}",
                        f"- topic_metadata_review_count: {values.get('topic_metadata_review_count', 0)}",
                    ]
                    if values.get("negative_topic_metadata_joined")
                    else []
                ),
                "",
            ]
        )

    lines.extend(["## 示例查询 Top-k", ""])
    for query, results in payload.get("example_queries", {}).items():
        lines.extend([f"### {query}", ""])
        for result in results:
            lines.append(_format_result_line(result))
        lines.append("")

    lines.extend(
        [
            "## 检索局限性",
            "",
            "- 当前只做向量相似度召回，不判断答案是否充分。",
            "- 评论存在短文本、多语言、拼写错误和噪声，可能影响 embedding 相似度。",
            "- topic 信息来自 Phase 4 的探索性聚类，不等于最终业务分类。",
            "- 本阶段没有做 RAG 检索质量评估，因此不能声明 Precision@K 或 Hit@K。",
            "",
            "## 下一步",
            "",
            "Phase 5.5 将做检索质量评估，建议构建小型 query set，并计算 Precision@3、Precision@5、Hit@5 和可选 MRR。",
        ]
    )
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def load_existing_metrics(path=MODEL_METRICS_PATH) -> dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def save_retrieval_payload(payload: dict[str, Any]) -> dict[str, Any]:
    existing = load_existing_metrics()
    merged = merge_retrieval_metrics(existing, _json_ready(payload))
    MODEL_METRICS_PATH.write_text(json.dumps(_json_ready(merged), ensure_ascii=False, indent=2), encoding="utf-8")
    return merged
