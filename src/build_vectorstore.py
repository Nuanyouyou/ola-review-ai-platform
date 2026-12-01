from __future__ import annotations

import json
import math
import os
import platform
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

try:
    from .config import (
        ALL_REVIEW_EMBEDDINGS_MINILM_PATH,
        CHROMA_DIR,
        EMBEDDING_MODEL_NAME,
        LABELED_DATA_PATH,
        MODEL_METRICS_PATH,
        NEGATIVE_REVIEW_EMBEDDINGS_MINILM_PATH,
        NEGATIVE_REVIEWS_WITH_TOPICS_PATH,
        RAG_RETRIEVAL_REPORT_ZH_PATH,
    )
    from .train_baseline_models import _json_ready, load_labeled_reviews
except ImportError:
    from config import (
        ALL_REVIEW_EMBEDDINGS_MINILM_PATH,
        CHROMA_DIR,
        EMBEDDING_MODEL_NAME,
        LABELED_DATA_PATH,
        MODEL_METRICS_PATH,
        NEGATIVE_REVIEW_EMBEDDINGS_MINILM_PATH,
        NEGATIVE_REVIEWS_WITH_TOPICS_PATH,
        RAG_RETRIEVAL_REPORT_ZH_PATH,
    )
    from train_baseline_models import _json_ready, load_labeled_reviews


ALL_REVIEWS_COLLECTION = "ola_all_reviews"
NEGATIVE_REVIEWS_COLLECTION = "ola_negative_reviews"
VECTORSTORE_EMBEDDING_SETTINGS = {
    "normalize_embeddings": True,
    "batch_size": 32,
}
METADATA_FIELDS = [
    "review_id",
    "rating",
    "sentiment_label",
    "review_date",
    "country_code",
    "appVersion",
    "thumbs_up",
    "topic_id",
    "topic_name",
]
TOPIC_METADATA_FIELDS = ["topic_id", "topic_name"]
EXAMPLE_QUERIES = [
    "driver cancelled ride",
    "refund payment issue",
    "app login not working",
    "customer support problem",
    "extra fare charged",
]


def clean_metadata_value(value: Any) -> str | int | float | bool:
    if value is None:
        return ""
    try:
        if pd.isna(value):
            return ""
    except TypeError:
        pass
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, (bool, int, float, str)):
        if isinstance(value, float) and math.isnan(value):
            return ""
        return value
    return str(value)


def build_review_metadata(row: pd.Series) -> dict[str, str | int | float | bool]:
    metadata = {}
    for field in METADATA_FIELDS:
        metadata[field] = clean_metadata_value(row[field]) if field in row.index else ""
    return metadata


def prepare_chroma_records(df: pd.DataFrame) -> tuple[list[str], list[str], list[dict[str, Any]]]:
    if "review_description" not in df.columns:
        raise ValueError("DataFrame must include review_description.")
    ids: list[str] = []
    documents: list[str] = []
    metadatas: list[dict[str, Any]] = []
    for index, row in df.reset_index(drop=True).iterrows():
        review_id = clean_metadata_value(row["review_id"]) if "review_id" in row.index else f"row_{index}"
        ids.append(str(review_id) if str(review_id) else f"row_{index}")
        documents.append(str(row["review_description"]))
        metadatas.append(build_review_metadata(row))
    return ids, documents, metadatas


def merge_negative_topics_into_all_reviews(
    all_reviews: pd.DataFrame,
    negative_reviews_with_topics: pd.DataFrame,
) -> pd.DataFrame:
    if "review_id" not in all_reviews.columns:
        raise ValueError("all_reviews must include review_id.")
    if "review_id" not in negative_reviews_with_topics.columns:
        raise ValueError("negative_reviews_with_topics must include review_id.")

    merged_reviews = all_reviews.copy()
    topic_columns = ["review_id", *TOPIC_METADATA_FIELDS]
    available_topic_columns = [column for column in topic_columns if column in negative_reviews_with_topics.columns]
    topic_lookup = (
        negative_reviews_with_topics[available_topic_columns]
        .drop_duplicates(subset=["review_id"], keep="first")
        .copy()
    )
    for field in TOPIC_METADATA_FIELDS:
        if field not in topic_lookup.columns:
            topic_lookup[field] = pd.NA

    merged_reviews = merged_reviews.drop(columns=TOPIC_METADATA_FIELDS, errors="ignore")
    return merged_reviews.merge(topic_lookup[topic_columns], on="review_id", how="left", sort=False)


def load_cached_embeddings(path: Path, expected_rows: int) -> np.ndarray | None:
    path = Path(path)
    if not path.exists():
        return None
    embeddings = np.load(path)
    if embeddings.shape[0] != expected_rows:
        return None
    return embeddings


def encode_documents(
    documents: list[str],
    cache_path: Path | None = None,
    model_name: str = EMBEDDING_MODEL_NAME,
    normalize_embeddings: bool = True,
    batch_size: int = 32,
) -> np.ndarray:
    if cache_path is not None:
        cached = load_cached_embeddings(cache_path, expected_rows=len(documents))
        if cached is not None:
            return cached
    try:
        from sentence_transformers import SentenceTransformer
    except ImportError as exc:
        raise RuntimeError(
            "Missing locked dependency sentence-transformers==3.0.1. "
            "Install locked requirements before building vectorstore."
        ) from exc

    os.environ.setdefault("HF_HOME", str(Path.cwd() / ".cache" / "huggingface"))
    model = SentenceTransformer(model_name)
    embeddings = model.encode(
        documents,
        batch_size=batch_size,
        show_progress_bar=True,
        normalize_embeddings=normalize_embeddings,
    )
    if cache_path is not None:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        np.save(cache_path, embeddings)
    return embeddings


def get_chroma_client(persist_directory: Path = CHROMA_DIR):
    try:
        import chromadb
    except ImportError as exc:
        raise RuntimeError(
            "Missing locked dependency chromadb==0.5.5. "
            "Install chromadb==0.5.5 from requirements.txt before building vectorstore."
        ) from exc
    persist_directory.mkdir(parents=True, exist_ok=True)
    return chromadb.PersistentClient(path=str(persist_directory))


def recreate_collection(client: Any, collection_name: str):
    try:
        client.delete_collection(collection_name)
    except Exception:
        pass
    return client.get_or_create_collection(
        name=collection_name,
        metadata={"hnsw:space": "cosine"},
    )


def upsert_in_batches(
    collection: Any,
    ids: list[str],
    documents: list[str],
    metadatas: list[dict[str, Any]],
    embeddings: np.ndarray,
    batch_size: int = 256,
) -> None:
    for start in range(0, len(ids), batch_size):
        end = start + batch_size
        collection.upsert(
            ids=ids[start:end],
            documents=documents[start:end],
            metadatas=metadatas[start:end],
            embeddings=embeddings[start:end].tolist(),
        )


def build_collection(
    df: pd.DataFrame,
    collection_name: str,
    cache_path: Path | None,
    persist_directory: Path = CHROMA_DIR,
) -> dict[str, Any]:
    ids, documents, metadatas = prepare_chroma_records(df)
    embeddings = encode_documents(
        documents,
        cache_path=cache_path,
        model_name=EMBEDDING_MODEL_NAME,
        normalize_embeddings=VECTORSTORE_EMBEDDING_SETTINGS["normalize_embeddings"],
        batch_size=VECTORSTORE_EMBEDDING_SETTINGS["batch_size"],
    )
    client = get_chroma_client(persist_directory)
    collection = recreate_collection(client, collection_name)
    upsert_in_batches(collection, ids, documents, metadatas, embeddings)
    return {
        "collection_name": collection_name,
        "document_count": int(collection.count()),
        "embedding_cache_path": str(cache_path) if cache_path else "",
        "metadata_fields": list(METADATA_FIELDS),
    }


def build_all_reviews_vectorstore(persist_directory: Path = CHROMA_DIR) -> dict[str, Any]:
    all_reviews = load_labeled_reviews(LABELED_DATA_PATH)
    negative_reviews = load_negative_reviews(NEGATIVE_REVIEWS_WITH_TOPICS_PATH)
    df = merge_negative_topics_into_all_reviews(all_reviews, negative_reviews)
    result = build_collection(
        df=df,
        collection_name=ALL_REVIEWS_COLLECTION,
        cache_path=ALL_REVIEW_EMBEDDINGS_MINILM_PATH,
        persist_directory=persist_directory,
    )
    result["data_source"] = str(LABELED_DATA_PATH)
    result["topic_metadata_source"] = str(NEGATIVE_REVIEWS_WITH_TOPICS_PATH)
    result["negative_topic_metadata_joined"] = True
    result["topic_metadata_review_count"] = int(df["topic_id"].notna().sum())
    return result


def load_negative_reviews(path: Path = NEGATIVE_REVIEWS_WITH_TOPICS_PATH) -> pd.DataFrame:
    df = pd.read_csv(path)
    usable_df = df.dropna(subset=["review_description"]).copy()
    usable_df["review_description"] = usable_df["review_description"].astype(str).str.strip()
    usable_df = usable_df[usable_df["review_description"].ne("")]
    return usable_df.reset_index(drop=True)


def build_negative_reviews_vectorstore(persist_directory: Path = CHROMA_DIR) -> dict[str, Any]:
    df = load_negative_reviews(NEGATIVE_REVIEWS_WITH_TOPICS_PATH)
    result = build_collection(
        df=df,
        collection_name=NEGATIVE_REVIEWS_COLLECTION,
        cache_path=NEGATIVE_REVIEW_EMBEDDINGS_MINILM_PATH,
        persist_directory=persist_directory,
    )
    result["data_source"] = str(NEGATIVE_REVIEWS_WITH_TOPICS_PATH)
    return result


def get_dependency_versions() -> dict[str, str]:
    import importlib.metadata as metadata

    packages = ["chromadb", "sentence-transformers", "transformers", "torch", "pandas", "numpy"]
    versions = {}
    for package in packages:
        try:
            versions[package] = metadata.version(package)
        except metadata.PackageNotFoundError:
            versions[package] = "NOT INSTALLED"
    return versions


def build_vectorstores() -> dict[str, Any]:
    all_reviews = build_all_reviews_vectorstore(CHROMA_DIR)
    negative_reviews = build_negative_reviews_vectorstore(CHROMA_DIR)
    return {
        "phase": "Phase 5",
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "python_version": platform.python_version(),
        "dependency_versions": get_dependency_versions(),
        "persist_directory": str(CHROMA_DIR),
        "embedding_model_name": EMBEDDING_MODEL_NAME,
        "embedding_settings": dict(VECTORSTORE_EMBEDDING_SETTINGS),
        "collections": {
            ALL_REVIEWS_COLLECTION: all_reviews,
            NEGATIVE_REVIEWS_COLLECTION: negative_reviews,
        },
        "scope_note": "Retrieval layer only; no LLM summary, Agent, Streamlit, RAG evaluation, or Prompt Engineering.",
    }


def run_example_queries(top_k: int = 3) -> dict[str, list[dict[str, Any]]]:
    try:
        from .rag_engine import query_reviews
    except ImportError:
        from rag_engine import query_reviews

    results = {}
    for query in EXAMPLE_QUERIES:
        collection_name = NEGATIVE_REVIEWS_COLLECTION if query != "app login not working" else ALL_REVIEWS_COLLECTION
        results[query] = query_reviews(
            query,
            collection_name=collection_name,
            top_k=top_k,
            persist_directory=CHROMA_DIR,
        )
    return results


def run_phase5_retrieval_build() -> dict[str, Any]:
    try:
        from .rag_engine import save_retrieval_payload, write_retrieval_report_zh
    except ImportError:
        from rag_engine import save_retrieval_payload, write_retrieval_report_zh

    payload = build_vectorstores()
    payload["example_queries"] = run_example_queries(top_k=3)
    payload["outputs"] = {
        "vectorstore_dir": str(CHROMA_DIR),
        "report_zh": str(RAG_RETRIEVAL_REPORT_ZH_PATH),
    }
    write_retrieval_report_zh(payload, RAG_RETRIEVAL_REPORT_ZH_PATH)
    return save_retrieval_payload(payload)


def main() -> None:
    payload = run_phase5_retrieval_build()
    retrieval_payload = payload.get("rag_retrieval", payload)
    summary = {
        "phase": retrieval_payload.get("phase"),
        "persist_directory": retrieval_payload.get("persist_directory"),
        "collections": {
            name: values.get("document_count")
            for name, values in retrieval_payload.get("collections", {}).items()
        },
        "report_zh": retrieval_payload.get("outputs", {}).get("report_zh"),
    }
    print(json.dumps(_json_ready(summary), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
