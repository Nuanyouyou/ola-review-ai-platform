from __future__ import annotations

import json
import os
import platform
from copy import deepcopy
from datetime import datetime
from pathlib import Path
from typing import Any, Iterable

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")

os.environ.setdefault("LOKY_MAX_CPU_COUNT", "1")

import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.cluster import KMeans
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import silhouette_score

try:
    from .config import (
        EMBEDDING_MODEL_NAME,
        LABELED_DATA_PATH,
        MODEL_METRICS_PATH,
        NEGATIVE_REVIEW_EMBEDDINGS_MINILM_PATH,
        NEGATIVE_REVIEWS_WITH_TOPICS_PATH,
        NEGATIVE_TOPIC_DISTRIBUTION_PATH,
        RANDOM_STATE,
        TOPIC_CLUSTERING_REPORT_ZH_PATH,
        TOPIC_KEYWORDS_PATH,
        TOPIC_SUMMARY_PATH,
    )
    from .train_baseline_models import _json_ready, load_labeled_reviews
except ImportError:
    from config import (
        EMBEDDING_MODEL_NAME,
        LABELED_DATA_PATH,
        MODEL_METRICS_PATH,
        NEGATIVE_REVIEW_EMBEDDINGS_MINILM_PATH,
        NEGATIVE_REVIEWS_WITH_TOPICS_PATH,
        NEGATIVE_TOPIC_DISTRIBUTION_PATH,
        RANDOM_STATE,
        TOPIC_CLUSTERING_REPORT_ZH_PATH,
        TOPIC_KEYWORDS_PATH,
        TOPIC_SUMMARY_PATH,
    )
    from train_baseline_models import _json_ready, load_labeled_reviews


TOPIC_K_RANGE = [4, 5, 6, 7, 8]
TOPIC_EMBEDDING_SETTINGS = {
    "normalize_embeddings": True,
    "batch_size": 32,
}


def filter_negative_reviews(df: pd.DataFrame) -> pd.DataFrame:
    required_columns = ["review_description", "sentiment_label"]
    missing = [column for column in required_columns if column not in df.columns]
    if missing:
        raise ValueError(f"Labeled data is missing required columns: {missing}")

    negative_df = df[df["sentiment_label"].eq("negative")].copy()
    negative_df = negative_df.dropna(subset=["review_description"])
    negative_df["review_description"] = negative_df["review_description"].astype(str).str.strip()
    negative_df = negative_df[negative_df["review_description"].ne("")]
    return negative_df.reset_index(drop=True)


def encode_negative_texts(
    texts: pd.Series,
    model_name: str = EMBEDDING_MODEL_NAME,
    normalize_embeddings: bool = True,
    batch_size: int = 32,
) -> np.ndarray:
    try:
        from sentence_transformers import SentenceTransformer
    except ImportError as exc:
        raise RuntimeError(
            "Missing locked dependency sentence-transformers==3.0.1. "
            "Install the locked requirements before running Phase 4."
        ) from exc

    model = SentenceTransformer(model_name)
    return model.encode(
        texts.astype(str).tolist(),
        batch_size=batch_size,
        show_progress_bar=True,
        normalize_embeddings=normalize_embeddings,
    )


def load_cached_embeddings(path: Path, expected_rows: int) -> np.ndarray | None:
    path = Path(path)
    if not path.exists():
        return None
    embeddings = np.load(path)
    if embeddings.shape[0] != expected_rows:
        return None
    return embeddings


def evaluate_kmeans_range(
    embeddings: np.ndarray,
    k_values: Iterable[int] = TOPIC_K_RANGE,
) -> dict[int, dict[str, float]]:
    results: dict[int, dict[str, float]] = {}
    n_samples = int(len(embeddings))
    for k in k_values:
        if k < 2 or k >= n_samples:
            continue
        model = KMeans(n_clusters=int(k), random_state=RANDOM_STATE, n_init=10)
        labels = model.fit_predict(embeddings)
        unique_labels = np.unique(labels)
        score = -1.0
        if len(unique_labels) > 1:
            score = float(silhouette_score(embeddings, labels, metric="cosine"))
        results[int(k)] = {
            "silhouette_score": score,
            "inertia": float(model.inertia_),
        }
    if not results:
        raise ValueError("No valid k values for KMeans evaluation.")
    return results


def select_best_k(k_selection: dict[int | str, dict[str, float]]) -> int:
    return max(
        (int(k) for k in k_selection.keys()),
        key=lambda k: (k_selection[k].get("silhouette_score") if k in k_selection else k_selection[str(k)].get("silhouette_score"), -k),
    )


def fit_kmeans(embeddings: np.ndarray, k: int) -> tuple[KMeans, np.ndarray]:
    model = KMeans(n_clusters=int(k), random_state=RANDOM_STATE, n_init=10)
    labels = model.fit_predict(embeddings)
    return model, labels


def extract_cluster_keywords(df: pd.DataFrame, top_n: int = 10) -> dict[int, list[str]]:
    if "topic_id" not in df.columns:
        raise ValueError("DataFrame must include topic_id before keyword extraction.")

    vectorizer = TfidfVectorizer(
        ngram_range=(1, 2),
        min_df=1,
        max_df=0.95,
        max_features=8000,
        stop_words="english",
    )
    matrix = vectorizer.fit_transform(df["review_description"].astype(str))
    feature_names = np.array(vectorizer.get_feature_names_out())
    keywords: dict[int, list[str]] = {}

    for topic_id in sorted(df["topic_id"].unique()):
        row_positions = np.flatnonzero(df["topic_id"].to_numpy() == topic_id)
        cluster_matrix = matrix[row_positions]
        mean_scores = np.asarray(cluster_matrix.mean(axis=0)).ravel()
        top_indices = mean_scores.argsort()[::-1]
        selected = [
            str(feature_names[index])
            for index in top_indices
            if mean_scores[index] > 0
        ][:top_n]
        keywords[int(topic_id)] = selected
    return keywords


def select_representative_reviews(
    df: pd.DataFrame,
    embeddings: np.ndarray,
    centroids: np.ndarray,
    top_n: int = 3,
) -> dict[int, list[dict[str, Any]]]:
    representatives: dict[int, list[dict[str, Any]]] = {}
    labels = df["topic_id"].to_numpy()
    has_review_id = "review_id" in df.columns

    for topic_id in sorted(df["topic_id"].unique()):
        row_positions = np.flatnonzero(labels == topic_id)
        distances = np.linalg.norm(embeddings[row_positions] - centroids[int(topic_id)], axis=1)
        nearest_order = np.argsort(distances)[:top_n]
        topic_representatives = []
        for order_index in nearest_order:
            row_position = int(row_positions[int(order_index)])
            row = df.iloc[row_position]
            item = {
                "review_id": str(row["review_id"]) if has_review_id else str(row_position),
                "review_description": str(row["review_description"]),
                "distance_to_centroid": float(distances[int(order_index)]),
            }
            for optional_column in ["rating", "review_date", "country_code", "laguage_code"]:
                if optional_column in df.columns and pd.notna(row[optional_column]):
                    item[optional_column] = row[optional_column].item() if hasattr(row[optional_column], "item") else row[optional_column]
            topic_representatives.append(item)
        representatives[int(topic_id)] = topic_representatives
    return representatives


def build_topic_name(topic_id: int, keywords: list[str], max_terms: int = 3) -> str:
    if not keywords:
        return f"Topic {topic_id}: no keywords"
    return f"Topic {topic_id}: {' / '.join(keywords[:max_terms])}"


def build_topic_summary(
    df: pd.DataFrame,
    keywords: dict[int, list[str]],
    representatives: dict[int, list[dict[str, Any]]],
) -> pd.DataFrame:
    total_rows = int(len(df))
    rows = []
    for topic_id in sorted(df["topic_id"].unique()):
        topic_id = int(topic_id)
        topic_size = int((df["topic_id"] == topic_id).sum())
        top_keywords = keywords.get(topic_id, [])
        representative_reviews = representatives.get(topic_id, [])
        rows.append(
            {
                "topic_id": topic_id,
                "topic_name": build_topic_name(topic_id, top_keywords),
                "topic_size": topic_size,
                "topic_share": float(topic_size / total_rows) if total_rows else 0.0,
                "top_keywords": json.dumps(top_keywords, ensure_ascii=False),
                "representative_reviews": json.dumps(representative_reviews, ensure_ascii=False),
            }
        )
    return pd.DataFrame(rows).sort_values("topic_id").reset_index(drop=True)


def topic_summary_records(summary_df: pd.DataFrame) -> list[dict[str, Any]]:
    records = []
    for row in summary_df.to_dict(orient="records"):
        parsed = dict(row)
        parsed["top_keywords"] = json.loads(parsed["top_keywords"])
        parsed["representative_reviews"] = json.loads(parsed["representative_reviews"])
        records.append(parsed)
    return records


def plot_topic_distribution(summary_df: pd.DataFrame, output_path: Path) -> None:
    plot_df = summary_df.copy()
    plt.figure(figsize=(9, 5))
    sns.barplot(data=plot_df, x="topic_name", y="topic_share", color="#4C78A8")
    plt.xlabel("")
    plt.ylabel("Topic share")
    plt.title("Negative Review Topic Distribution")
    plt.ylim(0, max(0.05, float(plot_df["topic_share"].max()) * 1.15))
    plt.xticks(rotation=20, ha="right")
    plt.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=180)
    plt.close()


def plot_topic_keywords(summary_df: pd.DataFrame, output_path: Path, max_keywords: int = 6) -> None:
    labels = []
    values = []
    for row in summary_df.to_dict(orient="records"):
        keywords = json.loads(row["top_keywords"])[:max_keywords]
        labels.append(f"{row['topic_name']}\n{', '.join(keywords)}")
        values.append(row["topic_size"])

    plt.figure(figsize=(10, max(4.5, len(labels) * 0.7)))
    sns.barplot(x=values, y=labels, color="#72B7B2")
    plt.xlabel("Topic size")
    plt.ylabel("")
    plt.title("Negative Review Topic Keywords")
    plt.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=180)
    plt.close()


def merge_topic_clustering_metrics(existing_payload: dict[str, Any], topic_payload: dict[str, Any]) -> dict[str, Any]:
    merged = deepcopy(existing_payload)
    merged["phase4_generated_at"] = datetime.now().isoformat(timespec="seconds")
    merged["topic_clustering"] = topic_payload
    merged.setdefault("outputs", {})
    merged["outputs"]["topic_clustering"] = topic_payload.get("outputs", {})
    return merged


def get_topic_dependency_versions() -> dict[str, str]:
    import importlib.metadata as metadata

    packages = ["sentence-transformers", "transformers", "torch", "scikit-learn", "pandas", "numpy", "matplotlib", "seaborn"]
    versions = {}
    for package in packages:
        try:
            versions[package] = metadata.version(package)
        except metadata.PackageNotFoundError:
            versions[package] = "NOT INSTALLED"
    return versions


def _format_float(value: float) -> str:
    return f"{value:.4f}"


def safe_console_text(text: Any, encoding: str = "gbk") -> str:
    return str(text).encode(encoding, errors="replace").decode(encoding)


def _k_selection_table(k_selection: dict[str, Any] | dict[int, Any]) -> str:
    lines = ["| k | Silhouette Score | Inertia |", "|---:|---:|---:|"]
    for key in sorted(k_selection, key=lambda value: int(value)):
        values = k_selection[key]
        lines.append(
            f"| {int(key)} | {_format_float(values['silhouette_score'])} | {_format_float(values['inertia'])} |"
        )
    return "\n".join(lines)


def _topic_table(records: list[dict[str, Any]]) -> str:
    lines = ["| Topic | Share | Size | Top Keywords |", "|---|---:|---:|---|"]
    for record in records:
        keywords = record["top_keywords"]
        lines.append(
            f"| {record['topic_name']} | {_format_float(record['topic_share'])} | "
            f"{record['topic_size']} | {', '.join(keywords[:8])} |"
        )
    return "\n".join(lines)


def _representative_review_sections(records: list[dict[str, Any]], max_reviews: int = 3) -> str:
    sections = []
    for record in records:
        lines = [f"### {record['topic_name']}", ""]
        for item in record["representative_reviews"][:max_reviews]:
            review_id = item.get("review_id", "")
            distance = _format_float(float(item.get("distance_to_centroid", 0.0)))
            text = str(item.get("review_description", "")).replace("\n", " ")
            lines.append(f"- review_id={review_id}, distance={distance}: {text}")
        sections.append("\n".join(lines))
    return "\n\n".join(sections)


def write_topic_clustering_report_zh(payload: dict[str, Any], output_path=TOPIC_CLUSTERING_REPORT_ZH_PATH) -> None:
    selected_k = payload["selected_k"]
    selected_score = payload["k_selection"][str(selected_k)]["silhouette_score"]
    records = payload["topic_summary_records"]
    embedding_settings = payload.get("embedding_settings", TOPIC_EMBEDDING_SETTINGS)
    lines = [
        "# Phase 4 负面评论主题聚类报告",
        "",
        "## 阶段范围",
        "",
        "本阶段只做真实聚类，不做 LLM 命名、RAG、Agent、Streamlit 或向量数据库。",
        "主题名称来自关键词，不是人工编造；第一版命名使用 `Topic id: keyword / keyword` 的自动格式。",
        "聚类结果是探索性分析，不等于绝对真实业务分类，后续可用 LLM 对主题进行业务化命名和总结。",
        "",
        "## 数据与方法",
        "",
        f"- 输入数据：data/processed/ola_reviews_labeled.csv",
        f"- negative 评论数量：{payload['negative_review_count']}",
        f"- embedding_model_name: {payload['embedding_model_name']}",
        f"- normalize_embeddings: {embedding_settings['normalize_embeddings']}",
        f"- clustering_method: {payload.get('clustering_method', 'KMeans')}",
        f"- random_state: {payload.get('random_state', RANDOM_STATE)}",
        f"- k_range: {payload.get('k_range', TOPIC_K_RANGE)}",
        "",
        "代表性评论使用距离 cluster centroid 最近的真实评论选择；关键词使用 TF-IDF 后按 cluster 聚合得到。",
        "",
        "## k 选择",
        "",
        _k_selection_table(payload["k_selection"]),
        "",
        f"最终选择 k={selected_k}，因为它在候选 k 中 silhouette score 最高（{_format_float(selected_score)}）。",
        "",
        "## 主题汇总",
        "",
        _topic_table(records),
        "",
        "## 代表性评论",
        "",
        _representative_review_sections(records),
        "",
        "## 局限性与下一步",
        "",
        "KMeans 聚类会强制每条负面评论进入某个 cluster，因此边界模糊的评论可能被分到近似主题。",
        "当前主题名称只来自关键词，适合作为可复现的探索起点，不应直接当作最终业务标签。",
        "后续可用 LLM 对主题进行业务化命名和总结，但必须基于这些真实评论和聚类结果，不能编造不存在的主题占比。",
    ]
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def load_existing_metrics(path=MODEL_METRICS_PATH) -> dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def run_topic_clustering() -> dict[str, Any]:
    labeled_df = load_labeled_reviews(LABELED_DATA_PATH)
    negative_df = filter_negative_reviews(labeled_df)

    embeddings = load_cached_embeddings(NEGATIVE_REVIEW_EMBEDDINGS_MINILM_PATH, expected_rows=len(negative_df))
    embedding_cache_used = embeddings is not None
    if embeddings is None:
        embeddings = encode_negative_texts(
            negative_df["review_description"],
            model_name=EMBEDDING_MODEL_NAME,
            normalize_embeddings=TOPIC_EMBEDDING_SETTINGS["normalize_embeddings"],
            batch_size=TOPIC_EMBEDDING_SETTINGS["batch_size"],
        )
        NEGATIVE_REVIEW_EMBEDDINGS_MINILM_PATH.parent.mkdir(parents=True, exist_ok=True)
        np.save(NEGATIVE_REVIEW_EMBEDDINGS_MINILM_PATH, embeddings)

    k_selection = evaluate_kmeans_range(embeddings, TOPIC_K_RANGE)
    selected_k = select_best_k(k_selection)
    model, labels = fit_kmeans(embeddings, selected_k)

    negative_with_topics = negative_df.copy()
    negative_with_topics["topic_id"] = labels.astype(int)
    keywords = extract_cluster_keywords(negative_with_topics)
    representatives = select_representative_reviews(negative_with_topics, embeddings, model.cluster_centers_)
    summary_df = build_topic_summary(negative_with_topics, keywords, representatives)
    topic_names = summary_df.set_index("topic_id")["topic_name"].to_dict()
    negative_with_topics["topic_name"] = negative_with_topics["topic_id"].map(topic_names)
    negative_with_topics["topic_keywords"] = negative_with_topics["topic_id"].map(
        {topic_id: json.dumps(values, ensure_ascii=False) for topic_id, values in keywords.items()}
    )

    NEGATIVE_REVIEWS_WITH_TOPICS_PATH.parent.mkdir(parents=True, exist_ok=True)
    negative_with_topics.to_csv(NEGATIVE_REVIEWS_WITH_TOPICS_PATH, index=False)
    summary_df.to_csv(TOPIC_SUMMARY_PATH, index=False)
    plot_topic_distribution(summary_df, NEGATIVE_TOPIC_DISTRIBUTION_PATH)
    plot_topic_keywords(summary_df, TOPIC_KEYWORDS_PATH)

    records = topic_summary_records(summary_df)
    topic_payload = {
        "phase": "Phase 4",
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "python_version": platform.python_version(),
        "dependency_versions": get_topic_dependency_versions(),
        "negative_review_count": int(len(negative_df)),
        "embedding_model_name": EMBEDDING_MODEL_NAME,
        "embedding_settings": dict(TOPIC_EMBEDDING_SETTINGS),
        "embedding_cache_used": bool(embedding_cache_used),
        "clustering_method": "KMeans",
        "random_state": RANDOM_STATE,
        "k_range": list(TOPIC_K_RANGE),
        "selected_k": int(selected_k),
        "k_selection": {str(key): value for key, value in k_selection.items()},
        "topic_summary_records": records,
        "outputs": {
            "negative_reviews_with_topics": str(NEGATIVE_REVIEWS_WITH_TOPICS_PATH),
            "topic_summary": str(TOPIC_SUMMARY_PATH),
            "negative_review_embeddings": str(NEGATIVE_REVIEW_EMBEDDINGS_MINILM_PATH),
            "negative_topic_distribution": str(NEGATIVE_TOPIC_DISTRIBUTION_PATH),
            "topic_keywords": str(TOPIC_KEYWORDS_PATH),
            "report_zh": str(TOPIC_CLUSTERING_REPORT_ZH_PATH),
        },
        "scope_note": "Real clustering only; no LLM naming, RAG, Agent, Streamlit, or vector database.",
    }

    write_topic_clustering_report_zh(topic_payload)
    existing_payload = load_existing_metrics()
    merged_payload = merge_topic_clustering_metrics(existing_payload, _json_ready(topic_payload))
    MODEL_METRICS_PATH.write_text(json.dumps(_json_ready(merged_payload), indent=2, ensure_ascii=False), encoding="utf-8")
    return merged_payload


def print_summary(payload: dict[str, Any]) -> None:
    topic_payload = payload["topic_clustering"]
    print("Negative review topic clustering:")
    print(f"- negative_review_count={topic_payload['negative_review_count']}")
    print(f"- selected_k={topic_payload['selected_k']}")
    for record in topic_payload["topic_summary_records"]:
        keywords = safe_console_text(", ".join(record["top_keywords"][:6]))
        topic_name = safe_console_text(record["topic_name"])
        print(
            f"- {topic_name}: "
            f"size={record['topic_size']}, "
            f"share={record['topic_share']:.4f}, "
            f"keywords={keywords}"
        )
    print(f"Saved metrics to: {MODEL_METRICS_PATH}")


def main() -> None:
    payload = run_topic_clustering()
    print_summary(payload)


if __name__ == "__main__":
    main()
