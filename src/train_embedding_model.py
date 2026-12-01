from __future__ import annotations

import json
import platform
from copy import deepcopy
from datetime import datetime
from pathlib import Path
from typing import Any

import joblib
import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

try:
    from .config import (
        EMBEDDING_MODEL_NAME,
        EMBEDDING_MODEL_REPORT_ZH_PATH,
        EMBEDDING_SPLIT_METADATA_PATH,
        EMBEDDINGS_TEST_MINILM_PATH,
        EMBEDDINGS_TRAIN_MINILM_PATH,
        LABEL_ORDER,
        LABELED_DATA_PATH,
        MODEL_COMPARISON_WITH_EMBEDDING_PATH,
        MODEL_METRICS_PATH,
        SENTENCE_BERT_CONFUSION_MATRIX_PATH,
        SENTENCE_BERT_LR_MODEL_PATH,
        RANDOM_STATE,
    )
    from .evaluate_models import compute_model_metrics, plot_confusion_matrix
    from .train_baseline_models import _json_ready, dependency_versions, load_labeled_reviews
except ImportError:
    from config import (
        EMBEDDING_MODEL_NAME,
        EMBEDDING_MODEL_REPORT_ZH_PATH,
        EMBEDDING_SPLIT_METADATA_PATH,
        EMBEDDINGS_TEST_MINILM_PATH,
        EMBEDDINGS_TRAIN_MINILM_PATH,
        LABEL_ORDER,
        LABELED_DATA_PATH,
        MODEL_COMPARISON_WITH_EMBEDDING_PATH,
        MODEL_METRICS_PATH,
        SENTENCE_BERT_CONFUSION_MATRIX_PATH,
        SENTENCE_BERT_LR_MODEL_PATH,
        RANDOM_STATE,
    )
    from evaluate_models import compute_model_metrics, plot_confusion_matrix
    from train_baseline_models import _json_ready, dependency_versions, load_labeled_reviews


EMBEDDING_MODEL_KEY = "sentence_bert_logistic_regression"
EMBEDDING_SETTINGS = {
    "normalize_embeddings": True,
    "batch_size": 32,
}


def split_reviews_with_indices(df: pd.DataFrame, test_size: float = 0.2) -> dict[str, Any]:
    indices = df.index.to_numpy()
    train_indices, test_indices = train_test_split(
        indices,
        test_size=test_size,
        stratify=df["sentiment_label"],
        random_state=RANDOM_STATE,
    )
    return {
        "train_indices": train_indices,
        "test_indices": test_indices,
        "X_train": df.loc[train_indices, "review_description"],
        "X_test": df.loc[test_indices, "review_description"],
        "y_train": df.loc[train_indices, "sentiment_label"],
        "y_test": df.loc[test_indices, "sentiment_label"],
    }


def _distribution(labels: pd.Series) -> dict[str, int]:
    return {label: int((labels == label).sum()) for label in LABEL_ORDER}


def build_split_metadata(df: pd.DataFrame, split: dict[str, Any]) -> dict[str, Any]:
    train_indices = split["train_indices"].tolist()
    test_indices = split["test_indices"].tolist()
    has_review_id = "review_id" in df.columns
    return {
        "label_order": LABEL_ORDER,
        "split_config": {
            "test_size": 0.2,
            "stratified": True,
            "random_state": RANDOM_STATE,
            "split_source": "same ordered labeled dataframe and sklearn train_test_split parameters as Phase 2",
        },
        "train_rows": int(len(train_indices)),
        "test_rows": int(len(test_indices)),
        "train_indices": train_indices,
        "test_indices": test_indices,
        "train_review_ids": df.loc[train_indices, "review_id"].tolist() if has_review_id else [],
        "test_review_ids": df.loc[test_indices, "review_id"].tolist() if has_review_id else [],
        "train_label_distribution": _distribution(split["y_train"]),
        "test_label_distribution": _distribution(split["y_test"]),
    }


def encode_texts(
    texts: pd.Series,
    model_name: str = EMBEDDING_MODEL_NAME,
    normalize_embeddings: bool = True,
    batch_size: int = 32,
) -> np.ndarray:
    try:
        from sentence_transformers import SentenceTransformer
    except ImportError as exc:
        raise RuntimeError(
            "Missing locked Phase 3 dependency sentence-transformers==3.0.1. "
            "Install the locked requirements before running this script."
        ) from exc

    model = SentenceTransformer(model_name)
    return model.encode(
        texts.astype(str).tolist(),
        batch_size=batch_size,
        show_progress_bar=True,
        normalize_embeddings=normalize_embeddings,
    )


def train_embedding_classifier(train_embeddings: np.ndarray, y_train: pd.Series) -> tuple[LogisticRegression, LabelEncoder]:
    label_encoder = LabelEncoder()
    label_encoder.fit(y_train)
    if list(label_encoder.classes_) != LABEL_ORDER:
        raise ValueError(f"Unexpected label order from training data: {list(label_encoder.classes_)}")

    classifier = LogisticRegression(
        class_weight="balanced",
        random_state=RANDOM_STATE,
        max_iter=2000,
    )
    classifier.fit(train_embeddings, label_encoder.transform(y_train))
    return classifier, label_encoder


def evaluate_embedding_classifier(
    classifier: LogisticRegression,
    label_encoder: LabelEncoder,
    test_embeddings: np.ndarray,
    y_test: pd.Series,
) -> dict[str, Any]:
    y_pred_encoded = classifier.predict(test_embeddings)
    y_pred = label_encoder.inverse_transform(y_pred_encoded)
    return compute_model_metrics(y_test.to_numpy(), y_pred, label_order=LABEL_ORDER)


def save_classifier_bundle(
    output_path: Path,
    classifier: LogisticRegression,
    label_encoder: LabelEncoder,
    split_metadata: dict[str, Any],
    embedding_model_name: str = EMBEDDING_MODEL_NAME,
    embedding_settings: dict[str, Any] = EMBEDDING_SETTINGS,
) -> None:
    bundle = {
        "classifier": classifier,
        "label_encoder": label_encoder,
        "embedding_model_name": embedding_model_name,
        "embedding_settings": dict(embedding_settings),
        "label_order": LABEL_ORDER,
        "split_config": split_metadata.get(
            "split_config",
            {"test_size": 0.2, "stratified": True, "random_state": RANDOM_STATE},
        ),
        "split_metadata": split_metadata,
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, output_path)


def build_embedding_comparison(
    embedding_metrics: dict[str, Any],
    baseline_metrics: dict[str, Any],
    baseline_model_name: str,
) -> dict[str, Any]:
    comparison = {
        "baseline_model_name": baseline_model_name,
        "accuracy_delta": embedding_metrics["accuracy"] - baseline_metrics["accuracy"],
        "macro_f1_delta": embedding_metrics["macro_f1"] - baseline_metrics["macro_f1"],
        "weighted_f1_delta": embedding_metrics["weighted_f1"] - baseline_metrics["weighted_f1"],
    }
    for label in LABEL_ORDER:
        for metric in ["precision", "recall", "f1"]:
            comparison[f"{label}_{metric}_delta"] = (
                embedding_metrics["per_class"][label][metric] - baseline_metrics["per_class"][label][metric]
            )
    comparison["neutral_recall_delta"] = comparison["neutral_recall_delta"]
    return comparison


def load_model_metrics(path=MODEL_METRICS_PATH) -> dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def merge_embedding_metrics(
    baseline_payload: dict[str, Any],
    embedding_metrics: dict[str, Any],
    comparison: dict[str, Any],
    split_metadata: dict[str, Any],
    output_paths: dict[str, str],
) -> dict[str, Any]:
    merged = deepcopy(baseline_payload)
    merged["phase3_generated_at"] = datetime.now().isoformat(timespec="seconds")
    merged["embedding_model_name"] = EMBEDDING_MODEL_NAME
    merged["embedding_settings"] = dict(EMBEDDING_SETTINGS)
    merged["embedding_dependency_versions"] = get_embedding_dependency_versions()
    merged.setdefault("embedding_models", {})
    merged["embedding_models"][EMBEDDING_MODEL_KEY] = embedding_metrics
    merged["embedding_vs_best_tfidf"] = comparison
    merged["split_metadata"] = split_metadata
    merged.setdefault("outputs", {})
    merged["outputs"].setdefault("embedding", {})
    merged["outputs"]["embedding"].update(output_paths)
    return merged


def get_embedding_dependency_versions() -> dict[str, str]:
    import importlib.metadata as metadata

    packages = ["sentence-transformers", "transformers", "torch", "tqdm"]
    versions = {}
    for package in packages:
        try:
            versions[package] = metadata.version(package)
        except metadata.PackageNotFoundError:
            versions[package] = "NOT INSTALLED"
    return versions


def save_split_metadata(metadata: dict[str, Any], output_path=EMBEDDING_SPLIT_METADATA_PATH) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(_json_ready(metadata), indent=2, ensure_ascii=False), encoding="utf-8")


def save_embeddings(train_embeddings: np.ndarray, test_embeddings: np.ndarray) -> None:
    EMBEDDINGS_TRAIN_MINILM_PATH.parent.mkdir(parents=True, exist_ok=True)
    np.save(EMBEDDINGS_TRAIN_MINILM_PATH, train_embeddings)
    np.save(EMBEDDINGS_TEST_MINILM_PATH, test_embeddings)


def plot_model_comparison_with_embedding(payload: dict[str, Any], output_path=MODEL_COMPARISON_WITH_EMBEDDING_PATH) -> None:
    rows = []
    for model_key, metrics in payload["models"]["balanced"].items():
        rows.extend(
            [
                {"model": model_key, "metric": "Macro F1", "score": metrics["macro_f1"]},
                {"model": model_key, "metric": "Weighted F1", "score": metrics["weighted_f1"]},
                {"model": model_key, "metric": "Accuracy", "score": metrics["accuracy"]},
            ]
        )
    embedding_metrics = payload["embedding_models"][EMBEDDING_MODEL_KEY]
    rows.extend(
        [
            {"model": "minilm_lr", "metric": "Macro F1", "score": embedding_metrics["macro_f1"]},
            {"model": "minilm_lr", "metric": "Weighted F1", "score": embedding_metrics["weighted_f1"]},
            {"model": "minilm_lr", "metric": "Accuracy", "score": embedding_metrics["accuracy"]},
        ]
    )
    comparison_df = pd.DataFrame(rows)
    plt.figure(figsize=(10, 5))
    sns.barplot(data=comparison_df, x="model", y="score", hue="metric")
    plt.ylim(0, 1)
    plt.xlabel("")
    plt.ylabel("Score")
    plt.title("TF-IDF Baselines vs MiniLM Embedding + LR")
    plt.xticks(rotation=12)
    plt.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=180)
    plt.close()


def _format_float(value: float) -> str:
    return f"{value:.4f}"


def _metric_table_zh(metrics: dict[str, Any]) -> str:
    lines = [
        "| 类别 | Precision | Recall | F1 | Support |",
        "|---|---:|---:|---:|---:|",
    ]
    for label in LABEL_ORDER:
        values = metrics["per_class"][label]
        lines.append(
            f"| {label} | {_format_float(values['precision'])} | {_format_float(values['recall'])} | "
            f"{_format_float(values['f1'])} | {values['support']} |"
        )
    return "\n".join(lines)


def _comparison_table_zh(comparison: dict[str, Any]) -> str:
    lines = [
        "| 指标 | MiniLM + LR 相对最佳 TF-IDF 的变化 |",
        "|---|---:|",
        f"| Accuracy | {_format_float(comparison.get('accuracy_delta', 0.0))} |",
        f"| Macro F1 | {_format_float(comparison.get('macro_f1_delta', 0.0))} |",
        f"| Weighted F1 | {_format_float(comparison.get('weighted_f1_delta', 0.0))} |",
        f"| neutral recall | {_format_float(comparison.get('neutral_recall_delta', 0.0))} |",
        f"| negative precision | {_format_float(comparison.get('negative_precision_delta', 0.0))} |",
        f"| positive precision | {_format_float(comparison.get('positive_precision_delta', 0.0))} |",
        f"| negative F1 | {_format_float(comparison.get('negative_f1_delta', 0.0))} |",
        f"| positive F1 | {_format_float(comparison.get('positive_f1_delta', 0.0))} |",
    ]
    return "\n".join(lines)


def write_embedding_report_zh(payload: dict[str, Any], output_path=EMBEDDING_MODEL_REPORT_ZH_PATH) -> None:
    metrics = payload["embedding_models"][EMBEDDING_MODEL_KEY]
    comparison = payload["embedding_vs_best_tfidf"]
    split_metadata = payload["split_metadata"]
    best_model = payload["best_model"]
    train_rows = split_metadata.get("train_rows", sum(split_metadata["train_label_distribution"].values()))
    test_rows = split_metadata.get("test_rows", sum(split_metadata["test_label_distribution"].values()))
    improved_macro = comparison["macro_f1_delta"] > 0
    improved_weighted = comparison["weighted_f1_delta"] > 0
    improved_neutral = comparison["neutral_recall_delta"] > 0

    lines = [
        "# Phase 3 MiniLM Embedding 分类报告",
        "",
        "## 阶段范围",
        "",
        "本阶段实现的是 Sentence-BERT / MiniLM embedding-based classification，不是 fine-tuning。",
        "具体做法是先用 MiniLM 生成评论向量，再训练 Logistic Regression 分类器；没有训练 Transformer 分类头。",
        "",
        "## Embedding 设置",
        "",
        f"- embedding_model_name: {payload['embedding_model_name']}",
        f"- normalize_embeddings: {payload['embedding_settings']['normalize_embeddings']}",
        f"- batch_size: {payload['embedding_settings'].get('batch_size', EMBEDDING_SETTINGS['batch_size'])}",
        f"- label_order: {', '.join(LABEL_ORDER)}",
        "",
        "## Split 一致性",
        "",
        "本实验使用与 Phase 2 相同的已清洗数据顺序、80/20 stratified split、random_state=42 和标签列，因此 train/test 样本划分可复现并与 TF-IDF baseline 对齐。",
        f"- 训练集：{train_rows}，分布：{split_metadata['train_label_distribution']}",
        f"- 测试集：{test_rows}，分布：{split_metadata['test_label_distribution']}",
        "",
        "## MiniLM + Logistic Regression 指标",
        "",
        f"- Accuracy: {_format_float(metrics['accuracy'])}",
        f"- Macro F1: {_format_float(metrics['macro_f1'])}",
        f"- Weighted F1: {_format_float(metrics['weighted_f1'])}",
        "",
        _metric_table_zh(metrics),
        "",
        "## 与最佳 TF-IDF baseline 对比",
        "",
        f"当前最佳 TF-IDF baseline 是 {best_model['model_name']}，Macro F1={_format_float(best_model['macro_f1'])}，Weighted F1={_format_float(best_model['weighted_f1'])}。",
        "",
        _comparison_table_zh(comparison),
        "",
        f"- Macro F1 是否提升：{'是' if improved_macro else '否'}",
        f"- Weighted F1 是否提升：{'是' if improved_weighted else '否'}",
        f"- neutral recall 是否改善：{'是' if improved_neutral else '否'}",
        "",
        "## 成本收益分析",
        "",
        "MiniLM embedding 需要下载/加载 Transformer 模型，并额外生成和保存 embedding，因此计算成本、存储成本和环境依赖都高于 TF-IDF。",
        "如果 MiniLM + LR 没有明显超过 TF-IDF baseline，说明在当前小数据集上，语义 embedding 的收益有限，传统 TF-IDF 仍然是很强且更便宜的 baseline。",
        "",
        "## neutral 类说明",
        "",
        "neutral 类样本少，测试集中只有 32 条，并且 rating=3 的语义模糊，可能表示中立、轻微不满或正负混合。",
        "因此 neutral recall/F1 低是预期风险；如果 MiniLM 没有显著改善 neutral 类，也应如实报告，而不是包装成模型成功。",
        "",
        "## 下一步建议",
        "",
        "可以考虑进入 Phase 3.5 做 DistilBERT fine-tuning，但只有在明确需要比较 fine-tuning 成本收益时再做；本阶段不实现它。",
    ]
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def train_embedding_model() -> dict[str, Any]:
    df = load_labeled_reviews(LABELED_DATA_PATH)
    split = split_reviews_with_indices(df)
    split_metadata = build_split_metadata(df, split)
    save_split_metadata(split_metadata)

    train_embeddings = encode_texts(
        split["X_train"],
        model_name=EMBEDDING_MODEL_NAME,
        normalize_embeddings=EMBEDDING_SETTINGS["normalize_embeddings"],
        batch_size=EMBEDDING_SETTINGS["batch_size"],
    )
    test_embeddings = encode_texts(
        split["X_test"],
        model_name=EMBEDDING_MODEL_NAME,
        normalize_embeddings=EMBEDDING_SETTINGS["normalize_embeddings"],
        batch_size=EMBEDDING_SETTINGS["batch_size"],
    )
    save_embeddings(train_embeddings, test_embeddings)

    classifier, label_encoder = train_embedding_classifier(train_embeddings, split["y_train"])
    metrics = evaluate_embedding_classifier(classifier, label_encoder, test_embeddings, split["y_test"])
    save_classifier_bundle(SENTENCE_BERT_LR_MODEL_PATH, classifier, label_encoder, split_metadata)

    baseline_payload = load_model_metrics()
    best_key = baseline_payload["best_model"]["model_key"]
    best_name = baseline_payload["best_model"]["model_name"]
    best_tfidf_metrics = baseline_payload["models"]["balanced"][best_key]
    comparison = build_embedding_comparison(metrics, best_tfidf_metrics, best_name)

    output_paths = {
        "classifier_bundle": str(SENTENCE_BERT_LR_MODEL_PATH),
        "train_embeddings": str(EMBEDDINGS_TRAIN_MINILM_PATH),
        "test_embeddings": str(EMBEDDINGS_TEST_MINILM_PATH),
        "split_metadata": str(EMBEDDING_SPLIT_METADATA_PATH),
        "confusion_matrix": str(SENTENCE_BERT_CONFUSION_MATRIX_PATH),
        "comparison_figure": str(MODEL_COMPARISON_WITH_EMBEDDING_PATH),
        "report_zh": str(EMBEDDING_MODEL_REPORT_ZH_PATH),
    }
    merged_payload = merge_embedding_metrics(
        baseline_payload,
        embedding_metrics=metrics,
        comparison=comparison,
        split_metadata=split_metadata,
        output_paths=output_paths,
    )

    plot_confusion_matrix(EMBEDDING_MODEL_KEY, metrics, SENTENCE_BERT_CONFUSION_MATRIX_PATH)
    plot_model_comparison_with_embedding(merged_payload)
    write_embedding_report_zh(merged_payload)
    MODEL_METRICS_PATH.write_text(json.dumps(_json_ready(merged_payload), indent=2), encoding="utf-8")
    return merged_payload


def print_summary(payload: dict[str, Any]) -> None:
    metrics = payload["embedding_models"][EMBEDDING_MODEL_KEY]
    comparison = payload["embedding_vs_best_tfidf"]
    print("MiniLM embedding + Logistic Regression metrics:")
    print(
        f"- accuracy={metrics['accuracy']:.4f}, "
        f"macro_f1={metrics['macro_f1']:.4f}, "
        f"weighted_f1={metrics['weighted_f1']:.4f}"
    )
    print(
        "Compared with best TF-IDF baseline "
        f"({comparison['baseline_model_name']}): "
        f"macro_f1_delta={comparison['macro_f1_delta']:.4f}, "
        f"weighted_f1_delta={comparison['weighted_f1_delta']:.4f}, "
        f"neutral_recall_delta={comparison['neutral_recall_delta']:.4f}"
    )
    print(f"Saved metrics to: {MODEL_METRICS_PATH}")


def main() -> None:
    payload = train_embedding_model()
    print_summary(payload)


if __name__ == "__main__":
    main()
