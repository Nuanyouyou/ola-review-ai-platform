from __future__ import annotations

import json
import platform
from copy import deepcopy
from datetime import datetime
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.svm import LinearSVC

try:
    from .config import (
        BINARY_CONFUSION_MATRIX_PATHS,
        BINARY_LABEL_ORDER,
        BINARY_MODEL_COMPARISON_PATH,
        BINARY_SENTIMENT_REPORT_ZH_PATH,
        LABELED_DATA_PATH,
        MODEL_METRICS_PATH,
        RANDOM_STATE,
        TFIDF_PARAMS,
    )
    from .evaluate_models import compute_model_metrics
    from .train_baseline_models import _json_ready, dependency_versions, load_labeled_reviews
except ImportError:
    from config import (
        BINARY_CONFUSION_MATRIX_PATHS,
        BINARY_LABEL_ORDER,
        BINARY_MODEL_COMPARISON_PATH,
        BINARY_SENTIMENT_REPORT_ZH_PATH,
        LABELED_DATA_PATH,
        MODEL_METRICS_PATH,
        RANDOM_STATE,
        TFIDF_PARAMS,
    )
    from evaluate_models import compute_model_metrics
    from train_baseline_models import _json_ready, dependency_versions, load_labeled_reviews


BINARY_MODEL_DISPLAY_NAMES = {
    "tfidf_logistic_regression": "TF-IDF + Logistic Regression",
    "tfidf_linear_svm": "TF-IDF + Linear SVM",
    "tfidf_random_forest": "TF-IDF + Random Forest",
}


def filter_binary_reviews(df: pd.DataFrame) -> pd.DataFrame:
    required_columns = ["review_description", "sentiment_label"]
    missing = [column for column in required_columns if column not in df.columns]
    if missing:
        raise ValueError(f"Labeled data is missing required columns: {missing}")

    binary_df = df[df["sentiment_label"].isin(BINARY_LABEL_ORDER)].copy()
    binary_df = binary_df.dropna(subset=["review_description", "sentiment_label"])
    binary_df["review_description"] = binary_df["review_description"].astype(str).str.strip()
    binary_df = binary_df[binary_df["review_description"].ne("")]
    return binary_df.reset_index(drop=True)


def split_binary_reviews_with_indices(df: pd.DataFrame, test_size: float = 0.2) -> dict[str, Any]:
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


def _distribution(labels: pd.Series, label_order=BINARY_LABEL_ORDER) -> dict[str, int]:
    return {label: int((labels == label).sum()) for label in label_order}


def build_binary_split_metadata(df: pd.DataFrame, split: dict[str, Any], test_size: float = 0.2) -> dict[str, Any]:
    train_indices = split["train_indices"].tolist()
    test_indices = split["test_indices"].tolist()
    has_review_id = "review_id" in df.columns
    return {
        "label_order": list(BINARY_LABEL_ORDER),
        "split_config": {
            "test_size": test_size,
            "stratified": True,
            "random_state": RANDOM_STATE,
            "split_source": "neutral rows removed, then sklearn train_test_split on the same ordered labeled dataframe",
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


def fit_transform_binary_tfidf(
    X_train: pd.Series,
    X_test: pd.Series,
    tfidf_params: dict[str, Any] | None = None,
) -> tuple[TfidfVectorizer, Any, Any]:
    vectorizer = TfidfVectorizer(**(tfidf_params or TFIDF_PARAMS))
    X_train_tfidf = vectorizer.fit_transform(X_train)
    X_test_tfidf = vectorizer.transform(X_test)
    return vectorizer, X_train_tfidf, X_test_tfidf


def build_binary_models(class_weight: str | None = "balanced") -> dict[str, Any]:
    return {
        "tfidf_logistic_regression": LogisticRegression(
            max_iter=2000,
            class_weight=class_weight,
            random_state=RANDOM_STATE,
        ),
        "tfidf_linear_svm": LinearSVC(
            class_weight=class_weight,
            random_state=RANDOM_STATE,
            dual="auto",
            max_iter=10000,
        ),
        "tfidf_random_forest": RandomForestClassifier(
            n_estimators=300,
            class_weight=class_weight,
            random_state=RANDOM_STATE,
            n_jobs=-1,
        ),
    }


def train_and_evaluate_binary_tfidf(
    X_train_tfidf,
    X_test_tfidf,
    y_train: pd.Series,
    y_test: pd.Series,
) -> dict[str, Any]:
    label_encoder = LabelEncoder()
    label_encoder.fit(y_train)
    if list(label_encoder.classes_) != BINARY_LABEL_ORDER:
        raise ValueError(f"Unexpected binary label order: {list(label_encoder.classes_)}")

    y_train_encoded = label_encoder.transform(y_train)
    model_metrics = {}
    for model_key, model in build_binary_models(class_weight="balanced").items():
        model.fit(X_train_tfidf, y_train_encoded)
        y_pred = label_encoder.inverse_transform(model.predict(X_test_tfidf))
        model_metrics[model_key] = compute_model_metrics(
            y_test.to_numpy(),
            y_pred,
            label_order=BINARY_LABEL_ORDER,
        )
    return model_metrics


def select_best_binary_model(model_metrics: dict[str, dict[str, Any]]) -> str:
    return max(model_metrics, key=lambda model_key: model_metrics[model_key]["macro_f1"])


def build_binary_vs_multiclass_comparison(
    binary_metrics: dict[str, Any],
    reference_metrics: dict[str, Any],
    reference_model_name: str,
) -> dict[str, Any]:
    comparison = {
        "reference_model_name": reference_model_name,
        "accuracy_delta": binary_metrics["accuracy"] - reference_metrics["accuracy"],
        "macro_f1_delta": binary_metrics["macro_f1"] - reference_metrics["macro_f1"],
        "weighted_f1_delta": binary_metrics["weighted_f1"] - reference_metrics["weighted_f1"],
    }
    for label in BINARY_LABEL_ORDER:
        for metric in ["precision", "recall", "f1"]:
            comparison[f"{label}_{metric}_delta"] = (
                binary_metrics["per_class"][label][metric] - reference_metrics["per_class"][label][metric]
            )
    return comparison


def build_all_binary_comparisons(binary_best_metrics: dict[str, Any], existing_payload: dict[str, Any]) -> dict[str, Any]:
    comparisons = {}

    best_tfidf_key = existing_payload["best_model"]["model_key"]
    best_tfidf_name = existing_payload["best_model"]["model_name"]
    comparisons["vs_best_tfidf_three_class"] = build_binary_vs_multiclass_comparison(
        binary_best_metrics,
        existing_payload["models"]["balanced"][best_tfidf_key],
        f"{best_tfidf_name} three-class",
    )

    embedding_metrics = existing_payload.get("embedding_models", {}).get("sentence_bert_logistic_regression")
    if embedding_metrics:
        comparisons["vs_minilm_three_class"] = build_binary_vs_multiclass_comparison(
            binary_best_metrics,
            embedding_metrics,
            "MiniLM embedding + LR three-class",
        )

    distilbert_metrics = existing_payload.get("finetuned_models", {}).get("distilbert")
    if distilbert_metrics:
        comparisons["vs_distilbert_three_class"] = build_binary_vs_multiclass_comparison(
            binary_best_metrics,
            distilbert_metrics,
            "DistilBERT three-class",
        )

    return comparisons


def plot_binary_confusion_matrix(model_key: str, metrics: dict[str, Any], output_path: Path) -> None:
    labels = metrics["label_order"]
    matrix = pd.DataFrame(metrics["confusion_matrix"], index=labels, columns=labels)
    plt.figure(figsize=(5.5, 4.8))
    sns.heatmap(matrix, annot=True, fmt="d", cmap="Blues", cbar=False)
    plt.title(f"{BINARY_MODEL_DISPLAY_NAMES.get(model_key, model_key)} Confusion Matrix")
    plt.xlabel("Predicted label")
    plt.ylabel("True label")
    plt.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=180)
    plt.close()


def plot_binary_model_comparison(model_metrics: dict[str, dict[str, Any]], output_path: Path) -> None:
    rows = []
    for model_key, metrics in model_metrics.items():
        rows.extend(
            [
                {"model": BINARY_MODEL_DISPLAY_NAMES.get(model_key, model_key), "metric": "Accuracy", "score": metrics["accuracy"]},
                {"model": BINARY_MODEL_DISPLAY_NAMES.get(model_key, model_key), "metric": "Macro F1", "score": metrics["macro_f1"]},
                {"model": BINARY_MODEL_DISPLAY_NAMES.get(model_key, model_key), "metric": "Weighted F1", "score": metrics["weighted_f1"]},
            ]
        )
    comparison_df = pd.DataFrame(rows)
    plt.figure(figsize=(9, 5))
    sns.barplot(data=comparison_df, x="model", y="score", hue="metric")
    plt.ylim(0, 1)
    plt.xlabel("")
    plt.ylabel("Score")
    plt.title("Binary Negative vs Positive TF-IDF Model Comparison")
    plt.xticks(rotation=10)
    plt.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=180)
    plt.close()


def save_binary_figures(model_metrics: dict[str, dict[str, Any]]) -> dict[str, str]:
    figure_paths = {}
    for model_key, metrics in model_metrics.items():
        output_path = BINARY_CONFUSION_MATRIX_PATHS[model_key]
        plot_binary_confusion_matrix(model_key, metrics, output_path)
        figure_paths[f"confusion_matrix_{model_key}"] = str(output_path)

    plot_binary_model_comparison(model_metrics, BINARY_MODEL_COMPARISON_PATH)
    figure_paths["model_comparison_binary_sentiment"] = str(BINARY_MODEL_COMPARISON_PATH)
    return figure_paths


def merge_binary_metrics(existing_payload: dict[str, Any], binary_payload: dict[str, Any]) -> dict[str, Any]:
    merged = deepcopy(existing_payload)
    merged["phase3_6_generated_at"] = datetime.now().isoformat(timespec="seconds")
    merged["binary_sentiment_experiment"] = binary_payload
    merged.setdefault("outputs", {})
    merged["outputs"]["binary_sentiment_experiment"] = binary_payload.get("outputs", {})
    return merged


def _format_float(value: float) -> str:
    return f"{value:.4f}"


def _metric_summary_table(model_metrics: dict[str, dict[str, Any]]) -> str:
    lines = ["| 模型 | Accuracy | Macro F1 | Weighted F1 |", "|---|---:|---:|---:|"]
    for model_key, metrics in model_metrics.items():
        lines.append(
            f"| {BINARY_MODEL_DISPLAY_NAMES.get(model_key, model_key)} | "
            f"{_format_float(metrics['accuracy'])} | "
            f"{_format_float(metrics['macro_f1'])} | "
            f"{_format_float(metrics['weighted_f1'])} |"
        )
    return "\n".join(lines)


def _per_class_tables(model_metrics: dict[str, dict[str, Any]]) -> str:
    sections = []
    for model_key, metrics in model_metrics.items():
        lines = [
            f"### {BINARY_MODEL_DISPLAY_NAMES.get(model_key, model_key)}",
            "",
            "| 类别 | Precision | Recall | F1 | Support |",
            "|---|---:|---:|---:|---:|",
        ]
        for label in BINARY_LABEL_ORDER:
            values = metrics["per_class"][label]
            lines.append(
                f"| {label} | {_format_float(values['precision'])} | "
                f"{_format_float(values['recall'])} | {_format_float(values['f1'])} | {values['support']} |"
            )
        sections.append("\n".join(lines))
    return "\n\n".join(sections)


def _comparison_table(comparisons: dict[str, Any]) -> str:
    lines = [
        "| 对比对象 | Accuracy 变化 | Macro F1 变化 | Weighted F1 变化 | negative F1 变化 | positive F1 变化 |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for comparison in comparisons.values():
        lines.append(
            f"| {comparison['reference_model_name']} | "
            f"{_format_float(comparison.get('accuracy_delta', 0.0))} | "
            f"{_format_float(comparison.get('macro_f1_delta', 0.0))} | "
            f"{_format_float(comparison.get('weighted_f1_delta', 0.0))} | "
            f"{_format_float(comparison.get('negative_f1_delta', 0.0))} | "
            f"{_format_float(comparison.get('positive_f1_delta', 0.0))} |"
        )
    return "\n".join(lines)


def write_binary_report_zh(payload: dict[str, Any], output_path=BINARY_SENTIMENT_REPORT_ZH_PATH) -> None:
    best_model = payload["best_model"]
    comparisons = payload.get("comparisons", {})
    tfidf_params = {**TFIDF_PARAMS, **payload.get("tfidf_params", {})}
    best_vs_distilbert = comparisons.get("vs_distilbert_three_class") or comparisons.get("vs_best_tfidf_three_class", {})
    clear_improvement = best_vs_distilbert.get("macro_f1_delta", 0.0) > 0.1

    lines = [
        "# Phase 3.6 Negative vs Positive 二分类对照实验报告",
        "",
        "## 阶段范围",
        "",
        "本阶段只做 negative vs positive 二分类对照实验，没有实现 RAG、LLM、Agent、Streamlit、主题聚类或向量数据库。",
        "二分类实验不是替代三分类，而是对照实验：它用于验证 neutral 类是否是三分类任务的主要瓶颈。",
        "",
        "## 数据处理",
        "",
        "实验从已清洗的三分类数据 `data/processed/ola_reviews_labeled.csv` 读取评论，过滤掉 `sentiment_label == \"neutral\"` 的样本，只保留 negative 和 positive。",
        "去掉 neutral 后，标签边界更清晰：negative 更接近明确不满，positive 更接近明确满意。",
        f"- 原始清洗数据行数：{payload['data_summary']['source_rows']}",
        f"- 移除 neutral 行数：{payload['data_summary']['removed_neutral_rows']}",
        f"- 二分类样本数：{payload['data_summary']['binary_rows']}",
        f"- 二分类标签分布：{payload['data_summary']['binary_label_distribution']}",
        "",
        "## Split 设置",
        "",
        "- test_size: 0.2",
        "- stratified: True",
        "- random_state: 42",
        f"- label_order: {', '.join(BINARY_LABEL_ORDER)}",
        f"- 训练集：{payload['split_config']['train_rows']}，分布：{payload['split_config']['train_label_distribution']}",
        f"- 测试集：{payload['split_config']['test_rows']}，分布：{payload['split_config']['test_label_distribution']}",
        "",
        "## TF-IDF 参数",
        "",
        f"- ngram_range: {tuple(tfidf_params['ngram_range'])}",
        f"- min_df: {tfidf_params['min_df']}",
        f"- max_df: {tfidf_params['max_df']}",
        f"- max_features: {tfidf_params['max_features']}",
        f"- sublinear_tf: {tfidf_params['sublinear_tf']}",
        f"- stop_words: {tfidf_params['stop_words']}",
        "",
        "TF-IDF 只在训练集上 fit，测试集只 transform，避免数据泄漏。",
        "",
        "## 二分类模型指标",
        "",
        _metric_summary_table(payload["models"]),
        "",
        "## 每类 Precision / Recall / F1",
        "",
        _per_class_tables(payload["models"]),
        "",
        "## 最佳模型",
        "",
        f"最佳二分类模型按 Macro F1 选择：{best_model['model_name']}，Macro F1={_format_float(best_model['macro_f1'])}，Accuracy={_format_float(best_model['accuracy'])}，Weighted F1={_format_float(best_model['weighted_f1'])}。",
        "",
        "## 与三分类实验对比",
        "",
        _comparison_table(comparisons) if comparisons else "暂无可用三分类对比结果。",
        "",
        "二分类相比三分类的主要提升来自标签边界变清晰：模型不再需要判断 rating=3 这种语义模糊、样本很少的 neutral 类。",
        "如果二分类表现明显提升，说明 neutral 类确实是三分类任务的主要瓶颈；本次结果应结合 Macro F1、negative/positive F1 和三分类 neutral 表现一起解释。",
        f"- 本次是否支持 neutral 是主要瓶颈之一：{'是' if clear_improvement else '不明显'}",
        "",
        "## 业务解释",
        "",
        "三分类仍适合做业务全量分析，因为它保留了用户评价中间地带，便于观察轻微不满、混合评价和模糊态度。",
        "二分类适合做更稳定的满意/不满意识别，例如快速区分明确投诉和明确好评，用于告警、抽样复核或高置信度运营看板。",
        "",
        "## 后续建议",
        "",
        "建议下一阶段可以进入 Phase 4：负面评论主题聚类。进入前应继续保持真实性原则，只对 negative 评论做真实可复现的主题分析，不要提前编造主题占比。",
    ]
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def load_existing_metrics(path=MODEL_METRICS_PATH) -> dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def run_binary_sentiment_experiment() -> dict[str, Any]:
    source_df = load_labeled_reviews(LABELED_DATA_PATH)
    binary_df = filter_binary_reviews(source_df)
    split = split_binary_reviews_with_indices(binary_df)
    split_metadata = build_binary_split_metadata(binary_df, split)

    _, X_train_tfidf, X_test_tfidf = fit_transform_binary_tfidf(split["X_train"], split["X_test"])
    model_metrics = train_and_evaluate_binary_tfidf(
        X_train_tfidf,
        X_test_tfidf,
        split["y_train"],
        split["y_test"],
    )

    best_model_key = select_best_binary_model(model_metrics)
    figure_paths = save_binary_figures(model_metrics)
    existing_payload = load_existing_metrics()
    comparisons = build_all_binary_comparisons(model_metrics[best_model_key], existing_payload)

    binary_payload = {
        "phase": "Phase 3.6",
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "python_version": platform.python_version(),
        "dependency_versions": dependency_versions(),
        "label_order": list(BINARY_LABEL_ORDER),
        "data_summary": {
            "source_rows": int(len(source_df)),
            "binary_rows": int(len(binary_df)),
            "removed_neutral_rows": int((source_df["sentiment_label"] == "neutral").sum()),
            "binary_label_distribution": _distribution(binary_df["sentiment_label"]),
        },
        "split_config": {
            "test_size": 0.2,
            "stratified": True,
            "random_state": RANDOM_STATE,
            "train_rows": split_metadata["train_rows"],
            "test_rows": split_metadata["test_rows"],
            "train_label_distribution": split_metadata["train_label_distribution"],
            "test_label_distribution": split_metadata["test_label_distribution"],
        },
        "split_metadata": split_metadata,
        "tfidf_params": _json_ready(TFIDF_PARAMS),
        "models": model_metrics,
        "best_model": {
            "model_key": best_model_key,
            "model_name": BINARY_MODEL_DISPLAY_NAMES.get(best_model_key, best_model_key),
            "selection_metric": "macro_f1",
            "macro_f1": model_metrics[best_model_key]["macro_f1"],
            "accuracy": model_metrics[best_model_key]["accuracy"],
            "weighted_f1": model_metrics[best_model_key]["weighted_f1"],
        },
        "comparisons": comparisons,
        "outputs": {
            "figures": figure_paths,
            "report_zh": str(BINARY_SENTIMENT_REPORT_ZH_PATH),
        },
        "scope_note": "Binary control experiment only; no RAG, LLM, Agent, Streamlit, topic clustering, or vector database.",
        "optional_models_note": (
            "MiniLM and DistilBERT binary variants were not run in this phase. "
            "The required TF-IDF binary baselines are sufficient for checking the neutral-class bottleneck, "
            "and DistilBERT fine-tuning is comparatively costly on the current CPU-only environment."
        ),
    }

    merged_payload = merge_binary_metrics(existing_payload, _json_ready(binary_payload))
    write_binary_report_zh(binary_payload)
    MODEL_METRICS_PATH.write_text(json.dumps(_json_ready(merged_payload), indent=2, ensure_ascii=False), encoding="utf-8")
    return merged_payload


def print_summary(payload: dict[str, Any]) -> None:
    binary_payload = payload["binary_sentiment_experiment"]
    print("Binary negative vs positive TF-IDF metrics:")
    for model_key, metrics in binary_payload["models"].items():
        print(
            f"- {BINARY_MODEL_DISPLAY_NAMES.get(model_key, model_key)}: "
            f"accuracy={metrics['accuracy']:.4f}, "
            f"macro_f1={metrics['macro_f1']:.4f}, "
            f"weighted_f1={metrics['weighted_f1']:.4f}"
        )
    best = binary_payload["best_model"]
    print(f"Best binary model by Macro F1: {best['model_name']}")
    print(f"Saved metrics to: {MODEL_METRICS_PATH}")


def main() -> None:
    payload = run_binary_sentiment_experiment()
    print_summary(payload)


if __name__ == "__main__":
    main()
