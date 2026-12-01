from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support

try:
    from .config import FIGURES_DIR, LABEL_ORDER, MODEL_EVALUATION_REPORT_PATH, MODEL_EVALUATION_REPORT_ZH_PATH
except ImportError:
    from config import FIGURES_DIR, LABEL_ORDER, MODEL_EVALUATION_REPORT_PATH, MODEL_EVALUATION_REPORT_ZH_PATH


MODEL_DISPLAY_NAMES = {
    "logistic_regression": "Logistic Regression",
    "linear_svm": "Linear SVM",
    "random_forest": "Random Forest",
}


def compute_model_metrics(y_true, y_pred, label_order=LABEL_ORDER) -> dict[str, Any]:
    precision, recall, f1, support = precision_recall_fscore_support(
        y_true,
        y_pred,
        labels=label_order,
        zero_division=0,
    )
    per_class = {
        label: {
            "precision": float(precision[index]),
            "recall": float(recall[index]),
            "f1": float(f1[index]),
            "support": int(support[index]),
        }
        for index, label in enumerate(label_order)
    }
    return {
        "label_order": list(label_order),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(sum(f1) / len(f1)),
        "weighted_f1": float(
            precision_recall_fscore_support(
                y_true,
                y_pred,
                labels=label_order,
                average="weighted",
                zero_division=0,
            )[2]
        ),
        "per_class": per_class,
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=label_order).astype(int).tolist(),
    }


def plot_confusion_matrix(model_key: str, metrics: dict[str, Any], output_path: Path) -> None:
    labels = metrics["label_order"]
    matrix = pd.DataFrame(metrics["confusion_matrix"], index=labels, columns=labels)
    plt.figure(figsize=(6, 5))
    sns.heatmap(matrix, annot=True, fmt="d", cmap="Blues", cbar=False)
    plt.title(f"{MODEL_DISPLAY_NAMES.get(model_key, model_key)} Confusion Matrix")
    plt.xlabel("Predicted label")
    plt.ylabel("True label")
    plt.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=180)
    plt.close()


def plot_model_comparison(model_metrics: dict[str, dict[str, Any]], output_path: Path) -> None:
    rows = []
    for model_key, metrics in model_metrics.items():
        rows.extend(
            [
                {"model": MODEL_DISPLAY_NAMES.get(model_key, model_key), "metric": "Accuracy", "score": metrics["accuracy"]},
                {"model": MODEL_DISPLAY_NAMES.get(model_key, model_key), "metric": "Macro F1", "score": metrics["macro_f1"]},
                {"model": MODEL_DISPLAY_NAMES.get(model_key, model_key), "metric": "Weighted F1", "score": metrics["weighted_f1"]},
            ]
        )
    comparison_df = pd.DataFrame(rows)
    plt.figure(figsize=(9, 5))
    sns.barplot(data=comparison_df, x="model", y="score", hue="metric")
    plt.ylim(0, 1)
    plt.xlabel("")
    plt.ylabel("Score")
    plt.title("Balanced TF-IDF Baseline Model Comparison")
    plt.xticks(rotation=10)
    plt.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=180)
    plt.close()


def build_class_weight_comparison(
    balanced_metrics: dict[str, dict[str, Any]],
    unweighted_metrics: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    comparison = {}
    for model_key, balanced in balanced_metrics.items():
        unweighted = unweighted_metrics[model_key]
        comparison[model_key] = {
            "neutral_recall_delta": balanced["per_class"]["neutral"]["recall"]
            - unweighted["per_class"]["neutral"]["recall"],
            "negative_precision_delta": balanced["per_class"]["negative"]["precision"]
            - unweighted["per_class"]["negative"]["precision"],
            "positive_precision_delta": balanced["per_class"]["positive"]["precision"]
            - unweighted["per_class"]["positive"]["precision"],
            "accuracy_delta": balanced["accuracy"] - unweighted["accuracy"],
            "macro_f1_delta": balanced["macro_f1"] - unweighted["macro_f1"],
            "weighted_f1_delta": balanced["weighted_f1"] - unweighted["weighted_f1"],
            "balanced_neutral_recall": balanced["per_class"]["neutral"]["recall"],
            "unweighted_neutral_recall": unweighted["per_class"]["neutral"]["recall"],
        }
    return comparison


def _format_float(value: float) -> str:
    return f"{value:.4f}"


def _markdown_metric_table(model_metrics: dict[str, dict[str, Any]]) -> str:
    lines = ["| Model | Accuracy | Macro F1 | Weighted F1 |", "|---|---:|---:|---:|"]
    for model_key, metrics in model_metrics.items():
        lines.append(
            "| "
            f"{MODEL_DISPLAY_NAMES.get(model_key, model_key)} | "
            f"{_format_float(metrics['accuracy'])} | "
            f"{_format_float(metrics['macro_f1'])} | "
            f"{_format_float(metrics['weighted_f1'])} |"
        )
    return "\n".join(lines)


def _markdown_per_class_tables(model_metrics: dict[str, dict[str, Any]]) -> str:
    sections = []
    for model_key, metrics in model_metrics.items():
        lines = [
            f"### {MODEL_DISPLAY_NAMES.get(model_key, model_key)}",
            "",
            "| Class | Precision | Recall | F1 | Support |",
            "|---|---:|---:|---:|---:|",
        ]
        for label in metrics["label_order"]:
            values = metrics["per_class"][label]
            lines.append(
                f"| {label} | {_format_float(values['precision'])} | "
                f"{_format_float(values['recall'])} | {_format_float(values['f1'])} | {values['support']} |"
            )
        sections.append("\n".join(lines))
    return "\n\n".join(sections)


def _markdown_class_weight_table(comparison: dict[str, Any]) -> str:
    lines = [
        "| Model | Neutral Recall Delta | Negative Precision Delta | Positive Precision Delta | Accuracy Delta | Macro F1 Delta | Weighted F1 Delta |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for model_key, values in comparison.items():
        lines.append(
            "| "
            f"{MODEL_DISPLAY_NAMES.get(model_key, model_key)} | "
            f"{_format_float(values['neutral_recall_delta'])} | "
            f"{_format_float(values['negative_precision_delta'])} | "
            f"{_format_float(values['positive_precision_delta'])} | "
            f"{_format_float(values['accuracy_delta'])} | "
            f"{_format_float(values['macro_f1_delta'])} | "
            f"{_format_float(values['weighted_f1_delta'])} |"
        )
    return "\n".join(lines)


def write_model_report(payload: dict[str, Any], output_path=MODEL_EVALUATION_REPORT_PATH) -> None:
    tfidf_params = payload["tfidf_params"]
    best_model_key = payload["best_model"]["model_key"]
    best_model_name = MODEL_DISPLAY_NAMES.get(best_model_key, best_model_key)
    best_metrics = payload["models"]["balanced"][best_model_key]
    comparison = payload["class_weight_comparison"]

    lines = [
        "# TF-IDF Baseline Model Evaluation Report",
        "",
        "This report covers Phase 2 only: TF-IDF baseline sentiment classification.",
        "Sentence-BERT, DistilBERT, RAG, LLM, Agent, and Streamlit are not implemented in this phase.",
        "",
        "## Data Summary",
        "",
        f"- Processed rows: {payload['data_summary']['rows']}",
        f"- Label order: {', '.join(payload['label_order'])}",
        f"- Label distribution: {json.dumps(payload['data_summary']['sentiment_label_distribution'])}",
        f"- Train rows: {payload['split_config']['train_rows']}",
        f"- Test rows: {payload['split_config']['test_rows']}",
        "",
        "## TF-IDF Parameters",
        "",
        f"- ngram_range: {tuple(tfidf_params['ngram_range'])}",
        f"- min_df: {tfidf_params['min_df']}",
        f"- max_df: {tfidf_params['max_df']}",
        f"- max_features: {tfidf_params['max_features']}",
        f"- sublinear_tf: {tfidf_params['sublinear_tf']}",
        f"- stop_words: {tfidf_params['stop_words']}",
        "",
        "The vectorizer is fit only on the training split. The test split is transformed with the fitted vectorizer.",
        "",
        "## Balanced Main Model Metrics",
        "",
        _markdown_metric_table(payload["models"]["balanced"]),
        "",
        "## Per-Class Metrics",
        "",
        _markdown_per_class_tables(payload["models"]["balanced"]),
        "",
        "## Class Weight Comparison",
        "",
        "Balanced models are the main models. Unweighted models are used only as a diagnostic baseline.",
        "",
        _markdown_class_weight_table(comparison),
        "",
        "The table reports balanced minus unweighted values. Positive neutral recall delta means class_weight='balanced' improved neutral recall. Negative precision, accuracy, or weighted F1 deltas indicate a trade-off.",
        "",
        "## Best Model Selection",
        "",
        f"Best model: {best_model_name}.",
        f"It is selected by Macro F1 ({_format_float(best_metrics['macro_f1'])}), not Accuracy ({_format_float(best_metrics['accuracy'])}).",
        "Macro F1 is preferred because the neutral class is much smaller than negative and positive, so Accuracy can hide poor neutral performance.",
        "",
        "If a model gains Macro F1 mainly by increasing neutral recall while reducing Weighted F1 or Accuracy, that trade-off should be read as a model behavior, not as a guaranteed business win.",
        "",
        "## Neutral Class Notes",
        "",
        "The neutral class has few samples and comes from rating=3, which is semantically ambiguous. Some 3-star reviews are mild complaints, some are mixed, and some are genuinely neutral.",
        "Low neutral recall or F1 should be reported directly instead of hidden.",
        "A future negative vs positive binary experiment may be useful as a stability comparison, but it is not implemented in this phase.",
    ]
    output = "\n".join(lines) + "\n"
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(output, encoding="utf-8")


def _distribution_inline(distribution: dict[str, int]) -> str:
    return "、".join(f"{label}={distribution.get(label, 0)}" for label in LABEL_ORDER)


def _markdown_metric_table_zh(model_metrics: dict[str, dict[str, Any]]) -> str:
    lines = ["| 模型 | Accuracy | Macro F1 | Weighted F1 |", "|---|---:|---:|---:|"]
    for model_key, metrics in model_metrics.items():
        lines.append(
            "| "
            f"{MODEL_DISPLAY_NAMES.get(model_key, model_key)} | "
            f"{_format_float(metrics['accuracy'])} | "
            f"{_format_float(metrics['macro_f1'])} | "
            f"{_format_float(metrics['weighted_f1'])} |"
        )
    return "\n".join(lines)


def _markdown_per_class_tables_zh(model_metrics: dict[str, dict[str, Any]]) -> str:
    sections = []
    for model_key, metrics in model_metrics.items():
        lines = [
            f"### {MODEL_DISPLAY_NAMES.get(model_key, model_key)}",
            "",
            "| 类别 | Precision | Recall | F1 | Support |",
            "|---|---:|---:|---:|---:|",
        ]
        for label in metrics["label_order"]:
            values = metrics["per_class"][label]
            lines.append(
                f"| {label} | {_format_float(values['precision'])} | "
                f"{_format_float(values['recall'])} | {_format_float(values['f1'])} | {values['support']} |"
            )
        sections.append("\n".join(lines))
    return "\n\n".join(sections)


def _markdown_class_weight_table_zh(comparison: dict[str, Any]) -> str:
    lines = [
        "| 模型 | neutral recall 变化 | negative precision 变化 | positive precision 变化 | Accuracy 变化 | Macro F1 变化 | Weighted F1 变化 |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for model_key, values in comparison.items():
        lines.append(
            "| "
            f"{MODEL_DISPLAY_NAMES.get(model_key, model_key)} | "
            f"{_format_float(values['neutral_recall_delta'])} | "
            f"{_format_float(values['negative_precision_delta'])} | "
            f"{_format_float(values['positive_precision_delta'])} | "
            f"{_format_float(values['accuracy_delta'])} | "
            f"{_format_float(values['macro_f1_delta'])} | "
            f"{_format_float(values['weighted_f1_delta'])} |"
        )
    return "\n".join(lines)


def write_chinese_model_report(payload: dict[str, Any], output_path=MODEL_EVALUATION_REPORT_ZH_PATH) -> None:
    tfidf_params = payload["tfidf_params"]
    data_distribution = payload["data_summary"]["sentiment_label_distribution"]
    train_distribution = payload["split_config"]["train_label_distribution"]
    test_distribution = payload["split_config"]["test_label_distribution"]
    best_model = payload["best_model"]

    lines = [
        "# TF-IDF Baseline 模型评估报告（中文）",
        "",
        "## 阶段范围",
        "",
        "本阶段只完成 TF-IDF baseline：使用 TF-IDF 文本特征分别训练 Logistic Regression、Linear SVM 和 Random Forest 三个传统机器学习模型。",
        "本阶段没有实现 Sentence-BERT、DistilBERT、RAG、LLM、Agent 或 Streamlit，也不会把这些能力写成已完成。",
        "",
        "## 数据分布",
        "",
        f"- 清洗后总样本数：{payload['data_summary']['rows']}",
        f"- 情感标签分布：{_distribution_inline(data_distribution)}",
        f"- 训练集样本数：{payload['split_config']['train_rows']}，分布：{_distribution_inline(train_distribution)}",
        f"- 测试集样本数：{payload['split_config']['test_rows']}，分布：{_distribution_inline(test_distribution)}",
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
        "## Balanced 主模型指标",
        "",
        _markdown_metric_table_zh(payload["models"]["balanced"]),
        "",
        "## 每类 Precision / Recall / F1",
        "",
        _markdown_per_class_tables_zh(payload["models"]["balanced"]),
        "",
        "## class_weight=\"balanced\" 与 unweighted 对比",
        "",
        "balanced 模型是主模型，unweighted 模型只用于对照分析，不保存为最佳模型。下表为 balanced 减去 unweighted 的差值：",
        "",
        _markdown_class_weight_table_zh(payload["class_weight_comparison"]),
        "",
        "如果 neutral recall 变化为正，说明 class_weight=\"balanced\" 对 neutral recall 有帮助；如果 Accuracy 或 Weighted F1 变化为负，说明这种帮助伴随整体性能权衡。",
        "",
        "## 最佳模型选择",
        "",
        f"最佳模型按 Macro F1 选择，因此当前最佳模型是 {best_model['model_name']}，Macro F1={_format_float(best_model['macro_f1'])}，Accuracy={_format_float(best_model['accuracy'])}，Weighted F1={_format_float(best_model['weighted_f1'])}。",
        "选择 Macro F1 而不是 Accuracy，是因为 neutral 类样本很少，Accuracy 容易被 negative 和 positive 这两个大类主导。",
        "Random Forest 虽然 Macro F1 最高，但和 Logistic Regression 的差距很小，不能夸大这个优势；更合理的表述是 Random Forest 在当前 split 下略高。",
        "",
        "## neutral 类表现说明",
        "",
        "neutral 类只有 160 条样本，测试集中只有 32 条，而且 rating=3 的语义本身比较模糊：它可能表示中立、勉强能用、轻微不满或正负混合。",
        "因此 neutral recall/F1 低是预期问题，不应该隐藏，也不应该简单解释为模型失败。",
        "",
        "## 后续建议",
        "",
        "后续可以继续做 Sentence-BERT embedding、DistilBERT fine-tuning 和 negative vs positive 二分类对照实验。",
        "其中二分类实验可以帮助判断 neutral 类是否是三分类任务的主要瓶颈。",
    ]
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def save_figures(model_metrics: dict[str, dict[str, Any]]) -> dict[str, str]:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    figure_paths = {}
    for model_key, metrics in model_metrics.items():
        path = FIGURES_DIR / f"confusion_matrix_{model_key}.png"
        plot_confusion_matrix(model_key, metrics, path)
        figure_paths[f"confusion_matrix_{model_key}"] = str(path)
    comparison_path = FIGURES_DIR / "model_comparison.png"
    plot_model_comparison(model_metrics, comparison_path)
    figure_paths["model_comparison"] = str(comparison_path)
    return figure_paths
