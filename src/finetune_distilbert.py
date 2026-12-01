from __future__ import annotations

import json
import random
import time
from copy import deepcopy
from datetime import datetime
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np
import pandas as pd
import torch
from sklearn.preprocessing import LabelEncoder
from torch.utils.data import DataLoader, Dataset

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import seaborn as sns

try:
    from .config import (
        DISTILBERT_CONFUSION_MATRIX_PATH,
        DISTILBERT_MODEL_DIR,
        DISTILBERT_MODEL_NAME,
        DISTILBERT_REPORT_ZH_PATH,
        LABEL_ORDER,
        LABELED_DATA_PATH,
        MODEL_COMPARISON_WITH_DISTILBERT_PATH,
        MODEL_METRICS_PATH,
        RANDOM_STATE,
    )
    from .evaluate_models import compute_model_metrics, plot_confusion_matrix
    from .train_baseline_models import _json_ready, load_labeled_reviews
    from .train_embedding_model import build_split_metadata, split_reviews_with_indices
except ImportError:
    from config import (
        DISTILBERT_CONFUSION_MATRIX_PATH,
        DISTILBERT_MODEL_DIR,
        DISTILBERT_MODEL_NAME,
        DISTILBERT_REPORT_ZH_PATH,
        LABEL_ORDER,
        LABELED_DATA_PATH,
        MODEL_COMPARISON_WITH_DISTILBERT_PATH,
        MODEL_METRICS_PATH,
        RANDOM_STATE,
    )
    from evaluate_models import compute_model_metrics, plot_confusion_matrix
    from train_baseline_models import _json_ready, load_labeled_reviews
    from train_embedding_model import build_split_metadata, split_reviews_with_indices


FINETUNED_MODEL_KEY = "distilbert"


def build_training_config() -> dict[str, Any]:
    return {
        "model_name": DISTILBERT_MODEL_NAME,
        "max_length": 128,
        "epochs": 2,
        "train_batch_size": 8,
        "eval_batch_size": 16,
        "learning_rate": 2e-5,
        "weight_decay": 0.01,
        "random_state": RANDOM_STATE,
        "label_order": LABEL_ORDER,
        "use_class_weights": True,
    }


def set_seed(seed: int = RANDOM_STATE) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class ReviewDataset(Dataset):
    def __init__(self, encodings: dict[str, torch.Tensor], labels: np.ndarray):
        self.encodings = encodings
        self.labels = torch.tensor(labels, dtype=torch.long)

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        item = {key: value[index] for key, value in self.encodings.items()}
        item["labels"] = self.labels[index]
        return item


def tokenize_texts(tokenizer, texts: pd.Series, max_length: int) -> dict[str, torch.Tensor]:
    return tokenizer(
        texts.astype(str).tolist(),
        truncation=True,
        padding=True,
        max_length=max_length,
        return_tensors="pt",
    )


def compute_class_weights(y_train_encoded: np.ndarray) -> torch.Tensor:
    counts = np.bincount(y_train_encoded, minlength=len(LABEL_ORDER)).astype(np.float32)
    total = counts.sum()
    weights = total / (len(LABEL_ORDER) * counts)
    return torch.tensor(weights, dtype=torch.float32)


def train_model(
    model,
    train_loader: DataLoader,
    training_config: dict[str, Any],
    class_weights: torch.Tensor,
    device: torch.device,
) -> list[dict[str, float]]:
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=training_config["learning_rate"],
        weight_decay=training_config["weight_decay"],
    )
    loss_fn = torch.nn.CrossEntropyLoss(weight=class_weights.to(device))
    history = []
    model.to(device)

    for epoch in range(training_config["epochs"]):
        model.train()
        total_loss = 0.0
        step_count = 0
        for batch in train_loader:
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["labels"].to(device)

            optimizer.zero_grad(set_to_none=True)
            outputs = model(input_ids=input_ids, attention_mask=attention_mask)
            loss = loss_fn(outputs.logits, labels)
            loss.backward()
            optimizer.step()

            total_loss += float(loss.item())
            step_count += 1

        history.append({"epoch": epoch + 1, "train_loss": total_loss / max(step_count, 1)})
    return history


def predict_model(model, eval_loader: DataLoader, device: torch.device) -> np.ndarray:
    model.eval()
    predictions = []
    with torch.no_grad():
        for batch in eval_loader:
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            outputs = model(input_ids=input_ids, attention_mask=attention_mask)
            predictions.extend(torch.argmax(outputs.logits, dim=1).cpu().numpy().tolist())
    return np.array(predictions, dtype=np.int64)


def build_distilbert_comparison(
    distilbert_metrics: dict[str, Any],
    reference_metrics: dict[str, Any],
    reference_model_name: str,
) -> dict[str, Any]:
    comparison = {
        "reference_model_name": reference_model_name,
        "accuracy_delta": distilbert_metrics["accuracy"] - reference_metrics["accuracy"],
        "macro_f1_delta": distilbert_metrics["macro_f1"] - reference_metrics["macro_f1"],
        "weighted_f1_delta": distilbert_metrics["weighted_f1"] - reference_metrics["weighted_f1"],
    }
    for label in LABEL_ORDER:
        for metric in ["precision", "recall", "f1"]:
            comparison[f"{label}_{metric}_delta"] = (
                distilbert_metrics["per_class"][label][metric] - reference_metrics["per_class"][label][metric]
            )
    comparison["neutral_recall_delta"] = comparison["neutral_recall_delta"]
    return comparison


def get_finetuning_dependency_versions() -> dict[str, str]:
    import importlib.metadata as metadata

    packages = ["transformers", "torch", "tqdm"]
    versions = {}
    for package in packages:
        try:
            versions[package] = metadata.version(package)
        except metadata.PackageNotFoundError:
            versions[package] = "NOT INSTALLED"
    return versions


def merge_distilbert_metrics(
    baseline_payload: dict[str, Any],
    distilbert_metrics: dict[str, Any],
    comparisons: dict[str, Any],
    training_config: dict[str, Any],
    split_metadata: dict[str, Any],
    output_paths: dict[str, str],
    training_runtime: dict[str, Any],
) -> dict[str, Any]:
    merged = deepcopy(baseline_payload)
    merged["phase3_5_generated_at"] = datetime.now().isoformat(timespec="seconds")
    merged.setdefault("finetuned_models", {})
    merged["finetuned_models"][FINETUNED_MODEL_KEY] = distilbert_metrics
    merged["distilbert_training_config"] = training_config
    merged["distilbert_training_runtime"] = training_runtime
    merged["distilbert_dependency_versions"] = get_finetuning_dependency_versions()
    merged["distilbert_comparisons"] = comparisons
    merged["distilbert_split_metadata"] = split_metadata
    merged.setdefault("outputs", {})
    merged["outputs"].setdefault("distilbert", {})
    merged["outputs"]["distilbert"].update(output_paths)
    return merged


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


def _comparison_lines(name: str, comparison: dict[str, Any]) -> list[str]:
    return [
        f"### 对比 {name}",
        "",
        f"- Accuracy 变化：{_format_float(comparison['accuracy_delta'])}",
        f"- Macro F1 变化：{_format_float(comparison['macro_f1_delta'])}",
        f"- Weighted F1 变化：{_format_float(comparison['weighted_f1_delta'])}",
        f"- neutral recall 变化：{_format_float(comparison['neutral_recall_delta'])}",
        "",
    ]


def write_distilbert_report_zh(payload: dict[str, Any], output_path=DISTILBERT_REPORT_ZH_PATH) -> None:
    metrics = payload["finetuned_models"][FINETUNED_MODEL_KEY]
    config = payload["distilbert_training_config"]
    runtime = payload["distilbert_training_runtime"]
    comparisons = payload["distilbert_comparisons"]
    split_metadata = payload["distilbert_split_metadata"] if "distilbert_split_metadata" in payload else payload["split_metadata"]

    improved_tfidf = comparisons["vs_best_tfidf"]["macro_f1_delta"] > 0
    improved_minilm = comparisons["vs_minilm_embedding"]["macro_f1_delta"] > 0
    improved_neutral_tfidf = comparisons["vs_best_tfidf"]["neutral_recall_delta"] > 0
    improved_neutral_minilm = comparisons["vs_minilm_embedding"]["neutral_recall_delta"] > 0

    lines = [
        "# Phase 3.5 DistilBERT Fine-tuning 报告",
        "",
        "## 阶段范围",
        "",
        "本阶段实现的是 DistilBERT true fine-tuning，不是 Sentence-BERT embedding。",
        "具体做法是使用 AutoTokenizer 和 AutoModelForSequenceClassification 训练三分类分类头，并反向传播更新 DistilBERT 参数。",
        "本阶段没有实现 RAG、LLM、Agent、Streamlit、主题聚类或二分类实验。",
        "",
        "## 训练配置",
        "",
        f"- model_name: {config['model_name']}",
        f"- max_length: {config['max_length']}",
        f"- epochs: {config['epochs']}",
        f"- train_batch_size: {config['train_batch_size']}",
        f"- eval_batch_size: {config['eval_batch_size']}",
        f"- learning_rate: {config['learning_rate']}",
        f"- weight_decay: {config['weight_decay']}",
        f"- use_class_weights: {config['use_class_weights']}",
        f"- random_state: {config['random_state']}",
        f"- device: {runtime['device']}",
        f"- training_seconds: {_format_float(runtime['seconds'])}",
        "",
        "## Split 一致性",
        "",
        "本实验使用与 Phase 2 / Phase 3 相同的已清洗数据顺序、80/20 stratified split、random_state=42 和固定标签顺序。",
        f"- 训练集分布：{split_metadata['train_label_distribution']}",
        f"- 测试集分布：{split_metadata['test_label_distribution']}",
        "",
        "## DistilBERT 指标",
        "",
        f"- Accuracy: {_format_float(metrics['accuracy'])}",
        f"- Macro F1: {_format_float(metrics['macro_f1'])}",
        f"- Weighted F1: {_format_float(metrics['weighted_f1'])}",
        "",
        _metric_table_zh(metrics),
        "",
        "## 与已有模型对比",
        "",
    ]
    lines.extend(_comparison_lines("TF-IDF Random Forest baseline", comparisons["vs_best_tfidf"]))
    lines.extend(_comparison_lines("MiniLM embedding + LR", comparisons["vs_minilm_embedding"]))
    lines.extend(
        [
            f"- 是否超过 TF-IDF baseline（按 Macro F1）：{'是' if improved_tfidf else '否'}",
            f"- 是否超过 MiniLM embedding + LR（按 Macro F1）：{'是' if improved_minilm else '否'}",
            f"- neutral recall 是否较 TF-IDF 改善：{'是' if improved_neutral_tfidf else '否'}",
            f"- neutral recall 是否较 MiniLM 改善：{'是' if improved_neutral_minilm else '否'}",
            "",
            "## neutral 类与成本收益说明",
            "",
            "neutral 类样本少，测试集中只有 32 条；rating=3 的语义也比较模糊，可能表示中立、轻微不满或正负混合。",
            "因此即使进行 DistilBERT true fine-tuning，neutral recall/F1 也不一定明显改善。",
            "如果 DistilBERT 没有显著超过 TF-IDF 或 MiniLM，合理解释是小数据集、类别不平衡和标签语义模糊限制了模型上限；不能把结果包装成一定优于 baseline。",
            "",
            "## 下一步建议",
            "",
            "建议进入 Phase 3.6 做 negative vs positive 二分类对照实验，用来验证 neutral 类是否是三分类任务的主要瓶颈。",
        ]
    )

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def plot_model_comparison_with_distilbert(payload: dict[str, Any], output_path=MODEL_COMPARISON_WITH_DISTILBERT_PATH) -> None:
    rows = []
    best_key = payload["best_model"]["model_key"]
    best_tfidf = payload["models"]["balanced"][best_key]
    minilm = payload["embedding_models"]["sentence_bert_logistic_regression"]
    distilbert = payload["finetuned_models"][FINETUNED_MODEL_KEY]

    for model_name, metrics in [
        ("tfidf_rf", best_tfidf),
        ("minilm_lr", minilm),
        ("distilbert", distilbert),
    ]:
        rows.extend(
            [
                {"model": model_name, "metric": "Accuracy", "score": metrics["accuracy"]},
                {"model": model_name, "metric": "Macro F1", "score": metrics["macro_f1"]},
                {"model": model_name, "metric": "Weighted F1", "score": metrics["weighted_f1"]},
            ]
        )
    comparison_df = pd.DataFrame(rows)
    plt.figure(figsize=(9, 5))
    sns.barplot(data=comparison_df, x="model", y="score", hue="metric")
    plt.ylim(0, 1)
    plt.xlabel("")
    plt.ylabel("Score")
    plt.title("TF-IDF RF vs MiniLM LR vs DistilBERT")
    plt.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=180)
    plt.close()


def finetune_distilbert() -> dict[str, Any]:
    try:
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
    except ImportError as exc:
        raise RuntimeError(
            "缺少 requirements.txt 中锁定的 transformers==4.44.2 或 torch==2.4.1，请先安装锁定版本。"
        ) from exc

    set_seed()
    config = build_training_config()
    start_time = time.perf_counter()

    df = load_labeled_reviews(LABELED_DATA_PATH)
    split = split_reviews_with_indices(df)
    split_metadata = build_split_metadata(df, split)

    label_encoder = LabelEncoder()
    label_encoder.fit(split["y_train"])
    if list(label_encoder.classes_) != LABEL_ORDER:
        raise ValueError(f"Unexpected label order from training data: {list(label_encoder.classes_)}")

    y_train_encoded = label_encoder.transform(split["y_train"])
    y_test_encoded = label_encoder.transform(split["y_test"])

    tokenizer = AutoTokenizer.from_pretrained(config["model_name"])
    model = AutoModelForSequenceClassification.from_pretrained(
        config["model_name"],
        num_labels=len(LABEL_ORDER),
        id2label={index: label for index, label in enumerate(LABEL_ORDER)},
        label2id={label: index for index, label in enumerate(LABEL_ORDER)},
    )

    train_encodings = tokenize_texts(tokenizer, split["X_train"], config["max_length"])
    test_encodings = tokenize_texts(tokenizer, split["X_test"], config["max_length"])
    train_dataset = ReviewDataset(train_encodings, y_train_encoded)
    test_dataset = ReviewDataset(test_encodings, y_test_encoded)

    generator = torch.Generator()
    generator.manual_seed(RANDOM_STATE)
    train_loader = DataLoader(
        train_dataset,
        batch_size=config["train_batch_size"],
        shuffle=True,
        generator=generator,
    )
    eval_loader = DataLoader(test_dataset, batch_size=config["eval_batch_size"], shuffle=False)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    class_weights = compute_class_weights(y_train_encoded) if config["use_class_weights"] else torch.ones(len(LABEL_ORDER))
    history = train_model(model, train_loader, config, class_weights, device)
    y_pred_encoded = predict_model(model, eval_loader, device)
    y_pred = label_encoder.inverse_transform(y_pred_encoded)
    metrics = compute_model_metrics(split["y_test"].to_numpy(), y_pred, label_order=LABEL_ORDER)

    DISTILBERT_MODEL_DIR.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(DISTILBERT_MODEL_DIR)
    tokenizer.save_pretrained(DISTILBERT_MODEL_DIR)
    joblib_payload = {
        "label_encoder_classes": label_encoder.classes_.tolist(),
        "label_order": LABEL_ORDER,
        "training_config": config,
        "split_metadata": split_metadata,
        "class_weights": class_weights.cpu().numpy().tolist(),
        "history": history,
    }
    (DISTILBERT_MODEL_DIR / "training_metadata.json").write_text(
        json.dumps(_json_ready(joblib_payload), indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    runtime = {
        "seconds": time.perf_counter() - start_time,
        "device": str(device),
        "cuda_available": bool(torch.cuda.is_available()),
        "history": history,
    }

    baseline_payload = json.loads(MODEL_METRICS_PATH.read_text(encoding="utf-8"))
    best_key = baseline_payload["best_model"]["model_key"]
    best_name = baseline_payload["best_model"]["model_name"]
    best_tfidf_metrics = baseline_payload["models"]["balanced"][best_key]
    minilm_metrics = baseline_payload["embedding_models"]["sentence_bert_logistic_regression"]
    comparisons = {
        "vs_best_tfidf": build_distilbert_comparison(metrics, best_tfidf_metrics, best_name),
        "vs_minilm_embedding": build_distilbert_comparison(metrics, minilm_metrics, "MiniLM embedding + LR"),
    }

    output_paths = {
        "model_dir": str(DISTILBERT_MODEL_DIR),
        "confusion_matrix": str(DISTILBERT_CONFUSION_MATRIX_PATH),
        "comparison_figure": str(MODEL_COMPARISON_WITH_DISTILBERT_PATH),
        "report_zh": str(DISTILBERT_REPORT_ZH_PATH),
    }
    merged_payload = merge_distilbert_metrics(
        baseline_payload,
        distilbert_metrics=metrics,
        comparisons=comparisons,
        training_config=config,
        split_metadata=split_metadata,
        output_paths=output_paths,
        training_runtime=runtime,
    )

    plot_confusion_matrix(FINETUNED_MODEL_KEY, metrics, DISTILBERT_CONFUSION_MATRIX_PATH)
    plot_model_comparison_with_distilbert(merged_payload)
    write_distilbert_report_zh(merged_payload)
    MODEL_METRICS_PATH.write_text(json.dumps(_json_ready(merged_payload), indent=2), encoding="utf-8")
    return merged_payload


def print_summary(payload: dict[str, Any]) -> None:
    metrics = payload["finetuned_models"][FINETUNED_MODEL_KEY]
    comparisons = payload["distilbert_comparisons"]
    runtime = payload["distilbert_training_runtime"]
    print("DistilBERT true fine-tuning metrics:")
    print(
        f"- accuracy={metrics['accuracy']:.4f}, "
        f"macro_f1={metrics['macro_f1']:.4f}, "
        f"weighted_f1={metrics['weighted_f1']:.4f}"
    )
    print(
        "Compared with TF-IDF RF: "
        f"macro_f1_delta={comparisons['vs_best_tfidf']['macro_f1_delta']:.4f}, "
        f"neutral_recall_delta={comparisons['vs_best_tfidf']['neutral_recall_delta']:.4f}"
    )
    print(
        "Compared with MiniLM + LR: "
        f"macro_f1_delta={comparisons['vs_minilm_embedding']['macro_f1_delta']:.4f}, "
        f"neutral_recall_delta={comparisons['vs_minilm_embedding']['neutral_recall_delta']:.4f}"
    )
    print(f"Training seconds={runtime['seconds']:.2f}, device={runtime['device']}")
    print(f"Saved metrics to: {MODEL_METRICS_PATH}")


def main() -> None:
    payload = finetune_distilbert()
    print_summary(payload)


if __name__ == "__main__":
    main()
