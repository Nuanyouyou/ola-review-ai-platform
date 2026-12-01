from __future__ import annotations

import json
import platform
from datetime import datetime
from pathlib import Path
from typing import Any

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.svm import LinearSVC

try:
    from .config import (
        BEST_MODEL_PATH,
        LABEL_ENCODER_PATH,
        LABEL_ORDER,
        LABELED_DATA_PATH,
        MODEL_METRICS_PATH,
        PREPROCESSING_SUMMARY_PATH,
        MODELS_DIR,
        RANDOM_STATE,
        TFIDF_PARAMS,
        TFIDF_VECTORIZER_PATH,
    )
    from .evaluate_models import (
        MODEL_DISPLAY_NAMES,
        build_class_weight_comparison,
        compute_model_metrics,
        save_figures,
        write_chinese_model_report,
        write_model_report,
    )
except ImportError:
    from config import (
        BEST_MODEL_PATH,
        LABEL_ENCODER_PATH,
        LABEL_ORDER,
        LABELED_DATA_PATH,
        MODEL_METRICS_PATH,
        PREPROCESSING_SUMMARY_PATH,
        MODELS_DIR,
        RANDOM_STATE,
        TFIDF_PARAMS,
        TFIDF_VECTORIZER_PATH,
    )
    from evaluate_models import (
        MODEL_DISPLAY_NAMES,
        build_class_weight_comparison,
        compute_model_metrics,
        save_figures,
        write_chinese_model_report,
        write_model_report,
    )


def _json_ready(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): _json_ready(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_json_ready(item) for item in value]
    if isinstance(value, tuple):
        return [_json_ready(item) for item in value]
    if hasattr(value, "item"):
        return value.item()
    return value


def load_labeled_reviews(path=LABELED_DATA_PATH) -> pd.DataFrame:
    df = pd.read_csv(path)
    required_columns = ["review_description", "sentiment_label"]
    missing = [column for column in required_columns if column not in df.columns]
    if missing:
        raise ValueError(f"Labeled data is missing required columns: {missing}")

    usable_df = df.dropna(subset=["review_description", "sentiment_label"]).copy()
    usable_df["review_description"] = usable_df["review_description"].astype(str).str.strip()
    usable_df = usable_df[usable_df["review_description"].ne("")]
    usable_df = usable_df[usable_df["sentiment_label"].isin(LABEL_ORDER)]
    return usable_df.reset_index(drop=True)


def split_reviews(df: pd.DataFrame):
    return train_test_split(
        df["review_description"],
        df["sentiment_label"],
        test_size=0.2,
        stratify=df["sentiment_label"],
        random_state=RANDOM_STATE,
    )


def build_models(class_weight: str | None) -> dict[str, Any]:
    return {
        "logistic_regression": LogisticRegression(
            max_iter=2000,
            class_weight=class_weight,
            random_state=RANDOM_STATE,
        ),
        "linear_svm": LinearSVC(
            class_weight=class_weight,
            random_state=RANDOM_STATE,
            dual="auto",
            max_iter=10000,
        ),
        "random_forest": RandomForestClassifier(
            n_estimators=300,
            class_weight=class_weight,
            random_state=RANDOM_STATE,
            n_jobs=-1,
        ),
    }


def train_and_evaluate_models(X_train_tfidf, X_test_tfidf, y_train_encoded, y_test, label_encoder):
    trained_models = {}
    metrics = {}

    for model_key, model in build_models(class_weight="balanced").items():
        model.fit(X_train_tfidf, y_train_encoded)
        y_pred_encoded = model.predict(X_test_tfidf)
        y_pred = label_encoder.inverse_transform(y_pred_encoded)
        trained_models[model_key] = model
        metrics[model_key] = compute_model_metrics(y_test, y_pred, label_order=LABEL_ORDER)

    unweighted_metrics = {}
    for model_key, model in build_models(class_weight=None).items():
        model.fit(X_train_tfidf, y_train_encoded)
        y_pred_encoded = model.predict(X_test_tfidf)
        y_pred = label_encoder.inverse_transform(y_pred_encoded)
        unweighted_metrics[model_key] = compute_model_metrics(y_test, y_pred, label_order=LABEL_ORDER)

    return trained_models, metrics, unweighted_metrics


def select_best_model(model_metrics: dict[str, dict[str, Any]]) -> str:
    return max(model_metrics, key=lambda model_key: model_metrics[model_key]["macro_f1"])


def dependency_versions() -> dict[str, str]:
    import importlib.metadata as metadata

    packages = ["pandas", "numpy", "scikit-learn", "matplotlib", "seaborn", "joblib"]
    return {package: metadata.version(package) for package in packages}


def load_preprocessing_summary(path=PREPROCESSING_SUMMARY_PATH) -> dict[str, Any] | None:
    path = Path(path)
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def train_baseline_models() -> dict[str, Any]:
    df = load_labeled_reviews()
    X_train, X_test, y_train, y_test = split_reviews(df)

    label_encoder = LabelEncoder()
    label_encoder.fit(y_train)
    if list(label_encoder.classes_) != LABEL_ORDER:
        raise ValueError(f"Unexpected label order from training data: {list(label_encoder.classes_)}")

    y_train_encoded = label_encoder.transform(y_train)

    vectorizer = TfidfVectorizer(**TFIDF_PARAMS)
    X_train_tfidf = vectorizer.fit_transform(X_train)
    X_test_tfidf = vectorizer.transform(X_test)

    trained_models, balanced_metrics, unweighted_metrics = train_and_evaluate_models(
        X_train_tfidf,
        X_test_tfidf,
        y_train_encoded,
        y_test.to_numpy(),
        label_encoder,
    )

    class_weight_comparison = build_class_weight_comparison(balanced_metrics, unweighted_metrics)
    best_model_key = select_best_model(balanced_metrics)
    best_model = trained_models[best_model_key]
    figure_paths = save_figures(balanced_metrics)

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(best_model, BEST_MODEL_PATH)
    joblib.dump(vectorizer, TFIDF_VECTORIZER_PATH)
    joblib.dump(label_encoder, LABEL_ENCODER_PATH)

    payload = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "python_version": platform.python_version(),
        "dependency_versions": dependency_versions(),
        "label_order": LABEL_ORDER,
        "data_summary": {
            "rows": int(len(df)),
            "sentiment_label_distribution": {
                label: int((df["sentiment_label"] == label).sum()) for label in LABEL_ORDER
            },
        },
        "preprocessing_summary": load_preprocessing_summary(),
        "split_config": {
            "test_size": 0.2,
            "stratified": True,
            "random_state": RANDOM_STATE,
            "train_rows": int(len(X_train)),
            "test_rows": int(len(X_test)),
            "train_label_distribution": {label: int((y_train == label).sum()) for label in LABEL_ORDER},
            "test_label_distribution": {label: int((y_test == label).sum()) for label in LABEL_ORDER},
        },
        "tfidf_params": _json_ready(TFIDF_PARAMS),
        "models": {
            "balanced": balanced_metrics,
            "unweighted_reference": unweighted_metrics,
        },
        "class_weight_comparison": class_weight_comparison,
        "best_model": {
            "model_key": best_model_key,
            "model_name": MODEL_DISPLAY_NAMES.get(best_model_key, best_model_key),
            "selection_metric": "macro_f1",
            "macro_f1": balanced_metrics[best_model_key]["macro_f1"],
            "accuracy": balanced_metrics[best_model_key]["accuracy"],
            "weighted_f1": balanced_metrics[best_model_key]["weighted_f1"],
        },
        "outputs": {
            "best_model": str(BEST_MODEL_PATH),
            "tfidf_vectorizer": str(TFIDF_VECTORIZER_PATH),
            "label_encoder": str(LABEL_ENCODER_PATH),
            "model_metrics": str(MODEL_METRICS_PATH),
            "figures": figure_paths,
        },
    }

    MODEL_METRICS_PATH.write_text(json.dumps(_json_ready(payload), indent=2), encoding="utf-8")
    write_model_report(_json_ready(payload))
    write_chinese_model_report(_json_ready(payload))
    return payload


def print_summary(payload: dict[str, Any]) -> None:
    print("Balanced model metrics:")
    for model_key, metrics in payload["models"]["balanced"].items():
        print(
            f"- {MODEL_DISPLAY_NAMES.get(model_key, model_key)}: "
            f"accuracy={metrics['accuracy']:.4f}, "
            f"macro_f1={metrics['macro_f1']:.4f}, "
            f"weighted_f1={metrics['weighted_f1']:.4f}"
        )
    print(f"Best model by Macro F1: {payload['best_model']['model_name']}")
    print(f"Saved metrics to: {MODEL_METRICS_PATH}")


def main() -> None:
    payload = train_baseline_models()
    print_summary(payload)


if __name__ == "__main__":
    main()
