from __future__ import annotations

import json
from typing import Any

import pandas as pd

try:
    from .config import (
        LABELED_DATA_PATH,
        LABEL_ORDER,
        PREPROCESSING_SUMMARY_PATH,
        PROCESSED_DATA_DIR,
        RAW_DATA_PATH,
        SENTIMENT_MAPPING,
    )
except ImportError:
    from config import (
        LABELED_DATA_PATH,
        LABEL_ORDER,
        PREPROCESSING_SUMMARY_PATH,
        PROCESSED_DATA_DIR,
        RAW_DATA_PATH,
        SENTIMENT_MAPPING,
    )


REQUIRED_COLUMNS = ["review_description", "rating", "laguage_code", "country_code"]


def _to_builtin(value: Any) -> Any:
    if pd.isna(value):
        return None
    if hasattr(value, "item"):
        return value.item()
    return value


def _value_counts(series: pd.Series, ordered_keys: list[str] | None = None) -> dict[str, int]:
    counts = series.value_counts(dropna=False).to_dict()
    normalized = {str(_to_builtin(key)): int(value) for key, value in counts.items()}
    if ordered_keys is None:
        return normalized
    return {key: int(normalized.get(key, 0)) for key in ordered_keys}


def validate_columns(df: pd.DataFrame) -> None:
    missing = [column for column in REQUIRED_COLUMNS if column not in df.columns]
    if missing:
        raise ValueError(f"Raw data is missing required columns: {missing}")


def load_raw_reviews(raw_path=RAW_DATA_PATH) -> pd.DataFrame:
    return pd.read_csv(raw_path)


def map_rating_to_sentiment(rating: Any) -> str | pd.NA:
    if pd.isna(rating):
        return pd.NA
    rating_int = int(rating)
    return SENTIMENT_MAPPING.get(rating_int, pd.NA)


def clean_reviews(raw_df: pd.DataFrame) -> pd.DataFrame:
    validate_columns(raw_df)
    cleaned_df = raw_df.copy()

    review_text = cleaned_df["review_description"]
    has_review_text = review_text.notna() & review_text.astype(str).str.strip().ne("")
    cleaned_df = cleaned_df.loc[has_review_text].copy()
    cleaned_df["review_description"] = cleaned_df["review_description"].astype(str).str.strip()

    rating_numeric = pd.to_numeric(cleaned_df["rating"], errors="coerce")
    cleaned_df["rating"] = rating_numeric.astype("Int64")
    cleaned_df["sentiment_label"] = cleaned_df["rating"].map(map_rating_to_sentiment)
    cleaned_df["language_code"] = cleaned_df["laguage_code"]

    return cleaned_df.reset_index(drop=True)


def summarize_reviews(raw_df: pd.DataFrame, cleaned_df: pd.DataFrame) -> dict[str, Any]:
    raw_review_text = raw_df["review_description"]
    raw_empty_reviews = int((raw_review_text.isna() | raw_review_text.astype(str).str.strip().eq("")).sum())
    rating_numeric = pd.to_numeric(cleaned_df["rating"], errors="coerce")
    invalid_rating_mask = rating_numeric.notna() & ~rating_numeric.isin([1, 2, 3, 4, 5])

    normalized_review_text = cleaned_df["review_description"].astype(str).str.strip().str.lower()
    duplicate_review_text = int(normalized_review_text.duplicated().sum())
    duplicate_full_rows = int(raw_df.duplicated().sum())
    duplicate_review_id = int(raw_df["review_id"].duplicated().sum()) if "review_id" in raw_df.columns else None

    summary = {
        "raw_rows": int(len(raw_df)),
        "processed_rows": int(len(cleaned_df)),
        "removed_empty_review_description": raw_empty_reviews,
        "rating_distribution": {
            str(int(key)): int(value)
            for key, value in rating_numeric.value_counts(dropna=False).sort_index().to_dict().items()
        },
        "sentiment_label_distribution": _value_counts(cleaned_df["sentiment_label"], LABEL_ORDER),
        "laguage_code_distribution": _value_counts(cleaned_df["laguage_code"]),
        "country_code_distribution": _value_counts(cleaned_df["country_code"]),
        "missing_counts": {
            column: int(raw_df[column].isna().sum())
            for column in ["review_id", "review_description", "rating", "review_date", "laguage_code", "country_code"]
            if column in raw_df.columns
        },
        "duplicate_full_rows": duplicate_full_rows,
        "duplicate_review_id": duplicate_review_id,
        "duplicate_review_text": duplicate_review_text,
        "quality_checks": {
            "rating_missing_after_numeric": int(rating_numeric.isna().sum()),
            "invalid_rating_count": int(invalid_rating_mask.sum()),
            "duplicate_full_rows": duplicate_full_rows,
            "duplicate_review_id": duplicate_review_id,
            "duplicate_review_text": duplicate_review_text,
        },
    }
    return summary


def save_preprocessing_summary(summary: dict[str, Any], summary_path=PREPROCESSING_SUMMARY_PATH) -> None:
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")


def preprocess_reviews(
    raw_path=RAW_DATA_PATH,
    output_path=LABELED_DATA_PATH,
    summary_path=PREPROCESSING_SUMMARY_PATH,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    raw_df = load_raw_reviews(raw_path)
    cleaned_df = clean_reviews(raw_df)
    summary = summarize_reviews(raw_df, cleaned_df)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    cleaned_df.to_csv(output_path, index=False, encoding="utf-8")
    save_preprocessing_summary(summary, summary_path)
    return cleaned_df, summary


def print_summary(summary: dict[str, Any]) -> None:
    print(json.dumps(summary, indent=2, ensure_ascii=False))


def main() -> None:
    _, summary = preprocess_reviews()
    print_summary(summary)
    print(f"Saved labeled data to: {LABELED_DATA_PATH}")


if __name__ == "__main__":
    main()
