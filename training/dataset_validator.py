"""Dataset quality validation and deduplication for model training."""

from __future__ import annotations

from typing import Dict, Tuple

import pandas as pd

from config import BANKING_ISSUE_CATEGORIES, EMOTION_CLASSES, SENTIMENT_CLASSES


def validate_training_dataset(df: pd.DataFrame) -> Tuple[pd.DataFrame, Dict]:
    """Validate and clean a training dataset, removing duplicates and invalid labels.

    Returns (cleaned_df, quality_report).
    """
    initial_rows = len(df)
    required_cols = {"review_id", "review_text", "rating", "sentiment_label", "emotion_label", "issue_labels"}
    missing_cols = required_cols - set(df.columns)
    if missing_cols:
        raise ValueError(f"Training dataset missing required columns: {sorted(missing_cols)}")

    cleaned = df.copy()
    cleaned["review_text"] = cleaned["review_text"].astype(str).str.strip()
    cleaned = cleaned[cleaned["review_text"].str.len() >= 3]
    cleaned["rating"] = pd.to_numeric(cleaned["rating"], errors="coerce")
    cleaned = cleaned[cleaned["rating"].between(1, 5)]

    # Validate sentiment & emotion labels
    cleaned = cleaned[cleaned["sentiment_label"].isin(SENTIMENT_CLASSES)]
    cleaned = cleaned[cleaned["emotion_label"].isin(EMOTION_CLASSES)]

    # Deduplicate by normalized text to prevent train/test leakage
    cleaned["_norm_key"] = cleaned["review_text"].str.lower().str.replace(r"\s+", " ", regex=True)
    duplicates_removed = int(cleaned.duplicated(subset=["_norm_key"]).sum())
    cleaned = cleaned.drop_duplicates(subset=["_norm_key"]).drop(columns=["_norm_key"]).reset_index(drop=True)

    # Validate multi-label banking issues
    valid_issue_set = set(BANKING_ISSUE_CATEGORIES)
    def _clean_issues(val: object) -> str:
        if pd.isna(val) or str(val).strip().lower() in ("", "none", "nan"):
            return "None"
        parts = [p.strip() for p in str(val).split(";") if p.strip() in valid_issue_set]
        return ";".join(dict.fromkeys(parts)) if parts else "None"

    cleaned["issue_labels"] = cleaned["issue_labels"].apply(_clean_issues)

    report = {
        "initial_rows": initial_rows,
        "final_rows": len(cleaned),
        "duplicates_removed": duplicates_removed,
        "sentiment_distribution": cleaned["sentiment_label"].value_counts().to_dict(),
        "emotion_distribution": cleaned["emotion_label"].value_counts().to_dict(),
    }
    return cleaned, report
