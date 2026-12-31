"""Input, rating, and dataset validation utilities for TruthPulse."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd

from config import (
    ALLOWED_UPLOAD_EXTENSIONS,
    MAX_RATING,
    MAX_REVIEW_LENGTH,
    MAX_UPLOAD_SIZE_BYTES,
    MIN_RATING,
)


@dataclass
class ValidationResult:
    """Structured validation outcome."""

    is_valid: bool
    errors: List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)
    summary: Dict[str, Any] = field(default_factory=dict)


def validate_single_review(review_text: Any, rating: Any) -> ValidationResult:
    """Validate a single review text and star rating."""
    errors: List[str] = []
    warnings: List[str] = []

    if review_text is None or not isinstance(review_text, str) or not review_text.strip():
        errors.append("Review text cannot be empty.")
    else:
        cleaned = review_text.strip()
        if len(cleaned) < 3:
            errors.append("Review text is too short (minimum 3 characters).")
        if len(cleaned) > MAX_REVIEW_LENGTH:
            errors.append(f"Review text exceeds maximum length of {MAX_REVIEW_LENGTH} characters.")

    if rating is None:
        errors.append("Star rating is required.")
    else:
        try:
            rating_num = float(rating)
            if not rating_num.is_integer():
                errors.append("Star rating must be an integer between 1 and 5.")
            else:
                rating_int = int(rating_num)
                if rating_int < MIN_RATING or rating_int > MAX_RATING:
                    errors.append(f"Star rating must be between {MIN_RATING} and {MAX_RATING}.")
        except (ValueError, TypeError):
            errors.append("Star rating must be a valid integer between 1 and 5.")

    return ValidationResult(is_valid=len(errors) == 0, errors=errors, warnings=warnings)


def validate_uploaded_file_meta(filename: str, file_size_bytes: int) -> ValidationResult:
    """Validate uploaded file extension and size before parsing."""
    errors: List[str] = []
    ext = Path(filename).suffix.lower()
    if ext not in ALLOWED_UPLOAD_EXTENSIONS:
        errors.append(
            f"Unsupported file format '{ext}'. Allowed formats: {', '.join(sorted(ALLOWED_UPLOAD_EXTENSIONS))}."
        )
    if file_size_bytes <= 0:
        errors.append("Uploaded file is empty.")
    elif file_size_bytes > MAX_UPLOAD_SIZE_BYTES:
        errors.append(
            f"File size ({file_size_bytes / (1024 * 1024):.2f} MB) exceeds the {MAX_UPLOAD_SIZE_BYTES // (1024 * 1024)} MB limit."
        )
    return ValidationResult(is_valid=len(errors) == 0, errors=errors)


def load_uploaded_dataframe(file_obj: Any, filename: str) -> Tuple[Optional[pd.DataFrame], ValidationResult]:
    """Safely load a CSV or Excel file object into a DataFrame with validation."""
    ext = Path(filename).suffix.lower()
    if ext not in ALLOWED_UPLOAD_EXTENSIONS:
        return None, ValidationResult(
            is_valid=False,
            errors=[f"Unsupported file format '{ext}'."],
        )

    try:
        if ext == ".csv":
            df = pd.read_csv(file_obj)
        else:
            df = pd.read_excel(file_obj, engine="openpyxl" if ext == ".xlsx" else None)
    except Exception as exc:
        return None, ValidationResult(
            is_valid=False,
            errors=[f"Failed to parse {ext} file: {exc}"],
        )

    if df.empty:
        return None, ValidationResult(
            is_valid=False,
            errors=["The uploaded dataset contains no rows."],
        )

    return df, ValidationResult(
        is_valid=True,
        summary={"rows": len(df), "columns": list(df.columns)},
    )


def validate_dataset_dataframe(
    df: pd.DataFrame,
    text_col: str = "review_text",
    rating_col: str = "rating",
    date_col: Optional[str] = "review_date",
) -> ValidationResult:
    """Validate mapped dataset columns, missing values, rating bounds, and duplicates."""
    errors: List[str] = []
    warnings: List[str] = []

    if df is None or df.empty:
        return ValidationResult(is_valid=False, errors=["Dataset is empty."])

    if text_col not in df.columns:
        errors.append(f"Missing required text column: '{text_col}'.")
    if rating_col not in df.columns:
        errors.append(f"Missing required rating column: '{rating_col}'.")
    if errors:
        return ValidationResult(is_valid=False, errors=errors)

    missing_text = int(df[text_col].isna().sum() + (df[text_col].astype(str).str.strip() == "").sum())
    numeric_ratings = pd.to_numeric(df[rating_col], errors="coerce")
    missing_ratings = int(numeric_ratings.isna().sum())
    invalid_ratings = int(
        ((numeric_ratings < MIN_RATING) | (numeric_ratings > MAX_RATING) | (numeric_ratings % 1 != 0))
        .fillna(False)
        .sum()
    )
    exact_duplicates = int(df[text_col].astype(str).str.strip().duplicated().sum())

    if missing_text > 0:
        warnings.append(f"{missing_text} row(s) have empty or missing review text.")
    if missing_ratings > 0:
        warnings.append(f"{missing_ratings} row(s) have missing or non-numeric ratings.")
    if invalid_ratings > 0:
        warnings.append(f"{invalid_ratings} row(s) have ratings outside {MIN_RATING}-{MAX_RATING}.")
    if exact_duplicates > 0:
        warnings.append(f"{exact_duplicates} exact duplicate review text(s) detected.")

    if date_col and date_col in df.columns:
        parsed_dates = pd.to_datetime(df[date_col], errors="coerce")
        invalid_dates = int(parsed_dates.isna().sum())
        if invalid_dates > 0:
            warnings.append(f"{invalid_dates} row(s) have unparseable dates in '{date_col}'.")

    valid_rows = len(df) - max(missing_text, invalid_ratings)
    if valid_rows <= 0:
        errors.append("No valid review rows remain after checking text and ratings.")

    summary = {
        "total_rows": len(df),
        "missing_text": missing_text,
        "missing_ratings": missing_ratings,
        "invalid_ratings": invalid_ratings,
        "exact_duplicates": exact_duplicates,
    }
    return ValidationResult(is_valid=len(errors) == 0, errors=errors, warnings=warnings, summary=summary)
