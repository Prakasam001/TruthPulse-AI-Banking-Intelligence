"""Tests for NLP preprocessing, negation preservation, PII redaction, and input validation."""

from io import BytesIO
from pathlib import Path

import pandas as pd

from core.preprocessing import preprocess_text
from core.text_normalizer import redact_pii
from core.validation import (
    load_uploaded_dataframe,
    validate_dataset_dataframe,
    validate_single_review,
)


def test_negation_words_preserved():
    text = "I did not receive my refund and I am unable to login. Never worked."
    processed = preprocess_text(text)
    assert "not" in processed
    assert "unable" in processed
    assert "never" in processed


def test_pii_redaction():
    text = "Call me at 9876543210 or email user@example.com for account no 123456789012 TXN99887766."
    redacted, counts = redact_pii(text)
    assert "9876543210" not in redacted
    assert "user@example.com" not in redacted
    assert "123456789012" not in redacted
    assert "TXN99887766" not in redacted
    assert sum(counts.values()) >= 3


def test_empty_review_validation():
    res = validate_single_review("", 5)
    assert not res.is_valid
    assert any("empty" in e.lower() for e in res.errors)


def test_invalid_rating_validation():
    res_high = validate_single_review("Good banking app", 6)
    res_low = validate_single_review("Good banking app", 0)
    res_str = validate_single_review("Good banking app", "five")
    assert not res_high.is_valid
    assert not res_low.is_valid
    assert not res_str.is_valid


def test_missing_dataset_columns():
    df = pd.DataFrame({"comment": ["Good app"], "stars": [5]})
    res = validate_dataset_dataframe(df, text_col="review_text", rating_col="rating")
    assert not res.is_valid
    assert len(res.errors) >= 2


def test_invalid_csv_and_excel():
    bad_csv = BytesIO(b"")
    df_csv, res_csv = load_uploaded_dataframe(bad_csv, "empty.csv")
    assert not res_csv.is_valid
    assert df_csv is None

    bad_xlsx = BytesIO(b"not-an-excel-file")
    df_xlsx, res_xlsx = load_uploaded_dataframe(bad_xlsx, "corrupt.xlsx")
    assert not res_xlsx.is_valid
    assert df_xlsx is None
