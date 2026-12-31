"""Tests for Engine 4: Anomaly & Similarity Detection."""

import pandas as pd
import pytest

from engines.anomaly_engine import AnomalyEngine


@pytest.fixture(scope="module")
def anomaly_engine():
    eng = AnomalyEngine()
    eng.ensure_loaded()
    return eng


def test_duplicate_and_near_duplicate_detection(anomaly_engine):
    df = pd.DataFrame([
        {"review_id": "R1", "review_text": "Very bad banking app. Refund not received.", "rating": 1, "review_date": "2026-11-01"},
        {"review_id": "R2", "review_text": "Very bad banking app. Refund not received.", "rating": 1, "review_date": "2026-11-02"},
        {"review_id": "R3", "review_text": "Terrible banking app. Still waiting for my refund.", "rating": 1, "review_date": "2026-11-03"},
        {"review_id": "R4", "review_text": "Terrible banking app. Still waiting for my refund to arrive.", "rating": 1, "review_date": "2026-11-04"},
        {"review_id": "R5", "review_text": "Smooth UPI payments and helpful customer support.", "rating": 5, "review_date": "2026-11-05"},
    ])
    report = anomaly_engine.analyze_batch(df)
    types = [f.anomaly_type for f in report.findings]
    assert "Exact Duplicate" in types
    assert "Near-Duplicate Pattern" in types or "Repetitive Template Pattern" in types
    assert len(report.exact_duplicate_groups) >= 1
