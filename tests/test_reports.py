"""Tests for CSV, Excel (OpenPyXL), and PDF (ReportLab) report generation."""

import pandas as pd

from engines.insight_engine import InsightEngine
from services.report_service import ReportService


def test_report_generation(tmp_path):
    analyzed_df = pd.DataFrame([
        {
            "review_id": "REP-001",
            "review_text": "UPI payment failed and refund delayed.",
            "rating": 5,
            "review_date": "2026-11-10",
            "predicted_sentiment": "Negative",
            "sentiment_confidence": 0.91,
            "predicted_emotion": "Frustration",
            "consistency_score": 0.25,
            "consistency_category": "Potential Contradiction",
            "detected_issues": "UPI Payments;Failed Transactions;Refund Delays",
            "investigation_status": "Open",
        },
        {
            "review_id": "REP-002",
            "review_text": "Great banking app and smooth transfers.",
            "rating": 5,
            "review_date": "2026-11-11",
            "predicted_sentiment": "Positive",
            "sentiment_confidence": 0.94,
            "predicted_emotion": "Happiness",
            "consistency_score": 0.96,
            "consistency_category": "Consistent",
            "detected_issues": "None",
            "investigation_status": "Open",
        },
    ])
    anomalies_df = pd.DataFrame([
        {
            "review_id": "REP-001",
            "anomaly_type": "Exact Duplicate",
            "anomaly_score": 1.0,
            "similarity_score": 1.0,
            "review_group": "EXACT-GRP-001",
            "priority": "High",
            "reason": "Test duplicate",
            "investigation_status": "Open",
        }
    ])

    insights = InsightEngine().generate_insights(analyzed_df, anomalies_df.to_dict("records"))
    svc = ReportService()

    csv_path = svc.export_csv(analyzed_df, "test_export.csv", output_dir=tmp_path)
    xlsx_path = svc.export_excel_report(analyzed_df, anomalies_df, insights, "test_report.xlsx", output_dir=tmp_path)
    pdf_path = svc.export_pdf_summary_report(analyzed_df, anomalies_df, insights, "test_summary.pdf", output_dir=tmp_path)

    assert csv_path.exists() and csv_path.stat().st_size > 0
    assert xlsx_path.exists() and xlsx_path.stat().st_size > 0
    assert pdf_path.exists() and pdf_path.stat().st_size > 0
