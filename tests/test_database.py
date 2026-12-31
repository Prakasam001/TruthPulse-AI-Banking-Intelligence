"""Tests for SQLite database schema, repository CRUD, and parameterized queries."""

from database.db_manager import DatabaseManager
from database.repository import TruthPulseRepository


def test_database_crud_and_status_update(tmp_path):
    db_mgr = DatabaseManager(db_path=tmp_path / "test_tp.db")
    repo = TruthPulseRepository(db_manager=db_mgr)

    record = {
        "review_id": "TST-001",
        "review_text": "UPI payment failed and refund pending.",
        "redacted_text": "UPI payment failed and refund pending.",
        "rating": 1,
        "review_date": "2026-11-10",
        "source_type": "test",
        "predicted_sentiment": "Negative",
        "sentiment_confidence": 0.92,
        "sentiment_probabilities": {"Negative": 0.92, "Positive": 0.03, "Neutral": 0.03, "Mixed": 0.02},
        "predicted_emotion": "Frustration",
        "emotion_confidence": 0.85,
        "consistency_score": 0.95,
        "consistency_category": "Consistent",
        "positive_aspects": [],
        "negative_aspects": ["UPI payment failed"],
        "contradiction_explanation": "Rating aligns with Negative sentiment.",
        "detected_issues": ["UPI Payments", "Failed Transactions", "Refund Delays"],
        "issue_scores": {"UPI Payments": 0.88},
        "top_terms": [("failed", 0.45)],
    }

    repo.save_review_and_analysis(record)
    df = repo.get_all_analyzed_reviews()
    assert len(df) == 1
    assert df.iloc[0]["review_id"] == "TST-001"

    repo.update_investigation_status("TST-001", "Resolved")
    df_updated = repo.get_all_analyzed_reviews()
    assert df_updated.iloc[0]["investigation_status"] == "Resolved"

    repo.clear_all_data()
    assert len(repo.get_all_analyzed_reviews()) == 0
