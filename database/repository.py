"""Parameterized SQLite repository for reviews, analysis results, and anomaly findings."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

import pandas as pd

from database.db_manager import DatabaseManager


class TruthPulseRepository:
    """CRUD and analytical query repository backed by SQLite."""

    def __init__(self, db_manager: Optional[DatabaseManager] = None) -> None:
        self.db = db_manager or DatabaseManager()

    def save_review_and_analysis(self, record: Dict[str, Any]) -> None:
        """Upsert a review and its complete Engines 1-3 analysis into SQLite."""
        now = datetime.now(timezone.utc).isoformat()
        with self.db.connect() as conn:
            conn.execute(
                """
                INSERT INTO reviews (review_id, review_text, redacted_text, rating, review_date, source_type, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(review_id) DO UPDATE SET
                    review_text = excluded.review_text,
                    redacted_text = excluded.redacted_text,
                    rating = excluded.rating,
                    review_date = excluded.review_date,
                    source_type = excluded.source_type
                """,
                (
                    str(record["review_id"]),
                    str(record["review_text"]),
                    str(record.get("redacted_text", record["review_text"])),
                    int(record["rating"]),
                    str(record.get("review_date", now[:10])),
                    str(record.get("source_type", "user_input")),
                    now,
                ),
            )

            conn.execute(
                """
                INSERT INTO analysis_results (
                    review_id, predicted_sentiment, sentiment_confidence, sentiment_probabilities,
                    predicted_emotion, emotion_confidence, consistency_score, consistency_category,
                    positive_aspects, negative_aspects, contradiction_explanation,
                    detected_issues, issue_scores, top_terms, investigation_status, analyzed_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(review_id) DO UPDATE SET
                    predicted_sentiment = excluded.predicted_sentiment,
                    sentiment_confidence = excluded.sentiment_confidence,
                    sentiment_probabilities = excluded.sentiment_probabilities,
                    predicted_emotion = excluded.predicted_emotion,
                    emotion_confidence = excluded.emotion_confidence,
                    consistency_score = excluded.consistency_score,
                    consistency_category = excluded.consistency_category,
                    positive_aspects = excluded.positive_aspects,
                    negative_aspects = excluded.negative_aspects,
                    contradiction_explanation = excluded.contradiction_explanation,
                    detected_issues = excluded.detected_issues,
                    issue_scores = excluded.issue_scores,
                    top_terms = excluded.top_terms,
                    analyzed_at = excluded.analyzed_at
                """,
                (
                    str(record["review_id"]),
                    str(record["predicted_sentiment"]),
                    float(record["sentiment_confidence"]),
                    json.dumps(record.get("sentiment_probabilities", {})),
                    str(record.get("predicted_emotion", "Satisfaction")),
                    float(record.get("emotion_confidence", 0.0)),
                    float(record["consistency_score"]),
                    str(record["consistency_category"]),
                    json.dumps(record.get("positive_aspects", [])),
                    json.dumps(record.get("negative_aspects", [])),
                    str(record.get("contradiction_explanation", "")),
                    ";".join(record.get("detected_issues", [])) if isinstance(record.get("detected_issues"), list) else str(record.get("detected_issues", "")),
                    json.dumps(record.get("issue_scores", {})),
                    json.dumps(record.get("top_terms", [])),
                    str(record.get("investigation_status", "Open")),
                    now,
                ),
            )

    def save_batch_analyses(self, records: List[Dict[str, Any]]) -> int:
        """Save multiple review analyses in a single transaction."""
        for rec in records:
            self.save_review_and_analysis(rec)
        return len(records)

    def replace_anomaly_findings(self, findings: List[Dict[str, Any]]) -> int:
        """Replace stored anomaly findings with the latest batch scan results."""
        now = datetime.now(timezone.utc).isoformat()
        with self.db.connect() as conn:
            conn.execute("DELETE FROM anomaly_findings")
            for f in findings:
                conn.execute(
                    """
                    INSERT INTO anomaly_findings (
                        review_id, anomaly_type, anomaly_score, similarity_score,
                        reason, review_group, priority, investigation_status, detected_at
                    )
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        str(f["review_id"]),
                        str(f["anomaly_type"]),
                        float(f["anomaly_score"]),
                        float(f["similarity_score"]) if f.get("similarity_score") is not None else None,
                        str(f["reason"]),
                        str(f["review_group"]),
                        str(f.get("priority", "Medium")),
                        str(f.get("investigation_status", "Open")),
                        now,
                    ),
                )
        return len(findings)

    def get_all_analyzed_reviews(
        self,
        sentiment_filter: Optional[str] = None,
        consistency_filter: Optional[str] = None,
        search_query: Optional[str] = None,
    ) -> pd.DataFrame:
        """Fetch joined reviews and analysis results with optional parameterized filters."""
        query = """
            SELECT
                r.review_id, r.redacted_text AS review_text, r.rating, r.review_date, r.source_type,
                a.predicted_sentiment, a.sentiment_confidence, a.sentiment_probabilities,
                a.predicted_emotion, a.emotion_confidence,
                a.consistency_score, a.consistency_category,
                a.positive_aspects, a.negative_aspects, a.contradiction_explanation,
                a.detected_issues, a.issue_scores, a.top_terms,
                a.investigation_status, a.analyzed_at
            FROM reviews r
            INNER JOIN analysis_results a ON r.review_id = a.review_id
            WHERE 1=1
        """
        params: List[Any] = []
        if sentiment_filter and sentiment_filter != "All":
            query += " AND a.predicted_sentiment = ?"
            params.append(sentiment_filter)
        if consistency_filter and consistency_filter != "All":
            query += " AND a.consistency_category = ?"
            params.append(consistency_filter)
        if search_query and search_query.strip():
            query += " AND (r.redacted_text LIKE ? OR r.review_id LIKE ? OR a.detected_issues LIKE ?)"
            like = f"%{search_query.strip()}%"
            params.extend([like, like, like])

        query += " ORDER BY a.analyzed_at DESC, r.review_id ASC"
        with self.db.connect() as conn:
            return pd.read_sql_query(query, conn, params=params)

    def get_all_anomalies(self) -> pd.DataFrame:
        """Fetch all stored anomaly findings joined with review text and rating."""
        query = """
            SELECT
                af.id, af.review_id, r.redacted_text AS review_text, r.rating, r.review_date,
                af.anomaly_type, af.anomaly_score, af.similarity_score,
                af.reason, af.review_group, af.priority, af.investigation_status, af.detected_at
            FROM anomaly_findings af
            LEFT JOIN reviews r ON af.review_id = r.review_id
            ORDER BY af.anomaly_score DESC, af.id ASC
        """
        with self.db.connect() as conn:
            return pd.read_sql_query(query, conn)

    def update_investigation_status(self, review_id: str, status: str) -> None:
        """Update investigation status for a review in analysis_results and anomaly_findings."""
        with self.db.connect() as conn:
            conn.execute(
                "UPDATE analysis_results SET investigation_status = ? WHERE review_id = ?",
                (status, review_id),
            )
            conn.execute(
                "UPDATE anomaly_findings SET investigation_status = ? WHERE review_id = ?",
                (status, review_id),
            )

    def clear_sample_data(self) -> int:
        """Delete sample_synthetic records from the database."""
        with self.db.connect() as conn:
            cur = conn.execute("DELETE FROM reviews WHERE source_type = 'sample_synthetic'")
            return cur.rowcount

    def clear_all_data(self) -> None:
        """Clear all stored reviews, analysis results, and anomaly findings."""
        with self.db.connect() as conn:
            conn.execute("DELETE FROM anomaly_findings")
            conn.execute("DELETE FROM analysis_results")
            conn.execute("DELETE FROM reviews")
