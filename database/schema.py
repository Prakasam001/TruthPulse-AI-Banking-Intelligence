"""SQLite schema definitions for TruthPulse."""

SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS reviews (
    review_id TEXT PRIMARY KEY,
    review_text TEXT NOT NULL,
    redacted_text TEXT NOT NULL,
    rating INTEGER NOT NULL CHECK (rating BETWEEN 1 AND 5),
    review_date TEXT,
    source_type TEXT DEFAULT 'user_input',
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS analysis_results (
    review_id TEXT PRIMARY KEY,
    predicted_sentiment TEXT NOT NULL,
    sentiment_confidence REAL NOT NULL,
    sentiment_probabilities TEXT NOT NULL,
    predicted_emotion TEXT NOT NULL,
    emotion_confidence REAL NOT NULL,
    consistency_score REAL NOT NULL,
    consistency_category TEXT NOT NULL,
    positive_aspects TEXT NOT NULL,
    negative_aspects TEXT NOT NULL,
    contradiction_explanation TEXT NOT NULL,
    detected_issues TEXT NOT NULL,
    issue_scores TEXT NOT NULL,
    top_terms TEXT NOT NULL,
    investigation_status TEXT NOT NULL DEFAULT 'Open',
    analyzed_at TEXT NOT NULL,
    FOREIGN KEY (review_id) REFERENCES reviews(review_id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS anomaly_findings (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    review_id TEXT NOT NULL,
    anomaly_type TEXT NOT NULL,
    anomaly_score REAL NOT NULL,
    similarity_score REAL,
    reason TEXT NOT NULL,
    review_group TEXT NOT NULL,
    priority TEXT NOT NULL,
    investigation_status TEXT NOT NULL DEFAULT 'Open',
    detected_at TEXT NOT NULL,
    FOREIGN KEY (review_id) REFERENCES reviews(review_id) ON DELETE CASCADE
);

CREATE INDEX IF NOT EXISTS idx_analysis_sentiment ON analysis_results(predicted_sentiment);
CREATE INDEX IF NOT EXISTS idx_analysis_consistency ON analysis_results(consistency_category);
CREATE INDEX IF NOT EXISTS idx_anomaly_review ON anomaly_findings(review_id);
"""
