"""Single-review analysis orchestration service for TruthPulse."""

from __future__ import annotations

import uuid
from datetime import date
from typing import Any, Dict, Optional

from core.explainability import format_highlighted_phrases
from core.text_normalizer import redact_pii
from core.validation import validate_single_review
from database.repository import TruthPulseRepository
from engines.banking_issue_engine import BankingIssueEngine
from engines.contradiction_engine import ContradictionEngine
from engines.sentiment_engine import SentimentEngine


class AnalysisService:
    """Orchestrates Engines 1, 2, and 3 for single-review inspection."""

    def __init__(
        self,
        sentiment_engine: Optional[SentimentEngine] = None,
        issue_engine: Optional[BankingIssueEngine] = None,
        contradiction_engine: Optional[ContradictionEngine] = None,
        repository: Optional[TruthPulseRepository] = None,
    ) -> None:
        self.sentiment_engine = sentiment_engine or SentimentEngine()
        self.issue_engine = issue_engine or BankingIssueEngine()
        self.contradiction_engine = contradiction_engine or ContradictionEngine()
        self.repository = repository or TruthPulseRepository()

    def analyze_single_review(
        self,
        review_text: str,
        rating: int,
        review_id: Optional[str] = None,
        review_date: Optional[str] = None,
        source_type: str = "user_input",
        persist: bool = True,
    ) -> Dict[str, Any]:
        """Validate, redact PII, run Engines 1-3, and optionally persist to SQLite."""
        val = validate_single_review(review_text, rating)
        if not val.is_valid:
            raise ValueError("; ".join(val.errors))

        redacted_text, redaction_counts = redact_pii(review_text.strip())
        rid = review_id or f"REV-{uuid.uuid4().hex[:8].upper()}"
        rdate = review_date or date.today().isoformat()

        sent_pred = self.sentiment_engine.predict_single(redacted_text)
        issue_pred = self.issue_engine.predict_single(redacted_text)
        contra = self.contradiction_engine.assess(
            rating=int(rating),
            review_text=redacted_text,
            sentiment_pred=sent_pred,
            detected_issues=issue_pred.issues,
        )

        highlights = format_highlighted_phrases(
            redacted_text,
            contra.positive_aspects,
            contra.negative_aspects,
            sent_pred.top_contributing_terms,
        )

        result: Dict[str, Any] = {
            "review_id": rid,
            "review_text": review_text.strip(),
            "redacted_text": redacted_text,
            "redaction_counts": redaction_counts,
            "rating": int(rating),
            "review_date": rdate,
            "source_type": source_type,
            "predicted_sentiment": sent_pred.sentiment,
            "sentiment_confidence": sent_pred.confidence,
            "sentiment_probabilities": sent_pred.probabilities,
            "predicted_emotion": sent_pred.emotion,
            "emotion_confidence": sent_pred.emotion_confidence,
            "emotion_probabilities": sent_pred.emotion_probabilities,
            "consistency_score": contra.consistency_score,
            "consistency_category": contra.consistency_category,
            "positive_aspects": contra.positive_aspects,
            "negative_aspects": contra.negative_aspects,
            "contradiction_explanation": contra.explanation,
            "sarcasm_limitation_note": contra.sarcasm_limitation_note,
            "detected_issues": issue_pred.issues,
            "issue_scores": issue_pred.issue_scores,
            "issue_evidence": issue_pred.evidence_terms,
            "top_terms": sent_pred.top_contributing_terms,
            "highlighted_phrases": highlights,
            "investigation_status": "Open",
        }

        if persist:
            self.repository.save_review_and_analysis(result)

        return result
