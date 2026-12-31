"""Engine 2: Rating Contradiction Intelligence (Signature Feature of TruthPulse)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional

from core.explainability import extract_aspect_evidence
from engines.sentiment_engine import SentimentPrediction


@dataclass
class ContradictionAssessment:
    """Structured output from Engine 2."""

    rating: int
    predicted_sentiment: str
    sentiment_confidence: float
    consistency_score: float
    consistency_category: str  # Consistent | Potential Contradiction | Needs Human Review
    positive_aspects: List[str]
    negative_aspects: List[str]
    explanation: str
    sarcasm_limitation_note: str


class ContradictionEngine:
    """Transparent hybrid rating-vs-text consistency analyzer."""

    def assess(
        self,
        rating: int,
        review_text: str,
        sentiment_pred: SentimentPrediction,
        detected_issues: Optional[List[str]] = None,
    ) -> ContradictionAssessment:
        """Compare numerical rating against predicted sentiment, aspect evidence, and confidence."""
        detected_issues = detected_issues or []
        aspects = extract_aspect_evidence(review_text)
        pos_aspects = aspects["positive_aspects"]
        neg_aspects = aspects["negative_aspects"]

        probs = sentiment_pred.probabilities
        p_pos = probs.get("Positive", 0.0)
        p_neg = probs.get("Negative", 0.0)
        p_mix = probs.get("Mixed", 0.0)
        p_neu = probs.get("Neutral", 0.0)

        # 1. Normalized rating polarity in [-1, +1]
        rating_polarity = (float(rating) - 3.0) / 2.0

        # 2. Text sentiment polarity in [-1, +1]
        text_polarity = p_pos - p_neg

        # 3. Aspect evidence polarity in [-1, +1]
        total_aspects = len(pos_aspects) + len(neg_aspects)
        if total_aspects > 0:
            aspect_polarity = (len(pos_aspects) - len(neg_aspects)) / float(total_aspects)
            semantic_polarity = 0.70 * text_polarity + 0.30 * aspect_polarity
        else:
            semantic_polarity = text_polarity

        # 4. Polarity gap in [0, 1]
        raw_gap = abs(rating_polarity - semantic_polarity) / 2.0

        # Confidence factor: low confidence attenuates decisive contradiction flagging
        conf = float(sentiment_pred.confidence)
        conf_weight = min(1.0, max(0.35, conf))
        weighted_gap = raw_gap * conf_weight

        # Penalize high rating (4-5) when concrete banking complaints are detected without positive balance
        issue_penalty = 0.0
        if rating >= 4 and detected_issues and sentiment_pred.sentiment == "Negative":
            issue_penalty = 0.12

        consistency_score = round(max(0.0, min(1.0, 1.0 - weighted_gap - issue_penalty)), 4)

        # 5. Category decision logic (transparent & hybrid)
        has_both_aspects = len(pos_aspects) > 0 and len(neg_aspects) > 0
        is_mixed = sentiment_pred.sentiment == "Mixed" or (has_both_aspects and p_mix >= 0.25)
        is_low_conf = conf < 0.55

        if is_low_conf:
            category = "Needs Human Review"
            reason = (
                f"Model confidence ({conf:.0%}) is relatively low or the language is ambiguous, "
                f"making automated rating-text alignment uncertain."
            )
        elif is_mixed:
            if rating in (3, 4) or (rating == 2 and len(pos_aspects) > 0):
                category = "Needs Human Review"
                reason = (
                    f"The review expresses mixed sentiment (both positive and negative aspects) "
                    f"alongside a {rating}-star rating."
                )
            elif rating == 5 and len(neg_aspects) > len(pos_aspects):
                category = "Potential Contradiction"
                reason = (
                    f"Despite a 5-star rating, the review contains mixed/negative complaints "
                    f"({len(neg_aspects)} negative aspect(s))."
                )
            elif rating == 1 and len(pos_aspects) > len(neg_aspects):
                category = "Potential Contradiction"
                reason = (
                    f"Despite a 1-star rating, the review highlights positive aspects "
                    f"({len(pos_aspects)} positive aspect(s))."
                )
            else:
                category = "Needs Human Review"
                reason = f"Mixed sentiment with {rating}-star rating warrants human review."
        elif rating >= 4 and sentiment_pred.sentiment == "Negative":
            category = "Potential Contradiction"
            issue_note = f" and mentions banking issues ({', '.join(detected_issues)})" if detected_issues else ""
            reason = (
                f"Contradiction detected: High star rating ({rating}/5, polarity {rating_polarity:+.2f}) "
                f"conflicts with predicted Negative text sentiment ({conf:.0%} confidence; "
                f"P(Pos)={p_pos:.0%}, P(Neg)={p_neg:.0%}){issue_note}. "
                f"Aspect evidence: {len(pos_aspects)} positive vs. {len(neg_aspects)} negative clause(s) "
                f"(consistency score: {consistency_score:.2f})."
            )
        elif rating <= 2 and sentiment_pred.sentiment == "Positive":
            category = "Potential Contradiction"
            reason = (
                f"Contradiction detected: Low star rating ({rating}/5, polarity {rating_polarity:+.2f}) "
                f"conflicts with predicted Positive text sentiment ({conf:.0%} confidence; "
                f"P(Pos)={p_pos:.0%}, P(Neg)={p_neg:.0%}). "
                f"Aspect evidence: {len(pos_aspects)} positive vs. {len(neg_aspects)} negative clause(s) "
                f"(consistency score: {consistency_score:.2f})."
            )
        elif (rating in (1, 5)) and sentiment_pred.sentiment == "Neutral" and p_neu >= 0.55:
            category = "Needs Human Review"
            reason = (
                f"Extreme rating ({rating}/5 stars) paired with Neutral/matter-of-fact text "
                f"({p_neu:.0%} neutral probability; consistency score: {consistency_score:.2f})."
            )
        elif consistency_score < 0.58:
            category = "Potential Contradiction"
            reason = (
                f"Significant divergence between {rating}-star rating ({rating_polarity:+.2f}) and "
                f"semantic text polarity ({semantic_polarity:+.2f}) at {conf:.0%} confidence "
                f"(consistency score: {consistency_score:.2f})."
            )
        else:
            category = "Consistent"
            reason = (
                f"The {rating}-star rating aligns with the predicted {sentiment_pred.sentiment} "
                f"sentiment ({conf:.0%} confidence; P(Pos)={p_pos:.0%}, P(Neg)={p_neg:.0%}; "
                f"consistency score: {consistency_score:.2f})."
            )

        sarcasm_note = (
            "Note: Automated NLP models have known limitations with subtle sarcasm or irony "
            "(e.g., praising language used sarcastically in a 1-star review). "
            "A contradiction flag indicates a rating-text mismatch for review, not that a review is fake."
        )

        return ContradictionAssessment(
            rating=int(rating),
            predicted_sentiment=sentiment_pred.sentiment,
            sentiment_confidence=conf,
            consistency_score=consistency_score,
            consistency_category=category,
            positive_aspects=pos_aspects,
            negative_aspects=neg_aspects,
            explanation=reason,
            sarcasm_limitation_note=sarcasm_note,
        )
