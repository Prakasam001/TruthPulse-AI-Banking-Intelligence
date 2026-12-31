"""Engine 3: Banking Issue Multi-Label Intelligence."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple

import joblib
import numpy as np

from config import ISSUE_MLB_PATH, ISSUE_MODEL_PATH, ISSUE_VECTORIZER_PATH
from core.explainability import extract_top_contributing_terms
from core.preprocessing import preprocess_text
from engines.sentiment_engine import ModelNotLoadedError


@dataclass
class IssuePrediction:
    """Structured output from Engine 3."""

    issues: List[str]
    issue_scores: Dict[str, float]
    evidence_terms: Dict[str, List[Tuple[str, float]]]


class BankingIssueEngine:
    """Multi-label classifier for 15 banking complaint categories."""

    def __init__(self, threshold: float = 0.42) -> None:
        self.threshold = threshold
        self.model = None
        self.vectorizer = None
        self.mlb = None
        self._loaded = False

    def load_models(self) -> bool:
        if not (ISSUE_MODEL_PATH.exists() and ISSUE_VECTORIZER_PATH.exists() and ISSUE_MLB_PATH.exists()):
            self._loaded = False
            return False
        self.model = joblib.load(ISSUE_MODEL_PATH)
        self.vectorizer = joblib.load(ISSUE_VECTORIZER_PATH)
        self.mlb = joblib.load(ISSUE_MLB_PATH)
        self._loaded = True
        return True

    def ensure_loaded(self) -> None:
        if not self._loaded and not self.load_models():
            raise ModelNotLoadedError(
                "Banking issue model artifacts not found. Run `python -m training.evaluate_models`."
            )

    def predict_single(self, review_text: str) -> IssuePrediction:
        """Predict multi-label banking issue categories and supporting TF-IDF evidence."""
        self.ensure_loaded()
        processed = preprocess_text(review_text)
        if not processed:
            return IssuePrediction(issues=[], issue_scores={}, evidence_terms={})

        vec = self.vectorizer.transform([processed])
        probs = self.model.predict_proba(vec)[0]
        classes = list(self.mlb.classes_)

        detected: List[str] = []
        scores: Dict[str, float] = {}
        evidence: Dict[str, List[Tuple[str, float]]] = {}

        for idx, (cat, prob) in enumerate(zip(classes, probs)):
            prob_val = round(float(prob), 4)
            if prob_val >= self.threshold:
                detected.append(str(cat))
                scores[str(cat)] = prob_val
                # Extract top contributing terms from that binary estimator
                est = self.model.estimators_[idx]
                terms = extract_top_contributing_terms(self.vectorizer, est, processed, 1, top_n=4)
                if terms:
                    evidence[str(cat)] = terms

        # Sort detected issues by descending confidence
        detected.sort(key=lambda c: scores[c], reverse=True)
        return IssuePrediction(issues=detected, issue_scores=scores, evidence_terms=evidence)

    def predict_batch(self, texts: List[str]) -> List[IssuePrediction]:
        self.ensure_loaded()
        return [self.predict_single(t) for t in texts]
