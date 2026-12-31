"""Explainability utilities for TruthPulse NLP models and aspect-level evidence."""

from __future__ import annotations

import re
from typing import Any, Dict, List, Tuple

import numpy as np

# Transparent banking-aware aspect cue lexicons (used for aspect evidence extraction,
# complementing the trained ML classifiers in Engines 1-3).
POSITIVE_ASPECT_CUES = {
    "excellent", "great", "good", "smooth", "fast", "quick", "easy", "helpful",
    "clean", "reliable", "dependable", "instant", "impressed", "love", "best",
    "perfect", "satisfied", "responsive", "seamless", "convenient", "polite",
    "decent", "simple", "secure", "resolved", "transparent", "appreciated",
}

NEGATIVE_ASPECT_CUES = {
    "terrible", "worst", "bad", "poor", "slow", "crashes", "crash", "freezes",
    "freeze", "failed", "fail", "failing", "deducted", "double", "twice",
    "pending", "delayed", "delay", "delays", "blocked", "locked", "rejected",
    "broken", "useless", "disappointing", "frustrated", "angry", "pathetic",
    "unacceptable", "ridiculous", "hidden", "unfairly", "penalty", "charge",
    "charges", "disconnected", "disconnecting", "unreachable", "timeout",
    "error", "stuck", "missing", "lost", "wrong", "never", "unable", "cannot",
    "not", "no", "inconvenience", "waste", "rude", "contradictory",
}

NEGATION_WORDS = {"not", "no", "never", "neither", "nor", "cannot", "unable", "without"}


def _get_linear_coef_for_class(classifier: Any, class_idx: int) -> np.ndarray | None:
    """Extract linear coefficients from LogisticRegression, LinearSVC, or CalibratedClassifierCV."""
    est = classifier
    # Unwrap CalibratedClassifierCV if present
    if hasattr(est, "calibrated_classifiers_") and est.calibrated_classifiers_:
        coefs = []
        for cc in est.calibrated_classifiers_:
            inner = getattr(cc, "estimator", getattr(cc, "base_estimator", None))
            if inner is not None and hasattr(inner, "coef_"):
                coefs.append(inner.coef_)
        if coefs:
            mean_coef = np.mean(coefs, axis=0)
            if mean_coef.ndim == 2:
                idx = min(class_idx, mean_coef.shape[0] - 1)
                return mean_coef[idx]
            return mean_coef

    if hasattr(est, "coef_"):
        coef = est.coef_
        if coef.ndim == 2:
            idx = min(class_idx, coef.shape[0] - 1)
            return coef[idx]
        return coef
    return None


def extract_top_contributing_terms(
    vectorizer: Any,
    classifier: Any,
    processed_text: str,
    predicted_class: Any,
    top_n: int = 6,
) -> List[Tuple[str, float]]:
    """Return top contributing TF-IDF n-grams for the predicted class."""
    if not processed_text or vectorizer is None or classifier is None:
        return []

    classes = list(getattr(classifier, "classes_", []))
    if predicted_class not in classes:
        return []
    class_idx = classes.index(predicted_class)

    coef = _get_linear_coef_for_class(classifier, class_idx)
    if coef is None:
        return []

    vec = vectorizer.transform([processed_text])
    feature_names = vectorizer.get_feature_names_out()
    row = vec.toarray()[0]
    nonzero_indices = np.where(row > 0)[0]

    contributions: List[Tuple[str, float]] = []
    for idx in nonzero_indices:
        score = float(row[idx] * coef[idx])
        if score > 0:
            contributions.append((str(feature_names[idx]), round(score, 4)))

    contributions.sort(key=lambda x: x[1], reverse=True)
    return contributions[:top_n]


def extract_aspect_evidence(raw_text: str) -> Dict[str, List[str]]:
    """Split review into clauses and identify positive vs negative aspect evidence."""
    if not raw_text or not isinstance(raw_text, str):
        return {"positive_aspects": [], "negative_aspects": []}

    # Split by sentence boundaries and contrast conjunctions
    clauses = re.split(r"[.!?;]+|\b(?:but|however|although|though|yet)\b", raw_text, flags=re.IGNORECASE)
    positive_aspects: List[str] = []
    negative_aspects: List[str] = []

    for clause in clauses:
        clean_clause = clause.strip(" ,:-")
        if len(clean_clause) < 3:
            continue
        words = re.findall(r"[a-zA-Z]+", clean_clause.lower())
        if not words:
            continue

        pos_hits = 0
        neg_hits = 0
        litotes_neg_adjectives = {"bad", "poor", "terrible", "worst", "slow"}
        for i, w in enumerate(words):
            prev_neg = i > 0 and words[i - 1] in NEGATION_WORDS
            next_is_litotes = (i + 1 < len(words)) and (words[i + 1] in litotes_neg_adjectives) and (w in NEGATION_WORDS)
            if next_is_litotes:
                continue
            if w in POSITIVE_ASPECT_CUES:
                if prev_neg:
                    neg_hits += 1
                else:
                    pos_hits += 1
            elif w in NEGATIVE_ASPECT_CUES:
                if prev_neg and w in litotes_neg_adjectives:
                    pos_hits += 1
                else:
                    neg_hits += 1

        if neg_hits > pos_hits:
            negative_aspects.append(clean_clause)
        elif pos_hits > neg_hits:
            positive_aspects.append(clean_clause)
        elif neg_hits > 0 and pos_hits > 0:
            negative_aspects.append(clean_clause)

    return {
        "positive_aspects": positive_aspects,
        "negative_aspects": negative_aspects,
    }


def format_highlighted_phrases(
    raw_text: str,
    positive_aspects: List[str],
    negative_aspects: List[str],
    top_terms: List[Tuple[str, float]],
) -> List[Dict[str, str]]:
    """Build structured phrase-highlight metadata for UI display."""
    highlights: List[Dict[str, str]] = []
    for phrase in positive_aspects:
        highlights.append({"phrase": phrase, "polarity": "Positive", "source": "aspect_clause"})
    for phrase in negative_aspects:
        highlights.append({"phrase": phrase, "polarity": "Negative", "source": "aspect_clause"})
    for term, weight in top_terms:
        highlights.append({"phrase": term, "polarity": f"Model Weight (+{weight:.3f})", "source": "tfidf_feature"})
    return highlights
