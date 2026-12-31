"""Engine 1: Sentiment & Emotion Intelligence."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import joblib
import numpy as np

from config import (
    EMOTION_MODEL_PATH,
    EMOTION_VECTORIZER_PATH,
    SENTIMENT_MODEL_PATH,
    SENTIMENT_VECTORIZER_PATH,
)
from core.explainability import extract_top_contributing_terms
from core.preprocessing import preprocess_text


class ModelNotLoadedError(RuntimeError):
    """Raised when required trained model artifacts are missing."""


@dataclass
class SentimentPrediction:
    """Structured output from Engine 1."""

    sentiment: str
    confidence: float
    probabilities: Dict[str, float]
    emotion: str
    emotion_confidence: float
    emotion_probabilities: Dict[str, float]
    processed_text: str
    top_contributing_terms: List[Tuple[str, float]]


class SentimentEngine:
    """Loads persisted sentiment and emotion models for single and batch inference."""

    def __init__(self) -> None:
        self.sentiment_model = None
        self.sentiment_vectorizer = None
        self.emotion_model = None
        self.emotion_vectorizer = None
        self._loaded = False

    def load_models(self) -> bool:
        """Load persisted models if present. Returns True if sentiment model loaded."""
        if not SENTIMENT_MODEL_PATH.exists() or not SENTIMENT_VECTORIZER_PATH.exists():
            self._loaded = False
            return False

        self.sentiment_model = joblib.load(SENTIMENT_MODEL_PATH)
        self.sentiment_vectorizer = joblib.load(SENTIMENT_VECTORIZER_PATH)

        if EMOTION_MODEL_PATH.exists() and EMOTION_VECTORIZER_PATH.exists():
            self.emotion_model = joblib.load(EMOTION_MODEL_PATH)
            self.emotion_vectorizer = joblib.load(EMOTION_VECTORIZER_PATH)

        self._loaded = True
        return True

    def ensure_loaded(self) -> None:
        if not self._loaded and not self.load_models():
            raise ModelNotLoadedError(
                "Sentiment model artifacts not found. Run `python -m training.evaluate_models` to train models."
            )

    def predict_single(self, review_text: str) -> SentimentPrediction:
        """Predict sentiment, calibrated confidence, emotion, and top TF-IDF terms."""
        self.ensure_loaded()
        processed = preprocess_text(review_text)

        if not processed:
            return SentimentPrediction(
                sentiment="Neutral",
                confidence=0.0,
                probabilities={"Positive": 0.0, "Negative": 0.0, "Neutral": 1.0, "Mixed": 0.0},
                emotion="Satisfaction",
                emotion_confidence=0.0,
                emotion_probabilities={},
                processed_text="",
                top_contributing_terms=[],
            )

        vec = self.sentiment_vectorizer.transform([processed])
        probs_arr = self.sentiment_model.predict_proba(vec)[0]
        classes = list(self.sentiment_model.classes_)
        prob_dict = {str(c): round(float(p), 4) for c, p in zip(classes, probs_arr)}
        best_idx = int(np.argmax(probs_arr))
        pred_sentiment = str(classes[best_idx])
        confidence = round(float(probs_arr[best_idx]), 4)

        # Emotion prediction
        if self.emotion_model is not None and self.emotion_vectorizer is not None:
            e_vec = self.emotion_vectorizer.transform([processed])
            e_probs_arr = self.emotion_model.predict_proba(e_vec)[0]
            e_classes = list(self.emotion_model.classes_)
            e_prob_dict = {str(c): round(float(p), 4) for c, p in zip(e_classes, e_probs_arr)}
            e_best = int(np.argmax(e_probs_arr))
            pred_emotion = str(e_classes[e_best])
            emotion_conf = round(float(e_probs_arr[e_best]), 4)
        else:
            pred_emotion = "Unavailable"
            emotion_conf = 0.0
            e_prob_dict = {}

        top_terms = extract_top_contributing_terms(
            self.sentiment_vectorizer,
            self.sentiment_model,
            processed,
            pred_sentiment,
            top_n=6,
        )

        return SentimentPrediction(
            sentiment=pred_sentiment,
            confidence=confidence,
            probabilities=prob_dict,
            emotion=pred_emotion,
            emotion_confidence=emotion_conf,
            emotion_probabilities=e_prob_dict,
            processed_text=processed,
            top_contributing_terms=top_terms,
        )

    def predict_batch(self, texts: List[str]) -> List[SentimentPrediction]:
        """Predict sentiment and emotion for a batch of reviews."""
        self.ensure_loaded()
        return [self.predict_single(t) for t in texts]
