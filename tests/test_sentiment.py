"""Tests for Engine 1: Sentiment & Emotion Intelligence."""

from pathlib import Path
import pytest

from engines.sentiment_engine import ModelNotLoadedError, SentimentEngine


@pytest.fixture(scope="module")
def sentiment_engine():
    eng = SentimentEngine()
    eng.ensure_loaded()
    return eng


def test_positive_sentiment(sentiment_engine):
    pred = sentiment_engine.predict_single("Excellent banking application. Very easy to use and transfers are instant.")
    assert pred.sentiment == "Positive"
    assert pred.confidence > 0.4


def test_negative_sentiment(sentiment_engine):
    pred = sentiment_engine.predict_single("Terrible experience. My UPI transaction failed and refund is still pending.")
    assert pred.sentiment == "Negative"
    assert pred.confidence > 0.4


def test_neutral_sentiment(sentiment_engine):
    pred = sentiment_engine.predict_single("Standard banking app with basic features for checking balance and transfers.")
    assert pred.sentiment == "Neutral"


def test_mixed_sentiment(sentiment_engine):
    pred = sentiment_engine.predict_single("Good mobile banking interface, however customer support did not respond to my email.")
    assert pred.sentiment in ("Mixed", "Negative")
    assert sum(pred.probabilities.values()) == pytest.approx(1.0, abs=0.02)


def test_negation_sentiment(sentiment_engine):
    pred = sentiment_engine.predict_single("Not happy at all. Refund was never received and I am unable to login.")
    assert pred.sentiment == "Negative"


def test_short_reviews_and_negations(sentiment_engine):
    assert sentiment_engine.predict_single("good").sentiment == "Positive"
    assert sentiment_engine.predict_single("excellent").sentiment == "Positive"
    assert sentiment_engine.predict_single("very good").sentiment == "Positive"
    assert sentiment_engine.predict_single("not bad").sentiment == "Positive"
    assert sentiment_engine.predict_single("bad").sentiment == "Negative"
    assert sentiment_engine.predict_single("worst").sentiment == "Negative"
    assert sentiment_engine.predict_single("not good").sentiment == "Negative"


def test_model_unavailable_raises(monkeypatch, tmp_path):
    monkeypatch.setattr("engines.sentiment_engine.SENTIMENT_MODEL_PATH", tmp_path / "missing.joblib")
    eng = SentimentEngine()
    with pytest.raises(ModelNotLoadedError):
        eng.predict_single("Test review")
