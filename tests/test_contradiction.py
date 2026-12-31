"""Tests for Engine 2: Rating Contradiction Intelligence."""

import pytest

from engines.contradiction_engine import ContradictionEngine
from engines.sentiment_engine import SentimentEngine


@pytest.fixture(scope="module")
def engines():
    sent = SentimentEngine()
    sent.ensure_loaded()
    contra = ContradictionEngine()
    return sent, contra


def test_consistent_five_star_positive(engines):
    sent, contra = engines
    text = "Excellent banking application. Very easy to use and smooth UPI transfers."
    s_pred = sent.predict_single(text)
    res = contra.assess(rating=5, review_text=text, sentiment_pred=s_pred)
    assert res.consistency_category == "Consistent"
    assert res.consistency_score >= 0.7


def test_five_star_negative_contradiction(engines):
    sent, contra = engines
    text = "Money deducted twice and refund still pending. Terrible experience."
    s_pred = sent.predict_single(text)
    res = contra.assess(rating=5, review_text=text, sentiment_pred=s_pred, detected_issues=["Duplicate Transactions", "Refund Delays"])
    assert res.consistency_category == "Potential Contradiction"
    assert res.consistency_score < 0.65


def test_one_star_positive_contradiction(engines):
    sent, contra = engines
    text = "Everything was perfect. Very helpful staff and smooth mobile banking app."
    s_pred = sent.predict_single(text)
    res = contra.assess(rating=1, review_text=text, sentiment_pred=s_pred)
    assert res.consistency_category == "Potential Contradiction"


def test_short_review_contradictions_and_rating_independence(engines):
    sent, contra = engines

    # Sentiment must be identical regardless of star rating
    s_good_2 = sent.predict_single("good")
    s_good_5 = sent.predict_single("good")
    assert s_good_2.sentiment == s_good_5.sentiment == "Positive"
    assert s_good_2.probabilities == s_good_5.probabilities

    # Positive short text + low rating -> Potential Contradiction (not Mixed)
    c_good_2 = contra.assess(rating=2, review_text="good", sentiment_pred=s_good_2)
    assert c_good_2.consistency_category == "Potential Contradiction"
    assert "Contradiction detected" in c_good_2.explanation

    c_exc_1 = contra.assess(rating=1, review_text="excellent", sentiment_pred=sent.predict_single("excellent"))
    assert c_exc_1.consistency_category == "Potential Contradiction"

    # Negative short text + high rating -> Potential Contradiction
    for neg_txt in ("bad", "worst", "not good"):
        c_neg_5 = contra.assess(rating=5, review_text=neg_txt, sentiment_pred=sent.predict_single(neg_txt))
        assert c_neg_5.consistency_category == "Potential Contradiction"

    # Litotes ("not bad") with low vs high rating
    s_nb = sent.predict_single("not bad")
    assert contra.assess(rating=1, review_text="not bad", sentiment_pred=s_nb).consistency_category == "Potential Contradiction"
    assert contra.assess(rating=4, review_text="not bad", sentiment_pred=s_nb).consistency_category == "Consistent"


def test_sarcasm_limitation_note_present(engines):
    sent, contra = engines
    text = "Oh wonderful, another failed UPI transfer!"
    s_pred = sent.predict_single(text)
    res = contra.assess(rating=1, review_text=text, sentiment_pred=s_pred)
    assert "sarcasm" in res.sarcasm_limitation_note.lower()
    assert "fake" in res.sarcasm_limitation_note.lower()
