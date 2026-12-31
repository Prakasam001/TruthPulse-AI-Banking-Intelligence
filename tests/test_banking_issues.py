"""Tests for Engine 3: Banking Issue Multi-Label Intelligence."""

import pytest

from engines.banking_issue_engine import BankingIssueEngine


@pytest.fixture(scope="module")
def issue_engine():
    eng = BankingIssueEngine()
    eng.ensure_loaded()
    return eng


def test_multiple_banking_issues_detected(issue_engine):
    text1 = "UPI payment failed and customer care did not respond."
    pred1 = issue_engine.predict_single(text1)
    assert len(pred1.issues) >= 2
    assert "UPI Payments" in pred1.issues
    assert "Customer Support" in pred1.issues

    text2 = "UPI payment failed, money was deducted twice, refund is still pending, and customer support did not respond."
    pred2 = issue_engine.predict_single(text2)
    assert len(pred2.issues) >= 3
    assert "Duplicate Transactions" in pred2.issues
    assert "Refund Delays" in pred2.issues
    assert "Customer Support" in pred2.issues


def test_positive_review_has_no_false_issues(issue_engine):
    text = "Smooth mobile banking experience and very helpful staff."
    pred = issue_engine.predict_single(text)
    assert len(pred.issues) <= 1
