"""Reusable review card and KPI metric components for TruthPulse."""

from __future__ import annotations

from typing import Any, Dict, List

import streamlit as st


def render_kpi_row(metrics: List[Dict[str, Any]]) -> None:
    """Render a responsive row of fintech KPI cards."""
    cols = st.columns(len(metrics))
    for col, m in zip(cols, metrics):
        with col:
            st.markdown(
                f"""
                <div class="tp-kpi-card">
                    <div class="tp-kpi-label">{m['label']}</div>
                    <div class="tp-kpi-value">{m['value']}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )


def sentiment_badge_html(sentiment: str) -> str:
    cls_map = {
        "Positive": "tp-badge-pos",
        "Negative": "tp-badge-neg",
        "Neutral": "tp-badge-neu",
        "Mixed": "tp-badge-mix",
    }
    cls = cls_map.get(sentiment, "tp-badge-blue")
    return f'<span class="tp-badge {cls}">{sentiment}</span>'


def consistency_badge_html(category: str) -> str:
    cls_map = {
        "Consistent": "tp-badge-pos",
        "Potential Contradiction": "tp-badge-neg",
        "Needs Human Review": "tp-badge-mix",
    }
    cls = cls_map.get(category, "tp-badge-blue")
    return f'<span class="tp-badge {cls}">{category}</span>'


def render_review_card(row: Dict[str, Any]) -> None:
    """Render a structured review intelligence card."""
    rid = row.get("review_id", "")
    rating = row.get("rating", "")
    sent = row.get("predicted_sentiment", "")
    conf = float(row.get("sentiment_confidence", 0.0))
    cat = row.get("consistency_category", "")
    cscore = float(row.get("consistency_score", 0.0))
    issues = row.get("detected_issues", "None")
    text = row.get("review_text", "")
    explanation = row.get("contradiction_explanation", "")

    st.markdown(
        f"""
        <div class="tp-card">
            <div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:0.45rem;">
                <div>
                    <strong style="color:#F8FAFC;">{rid}</strong>
                    <span style="color:#94A3B8; margin-left:0.5rem;">Rating: {"★" * int(rating)} ({rating}/5)</span>
                </div>
                <div>
                    {sentiment_badge_html(sent)}
                    {consistency_badge_html(cat)}
                </div>
            </div>
            <p style="color:#E2E8F0; margin-bottom:0.45rem;">{text}</p>
            <div style="font-size:0.83rem; color:#94A3B8;">
                <strong>Confidence:</strong> {conf:.0%} &nbsp;|&nbsp;
                <strong>Consistency Score:</strong> {cscore:.2f} &nbsp;|&nbsp;
                <strong>Issues:</strong> {issues}
            </div>
            {"<div style='font-size:0.83rem; color:#CBD5E1; margin-top:0.35rem;'><em>" + explanation + "</em></div>" if explanation else ""}
        </div>
        """,
        unsafe_allow_html=True,
    )
