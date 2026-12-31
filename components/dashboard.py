"""Dashboard aggregation helper for Screen 1: Intelligence Dashboard."""

from __future__ import annotations

import json
from typing import Any, Dict

import pandas as pd
import streamlit as st

from components.charts import (
    build_complaint_trend_chart,
    build_rating_vs_sentiment_chart,
    build_sentiment_distribution_chart,
    build_top_issues_chart,
)
from components.review_cards import render_kpi_row, render_review_card
from engines.insight_engine import InsightEngine


def render_intelligence_dashboard(analyzed_df: pd.DataFrame, anomalies_df: pd.DataFrame) -> None:
    """Render all KPIs, charts, insights, and recent activity on Screen 1."""
    if analyzed_df.empty:
        st.info(
            "No analyzed reviews in the database yet. Click **Load & Analyze Sample Dataset** "
            "in the sidebar or upload a dataset in **Dataset Management**."
        )
        return

    insight_engine = InsightEngine()
    anom_list = anomalies_df.to_dict("records") if not anomalies_df.empty else []
    insights_bundle: Dict[str, Any] = insight_engine.generate_insights(analyzed_df, anom_list)

    sent_counts = insights_bundle["sentiment_counts"]
    contra_counts = insights_bundle["contradiction_counts"]

    render_kpi_row([
        {"label": "Total Reviews", "value": len(analyzed_df)},
        {"label": "Positive", "value": sent_counts.get("Positive", 0)},
        {"label": "Negative", "value": sent_counts.get("Negative", 0)},
        {"label": "Neutral", "value": sent_counts.get("Neutral", 0)},
        {"label": "Mixed", "value": sent_counts.get("Mixed", 0)},
        {"label": "Contradictions", "value": contra_counts.get("Potential Contradiction", 0)},
        {"label": "Anomaly Flags", "value": len(anomalies_df)},
    ])

    st.markdown("<br>", unsafe_allow_html=True)

    c1, c2 = st.columns(2)
    with c1:
        st.plotly_chart(build_sentiment_distribution_chart(analyzed_df), use_container_width=True)
    with c2:
        st.plotly_chart(build_rating_vs_sentiment_chart(analyzed_df), use_container_width=True)

    c3, c4 = st.columns(2)
    with c3:
        st.plotly_chart(build_top_issues_chart(insights_bundle["top_issues"]), use_container_width=True)
    with c4:
        st.plotly_chart(build_complaint_trend_chart(analyzed_df), use_container_width=True)

    st.subheader("Evidence-Backed Banking Insights (Engine 5)")
    if insights_bundle["insights"]:
        for ins in insights_bundle["insights"]:
            st.markdown(
                f"""
                <div class="tp-card">
                    <span class="tp-badge tp-badge-blue">{ins.category}</span>
                    <strong style="color:#F8FAFC;">{ins.title}</strong>
                    <p style="color:#CBD5E1; margin:0.35rem 0 0.25rem 0;">{ins.description}</p>
                    <span style="font-size:0.78rem; color:#94A3B8;">
                        Supporting Review IDs: {", ".join(ins.supporting_review_ids[:6])}
                    </span>
                </div>
                """,
                unsafe_allow_html=True,
            )
    else:
        st.caption("Analyze more reviews to surface recurring trends.")

    st.subheader("Recent Analysis Activity")
    for _, row in analyzed_df.head(6).iterrows():
        render_review_card(row.to_dict())
