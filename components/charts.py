"""Plotly chart builders for TruthPulse dark-navy fintech theme."""

from __future__ import annotations

from typing import Any, Dict, List

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

SENTIMENT_COLORS = {
    "Positive": "#10B981",
    "Negative": "#EF4444",
    "Neutral": "#94A3B8",
    "Mixed": "#F59E0B",
}

CONSISTENCY_COLORS = {
    "Consistent": "#10B981",
    "Potential Contradiction": "#EF4444",
    "Needs Human Review": "#F59E0B",
}


def _apply_layout(fig: go.Figure, title: str, height: int = 340) -> go.Figure:
    fig.update_layout(
        title=dict(text=title, font=dict(size=14, color="#F8FAFC")),
        paper_bgcolor="#111C33",
        plot_bgcolor="#111C33",
        font=dict(color="#CBD5E1", size=12),
        height=height,
        margin=dict(l=24, r=24, t=44, b=24),
        legend=dict(bgcolor="rgba(0,0,0,0)"),
    )
    fig.update_xaxes(gridcolor="#1E293B", zerolinecolor="#1E293B")
    fig.update_yaxes(gridcolor="#1E293B", zerolinecolor="#1E293B")
    return fig


def build_sentiment_distribution_chart(df: pd.DataFrame) -> go.Figure:
    counts = df["predicted_sentiment"].value_counts().reset_index()
    counts.columns = ["Sentiment", "Count"]
    fig = px.pie(
        counts,
        names="Sentiment",
        values="Count",
        hole=0.52,
        color="Sentiment",
        color_discrete_map=SENTIMENT_COLORS,
    )
    return _apply_layout(fig, "Sentiment Distribution")


def build_rating_vs_sentiment_chart(df: pd.DataFrame) -> go.Figure:
    grouped = df.groupby(["rating", "predicted_sentiment"]).size().reset_index(name="Count")
    fig = px.bar(
        grouped,
        x="rating",
        y="Count",
        color="predicted_sentiment",
        barmode="stack",
        color_discrete_map=SENTIMENT_COLORS,
        labels={"rating": "Star Rating", "predicted_sentiment": "Sentiment"},
    )
    return _apply_layout(fig, "Star Rating vs. Predicted Sentiment")


def build_top_issues_chart(top_issues: List[Dict[str, Any]]) -> go.Figure:
    if not top_issues:
        fig = go.Figure()
        return _apply_layout(fig, "Top Banking Complaints")
    iss_df = pd.DataFrame(top_issues).sort_values("count", ascending=True)
    fig = px.bar(
        iss_df,
        x="count",
        y="issue",
        orientation="h",
        color_discrete_sequence=["#3B82F6"],
        labels={"count": "Mentions", "issue": "Banking Issue"},
    )
    return _apply_layout(fig, "Top Banking Complaints", height=360)


def build_complaint_trend_chart(df: pd.DataFrame) -> go.Figure:
    work = df.copy()
    work["date"] = pd.to_datetime(work["review_date"], errors="coerce")
    work = work.dropna(subset=["date"])
    if work.empty:
        fig = go.Figure()
        return _apply_layout(fig, "Review & Complaint Trend Over Time")
    trend = work.groupby([work["date"].dt.to_period("M").astype(str), "predicted_sentiment"]).size().reset_index(name="Count")
    trend.columns = ["Month", "Sentiment", "Count"]
    fig = px.line(
        trend,
        x="Month",
        y="Count",
        color="Sentiment",
        markers=True,
        color_discrete_map=SENTIMENT_COLORS,
    )
    return _apply_layout(fig, "Sentiment Trend Over Time", height=360)


def build_confusion_matrix_chart(cm: List[List[int]], labels: List[str], title: str = "Confusion Matrix") -> go.Figure:
    fig = px.imshow(
        cm,
        x=labels,
        y=labels,
        text_auto=True,
        color_continuous_scale="Blues",
        labels=dict(x="Predicted Label", y="True Label", color="Count"),
    )
    return _apply_layout(fig, title, height=380)
