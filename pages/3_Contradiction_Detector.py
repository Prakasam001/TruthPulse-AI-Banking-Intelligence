"""Screen 3: Contradiction Detector."""

from __future__ import annotations

import streamlit as st

from components.review_cards import render_kpi_row, render_review_card
from components.sidebar import render_page_header, render_sidebar
from database.repository import TruthPulseRepository

st.set_page_config(page_title="Contradiction Detector | TruthPulse", page_icon="⚖️", layout="wide")
render_sidebar()
render_page_header(
    "Contradiction Detector",
    "Identify mismatches between numerical star ratings and written review sentiment, aspect evidence, and confidence.",
)

repo = TruthPulseRepository()
df = repo.get_all_analyzed_reviews()

if df.empty:
    st.info("No analyzed reviews available. Load the sample dataset from the sidebar or upload data.")
else:
    counts = df["consistency_category"].value_counts().to_dict()
    render_kpi_row([
        {"label": "Consistent", "value": counts.get("Consistent", 0)},
        {"label": "Potential Contradiction", "value": counts.get("Potential Contradiction", 0)},
        {"label": "Needs Human Review", "value": counts.get("Needs Human Review", 0)},
        {"label": "Avg Consistency Score", "value": f"{df['consistency_score'].mean():.2f}"},
    ])

    st.markdown("<br>", unsafe_allow_html=True)
    f1, f2, f3 = st.columns(3)
    with f1:
        cat_filter = st.selectbox(
            "Filter by Consistency Category",
            ["All", "Potential Contradiction", "Needs Human Review", "Consistent"],
        )
    with f2:
        sent_filter = st.selectbox("Filter by Sentiment", ["All", "Positive", "Negative", "Neutral", "Mixed"])
    with f3:
        search_q = st.text_input("Search Review Text or ID", "")

    filtered = repo.get_all_analyzed_reviews(
        sentiment_filter=sent_filter,
        consistency_filter=cat_filter,
        search_query=search_q,
    )

    st.caption(f"Showing {len(filtered)} review(s)")
    for _, row in filtered.head(50).iterrows():
        render_review_card(row.to_dict())
