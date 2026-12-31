"""Screen 4: Banking Issue Explorer."""

from __future__ import annotations

from collections import Counter

import pandas as pd
import streamlit as st

from components.charts import build_top_issues_chart
from components.review_cards import render_review_card
from components.sidebar import render_page_header, render_sidebar
from config import BANKING_ISSUE_CATEGORIES
from database.repository import TruthPulseRepository

st.set_page_config(page_title="Banking Issue Explorer | TruthPulse", page_icon="🏦", layout="wide")
render_sidebar()
render_page_header(
    "Banking Issue Explorer",
    "Explore multi-label banking complaint categories, frequencies, and supporting customer reviews.",
)

repo = TruthPulseRepository()
df = repo.get_all_analyzed_reviews()

if df.empty:
    st.info("No analyzed reviews available yet.")
else:
    issue_counts: Counter = Counter()
    for val in df["detected_issues"].fillna(""):
        for part in str(val).split(";"):
            p = part.strip()
            if p and p != "None":
                issue_counts[p] += 1

    total = max(1, len(df))
    top_issues = [
        {"issue": k, "count": v, "share_pct": round(100.0 * v / total, 1)}
        for k, v in issue_counts.most_common()
    ]

    c1, c2 = st.columns([3, 2])
    with c1:
        st.plotly_chart(build_top_issues_chart(top_issues), use_container_width=True)
    with c2:
        st.markdown("#### Category Breakdown")
        if top_issues:
            st.dataframe(pd.DataFrame(top_issues), use_container_width=True, hide_index=True)
        else:
            st.info("No banking issues detected in current records.")

    selected_cat = st.selectbox("Inspect Reviews by Banking Issue Category", ["All"] + BANKING_ISSUE_CATEGORIES)
    if selected_cat != "All":
        sub = df[df["detected_issues"].astype(str).str.contains(selected_cat, na=False)]
    else:
        sub = df[df["detected_issues"].astype(str) != "None"]

    st.caption(f"Found {len(sub)} matching review(s)")
    for _, row in sub.head(30).iterrows():
        render_review_card(row.to_dict())
