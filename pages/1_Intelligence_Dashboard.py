"""Screen 1: Intelligence Dashboard."""

from __future__ import annotations

import streamlit as st

from components.dashboard import render_intelligence_dashboard
from components.sidebar import render_page_header, render_sidebar
from database.repository import TruthPulseRepository

st.set_page_config(page_title="Intelligence Dashboard | TruthPulse", page_icon="📊", layout="wide")
render_sidebar()
render_page_header(
    "Intelligence Dashboard",
    "Executive overview of analyzed banking reviews, sentiment distribution, contradictions, banking complaints, and anomaly flags.",
)

repo = TruthPulseRepository()
analyzed_df = repo.get_all_analyzed_reviews()
anomalies_df = repo.get_all_anomalies()

render_intelligence_dashboard(analyzed_df, anomalies_df)
