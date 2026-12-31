"""TruthPulse – Banking Review Intelligence & Contradiction Detection System."""

from __future__ import annotations

import streamlit as st

from components.dashboard import render_intelligence_dashboard
from components.sidebar import render_page_header, render_sidebar
from config import APP_SUBTITLE, APP_TITLE
from database.repository import TruthPulseRepository

st.set_page_config(
    page_title=f"{APP_TITLE} | {APP_SUBTITLE}",
    page_icon="🏦",
    layout="wide",
    initial_sidebar_state="expanded",
)

render_sidebar()
render_page_header(
    f"{APP_TITLE} – Banking Review Intelligence",
    "AI-powered sentiment analysis, rating contradiction detection, multi-label banking issue classification, and pattern anomaly monitoring.",
)

repo = TruthPulseRepository()
analyzed_df = repo.get_all_analyzed_reviews()
anomalies_df = repo.get_all_anomalies()

render_intelligence_dashboard(analyzed_df, anomalies_df)
