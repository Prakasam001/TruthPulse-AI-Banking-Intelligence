"""Shared sidebar, styling, and session bootstrap helpers for TruthPulse."""

from __future__ import annotations

import streamlit as st

from config import APP_SUBTITLE, APP_TITLE, ORGANIZATION
from database.repository import TruthPulseRepository
from services.batch_service import BatchAnalysisService

FINTECH_CSS = """
<style>
    .block-container {
        padding-top: 1.5rem;
        padding-bottom: 2rem;
        max-width: 1360px;
    }
    .tp-header {
        background: #111C33;
        border: 1px solid #1E3A5F;
        border-left: 4px solid #3B82F6;
        border-radius: 8px;
        padding: 1rem 1.25rem;
        margin-bottom: 1.25rem;
    }
    .tp-header h1 {
        font-size: 1.55rem;
        font-weight: 700;
        color: #F8FAFC;
        margin: 0 0 0.2rem 0;
    }
    .tp-header p {
        font-size: 0.9rem;
        color: #94A3B8;
        margin: 0;
    }
    .tp-kpi-card {
        background: #111C33;
        border: 1px solid #1E293B;
        border-radius: 8px;
        padding: 0.9rem 1rem;
        box-shadow: 0 2px 6px rgba(0, 0, 0, 0.22);
    }
    .tp-kpi-label {
        font-size: 0.78rem;
        text-transform: uppercase;
        letter-spacing: 0.04em;
        color: #94A3B8;
        margin-bottom: 0.25rem;
    }
    .tp-kpi-value {
        font-size: 1.55rem;
        font-weight: 700;
        color: #F8FAFC;
    }
    .tp-badge {
        display: inline-block;
        padding: 0.18rem 0.55rem;
        border-radius: 4px;
        font-size: 0.78rem;
        font-weight: 600;
        margin-right: 0.35rem;
        margin-bottom: 0.25rem;
    }
    .tp-badge-pos { background: rgba(16, 185, 129, 0.18); color: #34D399; border: 1px solid rgba(16, 185, 129, 0.35); }
    .tp-badge-neg { background: rgba(239, 68, 68, 0.18); color: #F87171; border: 1px solid rgba(239, 68, 68, 0.35); }
    .tp-badge-neu { background: rgba(148, 163, 184, 0.18); color: #CBD5E1; border: 1px solid rgba(148, 163, 184, 0.35); }
    .tp-badge-mix { background: rgba(245, 158, 11, 0.18); color: #FBBF24; border: 1px solid rgba(245, 158, 11, 0.35); }
    .tp-badge-blue { background: rgba(59, 130, 246, 0.18); color: #60A5FA; border: 1px solid rgba(59, 130, 246, 0.35); }
    .tp-card {
        background: #111C33;
        border: 1px solid #1E293B;
        border-radius: 8px;
        padding: 1rem 1.15rem;
        margin-bottom: 0.85rem;
    }
</style>
"""


def inject_fintech_theme() -> None:
    """Apply consistent dark-navy fintech CSS styling."""
    st.markdown(FINTECH_CSS, unsafe_allow_html=True)


def render_page_header(title: str, subtitle: str) -> None:
    """Render a clean, consistent page header."""
    st.markdown(
        f"""
        <div class="tp-header">
            <h1>{title}</h1>
            <p>{subtitle}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_sidebar() -> None:
    """Render the TruthPulse navigation sidebar and quick database controls."""
    inject_fintech_theme()
    with st.sidebar:
        st.markdown(f"### {APP_TITLE}")
        st.caption(APP_SUBTITLE)
        st.divider()

        repo = TruthPulseRepository()
        df = repo.get_all_analyzed_reviews()
        anomalies = repo.get_all_anomalies()

        st.metric("Stored Reviews", len(df))
        st.metric("Active Anomaly Flags", len(anomalies))
        st.divider()

        if st.button("Load & Analyze Sample Dataset", use_container_width=True):
            from config import DATASETS_DIR
            import pandas as pd

            sample_path = DATASETS_DIR / "sample_reviews.csv"
            if sample_path.exists():
                with st.spinner("Running 5-engine analysis on sample dataset..."):
                    sample_df = pd.read_csv(sample_path)
                    batch_svc = BatchAnalysisService(repository=repo)
                    res = batch_svc.run_batch(sample_df, source_type="sample_synthetic", persist=True)
                st.success(f"Analyzed {res['processed_count']} sample reviews.")
                st.rerun()
            else:
                st.error("sample_reviews.csv not found.")

        if st.button("Clear All Stored Data", use_container_width=True):
            repo.clear_all_data()
            st.info("Cleared all reviews, analyses, and anomaly records.")
            st.rerun()

        st.divider()
        st.caption(f"{ORGANIZATION}\nAnalytical Prototype • Local SQLite")
