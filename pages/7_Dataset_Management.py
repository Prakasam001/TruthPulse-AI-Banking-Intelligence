"""Screen 7: Dataset Management."""

from __future__ import annotations

import streamlit as st

from components.sidebar import render_page_header, render_sidebar
from core.validation import (
    load_uploaded_dataframe,
    validate_dataset_dataframe,
    validate_uploaded_file_meta,
)
from services.batch_service import BatchAnalysisService

st.set_page_config(page_title="Dataset Management | TruthPulse", page_icon="📁", layout="wide")
render_sidebar()
render_page_header(
    "Dataset Management",
    "Upload CSV or Excel review datasets, map columns, inspect data quality checks, and run full 5-engine batch analysis.",
)

uploaded = st.file_uploader("Upload Banking Reviews (.csv, .xlsx, .xls)", type=["csv", "xlsx", "xls"])

if uploaded is not None:
    meta_val = validate_uploaded_file_meta(uploaded.name, uploaded.size)
    if not meta_val.is_valid:
        for err in meta_val.errors:
            st.error(err)
    else:
        df, parse_val = load_uploaded_dataframe(uploaded, uploaded.name)
        if not parse_val.is_valid or df is None:
            for err in parse_val.errors:
                st.error(err)
        else:
            st.success(f"Loaded `{uploaded.name}` ({len(df)} rows, {len(df.columns)} columns).")
            st.dataframe(df.head(10), use_container_width=True, hide_index=True)

            cols = list(df.columns)
            st.subheader("Column Mapping & Data Quality Validation")
            m1, m2, m3, m4 = st.columns(4)
            with m1:
                text_col = st.selectbox("Review Text Column", cols, index=cols.index("review_text") if "review_text" in cols else 0)
            with m2:
                rating_col = st.selectbox("Star Rating Column", cols, index=cols.index("rating") if "rating" in cols else min(1, len(cols) - 1))
            with m3:
                date_options = ["(None)"] + cols
                date_choice = st.selectbox("Review Date Column", date_options, index=date_options.index("review_date") if "review_date" in date_options else 0)
                date_col = None if date_choice == "(None)" else date_choice
            with m4:
                id_options = ["(Auto-generate)"] + cols
                id_choice = st.selectbox("Review ID Column", id_options, index=id_options.index("review_id") if "review_id" in id_options else 0)
                id_col = None if id_choice == "(Auto-generate)" else id_choice

            dq = validate_dataset_dataframe(df, text_col=text_col, rating_col=rating_col, date_col=date_col)
            if dq.summary:
                st.json(dq.summary)
            for w in dq.warnings:
                st.warning(w)
            for e in dq.errors:
                st.error(e)

            if dq.is_valid:
                if st.button("Run Batch Analysis & Store in SQLite", type="primary"):
                    batch_svc = BatchAnalysisService()
                    with st.spinner("Running Sentiment, Contradiction, Banking Issue, Anomaly, and Insight Engines..."):
                        res = batch_svc.run_batch(
                            df,
                            text_col=text_col,
                            rating_col=rating_col,
                            date_col=date_col,
                            id_col=id_col,
                            source_type="uploaded_dataset",
                            persist=True,
                        )
                    st.success(
                        f"Processed and saved {res['processed_count']} reviews with "
                        f"{len(res['anomaly_findings'])} anomaly flags."
                    )
