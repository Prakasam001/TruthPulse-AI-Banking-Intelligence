"""Screen 5: Anomaly Monitor."""

from __future__ import annotations

import streamlit as st

from components.review_cards import render_kpi_row
from components.sidebar import render_page_header, render_sidebar
from database.repository import TruthPulseRepository

st.set_page_config(page_title="Anomaly Monitor | TruthPulse", page_icon="🛡️", layout="wide")
render_sidebar()
render_page_header(
    "Anomaly Monitor",
    "Inspect exact duplicates, near-duplicates, repetitive templates, volume bursts, and Isolation Forest statistical outliers.",
)

repo = TruthPulseRepository()
anom_df = repo.get_all_anomalies()

st.info(
    "Methodology Note: Anomaly flags highlight statistical patterns (similarity, volume spikes, "
    "or structural outliers) for customer-experience review. They do not label customers as fraudsters "
    "or prove manipulation."
)

if anom_df.empty:
    st.warning("No anomaly findings currently stored. Run batch analysis on a dataset to scan for review patterns.")
else:
    type_counts = anom_df["anomaly_type"].value_counts().to_dict()
    render_kpi_row([
        {"label": "Total Flags", "value": len(anom_df)},
        {"label": "Exact Duplicates", "value": type_counts.get("Exact Duplicate", 0)},
        {"label": "Near-Duplicates", "value": type_counts.get("Near-Duplicate Pattern", 0)},
        {"label": "Burst / Outliers", "value": type_counts.get("Review Volume Burst", 0) + type_counts.get("Unusual Review Characteristics (Isolation Forest)", 0)},
    ])

    st.markdown("<br>", unsafe_allow_html=True)
    selected_type = st.selectbox("Filter by Anomaly Type", ["All"] + sorted(anom_df["anomaly_type"].unique().tolist()))
    view_df = anom_df if selected_type == "All" else anom_df[anom_df["anomaly_type"] == selected_type]

    st.dataframe(
        view_df[[
            "review_id", "anomaly_type", "anomaly_score", "similarity_score",
            "review_group", "priority", "investigation_status", "reason", "review_text",
        ]],
        use_container_width=True,
        hide_index=True,
    )

    st.subheader("Update Investigation Status")
    c1, c2, c3 = st.columns([2, 2, 1])
    with c1:
        target_rid = st.selectbox("Select Review ID", sorted(view_df["review_id"].unique().tolist()))
    with c2:
        new_status = st.selectbox("New Status", ["Open", "Under Review", "Resolved", "Dismissed"])
    with c3:
        st.markdown("<br>", unsafe_allow_html=True)
        if st.button("Update Status", use_container_width=True):
            repo.update_investigation_status(target_rid, new_status)
            st.success(f"Updated {target_rid} to '{new_status}'.")
            st.rerun()
