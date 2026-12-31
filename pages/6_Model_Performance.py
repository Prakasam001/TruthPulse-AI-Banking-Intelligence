"""Screen 6: Model Performance."""

from __future__ import annotations

import json

import pandas as pd
import streamlit as st

from components.charts import build_confusion_matrix_chart
from components.review_cards import render_kpi_row
from components.sidebar import render_page_header, render_sidebar
from config import MODEL_METADATA_PATH
from training.evaluate_models import run_full_training_pipeline

st.set_page_config(page_title="Model Performance | TruthPulse", page_icon="📈", layout="wide")
render_sidebar()
render_page_header(
    "Model Performance & Evaluation",
    "Reproducible evaluation metrics, model comparison, confusion matrices, and per-class classification reports.",
)

if st.button("Retrain & Re-evaluate All Models", type="primary"):
    with st.spinner("Running full reproducible training & evaluation pipeline..."):
        run_full_training_pipeline()
    st.success("All models retrained and evaluated successfully.")
    st.rerun()

if not MODEL_METADATA_PATH.exists():
    st.error("Model metadata not found. Click 'Retrain & Re-evaluate All Models' above.")
else:
    meta = json.loads(MODEL_METADATA_PATH.read_text(encoding="utf-8"))
    st.caption(f"Last trained (UTC): `{meta['generated_at_utc']}` | Seed: `{meta['random_seed']}` | Dataset: `{meta['dataset_path']}`")
    st.info(meta["dataset_note"])

    sent = meta["sentiment"]
    sel = sent["selected_metrics"]
    emo = meta["emotion"]
    iss = meta["banking_issues"]
    anom = meta["anomaly"]

    render_kpi_row([
        {"label": "Sentiment Accuracy", "value": f"{sel['accuracy']:.2%}"},
        {"label": "Sentiment Macro F1", "value": f"{sel['f1_macro']:.4f}"},
        {"label": "Emotion Macro F1", "value": f"{emo['f1_macro']:.4f}"},
        {"label": "Issues Micro F1", "value": f"{iss['f1_micro']:.4f}"},
        {"label": "Anomaly Benchmark F1", "value": f"{anom['benchmark_f1']:.4f}"},
    ])

    st.markdown("<br>", unsafe_allow_html=True)
    st.subheader(f"1. Sentiment Model Comparison (Selected: {sent['selected_model']})")
    comp_rows = []
    for name, m in sent["model_comparison"].items():
        comp_rows.append({
            "Model": name,
            "Accuracy": m["accuracy"],
            "Macro Precision": m["precision_macro"],
            "Macro Recall": m["recall_macro"],
            "Macro F1": m["f1_macro"],
            "Weighted F1": m["f1_weighted"],
        })
    st.dataframe(pd.DataFrame(comp_rows), use_container_width=True, hide_index=True)

    c1, c2 = st.columns(2)
    with c1:
        st.plotly_chart(
            build_confusion_matrix_chart(sel["confusion_matrix"], sel["labels"], "Sentiment Confusion Matrix"),
            use_container_width=True,
        )
    with c2:
        st.plotly_chart(
            build_confusion_matrix_chart(emo["confusion_matrix"], emo["labels"], "Emotion Confusion Matrix"),
            use_container_width=True,
        )

    st.subheader("2. Per-Class Banking Issue Classifier Report (15 Categories)")
    per_class = []
    for label, stats in iss["per_class_report"].items():
        if label in ("micro avg", "macro avg", "weighted avg", "samples avg"):
            continue
        per_class.append({
            "Banking Issue": label,
            "Precision": round(stats["precision"], 4),
            "Recall": round(stats["recall"], 4),
            "F1-Score": round(stats["f1-score"], 4),
            "Support": int(stats["support"]),
        })
    st.dataframe(pd.DataFrame(per_class), use_container_width=True, hide_index=True)
    st.caption(f"Multi-Label Hamming Loss: `{iss['hamming_loss']}` | Macro F1: `{iss['f1_macro']}` | Micro F1: `{iss['f1_micro']}`")

    st.subheader("3. Anomaly Detector Evaluation Notes")
    st.write(anom["limitations"])
