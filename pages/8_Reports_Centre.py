"""Screen 8: Reports Centre."""

from __future__ import annotations

import json

import pandas as pd
import streamlit as st

from components.sidebar import render_page_header, render_sidebar
from config import MODEL_METADATA_PATH
from database.repository import TruthPulseRepository
from engines.insight_engine import InsightEngine
from services.report_service import ReportService

st.set_page_config(page_title="Reports Centre | TruthPulse", page_icon="📄", layout="wide")
render_sidebar()
render_page_header(
    "Reports Centre",
    "Generate and download CSV, multi-sheet Excel, and PDF executive summary reports from analyzed reviews.",
)

repo = TruthPulseRepository()
analyzed_df = repo.get_all_analyzed_reviews()
anomalies_df = repo.get_all_anomalies()

if analyzed_df.empty:
    st.info("No analyzed reviews in the database yet. Load the sample dataset or upload data first.")
else:
    insight_engine = InsightEngine()
    insights_bundle = insight_engine.generate_insights(
        analyzed_df, anomalies_df.to_dict("records") if not anomalies_df.empty else []
    )
    report_svc = ReportService()

    c1, c2 = st.columns(2)
    with c1:
        st.subheader("Executive & Full Reports")
        if st.button("Generate Multi-Sheet Excel Report", type="primary", use_container_width=True):
            xlsx_path = report_svc.export_excel_report(analyzed_df, anomalies_df, insights_bundle)
            st.success(f"Saved: `{xlsx_path}`")
            st.download_button(
                "Download Excel Report (.xlsx)",
                data=xlsx_path.read_bytes(),
                file_name=xlsx_path.name,
                mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                use_container_width=True,
            )

        if st.button("Generate PDF Summary Report", type="primary", use_container_width=True):
            pdf_path = report_svc.export_pdf_summary_report(analyzed_df, anomalies_df, insights_bundle)
            st.success(f"Saved: `{pdf_path}`")
            st.download_button(
                "Download PDF Summary (.pdf)",
                data=pdf_path.read_bytes(),
                file_name=pdf_path.name,
                mime="application/pdf",
                use_container_width=True,
            )

    with c2:
        st.subheader("Targeted CSV Exports")
        full_csv = report_svc.export_csv(analyzed_df, "truthpulse_full_analysis.csv")
        st.download_button(
            "Download Full Review Analysis (.csv)",
            data=full_csv.read_bytes(),
            file_name=full_csv.name,
            mime="text/csv",
            use_container_width=True,
        )

        contra_df = analyzed_df[analyzed_df["consistency_category"] != "Consistent"]
        contra_csv = report_svc.export_csv(contra_df, "truthpulse_contradictions.csv")
        st.download_button(
            "Download Contradictions Report (.csv)",
            data=contra_csv.read_bytes(),
            file_name=contra_csv.name,
            mime="text/csv",
            use_container_width=True,
        )

        anom_csv = report_svc.export_csv(anomalies_df, "truthpulse_anomalies.csv")
        st.download_button(
            "Download Anomaly Report (.csv)",
            data=anom_csv.read_bytes(),
            file_name=anom_csv.name,
            mime="text/csv",
            use_container_width=True,
        )

        issues_csv = report_svc.export_csv(pd.DataFrame(insights_bundle["top_issues"]), "truthpulse_banking_issues.csv")
        st.download_button(
            "Download Banking Issues Summary (.csv)",
            data=issues_csv.read_bytes(),
            file_name=issues_csv.name,
            mime="text/csv",
            use_container_width=True,
        )

        if MODEL_METADATA_PATH.exists():
            meta = json.loads(MODEL_METADATA_PATH.read_text(encoding="utf-8"))
            eval_df = pd.DataFrame([
                {"Component": "Sentiment", "Model": meta["sentiment"]["selected_model"], "Macro_F1": meta["sentiment"]["selected_metrics"]["f1_macro"], "Accuracy": meta["sentiment"]["selected_metrics"]["accuracy"]},
                {"Component": "Emotion", "Model": meta["emotion"]["model_name"], "Macro_F1": meta["emotion"]["f1_macro"], "Accuracy": meta["emotion"]["accuracy"]},
                {"Component": "Banking Issues", "Model": meta["banking_issues"]["model_name"], "Macro_F1": meta["banking_issues"]["f1_macro"], "Micro_F1": meta["banking_issues"]["f1_micro"]},
                {"Component": "Anomaly Detector", "Model": meta["anomaly"]["model_name"], "Benchmark_F1": meta["anomaly"]["benchmark_f1"]},
            ])
            eval_csv = report_svc.export_csv(eval_df, "truthpulse_model_evaluation.csv")
            st.download_button(
                "Download Model Evaluation Report (.csv)",
                data=eval_csv.read_bytes(),
                file_name=eval_csv.name,
                mime="text/csv",
                use_container_width=True,
            )
