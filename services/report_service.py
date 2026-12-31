"""Report generation service for CSV, Excel (OpenPyXL), and PDF (ReportLab) exports."""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd
from openpyxl import Workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

from config import EXPORTS_DIR, MODEL_METADATA_PATH, ORGANIZATION, REPORTS_DIR


class ReportService:
    """Generates CSV, styled Excel, and PDF reports from actual analyzed records."""

    def export_csv(self, df: pd.DataFrame, filename: str, output_dir: Optional[Path] = None) -> Path:
        target_dir = output_dir or EXPORTS_DIR
        target_dir.mkdir(parents=True, exist_ok=True)
        path = target_dir / filename
        df.to_csv(path, index=False, encoding="utf-8")
        return path

    def export_excel_report(
        self,
        analyzed_df: pd.DataFrame,
        anomalies_df: pd.DataFrame,
        insights_bundle: Dict[str, Any],
        filename: str = "truthpulse_intelligence_report.xlsx",
        output_dir: Optional[Path] = None,
    ) -> Path:
        """Create a multi-sheet styled Excel intelligence report."""
        target_dir = output_dir or REPORTS_DIR
        target_dir.mkdir(parents=True, exist_ok=True)
        path = target_dir / filename

        wb = Workbook()
        header_fill = PatternFill(start_color="0F2942", end_color="0F2942", fill_type="solid")
        header_font = Font(color="FFFFFF", bold=True, size=11)

        def _style_sheet(ws, df_sheet: pd.DataFrame) -> None:
            if df_sheet.empty:
                ws.append(["No records available for this section."])
                return
            headers = list(df_sheet.columns)
            ws.append(headers)
            for col_idx in range(1, len(headers) + 1):
                cell = ws.cell(row=1, column=col_idx)
                cell.fill = header_fill
                cell.font = header_font
                cell.alignment = Alignment(horizontal="center", vertical="center")

            for _, row in df_sheet.iterrows():
                ws.append([str(v) if v is not None else "" for v in row.tolist()])

            for col_idx, col_name in enumerate(headers, start=1):
                max_len = max(
                    [len(str(col_name))] + [min(60, len(str(ws.cell(row=r, column=col_idx).value or ""))) for r in range(2, min(len(df_sheet) + 2, 100))]
                )
                ws.column_dimensions[get_column_letter(col_idx)].width = min(max(max_len + 4, 14), 52)

        # Sheet 1: Executive Summary
        ws_sum = wb.active
        ws_sum.title = "Executive Summary"
        ws_sum.append(["TruthPulse – Banking Review Intelligence Report"])
        ws_sum["A1"].font = Font(bold=True, size=14, color="0F2942")
        ws_sum.append(["Organization", ORGANIZATION])
        ws_sum.append(["Generated At", datetime.now().strftime("%Y-%m-%d %H:%M:%S")])
        ws_sum.append(["Total Reviews Analyzed", int(len(analyzed_df))])
        ws_sum.append(["Total Anomaly Flags", int(len(anomalies_df))])
        ws_sum.append([])
        ws_sum.append(["Key Evidence-Backed Insights"])
        ws_sum["A7"].font = Font(bold=True, size=12, color="0F2942")
        for ins in insights_bundle.get("insights", []):
            ws_sum.append([ins.category, ins.title, ins.description, f"Supporting reviews: {ins.supporting_count}"])
        ws_sum.column_dimensions["A"].width = 24
        ws_sum.column_dimensions["B"].width = 34
        ws_sum.column_dimensions["C"].width = 65
        ws_sum.column_dimensions["D"].width = 24

        # Sheet 2: Full Review Analysis
        ws_all = wb.create_sheet("Full Review Analysis")
        export_cols = [
            c for c in [
                "review_id", "rating", "review_date", "predicted_sentiment", "sentiment_confidence",
                "predicted_emotion", "consistency_score", "consistency_category",
                "detected_issues", "investigation_status", "review_text",
            ] if c in analyzed_df.columns
        ]
        _style_sheet(ws_all, analyzed_df[export_cols] if export_cols else analyzed_df)

        # Sheet 3: Contradictions
        ws_con = wb.create_sheet("Contradictions")
        if "consistency_category" in analyzed_df.columns:
            con_df = analyzed_df[analyzed_df["consistency_category"] != "Consistent"]
        else:
            con_df = pd.DataFrame()
        _style_sheet(ws_con, con_df[export_cols] if not con_df.empty and export_cols else con_df)

        # Sheet 4: Banking Issues Summary
        ws_iss = wb.create_sheet("Banking Issues")
        top_issues_df = pd.DataFrame(insights_bundle.get("top_issues", []))
        _style_sheet(ws_iss, top_issues_df)

        # Sheet 5: Anomaly Findings
        ws_anom = wb.create_sheet("Anomalies")
        anom_cols = [
            c for c in [
                "review_id", "anomaly_type", "anomaly_score", "similarity_score",
                "review_group", "priority", "reason", "investigation_status",
            ] if c in anomalies_df.columns
        ]
        _style_sheet(ws_anom, anomalies_df[anom_cols] if anom_cols and not anomalies_df.empty else anomalies_df)

        # Sheet 6: Model Evaluation
        ws_eval = wb.create_sheet("Model Evaluation")
        if MODEL_METADATA_PATH.exists():
            meta = json.loads(MODEL_METADATA_PATH.read_text(encoding="utf-8"))
            rows = [
                {"Model": "Sentiment (Selected)", "Detail": meta["sentiment"]["selected_model"], "Metric": f"Macro F1: {meta['sentiment']['selected_metrics']['f1_macro']} | Acc: {meta['sentiment']['selected_metrics']['accuracy']}"},
                {"Model": "Emotion Classifier", "Detail": meta["emotion"]["model_name"], "Metric": f"Macro F1: {meta['emotion']['f1_macro']} | Acc: {meta['emotion']['accuracy']}"},
                {"Model": "Banking Issues (15-class)", "Detail": meta["banking_issues"]["model_name"], "Metric": f"Micro F1: {meta['banking_issues']['f1_micro']} | Macro F1: {meta['banking_issues']['f1_macro']}"},
                {"Model": "Anomaly Isolation Forest", "Detail": meta["anomaly"]["model_name"], "Metric": f"Benchmark F1: {meta['anomaly']['benchmark_f1']}"},
            ]
            _style_sheet(ws_eval, pd.DataFrame(rows))
        else:
            _style_sheet(ws_eval, pd.DataFrame())

        wb.save(path)
        return path

    def export_pdf_summary_report(
        self,
        analyzed_df: pd.DataFrame,
        anomalies_df: pd.DataFrame,
        insights_bundle: Dict[str, Any],
        filename: str = "truthpulse_summary_report.pdf",
        output_dir: Optional[Path] = None,
    ) -> Path:
        """Create a professional PDF executive summary report using ReportLab."""
        target_dir = output_dir or REPORTS_DIR
        target_dir.mkdir(parents=True, exist_ok=True)
        path = target_dir / filename

        doc = SimpleDocTemplate(str(path), pagesize=A4, rightMargin=36, leftMargin=36, topMargin=36, bottomMargin=36)
        styles = getSampleStyleSheet()
        title_style = ParagraphStyle("TPTitle", parent=styles["Title"], textColor=colors.HexColor("#0F2942"), fontSize=18)
        h2_style = ParagraphStyle("TPH2", parent=styles["Heading2"], textColor=colors.HexColor("#1E4E79"), fontSize=13, spaceBefore=10)
        body_style = styles["BodyText"]

        elements: List[Any] = [
            Paragraph("TruthPulse – Banking Review Intelligence Report", title_style),
            Paragraph(f"<b>Organization:</b> {ORGANIZATION}", body_style),
            Paragraph(f"<b>Generated:</b> {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}", body_style),
            Spacer(1, 12),
        ]

        total = len(analyzed_df)
        sent_counts = insights_bundle.get("sentiment_counts", {})
        contra_counts = insights_bundle.get("contradiction_counts", {})

        kpi_data = [
            ["Metric", "Value"],
            ["Total Reviews Analyzed", str(total)],
            ["Positive / Negative / Neutral / Mixed", f"{sent_counts.get('Positive', 0)} / {sent_counts.get('Negative', 0)} / {sent_counts.get('Neutral', 0)} / {sent_counts.get('Mixed', 0)}"],
            ["Potential Contradictions", str(contra_counts.get("Potential Contradiction", 0))],
            ["Needs Human Review", str(contra_counts.get("Needs Human Review", 0))],
            ["Total Anomaly Flags", str(len(anomalies_df))],
        ]
        kpi_table = Table(kpi_data, colWidths=[220, 280])
        kpi_table.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#0F2942")),
            ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
            ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
            ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#CBD5E1")),
            ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F8FAFC")]),
            ("PADDING", (0, 0), (-1, -1), 6),
        ]))
        elements.extend([Paragraph("1. Executive Overview", h2_style), kpi_table, Spacer(1, 10)])

        # Top Banking Issues
        elements.append(Paragraph("2. Top Banking Complaint Categories", h2_style))
        top_issues = insights_bundle.get("top_issues", [])[:8]
        if top_issues:
            iss_data = [["Banking Issue Category", "Count", "Share (%)"]] + [
                [item["issue"], str(item["count"]), f"{item['share_pct']}%"] for item in top_issues
            ]
            iss_table = Table(iss_data, colWidths=[260, 100, 140])
            iss_table.setStyle(TableStyle([
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1E4E79")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#CBD5E1")),
                ("PADDING", (0, 0), (-1, -1), 5),
            ]))
            elements.append(iss_table)
        else:
            elements.append(Paragraph("No banking issue complaints recorded.", body_style))

        # Key Insights
        elements.append(Paragraph("3. Evidence-Backed Insights", h2_style))
        for ins in insights_bundle.get("insights", []):
            elements.append(Paragraph(f"• <b>[{ins.category}] {ins.title}:</b> {ins.description}", body_style))
            elements.append(Spacer(1, 4))

        elements.append(Spacer(1, 10))
        elements.append(Paragraph(
            "<i>Disclaimer: TruthPulse is an analytical prototype. Contradiction and anomaly flags highlight patterns for human review and do not constitute proof of fraud or manipulation.</i>",
            body_style,
        ))

        doc.build(elements)
        return path
