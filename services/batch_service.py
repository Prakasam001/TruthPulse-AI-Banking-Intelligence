"""Batch dataset analysis service orchestrating Engines 1-5 and SQLite persistence."""

from __future__ import annotations

from datetime import date
from typing import Any, Dict, List, Optional

import pandas as pd

from core.text_normalizer import redact_pii
from core.validation import validate_dataset_dataframe
from database.repository import TruthPulseRepository
from engines.anomaly_engine import AnomalyEngine
from engines.banking_issue_engine import BankingIssueEngine
from engines.contradiction_engine import ContradictionEngine
from engines.insight_engine import InsightEngine
from engines.sentiment_engine import SentimentEngine


class BatchAnalysisService:
    """Runs full 5-engine intelligence pipeline on uploaded or sample datasets."""

    def __init__(
        self,
        sentiment_engine: Optional[SentimentEngine] = None,
        issue_engine: Optional[BankingIssueEngine] = None,
        contradiction_engine: Optional[ContradictionEngine] = None,
        anomaly_engine: Optional[AnomalyEngine] = None,
        insight_engine: Optional[InsightEngine] = None,
        repository: Optional[TruthPulseRepository] = None,
    ) -> None:
        self.sentiment_engine = sentiment_engine or SentimentEngine()
        self.issue_engine = issue_engine or BankingIssueEngine()
        self.contradiction_engine = contradiction_engine or ContradictionEngine()
        self.anomaly_engine = anomaly_engine or AnomalyEngine()
        self.insight_engine = insight_engine or InsightEngine()
        self.repository = repository or TruthPulseRepository()

    def run_batch(
        self,
        df: pd.DataFrame,
        text_col: str = "review_text",
        rating_col: str = "rating",
        date_col: Optional[str] = "review_date",
        id_col: Optional[str] = "review_id",
        source_type: str = "uploaded_dataset",
        persist: bool = True,
    ) -> Dict[str, Any]:
        """Validate, redact PII, run Engines 1-5, and persist to SQLite."""
        val = validate_dataset_dataframe(df, text_col=text_col, rating_col=rating_col, date_col=date_col)
        if not val.is_valid:
            raise ValueError("; ".join(val.errors))

        work = df.copy()
        work[text_col] = work[text_col].astype(str).str.strip()
        work[rating_col] = pd.to_numeric(work[rating_col], errors="coerce")
        work = work[
            (work[text_col].str.len() >= 3)
            & (work[rating_col].between(1, 5))
            & (work[rating_col] % 1 == 0)
        ].reset_index(drop=True)

        records: List[Dict[str, Any]] = []
        for idx, row in work.iterrows():
            raw_text = str(row[text_col])
            redacted_text, _ = redact_pii(raw_text)
            rating = int(row[rating_col])
            rid = str(row[id_col]) if id_col and id_col in work.columns and pd.notna(row[id_col]) else f"BATCH-{idx + 1:04d}"
            rdate = (
                str(row[date_col])[:10]
                if date_col and date_col in work.columns and pd.notna(row[date_col])
                else date.today().isoformat()
            )
            src = str(row["source_type"]) if "source_type" in work.columns and pd.notna(row["source_type"]) else source_type

            sent_pred = self.sentiment_engine.predict_single(redacted_text)
            issue_pred = self.issue_engine.predict_single(redacted_text)
            contra = self.contradiction_engine.assess(
                rating=rating,
                review_text=redacted_text,
                sentiment_pred=sent_pred,
                detected_issues=issue_pred.issues,
            )

            records.append({
                "review_id": rid,
                "review_text": raw_text,
                "redacted_text": redacted_text,
                "rating": rating,
                "review_date": rdate,
                "source_type": src,
                "predicted_sentiment": sent_pred.sentiment,
                "sentiment_confidence": sent_pred.confidence,
                "sentiment_probabilities": sent_pred.probabilities,
                "predicted_emotion": sent_pred.emotion,
                "emotion_confidence": sent_pred.emotion_confidence,
                "consistency_score": contra.consistency_score,
                "consistency_category": contra.consistency_category,
                "positive_aspects": contra.positive_aspects,
                "negative_aspects": contra.negative_aspects,
                "contradiction_explanation": contra.explanation,
                "detected_issues": ";".join(issue_pred.issues) if issue_pred.issues else "None",
                "issue_scores": issue_pred.issue_scores,
                "top_terms": sent_pred.top_contributing_terms,
                "investigation_status": "Open",
            })

        analyzed_df = pd.DataFrame(records)

        # Engine 4: Anomaly detection across the batch
        anomaly_report = self.anomaly_engine.analyze_batch(
            analyzed_df.assign(review_text=analyzed_df["redacted_text"])
        )
        anomaly_dicts = [
            {
                "review_id": f.review_id,
                "anomaly_type": f.anomaly_type,
                "anomaly_score": f.anomaly_score,
                "similarity_score": f.similarity_score,
                "reason": f.reason,
                "review_group": f.review_group,
                "priority": f.priority,
                "investigation_status": "Open",
            }
            for f in anomaly_report.findings
        ]

        # Engine 5: Insights
        insights_bundle = self.insight_engine.generate_insights(analyzed_df, anomaly_dicts)

        if persist:
            self.repository.save_batch_analyses(records)
            self.repository.replace_anomaly_findings(anomaly_dicts)

        return {
            "processed_count": len(records),
            "validation_warnings": val.warnings,
            "analyzed_df": analyzed_df,
            "anomaly_report": anomaly_report,
            "anomaly_findings": anomaly_dicts,
            "insights_bundle": insights_bundle,
        }
