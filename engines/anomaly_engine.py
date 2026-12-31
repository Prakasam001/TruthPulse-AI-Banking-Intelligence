"""Engine 4: Review Pattern Anomaly Intelligence."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity

from config import (
    ANOMALY_MODEL_PATH,
    ANOMALY_SCALER_PATH,
    ANOMALY_VECTORIZER_PATH,
    BURST_Z_SCORE_THRESHOLD,
    EXACT_DUPLICATE_SIMILARITY_THRESHOLD,
    NEAR_DUPLICATE_SIMILARITY_THRESHOLD,
    TEMPLATE_SIMILARITY_THRESHOLD,
)
from core.preprocessing import preprocess_text
from engines.sentiment_engine import ModelNotLoadedError
from training.train_anomaly import extract_structural_features


@dataclass
class AnomalyFinding:
    """Structured anomaly finding for a review."""

    review_id: str
    anomaly_type: str
    anomaly_score: float
    similarity_score: Optional[float]
    reason: str
    review_group: str
    priority: str  # High | Medium | Low
    limitation_note: str


@dataclass
class BatchAnomalyReport:
    """Batch-level anomaly analysis output."""

    findings: List[AnomalyFinding] = field(default_factory=list)
    exact_duplicate_groups: List[Dict[str, Any]] = field(default_factory=list)
    near_duplicate_groups: List[Dict[str, Any]] = field(default_factory=list)
    burst_dates: List[Dict[str, Any]] = field(default_factory=list)
    method_limitations: List[str] = field(default_factory=list)


class AnomalyEngine:
    """Detects duplicates, near-duplicates, templates, bursts, repeated contradictions, and outliers."""

    def __init__(self) -> None:
        self.iso_forest = None
        self.vectorizer = None
        self.scaler = None
        self._loaded = False

    def load_models(self) -> bool:
        if not (ANOMALY_MODEL_PATH.exists() and ANOMALY_VECTORIZER_PATH.exists() and ANOMALY_SCALER_PATH.exists()):
            self._loaded = False
            return False
        self.iso_forest = joblib.load(ANOMALY_MODEL_PATH)
        self.vectorizer = joblib.load(ANOMALY_VECTORIZER_PATH)
        self.scaler = joblib.load(ANOMALY_SCALER_PATH)
        self._loaded = True
        return True

    def ensure_loaded(self) -> None:
        if not self._loaded and not self.load_models():
            raise ModelNotLoadedError(
                "Anomaly model artifacts not found. Run `python -m training.evaluate_models`."
            )

    def analyze_batch(self, df: pd.DataFrame) -> BatchAnomalyReport:
        """Analyze a DataFrame of reviews for all 7 anomaly patterns.

        Expected columns: review_id, review_text, rating, and optional review_date,
        consistency_category.
        """
        self.ensure_loaded()
        report = BatchAnomalyReport(
            method_limitations=[
                "Exact/near-duplicate detection flags textual similarity; legitimate customers experiencing the same banking outage may write very similar complaints.",
                "Burst detection identifies unusual daily volume spikes via z-score, which often correspond to real service incidents (e.g., UPI downtime) rather than manipulation.",
                "Isolation Forest identifies statistical outliers in length, casing, punctuation, and rating; outliers are not proof of fake reviews.",
            ]
        )
        if df is None or df.empty:
            return report

        work = df.copy().reset_index(drop=True)
        if "review_id" not in work.columns:
            work["review_id"] = [f"REV-{i+1:04d}" for i in range(len(work))]

        processed_texts = work["review_text"].astype(str).apply(preprocess_text).tolist()
        tfidf_mat = self.vectorizer.transform(processed_texts)
        sim_mat = cosine_similarity(tfidf_mat)

        findings: List[AnomalyFinding] = []
        n = len(work)

        # 1 & 2. Exact and Near-Duplicate Groups (Union-Find style clustering)
        exact_visited = set()
        near_visited = set()
        exact_grp_idx = 1
        near_grp_idx = 1

        norm_texts = work["review_text"].astype(str).str.lower().str.strip().str.replace(r"\s+", " ", regex=True).tolist()

        for i in range(n):
            if i not in exact_visited:
                exact_members = [i]
                for j in range(i + 1, n):
                    if norm_texts[i] == norm_texts[j] or sim_mat[i, j] >= EXACT_DUPLICATE_SIMILARITY_THRESHOLD:
                        exact_members.append(j)
                if len(exact_members) > 1:
                    grp_name = f"EXACT-GRP-{exact_grp_idx:03d}"
                    exact_grp_idx += 1
                    for m in exact_members:
                        exact_visited.add(m)
                        findings.append(AnomalyFinding(
                            review_id=str(work.loc[m, "review_id"]),
                            anomaly_type="Exact Duplicate",
                            anomaly_score=1.0,
                            similarity_score=1.0,
                            reason=f"Exact duplicate text shared across {len(exact_members)} reviews.",
                            review_group=grp_name,
                            priority="High",
                            limitation_note="Identical short phrases may occur organically during widespread outages.",
                        ))
                    report.exact_duplicate_groups.append({
                        "group_id": grp_name,
                        "count": len(exact_members),
                        "review_ids": [str(work.loc[m, "review_id"]) for m in exact_members],
                        "sample_text": str(work.loc[exact_members[0], "review_text"])[:140],
                    })

        for i in range(n):
            if i in exact_visited or i in near_visited:
                continue
            near_members = [i]
            max_sim = 0.0
            for j in range(i + 1, n):
                if j in exact_visited:
                    continue
                sim = float(sim_mat[i, j])
                if NEAR_DUPLICATE_SIMILARITY_THRESHOLD <= sim < EXACT_DUPLICATE_SIMILARITY_THRESHOLD:
                    near_members.append(j)
                    max_sim = max(max_sim, sim)
            if len(near_members) > 1:
                grp_name = f"NEAR-GRP-{near_grp_idx:03d}"
                near_grp_idx += 1
                for m in near_members:
                    near_visited.add(m)
                    findings.append(AnomalyFinding(
                        review_id=str(work.loc[m, "review_id"]),
                        anomaly_type="Near-Duplicate Pattern",
                        anomaly_score=round(max_sim, 4),
                        similarity_score=round(max_sim, 4),
                        reason=f"High textual similarity ({max_sim:.2f}) with {len(near_members) - 1} other review(s).",
                        review_group=grp_name,
                        priority="Medium",
                        limitation_note="Similar wording may reflect a common banking incident rather than duplication.",
                    ))
                report.near_duplicate_groups.append({
                    "group_id": grp_name,
                    "count": len(near_members),
                    "max_similarity": round(max_sim, 4),
                    "review_ids": [str(work.loc[m, "review_id"]) for m in near_members],
                    "sample_text": str(work.loc[near_members[0], "review_text"])[:140],
                })

        # 3. Repetitive Text Templates (clusters of >= 3 reviews with sim >= TEMPLATE_SIMILARITY_THRESHOLD)
        for i in range(n):
            if i in exact_visited or i in near_visited:
                continue
            sim_peers = [j for j in range(n) if j != i and TEMPLATE_SIMILARITY_THRESHOLD <= sim_mat[i, j] < NEAR_DUPLICATE_SIMILARITY_THRESHOLD]
            if len(sim_peers) >= 2:
                avg_sim = float(np.mean([sim_mat[i, j] for j in sim_peers]))
                findings.append(AnomalyFinding(
                    review_id=str(work.loc[i, "review_id"]),
                    anomaly_type="Repetitive Template Pattern",
                    anomaly_score=round(avg_sim, 4),
                    similarity_score=round(avg_sim, 4),
                    reason=f"Shares template-like phrasing (avg similarity {avg_sim:.2f}) with {len(sim_peers)} other reviews.",
                    review_group="TEMPLATE-CLUSTER",
                    priority="Medium",
                    limitation_note="Recurring banking complaints often follow similar phrasing.",
                ))

        # 4 & 5. Unusual Review Bursts & Rating Skew on Burst Dates
        if "review_date" in work.columns:
            date_series = work["review_date"].astype(str).str.slice(0, 10)
            date_counts = date_series.value_counts()
            if len(date_counts) >= 3:
                mean_c = float(date_counts.mean())
                std_c = float(date_counts.std(ddof=0))
                if std_c > 0:
                    for dt, cnt in date_counts.items():
                        z = (float(cnt) - mean_c) / std_c
                        if z >= BURST_Z_SCORE_THRESHOLD and cnt >= 5:
                            dt_mask = date_series == dt
                            dt_ratings = pd.to_numeric(work.loc[dt_mask, "rating"], errors="coerce").dropna()
                            low_ratio = float((dt_ratings <= 2).mean()) if len(dt_ratings) > 0 else 0.0
                            report.burst_dates.append({
                                "date": str(dt),
                                "count": int(cnt),
                                "z_score": round(z, 2),
                                "low_rating_share": round(low_ratio, 2),
                            })
                            for idx in work.index[dt_mask]:
                                findings.append(AnomalyFinding(
                                    review_id=str(work.loc[idx, "review_id"]),
                                    anomaly_type="Review Volume Burst",
                                    anomaly_score=round(min(1.0, z / 5.0), 4),
                                    similarity_score=None,
                                    reason=f"Submitted on {dt} during a volume spike ({cnt} reviews, z={z:.2f}, {low_ratio:.0%} low-star).",
                                    review_group=f"BURST-{dt}",
                                    priority="Medium",
                                    limitation_note="Volume bursts frequently align with real banking service outages.",
                                ))

        # 6. Repeated Rating-Text Contradictions
        if "consistency_category" in work.columns:
            contra_df = work[work["consistency_category"] == "Potential Contradiction"]
            if len(contra_df) >= 3:
                for idx in contra_df.index:
                    findings.append(AnomalyFinding(
                        review_id=str(work.loc[idx, "review_id"]),
                        anomaly_type="Repeated Rating-Text Contradiction",
                        anomaly_score=0.75,
                        similarity_score=None,
                        reason="Part of multiple rating-text contradiction cases in the analyzed dataset.",
                        review_group="CONTRADICTION-CLUSTER",
                        priority="Medium",
                        limitation_note="Users occasionally select the wrong star rating by mistake.",
                    ))

        # 7. Isolation Forest Structural Outliers
        X_struct = extract_structural_features(work)
        X_scaled = self.scaler.transform(X_struct)
        iso_preds = self.iso_forest.predict(X_scaled)
        # decision_function: lower = more anomalous
        iso_scores = -self.iso_forest.decision_function(X_scaled)
        for i in range(n):
            if iso_preds[i] == -1:
                norm_score = round(float(max(0.5, min(1.0, 0.5 + iso_scores[i]))), 4)
                findings.append(AnomalyFinding(
                    review_id=str(work.loc[i, "review_id"]),
                    anomaly_type="Unusual Review Characteristics (Isolation Forest)",
                    anomaly_score=norm_score,
                    similarity_score=None,
                    reason="Statistical outlier in review length, punctuation, uppercase ratio, or rating combination.",
                    review_group="ISO-OUTLIER",
                    priority="Low",
                    limitation_note="Statistical outliers reflect unusual formatting or length, not fraudulent intent.",
                ))

        report.findings = findings
        return report
