"""Engine 5: Banking Insight Intelligence."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from itertools import combinations
from typing import Any, Dict, List, Optional

import pandas as pd


@dataclass
class InsightItem:
    """Evidence-backed insight traceable to analyzed reviews."""

    title: str
    description: str
    category: str  # Issue Trend | Co-occurrence | Contradiction | Anomaly | Recommendation
    severity: str  # High | Medium | Low
    supporting_count: int
    supporting_review_ids: List[str] = field(default_factory=list)


class InsightEngine:
    """Aggregates outputs from Engines 1-4 into traceable CX intelligence."""

    def generate_insights(
        self,
        analyzed_df: pd.DataFrame,
        anomaly_findings: Optional[List[Dict[str, Any]]] = None,
    ) -> Dict[str, Any]:
        """Produce statistical summaries, co-occurrence patterns, and traceable insights."""
        if analyzed_df is None or analyzed_df.empty:
            return {
                "total_reviews": 0,
                "insights": [],
                "top_issues": [],
                "issue_cooccurrences": [],
                "sentiment_counts": {},
                "contradiction_counts": {},
            }

        df = analyzed_df.copy()
        total = len(df)
        sentiment_counts = df["predicted_sentiment"].value_counts().to_dict() if "predicted_sentiment" in df else {}
        contradiction_counts = (
            df["consistency_category"].value_counts().to_dict() if "consistency_category" in df else {}
        )

        # Count banking issues and track supporting review_ids
        issue_counter: Counter = Counter()
        issue_review_ids: Dict[str, List[str]] = {}
        cooccurrence_counter: Counter = Counter()
        cooccurrence_ids: Dict[tuple, List[str]] = {}

        for _, row in df.iterrows():
            rid = str(row.get("review_id", ""))
            raw_issues = row.get("detected_issues", "")
            if isinstance(raw_issues, list):
                issues = [i for i in raw_issues if i and i != "None"]
            elif isinstance(raw_issues, str) and raw_issues.strip() and raw_issues.strip() != "None":
                issues = [p.strip() for p in raw_issues.split(";") if p.strip() and p.strip() != "None"]
            else:
                issues = []

            for iss in issues:
                issue_counter[iss] += 1
                issue_review_ids.setdefault(iss, []).append(rid)

            if len(issues) >= 2:
                for pair in combinations(sorted(set(issues)), 2):
                    cooccurrence_counter[pair] += 1
                    cooccurrence_ids.setdefault(pair, []).append(rid)

        top_issues = [{"issue": k, "count": v, "share_pct": round(100.0 * v / total, 1)} for k, v in issue_counter.most_common(10)]
        top_cooccurrences = [
            {"pair": f"{a} + {b}", "count": cnt}
            for (a, b), cnt in cooccurrence_counter.most_common(5)
        ]

        insights: List[InsightItem] = []

        # 1. Top recurring banking issues
        for iss, cnt in issue_counter.most_common(3):
            share = 100.0 * cnt / total
            if cnt >= 2:
                insights.append(InsightItem(
                    title=f"Recurring {iss} Complaints",
                    description=(
                        f"{iss} appears in {cnt} of {total} analyzed reviews ({share:.1f}%), "
                        f"representing a recurring customer pain point."
                    ),
                    category="Issue Trend",
                    severity="High" if share >= 15.0 else "Medium",
                    supporting_count=cnt,
                    supporting_review_ids=issue_review_ids.get(iss, [])[:10],
                ))

        # 2. Multi-issue co-occurrence insight
        for (a, b), cnt in cooccurrence_counter.most_common(2):
            if cnt >= 2:
                insights.append(InsightItem(
                    title=f"Co-occurring {a} & {b}",
                    description=(
                        f"{cnt} review(s) mention both {a} and {b} together, suggesting a "
                        f"compound operational friction point."
                    ),
                    category="Co-occurrence",
                    severity="Medium",
                    supporting_count=cnt,
                    supporting_review_ids=cooccurrence_ids.get((a, b), [])[:10],
                ))

        # 3. Rating contradiction insight
        contra_df = df[df.get("consistency_category") == "Potential Contradiction"] if "consistency_category" in df else pd.DataFrame()
        if not contra_df.empty:
            c_cnt = len(contra_df)
            insights.append(InsightItem(
                title="Rating-Text Contradictions Detected",
                description=(
                    f"{c_cnt} review(s) ({100.0 * c_cnt / total:.1f}%) show potential contradictions "
                    f"between their numerical star rating and written feedback."
                ),
                category="Contradiction",
                severity="High" if c_cnt >= 3 else "Medium",
                supporting_count=c_cnt,
                supporting_review_ids=contra_df["review_id"].astype(str).tolist()[:10],
            ))

        # 4. Anomaly insight
        if anomaly_findings:
            dup_ids = [f["review_id"] for f in anomaly_findings if "Duplicate" in f.get("anomaly_type", "")]
            burst_ids = [f["review_id"] for f in anomaly_findings if "Burst" in f.get("anomaly_type", "")]
            if dup_ids:
                insights.append(InsightItem(
                    title="Repeated / Near-Duplicate Review Patterns",
                    description=(
                        f"{len(set(dup_ids))} review(s) exhibit exact or near-duplicate phrasing. "
                        f"CX teams should check whether these reflect a single service incident or copy-paste submissions."
                    ),
                    category="Anomaly",
                    severity="Medium",
                    supporting_count=len(set(dup_ids)),
                    supporting_review_ids=list(dict.fromkeys(dup_ids))[:10],
                ))
            if burst_ids:
                insights.append(InsightItem(
                    title="Review Volume Spike Detected",
                    description=(
                        f"{len(set(burst_ids))} review(s) were submitted during a statistically elevated daily volume burst."
                    ),
                    category="Anomaly",
                    severity="Medium",
                    supporting_count=len(set(burst_ids)),
                    supporting_review_ids=list(dict.fromkeys(burst_ids))[:10],
                ))

        # 5. Evidence-backed CX investigation recommendation
        if top_issues:
            lead_issue = top_issues[0]["issue"]
            insights.append(InsightItem(
                title=f"Suggested Investigation: {lead_issue} Workflow",
                description=(
                    f"Prioritize root-cause review of {lead_issue} ({top_issues[0]['count']} mentions) "
                    f"and associated customer support turnaround times."
                ),
                category="Recommendation",
                severity="Medium",
                supporting_count=top_issues[0]["count"],
                supporting_review_ids=issue_review_ids.get(lead_issue, [])[:10],
            ))

        return {
            "total_reviews": total,
            "insights": insights,
            "top_issues": top_issues,
            "issue_cooccurrences": top_cooccurrences,
            "sentiment_counts": sentiment_counts,
            "contradiction_counts": contradiction_counts,
        }
