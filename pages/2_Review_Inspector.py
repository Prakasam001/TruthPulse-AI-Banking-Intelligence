"""Screen 2: Review Inspector."""

from __future__ import annotations

import streamlit as st

from components.review_cards import consistency_badge_html, render_kpi_row, sentiment_badge_html
from components.sidebar import render_page_header, render_sidebar
from services.analysis_service import AnalysisService

st.set_page_config(page_title="Review Inspector | TruthPulse", page_icon="🔍", layout="wide")
render_sidebar()
render_page_header(
    "Review Inspector",
    "Inspect an individual banking customer review across Sentiment, Emotion, Rating Contradiction, and Multi-Label Issue Engines.",
)

with st.form("review_inspector_form"):
    review_text = st.text_area(
        "Customer Review Text",
        placeholder="Example: Good banking app, but UPI payment failed and customer support did not respond.",
        height=130,
    )
    c1, c2, c3 = st.columns([1, 1, 2])
    with c1:
        rating = st.slider("Star Rating", min_value=1, max_value=5, value=4)
    with c2:
        persist_flag = st.checkbox("Save to SQLite Database", value=True)
    submitted = st.form_submit_button("Analyse Review", type="primary", use_container_width=True)

if submitted:
    service = AnalysisService()
    try:
        res = service.analyze_single_review(review_text=review_text, rating=rating, persist=persist_flag)
    except Exception as exc:
        st.error(f"Analysis failed: {exc}")
    else:
        if res["redaction_counts"]:
            st.warning(f"Sensitive identifiers automatically redacted before analysis: {res['redaction_counts']}")

        render_kpi_row([
            {"label": "Predicted Sentiment", "value": res["predicted_sentiment"]},
            {"label": "Sentiment Confidence", "value": f"{res['sentiment_confidence']:.1%}"},
            {"label": "Predicted Emotion", "value": res["predicted_emotion"]},
            {"label": "Consistency Score", "value": f"{res['consistency_score']:.2f}"},
            {"label": "Consistency Status", "value": res["consistency_category"]},
        ])

        st.markdown("<br>", unsafe_allow_html=True)

        col_left, col_right = st.columns(2)
        with col_left:
            st.markdown("#### Sentiment & Emotion Breakdown")
            st.markdown(
                f"{sentiment_badge_html(res['predicted_sentiment'])} "
                f"{consistency_badge_html(res['consistency_category'])}",
                unsafe_allow_html=True,
            )
            st.write(res["contradiction_explanation"])
            st.caption(res["sarcasm_limitation_note"])

            st.markdown("**Class Probabilities**")
            st.json(res["sentiment_probabilities"])

        with col_right:
            st.markdown("#### Detected Banking Issues (Multi-Label)")
            if res["detected_issues"]:
                for iss in res["detected_issues"]:
                    score = res["issue_scores"].get(iss, 0.0)
                    st.markdown(f"- **{iss}** (confidence: `{score:.1%}`)")
            else:
                st.info("No specific banking complaint categories detected.")

            st.markdown("#### Aspect & Phrase Evidence")
            if res["positive_aspects"]:
                st.success("Positive aspects: " + " | ".join(res["positive_aspects"]))
            if res["negative_aspects"]:
                st.error("Negative aspects: " + " | ".join(res["negative_aspects"]))
            if res["top_terms"]:
                st.caption(
                    "Top TF-IDF features: "
                    + ", ".join(f"`{t}` (+{w:.3f})" for t, w in res["top_terms"])
                )
