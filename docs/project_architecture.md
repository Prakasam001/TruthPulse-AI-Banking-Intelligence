# TruthPulse Project Architecture

**Organization:** Wyntrix Innovation OPC Private Limited  
**Project:** TruthPulse – Banking Review Intelligence & Contradiction Detection System  

## System Layers

1. **Core Layer (`core/`)**:
   - `text_normalizer.py`: PII redaction (`[REDACTED_EMAIL]`, `[REDACTED_ACCOUNT]`, `[REDACTED_TXN_ID]`, `[REDACTED_CARD]`, `[REDACTED_PHONE]`), URL stripping, and negation-preserving contraction expansion.
   - `preprocessing.py`: Tokenization, stopword filtering that preserves negations and banking-critical words (`not`, `no`, `never`, `failed`, `unable`, `cannot`), and N-gram helpers.
   - `validation.py`: Input validation, rating bounds (`1–5`), file size/extension checks, CSV/Excel parsing, and dataset quality diagnostics.
   - `explainability.py`: Linear TF-IDF feature contribution extraction and aspect-level clause polarity analysis.

2. **ML & Analytical Engines (`engines/`)**:
   - **Engine 1 (`sentiment_engine.py`)**: 4-class Sentiment (`Positive`, `Negative`, `Neutral`, `Mixed`) + 5-class Emotion (`Happiness`, `Satisfaction`, `Frustration`, `Disappointment`, `Anger`) using persisted TF-IDF vectorizers and calibrated classifiers.
   - **Engine 2 (`contradiction_engine.py`)**: Hybrid Rating Contradiction Intelligence comparing star ratings, calibrated sentiment probabilities, aspect-level evidence, and model confidence.
   - **Engine 3 (`banking_issue_engine.py`)**: Multi-label `OneVsRestClassifier` across 15 banking complaint categories.
   - **Engine 4 (`anomaly_engine.py`)**: TF-IDF cosine similarity (exact/near-duplicates, repetitive templates), z-score volume burst detection, repeated contradiction clustering, and Isolation Forest structural outlier detection.
   - **Engine 5 (`insight_engine.py`)**: Evidence-backed statistical aggregation and issue co-occurrence analysis traceable to `review_id`s.

3. **Training & Evaluation (`training/`)**:
   - Reproducible pipelines with fixed `RANDOM_SEED = 42`, deduplication prior to splitting, stratified train/test splits, and `models/metadata.json` persistence.

4. **Database & Services (`database/`, `services/`)**:
   - SQLite storage (`truthpulse.db`) with parameterized queries, upsert semantics, and investigation status tracking.
   - `AnalysisService`, `BatchAnalysisService`, and `ReportService` (CSV, OpenPyXL Excel, ReportLab PDF).

5. **Presentation Layer (`app.py`, `components/`, `pages/`)**:
   - Dark-navy fintech Streamlit multi-page application with 8 interactive screens.
