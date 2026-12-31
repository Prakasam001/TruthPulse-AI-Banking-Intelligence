# TruthPulse – Banking Review Intelligence & Contradiction Detection System

**Organization:** Wyntrix Innovation OPC Private Limited  
**Category:** Artificial Intelligence, Machine Learning, NLP, Anomaly Detection  

---

## Project Overview

**TruthPulse** is an AI-powered banking customer review intelligence and contradiction detection system built for customer-experience (CX) and product analytics teams. Rather than performing basic positive/negative sentiment tagging, TruthPulse combines five specialized analytical engines to:

1. Classify customer review sentiment (`Positive`, `Negative`, `Neutral`, `Mixed`) and emotion (`Happiness`, `Satisfaction`, `Frustration`, `Disappointment`, `Anger`) independently of star ratings.
2. Detect **rating-vs-text contradictions** (e.g., 5-star reviews describing failed transactions or 1-star reviews with glowing praise) using calibrated probabilities, aspect-level clause polarity, and model confidence.
3. Perform **multi-label banking issue classification** across 15 domain-specific complaint categories.
4. Detect **review pattern anomalies** including exact duplicates, near-duplicates, repetitive templates, daily volume bursts, and statistical outliers.
5. Aggregate findings into **evidence-backed CX insights** traceable to specific `review_id`s.

> **Disclaimer:** TruthPulse is an analytical prototype. Contradiction and anomaly flags highlight patterns for human review and do not label customers as fraudsters or prove manipulation.

---

## Key Features

- **Engine 1 – Sentiment & Emotion Intelligence**: Negation-preserving TF-IDF preprocessing (`not`, `never`, `no`, `failed`, `unable`), model comparison between Logistic Regression and `CalibratedClassifierCV(LinearSVC)`, and a dedicated 5-class Emotion classifier with TF-IDF feature explainability.
- **Engine 2 – Rating Contradiction Intelligence**: Hybrid scoring comparing star rating polarity (`1–5`), calibrated text sentiment probabilities, aspect-level positive/negative clauses, and confidence gating (`Consistent`, `Potential Contradiction`, `Needs Human Review`).
- **Engine 3 – Banking Issue Intelligence**: Multi-label `OneVsRestClassifier` across 15 banking categories (`UPI Payments`, `Failed Transactions`, `Duplicate Transactions`, `Refund Delays`, `ATM Withdrawals`, `Debit Cards`, `Credit Cards`, `Loan Processing`, `Hidden Charges`, `Account Access`, `KYC Verification`, `Mobile Banking`, `Internet Banking`, `Customer Support`, `Other Banking Issues`).
- **Engine 4 – Review Pattern Anomaly Intelligence**: TF-IDF cosine similarity (exact/near-duplicates, repetitive templates), z-score daily volume bursts, repeated contradiction clusters, and Isolation Forest structural outlier detection.
- **Engine 5 – Banking Insight Intelligence**: Co-occurrence analysis, recurring complaint trends, and traceable investigation recommendations.
- **PII Redaction & SQLite Persistence**: Automatically redacts emails, phone numbers, card/account numbers, and transaction IDs before storing records in SQLite (`truthpulse.db`).
- **8-Screen Dark-Navy Fintech UI**: Interactive Streamlit dashboard, single-review inspector, contradiction detector, issue explorer, anomaly monitor, model performance viewer, CSV/Excel dataset uploader, and PDF/Excel/CSV Reports Centre.

---

## Architecture

```
+-------------------------------------------------------------------+
|               Streamlit Multi-Page Fintech UI (8 Screens)         |
|  app.py | pages/1..8 | components/ (sidebar, charts, cards)       |
+-------------------------------------------------------------------+
                                  |
                                  v
+-------------------------------------------------------------------+
|                      Application Services                         |
|  AnalysisService | BatchAnalysisService | ReportService           |
+-------------------------------------------------------------------+
          |                                           |
          v                                           v
+-------------------------------------+   +-------------------------+
|         5 AI/ML Engines             |   |   SQLite Repository     |
|  1. Sentiment & Emotion (TF-IDF+ML) |   |   truthpulse.db         |
|  2. Contradiction Intelligence      |   |   Parameterized CRUD    |
|  3. Banking Issues (15-class OVR)   |   +-------------------------+
|  4. Anomaly (Cosine + IsoForest)    |
|  5. Banking Insights (Aggregation)  |
+-------------------------------------+
          ^
          |
+-------------------------------------+
|   Core NLP & Validation Layer       |
|   PII Redaction | Negation-Safe     |
|   Preprocessing | Explainability    |
+-------------------------------------+
```

---

## Project Folder Structure

```text
TruthPulse/
├── app.py                              # Main Streamlit entry point
├── config.py                           # Central paths, thresholds, and constants
├── requirements.txt                    # Python dependencies
├── README.md                           # Project documentation
├── .gitignore                          # Git exclusion rules
├── .streamlit/config.toml              # Dark-navy fintech theme configuration
├── core/
│   ├── text_normalizer.py              # PII redaction & contraction expansion
│   ├── preprocessing.py                # Tokenization & negation-preserving stopwords
│   ├── validation.py                   # Input, rating, CSV & Excel validation
│   └── explainability.py               # TF-IDF feature weights & aspect clauses
├── engines/
│   ├── sentiment_engine.py             # Engine 1: Sentiment & Emotion inference
│   ├── contradiction_engine.py         # Engine 2: Rating-text contradiction scoring
│   ├── banking_issue_engine.py         # Engine 3: 15-category multi-label classifier
│   ├── anomaly_engine.py               # Engine 4: Duplicates, bursts & Isolation Forest
│   └── insight_engine.py               # Engine 5: Evidence-backed CX insights
├── training/
│   ├── generate_datasets.py            # Deterministic synthetic & sample dataset generator
│   ├── dataset_validator.py            # Deduplication & label validation
│   ├── train_sentiment.py              # Sentiment model training & comparison
│   ├── train_emotion.py                # Emotion model training
│   ├── train_issue_classifier.py       # Multi-label banking issue training
│   ├── train_anomaly.py                # Isolation Forest training & benchmark
│   └── evaluate_models.py              # Unified training & metadata.json generator
├── database/
│   ├── schema.py                       # SQLite DDL schema
│   ├── db_manager.py                   # Connection & transaction manager
│   └── repository.py                   # Parameterized SQL queries & CRUD
├── services/
│   ├── analysis_service.py             # Single-review orchestration
│   ├── batch_service.py                # 5-engine batch dataset pipeline
│   └── report_service.py               # CSV, OpenPyXL Excel & ReportLab PDF exports
├── components/                         # Reusable UI theme, KPIs, cards & Plotly charts
├── pages/                              # 8 Streamlit application screens
├── datasets/
│   ├── README.md
│   ├── sample_reviews.csv              # 120-review demonstration dataset
│   ├── synthetic_reviews.csv           # 1,537-review training/evaluation dataset
│   └── processed/                      # Train/test splits
├── models/
│   ├── README.md
│   ├── metadata.json                   # Reproducible evaluation metrics
│   └── *.joblib                        # Persisted ML models, vectorizers & scalers
├── reports/
│   ├── truthpulse_intelligence_report.xlsx
│   └── truthpulse_summary_report.pdf
├── tests/                              # 25 automated unit, integration & AppTest tests
└── docs/                               # Architecture, methodology, dataset & user docs
```

---

## Technologies Used

- **Language:** Python 3.12
- **Machine Learning & NLP:** Scikit-learn (TF-IDF, Logistic Regression, Calibrated Linear SVM, OneVsRestClassifier, Isolation Forest, Cosine Similarity), NLTK, Joblib
- **Data Processing:** Pandas, NumPy
- **Frontend & Visualization:** Streamlit, Plotly, Matplotlib, Seaborn
- **Database:** SQLite3
- **Reports:** OpenPyXL (Excel), ReportLab (PDF)
- **Testing:** Pytest, Streamlit AppTest

---

## Installation Instructions

```powershell
git clone https://github.com/Prakasam001/TruthPulse-AI-Banking-Intelligence.git
cd TruthPulse-AI-Banking-Intelligence
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Download required NLTK corpora (first-time setup):
```powershell
python -c "import nltk; nltk.download('punkt'); nltk.download('punkt_tab'); nltk.download('stopwords')"
```

---

## How to Run the Application

```powershell
.\.venv\Scripts\streamlit.exe run app.py
```

Then open **http://localhost:8501** in your browser. Use **Load & Analyze Sample Dataset** in the sidebar to populate the dashboard with the 120-review demonstration dataset.

---

## How to Train Models

Pre-trained model artifacts (`.joblib`) and evaluation metadata (`models/metadata.json`) are included in `models/`. To regenerate datasets and retrain all models from scratch:

```powershell
.\.venv\Scripts\python.exe -m training.generate_datasets
.\.venv\Scripts\python.exe -m training.evaluate_models
```

---

## How to Run Tests

```powershell
.\.venv\Scripts\python.exe -m pytest -v
```

The automated test suite includes **25 tests** covering NLP preprocessing, PII redaction, input/file validation, sentiment/negation/short-review classification, rating contradiction logic, multi-label banking issues, duplicate/near-duplicate anomaly detection, SQLite CRUD, Excel/PDF/CSV report generation, and Streamlit `AppTest` rendering across all 8 screens.

---

## Model Evaluation Results

> **Important Note on Synthetic Data:**  
> All models were trained and evaluated on deterministically generated **synthetic banking reviews** (`datasets/synthetic_reviews.csv`, `source_type='synthetic'`, `1,537` deduplicated records split 80/20 stratified into `1,229` train / `308` test, `RANDOM_SEED = 42`). Because synthetic templates have cleaner class boundaries than noisy real-world app-store reviews, these scores reflect held-out synthetic performance and should not be interpreted as real-world production accuracy.

| Component | Model | Held-Out Test Result |
|---|---|---|
| **Sentiment (4-class)** | `CalibratedClassifierCV(LinearSVC)` | Accuracy: `0.9968` \| Macro F1: `0.9967` |
| **Emotion (5-class)** | `LogisticRegression` | Accuracy: `0.7727` \| Macro F1: `0.7732` |
| **Banking Issues (15-class)** | `OneVsRestClassifier(LogisticRegression)` | Micro F1: `0.9894` \| Macro F1: `0.9895` \| Hamming Loss: `0.0013` |
| **Anomaly Detector** | `IsolationForest` (48-review structural benchmark) | Precision: `0.8750` \| Recall: `0.8750` \| F1: `0.8750` |

See [docs/model_evaluation.md](docs/model_evaluation.md) and [models/metadata.json](models/metadata.json) for full confusion matrices and per-class reports.

---

## Screenshots

The TruthPulse UI features 8 dark-navy fintech screens:
1. **Intelligence Dashboard** — KPI cards, sentiment & rating-vs-sentiment charts, top complaints, trends, and Engine 5 insights.
2. **Review Inspector** — Single-review analysis with PII redaction, calibrated probabilities, emotion, banking issues, and aspect highlights.
3. **Contradiction Detector** — Filterable list of `Potential Contradiction`, `Needs Human Review`, and `Consistent` reviews.
4. **Banking Issue Explorer** — Category breakdown across 15 banking complaint domains.
5. **Anomaly Monitor** — Exact/near-duplicate clusters, volume bursts, Isolation Forest outliers, and investigation status tracking.
6. **Model Performance** — Live evaluation metrics, confusion matrices, and one-click retraining.
7. **Dataset Management** — CSV/Excel upload, column mapping, data quality checks, and batch analysis.
8. **Reports Centre** — Downloadable Excel (`.xlsx`), PDF (`.pdf`), and targeted CSV reports.

---

## Documentation

- [Project Architecture](docs/project_architecture.md)
- [ML Methodology](docs/methodology.md)
- [Dataset Documentation](docs/dataset_documentation.md)
- [Model Evaluation](docs/model_evaluation.md)
- [User Manual](docs/user_manual.md)
- [Development Status](docs/DEVELOPMENT_STATUS.md)
