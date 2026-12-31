"""Central configuration for TruthPulse – Banking Review Intelligence & Contradiction Detection System."""

from pathlib import Path

# Base paths
BASE_DIR = Path(__file__).resolve().parent
DATASETS_DIR = BASE_DIR / "datasets"
PROCESSED_DATASETS_DIR = DATASETS_DIR / "processed"
MODELS_DIR = BASE_DIR / "models"
EXPORTS_DIR = BASE_DIR / "exports"
REPORTS_DIR = BASE_DIR / "reports"
DOCS_DIR = BASE_DIR / "docs"
DATABASE_PATH = BASE_DIR / "truthpulse.db"

# Ensure output directories exist
for _dir in (PROCESSED_DATASETS_DIR, MODELS_DIR, EXPORTS_DIR, REPORTS_DIR):
    _dir.mkdir(parents=True, exist_ok=True)

# Reproducibility
RANDOM_SEED = 42

# Upload & validation limits
MAX_UPLOAD_SIZE_MB = 25
MAX_UPLOAD_SIZE_BYTES = MAX_UPLOAD_SIZE_MB * 1024 * 1024
ALLOWED_UPLOAD_EXTENSIONS = {".csv", ".xlsx", ".xls"}
MIN_RATING = 1
MAX_RATING = 5
MAX_REVIEW_LENGTH = 5000

# Sentiment & Emotion classes
SENTIMENT_CLASSES = ["Positive", "Negative", "Neutral", "Mixed"]
EMOTION_CLASSES = ["Happiness", "Satisfaction", "Frustration", "Disappointment", "Anger"]

# 15 Banking Issue Categories (Engine 3)
BANKING_ISSUE_CATEGORIES = [
    "UPI Payments",
    "Failed Transactions",
    "Duplicate Transactions",
    "Refund Delays",
    "ATM Withdrawals",
    "Debit Cards",
    "Credit Cards",
    "Loan Processing",
    "Hidden Charges",
    "Account Access",
    "KYC Verification",
    "Mobile Banking",
    "Internet Banking",
    "Customer Support",
    "Other Banking Issues",
]

# Contradiction categories (Engine 2)
CONTRADICTION_CATEGORIES = [
    "Consistent",
    "Potential Contradiction",
    "Needs Human Review",
]

# Model artifact paths
SENTIMENT_MODEL_PATH = MODELS_DIR / "sentiment_model.joblib"
SENTIMENT_VECTORIZER_PATH = MODELS_DIR / "sentiment_vectorizer.joblib"
EMOTION_MODEL_PATH = MODELS_DIR / "emotion_model.joblib"
EMOTION_VECTORIZER_PATH = MODELS_DIR / "emotion_vectorizer.joblib"
ISSUE_MODEL_PATH = MODELS_DIR / "issue_classifier_model.joblib"
ISSUE_VECTORIZER_PATH = MODELS_DIR / "issue_vectorizer.joblib"
ISSUE_MLB_PATH = MODELS_DIR / "issue_mlb.joblib"
ANOMALY_MODEL_PATH = MODELS_DIR / "anomaly_isolation_forest.joblib"
ANOMALY_VECTORIZER_PATH = MODELS_DIR / "anomaly_vectorizer.joblib"
ANOMALY_SCALER_PATH = MODELS_DIR / "anomaly_scaler.joblib"
MODEL_METADATA_PATH = MODELS_DIR / "metadata.json"

# Anomaly detection thresholds
NEAR_DUPLICATE_SIMILARITY_THRESHOLD = 0.80
EXACT_DUPLICATE_SIMILARITY_THRESHOLD = 0.995
TEMPLATE_SIMILARITY_THRESHOLD = 0.72
BURST_Z_SCORE_THRESHOLD = 2.0

# App metadata
APP_TITLE = "TruthPulse"
APP_SUBTITLE = "Banking Review Intelligence & Contradiction Detection System"
ORGANIZATION = "Wyntrix Innovation OPC Private Limited"
