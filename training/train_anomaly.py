"""Reproducible training and evaluation for Engine 4: Isolation Forest Anomaly Detector."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import f1_score, precision_score, recall_score
from sklearn.preprocessing import StandardScaler

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from config import (
    ANOMALY_MODEL_PATH,
    ANOMALY_SCALER_PATH,
    ANOMALY_VECTORIZER_PATH,
    DATASETS_DIR,
    RANDOM_SEED,
)
from core.preprocessing import preprocess_text
from training.dataset_validator import validate_training_dataset


def extract_structural_features(df: pd.DataFrame) -> np.ndarray:
    """Extract non-personal structural and behavioral review features for Isolation Forest."""
    texts = df["review_text"].astype(str)
    ratings = pd.to_numeric(df["rating"], errors="coerce").fillna(3.0)

    char_len = texts.str.len().astype(float)
    word_count = texts.str.split().str.len().astype(float)
    excl_count = texts.str.count("!").astype(float)
    upper_ratio = texts.apply(
        lambda s: sum(1 for c in s if c.isupper()) / max(1, len(s))
    ).astype(float)
    question_count = texts.str.count(r"\?").astype(float)
    digit_ratio = texts.apply(
        lambda s: sum(1 for c in s if c.isdigit()) / max(1, len(s))
    ).astype(float)

    features = np.column_stack([
        char_len,
        word_count,
        excl_count,
        upper_ratio,
        question_count,
        digit_ratio,
        ratings.to_numpy(dtype=float),
    ])
    return features


def train_anomaly_model(dataset_path: Path | None = None) -> Dict[str, Any]:
    """Train TF-IDF + Isolation Forest for review characteristic anomaly detection."""
    src_path = dataset_path or (DATASETS_DIR / "synthetic_reviews.csv")
    raw_df = pd.read_csv(src_path)
    df, _ = validate_training_dataset(raw_df)

    # Fit TF-IDF vectorizer on corpus for similarity / template analysis
    processed = df["review_text"].apply(preprocess_text)
    vectorizer = TfidfVectorizer(ngram_range=(1, 2), max_features=5000, sublinear_tf=True)
    vectorizer.fit(processed)

    X_struct = extract_structural_features(df)
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_struct)

    iso_forest = IsolationForest(
        n_estimators=150,
        contamination=0.05,
        random_state=RANDOM_SEED,
    )
    iso_forest.fit(X_scaled)

    # Evaluate on a labelled synthetic benchmark of normal vs unusual-characteristic reviews
    normal_bench = df.sample(n=min(40, len(df)), random_state=RANDOM_SEED)[["review_text", "rating"]].copy()
    normal_bench["is_anomaly"] = 0

    unusual_bench = pd.DataFrame([
        {"review_text": "BAD APP!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!", "rating": 5, "is_anomaly": 1},
        {"review_text": "NOOOOOO REFUND!! WORST BANKING!!", "rating": 5, "is_anomaly": 1},
        {"review_text": "ok", "rating": 1, "is_anomaly": 1},
        {"review_text": "TEST REVIEW 123456 999999999999", "rating": 5, "is_anomaly": 1},
        {"review_text": "MONEY DEDUCTED TWICE REFUND PENDING!!!!!!! HELP!!!!!!!", "rating": 5, "is_anomaly": 1},
        {"review_text": "GREAT APP VERY GOOD", "rating": 1, "is_anomaly": 1},
        {"review_text": "A" * 400 + " bad app", "rating": 1, "is_anomaly": 1},
        {"review_text": "??? ??? ??? error ???", "rating": 5, "is_anomaly": 1},
    ])

    bench = pd.concat([normal_bench, unusual_bench], ignore_index=True)
    X_bench = scaler.transform(extract_structural_features(bench))
    preds = np.where(iso_forest.predict(X_bench) == -1, 1, 0)
    y_true = bench["is_anomaly"].to_numpy()

    joblib.dump(iso_forest, ANOMALY_MODEL_PATH)
    joblib.dump(vectorizer, ANOMALY_VECTORIZER_PATH)
    joblib.dump(scaler, ANOMALY_SCALER_PATH)

    return {
        "model_name": "Isolation Forest (Structural & Rating Pattern)",
        "training_samples": int(len(df)),
        "contamination": 0.05,
        "benchmark_samples": int(len(bench)),
        "benchmark_precision": round(float(precision_score(y_true, preds, zero_division=0)), 4),
        "benchmark_recall": round(float(recall_score(y_true, preds, zero_division=0)), 4),
        "benchmark_f1": round(float(f1_score(y_true, preds, zero_division=0)), 4),
        "limitations": (
            "Evaluated on a small synthetic structural benchmark; Isolation Forest detects "
            "statistical outliers in review length, punctuation, casing, and rating, which does not "
            "prove manipulation or fraudulent intent."
        ),
    }


if __name__ == "__main__":
    res = train_anomaly_model()
    print(f"Anomaly Benchmark F1: {res['benchmark_f1']} (P={res['benchmark_precision']}, R={res['benchmark_recall']})")
