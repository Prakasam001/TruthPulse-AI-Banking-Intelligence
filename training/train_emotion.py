"""Reproducible training pipeline for Emotion Classification (Engine 1 companion)."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict

import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from config import (
    DATASETS_DIR,
    EMOTION_CLASSES,
    EMOTION_MODEL_PATH,
    EMOTION_VECTORIZER_PATH,
    RANDOM_SEED,
)
from core.preprocessing import preprocess_text
from training.dataset_validator import validate_training_dataset


def train_emotion_model(dataset_path: Path | None = None) -> Dict[str, Any]:
    """Train and persist a dedicated TF-IDF + Logistic Regression emotion classifier."""
    src_path = dataset_path or (DATASETS_DIR / "synthetic_reviews.csv")
    raw_df = pd.read_csv(src_path)
    df, _ = validate_training_dataset(raw_df)

    df["processed_text"] = df["review_text"].apply(preprocess_text)
    df = df[df["processed_text"].str.len() > 0].reset_index(drop=True)

    X_train, X_test, y_train, y_test = train_test_split(
        df["processed_text"],
        df["emotion_label"],
        test_size=0.20,
        random_state=RANDOM_SEED,
        stratify=df["emotion_label"],
    )

    vectorizer = TfidfVectorizer(
        ngram_range=(1, 2),
        max_features=5000,
        min_df=2,
        sublinear_tf=True,
    )
    X_train_vec = vectorizer.fit_transform(X_train)
    X_test_vec = vectorizer.transform(X_test)

    model = LogisticRegression(
        C=1.5,
        max_iter=1000,
        class_weight="balanced",
        random_state=RANDOM_SEED,
    )
    model.fit(X_train_vec, y_train)
    y_pred = model.predict(X_test_vec)

    cm = confusion_matrix(y_test, y_pred, labels=EMOTION_CLASSES)
    report = classification_report(
        y_test, y_pred, labels=EMOTION_CLASSES, output_dict=True, zero_division=0
    )

    joblib.dump(model, EMOTION_MODEL_PATH)
    joblib.dump(vectorizer, EMOTION_VECTORIZER_PATH)

    return {
        "model_name": "Logistic Regression (Emotion)",
        "train_samples": int(len(X_train)),
        "test_samples": int(len(X_test)),
        "accuracy": round(float(accuracy_score(y_test, y_pred)), 4),
        "precision_macro": round(float(precision_score(y_test, y_pred, average="macro", zero_division=0)), 4),
        "recall_macro": round(float(recall_score(y_test, y_pred, average="macro", zero_division=0)), 4),
        "f1_macro": round(float(f1_score(y_test, y_pred, average="macro", zero_division=0)), 4),
        "f1_weighted": round(float(f1_score(y_test, y_pred, average="weighted", zero_division=0)), 4),
        "confusion_matrix": cm.tolist(),
        "labels": EMOTION_CLASSES,
        "classification_report": report,
    }


if __name__ == "__main__":
    res = train_emotion_model()
    print(f"Emotion Model Accuracy: {res['accuracy']}, Macro F1: {res['f1_macro']}")
