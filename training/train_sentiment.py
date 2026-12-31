"""Reproducible training and evaluation pipeline for Engine 1: Sentiment Intelligence."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict

import joblib
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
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
from sklearn.svm import LinearSVC

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from config import (
    DATASETS_DIR,
    PROCESSED_DATASETS_DIR,
    RANDOM_SEED,
    SENTIMENT_CLASSES,
    SENTIMENT_MODEL_PATH,
    SENTIMENT_VECTORIZER_PATH,
)
from core.preprocessing import preprocess_text
from training.dataset_validator import validate_training_dataset


def _evaluate_model(model: Any, X_test_vec: Any, y_test: pd.Series) -> Dict[str, Any]:
    y_pred = model.predict(X_test_vec)
    cm = confusion_matrix(y_test, y_pred, labels=SENTIMENT_CLASSES)
    report = classification_report(
        y_test, y_pred, labels=SENTIMENT_CLASSES, output_dict=True, zero_division=0
    )
    return {
        "accuracy": round(float(accuracy_score(y_test, y_pred)), 4),
        "precision_macro": round(float(precision_score(y_test, y_pred, average="macro", zero_division=0)), 4),
        "recall_macro": round(float(recall_score(y_test, y_pred, average="macro", zero_division=0)), 4),
        "f1_macro": round(float(f1_score(y_test, y_pred, average="macro", zero_division=0)), 4),
        "precision_weighted": round(float(precision_score(y_test, y_pred, average="weighted", zero_division=0)), 4),
        "recall_weighted": round(float(recall_score(y_test, y_pred, average="weighted", zero_division=0)), 4),
        "f1_weighted": round(float(f1_score(y_test, y_pred, average="weighted", zero_division=0)), 4),
        "confusion_matrix": cm.tolist(),
        "labels": SENTIMENT_CLASSES,
        "classification_report": report,
    }


def train_sentiment_model(dataset_path: Path | None = None) -> Dict[str, Any]:
    """Train, compare Logistic Regression vs Calibrated Linear SVM, and persist the best model."""
    src_path = dataset_path or (DATASETS_DIR / "synthetic_reviews.csv")
    raw_df = pd.read_csv(src_path)
    df, quality_report = validate_training_dataset(raw_df)

    df["processed_text"] = df["review_text"].apply(preprocess_text)
    df = df[df["processed_text"].str.len() > 0].reset_index(drop=True)

    X_train, X_test, y_train, y_test = train_test_split(
        df["processed_text"],
        df["sentiment_label"],
        test_size=0.20,
        random_state=RANDOM_SEED,
        stratify=df["sentiment_label"],
    )

    # Save processed split for reproducibility
    train_split = df.loc[X_train.index, ["review_id", "review_text", "processed_text", "rating", "sentiment_label"]]
    test_split = df.loc[X_test.index, ["review_id", "review_text", "processed_text", "rating", "sentiment_label"]]
    train_split.to_csv(PROCESSED_DATASETS_DIR / "sentiment_train.csv", index=False)
    test_split.to_csv(PROCESSED_DATASETS_DIR / "sentiment_test.csv", index=False)

    vectorizer = TfidfVectorizer(
        ngram_range=(1, 2),
        max_features=6000,
        min_df=2,
        sublinear_tf=True,
    )
    X_train_vec = vectorizer.fit_transform(X_train)
    X_test_vec = vectorizer.transform(X_test)

    # Model 1: Logistic Regression
    lr_model = LogisticRegression(
        C=2.0,
        max_iter=1000,
        class_weight="balanced",
        random_state=RANDOM_SEED,
    )
    lr_model.fit(X_train_vec, y_train)
    lr_metrics = _evaluate_model(lr_model, X_test_vec, y_test)

    # Model 2: Calibrated Linear SVM (sigmoid calibration for calibrated probabilities)
    base_svc = LinearSVC(C=1.0, class_weight="balanced", random_state=RANDOM_SEED)
    svm_model = CalibratedClassifierCV(base_svc, cv=3, method="sigmoid")
    svm_model.fit(X_train_vec, y_train)
    svm_metrics = _evaluate_model(svm_model, X_test_vec, y_test)

    if svm_metrics["f1_macro"] >= lr_metrics["f1_macro"]:
        selected_name = "Calibrated Linear SVM"
        selected_model = svm_model
        selected_metrics = svm_metrics
    else:
        selected_name = "Logistic Regression"
        selected_model = lr_model
        selected_metrics = lr_metrics

    joblib.dump(selected_model, SENTIMENT_MODEL_PATH)
    joblib.dump(vectorizer, SENTIMENT_VECTORIZER_PATH)

    return {
        "selected_model": selected_name,
        "train_samples": int(len(X_train)),
        "test_samples": int(len(X_test)),
        "vocabulary_size": int(len(vectorizer.vocabulary_)),
        "dataset_quality": quality_report,
        "model_comparison": {
            "Logistic Regression": lr_metrics,
            "Calibrated Linear SVM": svm_metrics,
        },
        "selected_metrics": selected_metrics,
    }


if __name__ == "__main__":
    results = train_sentiment_model()
    print(f"Selected Sentiment Model: {results['selected_model']}")
    print("Selected Metrics:", {k: v for k, v in results["selected_metrics"].items() if k not in ("confusion_matrix", "classification_report")})
