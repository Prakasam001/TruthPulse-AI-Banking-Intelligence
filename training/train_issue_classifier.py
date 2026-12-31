"""Reproducible training and evaluation for Engine 3: Banking Issue Multi-Label Classifier."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List

import joblib
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    classification_report,
    f1_score,
    hamming_loss,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.multiclass import OneVsRestClassifier
from sklearn.preprocessing import MultiLabelBinarizer

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from config import (
    BANKING_ISSUE_CATEGORIES,
    DATASETS_DIR,
    ISSUE_MLB_PATH,
    ISSUE_MODEL_PATH,
    ISSUE_VECTORIZER_PATH,
    RANDOM_SEED,
)
from core.preprocessing import preprocess_text
from training.dataset_validator import validate_training_dataset


def _parse_issue_list(val: str) -> List[str]:
    if not val or val == "None":
        return []
    return [p.strip() for p in val.split(";") if p.strip() in BANKING_ISSUE_CATEGORIES]


def train_issue_classifier(dataset_path: Path | None = None) -> Dict[str, Any]:
    """Train OneVsRestClassifier (TF-IDF + Logistic Regression) for 15 banking issues."""
    src_path = dataset_path or (DATASETS_DIR / "synthetic_reviews.csv")
    raw_df = pd.read_csv(src_path)
    df, _ = validate_training_dataset(raw_df)

    df["processed_text"] = df["review_text"].apply(preprocess_text)
    df = df[df["processed_text"].str.len() > 0].reset_index(drop=True)
    df["issue_list"] = df["issue_labels"].apply(_parse_issue_list)

    mlb = MultiLabelBinarizer(classes=BANKING_ISSUE_CATEGORIES)
    Y = mlb.fit_transform(df["issue_list"])

    # Stratify by primary issue or "None" for balanced train/test split
    primary_label = df["issue_list"].apply(lambda lst: lst[0] if lst else "None")
    X_train, X_test, Y_train, Y_test = train_test_split(
        df["processed_text"],
        Y,
        test_size=0.20,
        random_state=RANDOM_SEED,
        stratify=primary_label,
    )

    vectorizer = TfidfVectorizer(
        ngram_range=(1, 2),
        max_features=7000,
        min_df=2,
        sublinear_tf=True,
    )
    X_train_vec = vectorizer.fit_transform(X_train)
    X_test_vec = vectorizer.transform(X_test)

    base_clf = LogisticRegression(
        C=3.0,
        max_iter=1000,
        class_weight="balanced",
        random_state=RANDOM_SEED,
    )
    ovr_model = OneVsRestClassifier(base_clf)
    ovr_model.fit(X_train_vec, Y_train)

    Y_pred = ovr_model.predict(X_test_vec)

    report = classification_report(
        Y_test,
        Y_pred,
        target_names=list(mlb.classes_),
        output_dict=True,
        zero_division=0,
    )

    joblib.dump(ovr_model, ISSUE_MODEL_PATH)
    joblib.dump(vectorizer, ISSUE_VECTORIZER_PATH)
    joblib.dump(mlb, ISSUE_MLB_PATH)

    return {
        "model_name": "OneVsRestClassifier (TF-IDF + LogisticRegression)",
        "train_samples": int(len(X_train)),
        "test_samples": int(len(X_test)),
        "num_categories": len(BANKING_ISSUE_CATEGORIES),
        "hamming_loss": round(float(hamming_loss(Y_test, Y_pred)), 4),
        "precision_micro": round(float(precision_score(Y_test, Y_pred, average="micro", zero_division=0)), 4),
        "recall_micro": round(float(recall_score(Y_test, Y_pred, average="micro", zero_division=0)), 4),
        "f1_micro": round(float(f1_score(Y_test, Y_pred, average="micro", zero_division=0)), 4),
        "precision_macro": round(float(precision_score(Y_test, Y_pred, average="macro", zero_division=0)), 4),
        "recall_macro": round(float(recall_score(Y_test, Y_pred, average="macro", zero_division=0)), 4),
        "f1_macro": round(float(f1_score(Y_test, Y_pred, average="macro", zero_division=0)), 4),
        "per_class_report": report,
    }


if __name__ == "__main__":
    res = train_issue_classifier()
    print(f"Issue Classifier Micro F1: {res['f1_micro']}, Macro F1: {res['f1_macro']}, Hamming Loss: {res['hamming_loss']}")
