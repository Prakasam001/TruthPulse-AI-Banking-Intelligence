"""Unified model training and evaluation runner for TruthPulse.

Trains all four ML components (Sentiment, Emotion, Multi-Label Banking Issues,
and Isolation Forest Anomaly Detector) and persists reproducible evaluation
metrics to models/metadata.json.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from config import DATASETS_DIR, MODEL_METADATA_PATH, RANDOM_SEED
from training.generate_datasets import main as generate_datasets_main
from training.train_anomaly import train_anomaly_model
from training.train_emotion import train_emotion_model
from training.train_issue_classifier import train_issue_classifier
from training.train_sentiment import train_sentiment_model


def run_full_training_pipeline(dataset_path: Path | None = None) -> Dict[str, Any]:
    """Run all model training & evaluation scripts and persist metadata.json."""
    src_path = dataset_path or (DATASETS_DIR / "synthetic_reviews.csv")
    if not src_path.exists():
        generate_datasets_main()

    sentiment_res = train_sentiment_model(src_path)
    emotion_res = train_emotion_model(src_path)
    issue_res = train_issue_classifier(src_path)
    anomaly_res = train_anomaly_model(src_path)

    metadata = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "random_seed": RANDOM_SEED,
        "dataset_path": str(src_path.name),
        "dataset_note": (
            "Models trained and evaluated on deduplicated synthetic banking review data "
            "(source_type='synthetic'). Metrics reflect held-out stratified test splits."
        ),
        "sentiment": sentiment_res,
        "emotion": emotion_res,
        "banking_issues": issue_res,
        "anomaly": anomaly_res,
    }

    MODEL_METADATA_PATH.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return metadata


if __name__ == "__main__":
    meta = run_full_training_pipeline()
    print("Full training & evaluation complete. Metadata saved to:", MODEL_METADATA_PATH)
    print("Sentiment:", meta["sentiment"]["selected_model"], meta["sentiment"]["selected_metrics"]["f1_macro"])
    print("Emotion Macro F1:", meta["emotion"]["f1_macro"])
    print("Banking Issues Micro F1:", meta["banking_issues"]["f1_micro"], "Macro F1:", meta["banking_issues"]["f1_macro"])
    print("Anomaly Benchmark F1:", meta["anomaly"]["benchmark_f1"])
