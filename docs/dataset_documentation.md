# TruthPulse Dataset Documentation

## Overview
TruthPulse uses deterministically generated synthetic banking review datasets (`RANDOM_SEED = 42`) for model training, evaluation, and application demonstration. All synthetic records are explicitly tagged with `source_type = "synthetic"` or `"sample_synthetic"`.

## Datasets
1. `datasets/synthetic_reviews.csv` (1,500 records):
   - Covers all 4 sentiment classes (`Positive`, `Negative`, `Neutral`, `Mixed`), 5 emotion classes, and 15 banking issue categories (single-label and multi-label).
   - Validated and deduplicated by `training/dataset_validator.py` prior to stratified 80/20 train/test splitting to prevent train/test leakage.
2. `datasets/sample_reviews.csv` (~120 records):
   - Curated demonstration dataset including normal reviews, 5-star negative contradictions, 1-star positive contradictions, mixed 4-star reviews, exact duplicates, near-duplicates, and a volume burst on `2026-11-18`.

## PII Protection
Before storage or analysis, `core/text_normalizer.py` redacts email addresses, account numbers, transaction IDs, card numbers, and phone numbers.

## Limitations
- Synthetic datasets capture realistic banking complaint structures and phrasing variations, but do not reflect the full linguistic diversity, slang, or regional dialects of real-world production app-store reviews.
