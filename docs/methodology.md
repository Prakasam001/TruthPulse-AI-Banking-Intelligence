# TruthPulse ML & NLP Methodology

## 1. NLP Preprocessing & Negation Preservation
Standard stopword lists remove words like `not`, `no`, `never`, and `but`, which reverses sentiment in banking reviews (e.g., *"refund not received"*). TruthPulse explicitly preserves negation and contrast words (`PRESERVED_WORDS` in `core/preprocessing.py`) and expands contractions (`can't` -> `cannot`, `didn't` -> `did not`) before TF-IDF vectorization with `(1, 2)`-grams.

## 2. Engine 1: Sentiment & Emotion Classification
- **Sentiment**: Compares `LogisticRegression(class_weight="balanced")` against `CalibratedClassifierCV(LinearSVC(class_weight="balanced"), cv=3, method="sigmoid")` on held-out stratified test data and persists the higher Macro-F1 model. Using `CalibratedClassifierCV` ensures Linear SVM produces calibrated class probabilities rather than raw decision margins.
- **Emotion**: Separately trained TF-IDF + Logistic Regression classifier across 5 emotion classes (`Happiness`, `Satisfaction`, `Frustration`, `Disappointment`, `Anger`).

## 3. Engine 2: Rating Contradiction Intelligence
Rather than naively mapping `1-2 stars -> Negative` and `4-5 stars -> Positive`, TruthPulse computes:
1. Normalized rating polarity $R = (\text{rating} - 3) / 2 \in [-1, +1]$.
2. Continuous text polarity $T = P(\text{Positive}) - P(\text{Negative}) \in [-1, +1]$.
3. Aspect-clause polarity $A = (n_{\text{pos}} - n_{\text{neg}}) / (n_{\text{pos}} + n_{\text{neg}})$.
4. Confidence-weighted consistency score $\in [0, 1]$, routing low-confidence (`< 0.55`) or mixed reviews to `Needs Human Review` and clear rating-sentiment conflicts to `Potential Contradiction`.

## 4. Engine 3: Multi-Label Banking Issue Classification
Uses `OneVsRestClassifier(LogisticRegression(class_weight="balanced"))` with `MultiLabelBinarizer` across 15 banking domains, evaluated with Hamming loss, micro/macro F1, and per-class precision/recall/F1.

## 5. Engine 4: Anomaly & Similarity Detection
Combines TF-IDF cosine similarity (exact duplicates $\ge 0.995$, near-duplicates $\ge 0.80$, templates $\ge 0.72$), daily volume burst z-scores ($\ge 2.0$), and an Isolation Forest trained on non-personal structural features (character length, word count, punctuation counts, uppercase/digit ratios, and rating). All findings include explicit methodological limitations and never label users as fraudsters.
