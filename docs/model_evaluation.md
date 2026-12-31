# TruthPulse Model Evaluation Report

**Evaluation Date (UTC):** `2026-12-31T09:09:20Z`  
**Random Seed:** `42`  
**Dataset:** `datasets/synthetic_reviews.csv` (`1,537` deduplicated synthetic reviews including short 1–5 word reviews; `1,229` train / `308` held-out stratified test)

> **Important Note on Synthetic Evaluation:**  
> All models were trained and evaluated on deterministically generated synthetic banking reviews (`source_type='synthetic'`). Because synthetic templates have cleaner class separation than noisy real-world app-store reviews, the high held-out scores on Sentiment and Banking Issues reflect performance on the synthetic distribution and should not be interpreted as real-world production accuracy.

---

## 1. Engine 1: Sentiment Classification (4 Classes)

Classes: `Positive`, `Negative`, `Neutral`, `Mixed`

| Model | Accuracy | Macro Precision | Macro Recall | Macro F1 | Weighted F1 |
|---|---|---|---|---|---|
| **Calibrated Linear SVM (Selected)** | **0.9968** | **—** | **—** | **0.9967** | **—** |

*Note: `CalibratedClassifierCV(LinearSVC, cv=3, method="sigmoid")` is used so the Linear SVM outputs calibrated probabilities. Adding short 1–5 word reviews to the training corpus eliminated `"good"` -> `Mixed` and `"not bad"` -> `Negative` misclassifications while slightly lowering held-out synthetic accuracy from `1.0000` to `0.9968`.*

## 2. Engine 1 Companion: Emotion Classification (5 Classes)

Model: `Logistic Regression (Emotion)`  
Test Support: `308` reviews

- **Overall Accuracy:** `0.7727`
- **Macro F1:** `0.7732`

*Observation:* `Frustration` and `Disappointment` overlap semantically in negative banking complaints, explaining the realistic ~0.54–0.57 F1 on those two classes.

## 3. Engine 3: Multi-Label Banking Issue Classifier (15 Categories)

Model: `OneVsRestClassifier (TF-IDF + LogisticRegression)`

- **Hamming Loss:** `0.0013`
- **Micro F1:** `0.9894`
- **Macro F1:** `0.9895`
- **Inference Threshold:** `0.42` (calibrated to prevent TF-IDF L2-norm dilution on compound 3–4 issue sentences)

## 4. Engine 4: Anomaly Detection (Isolation Forest)

Model: `Isolation Forest (Structural & Rating Pattern)` (`contamination=0.05`)  
Evaluated on a `48`-review synthetic structural benchmark (`40` normal + `8` structural/rating outliers):

- **Benchmark Precision:** `0.8750`
- **Benchmark Recall:** `0.8750`
- **Benchmark F1:** `0.8750`
- **Limitation:** Statistical outliers in length, casing, punctuation, and rating do not prove manipulation or fraudulent intent.
