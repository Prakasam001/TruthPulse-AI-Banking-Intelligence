# TruthPulse User Manual

## Launching the Application
```powershell
cd "C:\Users\THIS PC\.antigravity-ide\TruthPulse"
.\.venv\Scripts\streamlit.exe run app.py
```

## Screen Guide
1. **Intelligence Dashboard**: Executive KPIs, sentiment/rating charts, top banking issues, sentiment trends, and Engine 5 insights. Use **Load & Analyze Sample Dataset** in the sidebar to populate initial data.
2. **Review Inspector**: Enter any customer review and star rating (1–5) to inspect sentiment, calibrated confidence, emotion, rating consistency, detected banking issues, and highlighted evidence phrases.
3. **Contradiction Detector**: Filter and inspect `Potential Contradiction`, `Needs Human Review`, and `Consistent` reviews.
4. **Banking Issue Explorer**: Explore complaint counts across the 15 banking categories and read matching reviews.
5. **Anomaly Monitor**: Review exact duplicates, near-duplicates, template clusters, volume bursts, and Isolation Forest outliers, and update investigation statuses (`Open`, `Under Review`, `Resolved`, `Dismissed`).
6. **Model Performance**: View reproducible evaluation metrics, model comparison tables, confusion matrices, and trigger model retraining.
7. **Dataset Management**: Upload `.csv` or `.xlsx` files, map columns, inspect data quality diagnostics, and run batch analysis.
8. **Reports Centre**: Generate and download multi-sheet Excel reports (`.xlsx`), PDF executive summaries (`.pdf`), and targeted CSV exports.
