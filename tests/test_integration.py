"""End-to-end integration tests for TruthPulse services and Streamlit AppTest."""

from pathlib import Path
import pandas as pd
from streamlit.testing.v1 import AppTest

from config import BASE_DIR
from database.db_manager import DatabaseManager
from database.repository import TruthPulseRepository
from services.analysis_service import AnalysisService
from services.batch_service import BatchAnalysisService


def test_single_and_batch_pipeline(tmp_path):
    db_mgr = DatabaseManager(db_path=tmp_path / "int_test.db")
    repo = TruthPulseRepository(db_manager=db_mgr)

    single_svc = AnalysisService(repository=repo)
    single_res = single_svc.analyze_single_review(
        review_text="UPI payment failed and customer support did not respond.",
        rating=5,
        review_id="INT-001",
        persist=True,
    )
    assert single_res["consistency_category"] == "Potential Contradiction"
    assert len(single_res["detected_issues"]) >= 1

    batch_df = pd.DataFrame([
        {"review_id": "B-1", "review_text": "Excellent banking app!", "rating": 5, "review_date": "2026-11-01"},
        {"review_id": "B-2", "review_text": "Excellent banking app!", "rating": 5, "review_date": "2026-11-01"},
    ])
    batch_svc = BatchAnalysisService(repository=repo)
    batch_res = batch_svc.run_batch(batch_df, persist=True)
    assert batch_res["processed_count"] == 2
    assert len(batch_res["anomaly_findings"]) >= 1


def test_streamlit_app_pages_render():
    pages = [
        BASE_DIR / "app.py",
        BASE_DIR / "pages" / "1_Intelligence_Dashboard.py",
        BASE_DIR / "pages" / "2_Review_Inspector.py",
        BASE_DIR / "pages" / "3_Contradiction_Detector.py",
        BASE_DIR / "pages" / "4_Banking_Issue_Explorer.py",
        BASE_DIR / "pages" / "5_Anomaly_Monitor.py",
        BASE_DIR / "pages" / "6_Model_Performance.py",
        BASE_DIR / "pages" / "7_Dataset_Management.py",
        BASE_DIR / "pages" / "8_Reports_Centre.py",
    ]
    for page_path in pages:
        at = AppTest.from_file(str(page_path), default_timeout=20)
        at.run()
        assert not at.exception, f"Exception on {page_path.name}: {at.exception}"
