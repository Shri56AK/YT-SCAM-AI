from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
DEFAULT_DATA_PATH = ROOT_DIR / "data" / "raw" / "Youtube-Spam-Dataset.csv"
MODEL_DIR = ROOT_DIR / "models"
REPORT_DIR = ROOT_DIR / "reports"
MODEL_PATH = MODEL_DIR / "yt_scam_pipeline.joblib"
METRICS_PATH = REPORT_DIR / "evaluation.json"
CV_RESULTS_PATH = REPORT_DIR / "cv_results.csv"
CONFUSION_MATRIX_PATH = REPORT_DIR / "confusion_matrix.png"
