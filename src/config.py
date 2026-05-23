"""Project-level configuration constants."""
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw" / "chest_xray"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
MODEL_DIR = PROJECT_ROOT / "models"
OUTPUT_DIR = PROJECT_ROOT / "outputs"
FIGURES_DIR = OUTPUT_DIR / "figures"
REPORTS_DIR = OUTPUT_DIR / "reports"
PREDICTIONS_DIR = OUTPUT_DIR / "predictions"

IMAGE_SIZE = (64, 64)
PCA_VARIANCE = 0.95
RANDOM_STATE = 15
SAMPLING_RANDOM_STATE = 11
FINAL_K_NEIGHBORS = 9
MODEL_FILENAME = "pneumonia_knn_pipeline.joblib"

CLASS_MAP = {"NORMAL": 0, "PNEUMONIA": 1}
INVERSE_CLASS_MAP = {value: key for key, value in CLASS_MAP.items()}
