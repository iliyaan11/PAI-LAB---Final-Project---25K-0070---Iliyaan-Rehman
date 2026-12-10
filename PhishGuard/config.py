"""Central settings for PhishGuard (paths, seeds, model options)."""
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
MODEL_DIR = BASE_DIR / "models"
OUTPUT_DIR = BASE_DIR / "outputs"

# If you download the real Kaggle file, save it as data/phishing_email.csv
REAL_DATASET = DATA_DIR / "phishing_email.csv"
SAMPLE_DATASET = DATA_DIR / "sample_phishing_emails.csv"

MODEL_PATH = MODEL_DIR / "phishguard_model.joblib"
METRICS_PATH = OUTPUT_DIR / "metrics.json"

RANDOM_SEED = 42
TEST_SIZE = 0.20          # 80/20 split
THRESHOLD = 0.50          # probability above which a message is "phishing"

# TF-IDF settings
MAX_FEATURES = 50000
NGRAM_RANGE = (1, 2)
MIN_DF = 2


def default_dataset_path() -> Path:
    """Use the real dataset if present, otherwise the generated sample."""
    return REAL_DATASET if REAL_DATASET.exists() else SAMPLE_DATASET
