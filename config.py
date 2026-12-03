"""Central configuration for the adaptive IDS project.

All paths are resolved relative to this file so the project runs from any
working directory. Dataset-specific values (label column, benign label) must be
verified against the downloaded CICIoT2023 files before the sampling step.
"""

from pathlib import Path

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent

DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"

MODELS_DIR = PROJECT_ROOT / "models"
BASELINE_MODEL_DIR = MODELS_DIR / "baseline"
AUTOML_MODEL_DIR = MODELS_DIR / "automl"
ADAPTIVE_MODEL_DIR = MODELS_DIR / "adaptive"

EXPERIMENTS_DIR = PROJECT_ROOT / "experiments"
RESULTS_DIR = EXPERIMENTS_DIR / "results"
LOGS_DIR = EXPERIMENTS_DIR / "logs"

# Reference repositories (kept as separate clones, not modified)
ORIGINAL_IDS_REPO = PROJECT_ROOT / "original-ids"
AUTOML_REFERENCE_REPO = PROJECT_ROOT / "automl-reference"

# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------
DATASET_NAME = "CICIoT2023"

# Sampled subset written by src/sample_dataset.py
SAMPLE_FILE = PROCESSED_DATA_DIR / "ciciot2023_sample.parquet"

# Label handling. Verify against the downloaded CSVs; CICIoT2023 files use a
# "label" column whose benign class is named "BenignTraffic".
LABEL_COLUMN = "label"
BENIGN_LABEL = "BenignTraffic"

# Maximum rows kept per class when building the stratified sample.
# Benign and attack classes are capped equally so rare attacks are retained.
SAMPLE_CAP_PER_CLASS = 20_000

# Rows read per chunk when streaming the raw CSV files.
CSV_CHUNK_ROWS = 200_000

# ---------------------------------------------------------------------------
# Reproducibility
# ---------------------------------------------------------------------------
RANDOM_SEED = 42

# ---------------------------------------------------------------------------
# Splitting (chronological for dynamic experiments)
# ---------------------------------------------------------------------------
TRAIN_RATIO = 0.6
VALIDATION_RATIO = 0.2
TEST_RATIO = 0.2

# ---------------------------------------------------------------------------
# Dynamic traffic simulation, drift detection and adaptation
# (placeholders for later phases; not used in Phase 2)
# ---------------------------------------------------------------------------
STREAM_BATCH_SIZE = 1_000
ADWIN_DELTA = 0.002
RETRAIN_BUFFER_SIZE = 5_000
RETRAIN_VALIDATION_WINDOW = 1_000

# ---------------------------------------------------------------------------
# Models & Processed Artifacts
# ---------------------------------------------------------------------------
CANDIDATE_MODELS = ["random_forest", "extra_trees", "xgboost"]
TASK_MODES = ("binary", "multiclass")

PREPROCESSED_DIR = PROCESSED_DATA_DIR / "prepared"
BASELINE_MODEL_FILE = BASELINE_MODEL_DIR / "baseline_model.joblib"
AUTOML_MODEL_FILE = AUTOML_MODEL_DIR / "best_model.joblib"
ADAPTIVE_MODEL_FILE = ADAPTIVE_MODEL_DIR / "adaptive_model.joblib"

# Identifier/timestamp columns commonly present in flow exports that should not
# be used as ML features to avoid overfitting/data leakage.
DROP_IDENTIFIER_COLUMNS = (
    "Flow_ID",
    "Flow ID",
    "Src_IP",
    "Src IP",
    "Dst_IP",
    "Dst IP",
    "Timestamp",
)
