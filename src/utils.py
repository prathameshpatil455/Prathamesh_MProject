"""Shared helper functions: reproducibility, paths, and result logging."""

from __future__ import annotations

import json
import random
from datetime import datetime
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

import config


def set_seed(seed: int = config.RANDOM_SEED) -> None:
    """Seed Python and NumPy random generators for reproducible runs."""
    random.seed(seed)
    np.random.seed(seed)


def ensure_dirs() -> None:
    """Create every output directory the project writes to."""
    for directory in (
        config.RAW_DATA_DIR,
        config.PROCESSED_DATA_DIR,
        config.BASELINE_MODEL_DIR,
        config.AUTOML_MODEL_DIR,
        config.ADAPTIVE_MODEL_DIR,
        config.RESULTS_DIR,
        config.LOGS_DIR,
    ):
        directory.mkdir(parents=True, exist_ok=True)


def project_path(*parts: str) -> Path:
    """Build an absolute path inside the project root."""
    return config.PROJECT_ROOT.joinpath(*parts)


def timestamp() -> str:
    """Return a filesystem-safe timestamp string."""
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def save_json(data: dict[str, Any], path: Path) -> Path:
    """Write a dictionary as indented JSON, creating parent folders if needed."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(data, handle, indent=2, default=str)
    return path


def load_json(path: Path) -> dict[str, Any]:
    """Read a JSON file into a dictionary."""
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def save_model(model: Any, path: Path) -> Path:
    """Persist a fitted model or pipeline artifact via joblib."""
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, path)
    return path


def load_model(path: Path) -> Any:
    """Load a persisted joblib model or pipeline artifact."""
    return joblib.load(path)


def save_csv(frame: pd.DataFrame, path: Path) -> Path:
    """Write a DataFrame to CSV, creating parent folders if needed."""
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=False)
    return path


def log_message(message: str, log_name: str = "run") -> None:
    """Print a message and append it to a timestamped log file in experiments/logs."""
    line = f"[{datetime.now().isoformat(timespec='seconds')}] {message}"
    print(line)
    config.LOGS_DIR.mkdir(parents=True, exist_ok=True)
    with (config.LOGS_DIR / f"{log_name}.log").open("a", encoding="utf-8") as handle:
        handle.write(line + "\n")
