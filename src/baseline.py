"""Phase 3: Static baseline Intrusion Detection System.

Trains a default RandomForestClassifier (or DecisionTreeClassifier) on the
preprocessed training split, evaluates it on validation and test splits, and
persists the baseline model and metrics.

Usage (from the project root):
    python src/baseline.py
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Any

from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import config  # noqa: E402
from src.data_preprocessing import load_prepared_data  # noqa: E402
from src.evaluation import compute_classification_metrics  # noqa: E402
from src.utils import ensure_dirs, log_message, save_json, save_model, set_seed  # noqa: E402


def _predict_with_proba(model: Any, X: Any) -> tuple[Any, Any | None]:
    """Return class predictions and probabilities when supported by the model."""
    y_pred = model.predict(X)
    y_proba = model.predict_proba(X) if hasattr(model, "predict_proba") else None
    return y_pred, y_proba


def train_baseline(
    prepared_dir: Path = config.PREPROCESSED_DIR,
    model_type: str = "random_forest",
    model_out: Path = config.BASELINE_MODEL_FILE,
    seed: int = config.RANDOM_SEED,
    log_name: str = "baseline",
) -> dict[str, Any]:
    """Train and evaluate a static baseline classifier on prepared splits."""
    ensure_dirs()
    set_seed(seed)

    data = load_prepared_data(prepared_dir)
    X_train, y_train = data["X_train"], data["y_train"]
    X_val, y_val = data["X_val"], data["y_val"]
    X_test, y_test = data["X_test"], data["y_test"]
    class_names = data["metadata"]["class_names"]

    if model_type == "decision_tree":
        clf = DecisionTreeClassifier(random_state=seed, class_weight="balanced")
    elif model_type == "random_forest":
        clf = RandomForestClassifier(
            n_estimators=100, random_state=seed, n_jobs=-1, class_weight="balanced"
        )
    else:
        raise ValueError("Baseline model_type must be 'random_forest' or 'decision_tree'.")

    t0 = time.perf_counter()
    clf.fit(X_train, y_train)
    train_seconds = time.perf_counter() - t0

    val_pred, val_proba = _predict_with_proba(clf, X_val)
    t_inf0 = time.perf_counter()
    test_pred, test_proba = _predict_with_proba(clf, X_test)
    inf_seconds = time.perf_counter() - t_inf0

    val_metrics = compute_classification_metrics(y_val, val_pred, val_proba, class_names)
    test_metrics = compute_classification_metrics(y_test, test_pred, test_proba, class_names)

    save_model(
        {
            "model": clf,
            "model_type": model_type,
            "feature_names": list(X_train.columns),
            "class_names": class_names,
        },
        model_out,
    )

    result = {
        "model_type": model_type,
        "seed": seed,
        "train_seconds": round(train_seconds, 4),
        "test_inference_seconds": round(inf_seconds, 4),
        "val_metrics": val_metrics,
        "test_metrics": test_metrics,
        "model_path": str(model_out),
    }
    save_json(result, config.RESULTS_DIR / "baseline_metrics.json")

    log_message(
        f"Baseline ({model_type}): val_f1={val_metrics['f1']:.4f}, "
        f"test_acc={test_metrics['accuracy']:.4f}, test_f1={test_metrics['f1']:.4f}",
        log_name=log_name,
    )
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description="Train static baseline IDS model.")
    parser.add_argument("--prepared-dir", type=Path, default=config.PREPROCESSED_DIR)
    parser.add_argument(
        "--model-type", choices=("random_forest", "decision_tree"), default="random_forest"
    )
    parser.add_argument("--model-out", type=Path, default=config.BASELINE_MODEL_FILE)
    parser.add_argument("--seed", type=int, default=config.RANDOM_SEED)
    args = parser.parse_args()

    try:
        train_baseline(
            prepared_dir=args.prepared_dir,
            model_type=args.model_type,
            model_out=args.model_out,
            seed=args.seed,
        )
    except FileNotFoundError as exc:
        print(exc)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
