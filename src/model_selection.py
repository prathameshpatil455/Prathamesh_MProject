"""Phase 4: Automated model selection and hyperparameter tuning (AutoML).

Searches over candidate tree-based classifiers (Random Forest, Extra Trees,
and XGBoost) using RandomizedSearchCV, ranks them on validation F1, saves the
leaderboard, and persists the winning model for static & adaptive evaluation.

Usage (from the project root):
    python src/model_selection.py
    python src/model_selection.py --n-iter 8 --cv 3
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold
from xgboost import XGBClassifier

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import config  # noqa: E402
from src.data_preprocessing import load_prepared_data  # noqa: E402
from src.evaluation import compute_classification_metrics  # noqa: E402
from src.utils import (  # noqa: E402
    ensure_dirs,
    log_message,
    save_csv,
    save_json,
    save_model,
    set_seed,
)


def get_candidate_specs(
    seed: int,
    num_classes: int,
) -> dict[str, tuple[Any, dict[str, list[Any]]]]:
    """Return candidate estimator instances and hyperparameter search spaces."""
    xgb_objective = "binary:logistic" if num_classes <= 2 else "multi:softprob"
    xgb_eval_metric = "logloss" if num_classes <= 2 else "mlogloss"

    return {
        "random_forest": (
            RandomForestClassifier(random_state=seed, n_jobs=-1, class_weight="balanced"),
            {
                "n_estimators": [100, 150, 250],
                "max_depth": [None, 12, 20, 30],
                "min_samples_split": [2, 5, 10],
                "min_samples_leaf": [1, 2, 4],
                "max_features": ["sqrt", "log2", 0.5],
            },
        ),
        "extra_trees": (
            ExtraTreesClassifier(random_state=seed, n_jobs=-1, class_weight="balanced"),
            {
                "n_estimators": [100, 150, 250],
                "max_depth": [None, 12, 20, 30],
                "min_samples_split": [2, 5, 10],
                "min_samples_leaf": [1, 2, 4],
                "max_features": ["sqrt", "log2", 0.5],
            },
        ),
        "xgboost": (
            XGBClassifier(
                random_state=seed,
                n_jobs=-1,
                objective=xgb_objective,
                eval_metric=xgb_eval_metric,
                tree_method="hist",
            ),
            {
                "n_estimators": [80, 140, 220],
                "max_depth": [4, 6, 8, 10],
                "learning_rate": [0.05, 0.1, 0.2],
                "subsample": [0.8, 1.0],
                "colsample_bytree": [0.7, 0.9, 1.0],
            },
        ),
    }


def extract_feature_importances(
    model: Any,
    feature_names: list[str],
    top_k: int = 15,
) -> list[dict[str, Any]]:
    """Return sorted top-k feature importances when exposed by the estimator."""
    if not hasattr(model, "feature_importances_"):
        return []
    importances = np.asarray(model.feature_importances_, dtype=float)
    order = np.argsort(importances)[::-1][:top_k]
    return [
        {"feature": feature_names[i], "importance": round(float(importances[i]), 6)}
        for i in order
    ]


def run_automl(
    prepared_dir: Path = config.PREPROCESSED_DIR,
    candidates: list[str] | None = None,
    n_iter: int = 6,
    cv_folds: int = 3,
    model_out: Path = config.AUTOML_MODEL_FILE,
    seed: int = config.RANDOM_SEED,
    log_name: str = "model_selection",
) -> dict[str, Any]:
    """Run AutoML search across candidates, rank on validation F1, and persist best."""
    ensure_dirs()
    set_seed(seed)

    data = load_prepared_data(prepared_dir)
    X_train, y_train = data["X_train"], data["y_train"]
    X_val, y_val = data["X_val"], data["y_val"]
    X_test, y_test = data["X_test"], data["y_test"]
    class_names = data["metadata"]["class_names"]
    feature_names = list(X_train.columns)

    num_classes = len(np.unique(y_train))
    specs = get_candidate_specs(seed=seed, num_classes=num_classes)
    selected_names = candidates or config.CANDIDATE_MODELS

    min_class_count = int(np.min(np.bincount(y_train)))
    effective_cv = max(2, min(cv_folds, min_class_count))
    scoring = "f1" if num_classes <= 2 else "f1_weighted"
    cv = StratifiedKFold(n_splits=effective_cv, shuffle=True, random_state=seed)

    leaderboard: list[dict[str, Any]] = []
    fitted_models: dict[str, Any] = {}

    for name in selected_names:
        if name not in specs:
            raise ValueError(f"Unknown candidate '{name}'. Supported: {list(specs)}")
        estimator, param_dist = specs[name]

        t0 = time.perf_counter()
        search = RandomizedSearchCV(
            estimator=estimator,
            param_distributions=param_dist,
            n_iter=n_iter,
            scoring=scoring,
            cv=cv,
            random_state=seed,
            n_jobs=-1,
            refit=True,
        )
        search.fit(X_train, y_train)
        search_seconds = time.perf_counter() - t0

        best_est = search.best_estimator_
        fitted_models[name] = best_est

        val_pred = best_est.predict(X_val)
        val_proba = best_est.predict_proba(X_val) if hasattr(best_est, "predict_proba") else None
        val_metrics = compute_classification_metrics(y_val, val_pred, val_proba, class_names)

        t_inf0 = time.perf_counter()
        test_pred = best_est.predict(X_test)
        inf_seconds = time.perf_counter() - t_inf0
        test_proba = best_est.predict_proba(X_test) if hasattr(best_est, "predict_proba") else None
        test_metrics = compute_classification_metrics(y_test, test_pred, test_proba, class_names)

        row = {
            "model_name": name,
            "cv_best_score": round(float(search.best_score_), 6),
            "val_accuracy": val_metrics["accuracy"],
            "val_precision": val_metrics["precision"],
            "val_recall": val_metrics["recall"],
            "val_f1": val_metrics["f1"],
            "val_roc_auc": val_metrics["roc_auc"],
            "test_accuracy": test_metrics["accuracy"],
            "test_f1": test_metrics["f1"],
            "search_seconds": round(search_seconds, 4),
            "test_inference_seconds": round(inf_seconds, 4),
            "best_params": search.best_params_,
            "val_metrics": val_metrics,
            "test_metrics": test_metrics,
        }
        leaderboard.append(row)
        log_message(
            f"AutoML [{name}]: cv={row['cv_best_score']:.4f}, val_f1={row['val_f1']:.4f}, "
            f"test_f1={row['test_f1']:.4f}, time={row['search_seconds']:.2f}s",
            log_name=log_name,
        )

    leaderboard.sort(key=lambda r: (r["val_f1"], r["val_accuracy"]), reverse=True)
    winner = leaderboard[0]
    best_name = winner["model_name"]
    best_model = fitted_models[best_name]

    save_model(
        {
            "model": best_model,
            "model_name": best_name,
            "best_params": winner["best_params"],
            "feature_names": feature_names,
            "class_names": class_names,
        },
        model_out,
    )

    flat_rows = [
        {
            k: v
            for k, v in r.items()
            if k not in {"val_metrics", "test_metrics", "best_params"}
        }
        | {"best_params": str(r["best_params"])}
        for r in leaderboard
    ]
    save_csv(pd.DataFrame(flat_rows), config.RESULTS_DIR / "automl_leaderboard.csv")

    summary = {
        "best_model": best_name,
        "best_params": winner["best_params"],
        "val_metrics": winner["val_metrics"],
        "test_metrics": winner["test_metrics"],
        "feature_importances": extract_feature_importances(best_model, feature_names),
        "leaderboard": flat_rows,
        "model_path": str(model_out),
    }
    save_json(summary, config.RESULTS_DIR / "automl_summary.json")
    log_message(f"Selected AutoML winner: {best_name} (saved to {model_out})", log_name=log_name)
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description="Run AutoML model selection for IDS.")
    parser.add_argument("--prepared-dir", type=Path, default=config.PREPROCESSED_DIR)
    parser.add_argument("--candidates", nargs="+", default=None)
    parser.add_argument("--n-iter", type=int, default=6)
    parser.add_argument("--cv", type=int, default=3)
    parser.add_argument("--model-out", type=Path, default=config.AUTOML_MODEL_FILE)
    parser.add_argument("--seed", type=int, default=config.RANDOM_SEED)
    args = parser.parse_args()

    try:
        run_automl(
            prepared_dir=args.prepared_dir,
            candidates=args.candidates,
            n_iter=args.n_iter,
            cv_folds=args.cv,
            model_out=args.model_out,
            seed=args.seed,
        )
    except FileNotFoundError as exc:
        print(exc)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
