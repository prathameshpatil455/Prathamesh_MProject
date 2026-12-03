"""Model evaluation, comparison, and visualization helpers.

Provides shared classification metrics used by baseline, AutoML, and adaptive
training scripts, plus Phase 7 cross-model comparison tables and plots.

Usage (from the project root):
    python src/evaluation.py
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import seaborn as sns  # noqa: E402
from sklearn.metrics import (  # noqa: E402
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import config  # noqa: E402
from src.utils import ensure_dirs, load_json, log_message, save_csv, save_json  # noqa: E402


def compute_classification_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_proba: np.ndarray | None = None,
    class_names: dict[str, str] | dict[int, str] | None = None,
) -> dict[str, Any]:
    """Compute standardized accuracy, precision, recall, F1, ROC-AUC, and CM."""
    unique_labels = sorted(int(v) for v in np.unique(np.concatenate([y_true, y_pred])))
    is_binary = len(unique_labels) <= 2 and set(unique_labels).issubset({0, 1})
    avg = "binary" if is_binary else "weighted"

    roc_auc: float | None = None
    if y_proba is not None and len(np.unique(y_true)) >= 2:
        try:
            if is_binary:
                probs = y_proba[:, 1] if y_proba.ndim == 2 else y_proba
                roc_auc = float(roc_auc_score(y_true, probs))
            else:
                roc_auc = float(roc_auc_score(y_true, y_proba, multi_class="ovr", average="weighted"))
        except ValueError:
            roc_auc = None

    target_names = None
    if class_names:
        target_names = [str(class_names.get(str(lbl), class_names.get(lbl, lbl))) for lbl in unique_labels]

    cm = confusion_matrix(y_true, y_pred, labels=unique_labels)
    report = classification_report(
        y_true,
        y_pred,
        labels=unique_labels,
        target_names=target_names,
        output_dict=True,
        zero_division=0,
    )

    return {
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 6),
        "precision": round(float(precision_score(y_true, y_pred, average=avg, zero_division=0)), 6),
        "recall": round(float(recall_score(y_true, y_pred, average=avg, zero_division=0)), 6),
        "f1": round(float(f1_score(y_true, y_pred, average=avg, zero_division=0)), 6),
        "macro_f1": round(float(f1_score(y_true, y_pred, average="macro", zero_division=0)), 6),
        "roc_auc": round(roc_auc, 6) if roc_auc is not None else None,
        "support": int(len(y_true)),
        "labels": unique_labels,
        "confusion_matrix": cm.tolist(),
        "classification_report": report,
    }


def plot_model_comparison(comparison_df: pd.DataFrame, out_path: Path) -> Path:
    """Plot side-by-side accuracy, precision, recall, and F1 across stages."""
    metric_cols = ["accuracy", "precision", "recall", "f1"]
    melted = comparison_df.melt(
        id_vars=["model"],
        value_vars=[c for c in metric_cols if c in comparison_df.columns],
        var_name="metric",
        value_name="score",
    )

    fig, ax = plt.subplots(figsize=(9, 4.5))
    sns.barplot(data=melted, x="metric", y="score", hue="model", ax=ax)
    ax.set_ylim(0.0, 1.08)
    ax.set_ylabel("Score")
    ax.set_xlabel("Metric")
    ax.set_title("IDS Performance Comparison (Baseline vs AutoML vs Adaptive)")
    ax.legend(title="Stage", loc="lower right")
    for container in ax.containers:
        ax.bar_label(container, fmt="%.3f", fontsize=8, padding=2)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def plot_stream_accuracy(
    history_df: pd.DataFrame,
    drift_batches: list[int],
    replacement_batches: list[int],
    out_path: Path,
) -> Path:
    """Plot static vs adaptive batch accuracy over the traffic stream."""
    fig, ax = plt.subplots(figsize=(10, 4.5))
    ax.plot(
        history_df["batch_id"],
        history_df["static_accuracy"],
        label="Static AutoML Model",
        color="#C44E52",
        linewidth=2,
        linestyle="--",
    )
    ax.plot(
        history_df["batch_id"],
        history_df["adaptive_accuracy"],
        label="Adaptive IDS (AutoML + ADWIN)",
        color="#2E8B57",
        linewidth=2.2,
    )

    for idx, batch_id in enumerate(drift_batches):
        ax.axvline(
            x=batch_id,
            color="#E67E22",
            linestyle=":",
            linewidth=1.5,
            label="ADWIN Drift Detected" if idx == 0 else None,
        )
    for idx, batch_id in enumerate(replacement_batches):
        ax.axvline(
            x=batch_id,
            color="#3498DB",
            linestyle="-.",
            linewidth=1.4,
            label="Model Replaced" if idx == 0 else None,
        )

    ax.set_ylim(0.0, 1.05)
    ax.set_xlabel("Stream Batch")
    ax.set_ylabel("Batch Accuracy")
    ax.set_title("Dynamic Traffic Stream: Static vs Adaptive IDS")
    ax.legend(loc="lower left")
    ax.grid(alpha=0.25)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def generate_evaluation_report(results_dir: Path = config.RESULTS_DIR) -> dict[str, Any]:
    """Aggregate baseline, AutoML, and adaptive stream results into summary files."""
    ensure_dirs()
    rows: list[dict[str, Any]] = []

    baseline_path = results_dir / "baseline_metrics.json"
    if baseline_path.exists():
        base = load_json(baseline_path)
        m = base["test_metrics"]
        rows.append(
            {
                "model": f"Baseline ({base.get('model_type', 'random_forest')})",
                "accuracy": m["accuracy"],
                "precision": m["precision"],
                "recall": m["recall"],
                "f1": m["f1"],
                "macro_f1": m.get("macro_f1", m["f1"]),
                "roc_auc": m.get("roc_auc"),
                "eval_scope": "test_split",
            }
        )

    automl_path = results_dir / "automl_summary.json"
    if automl_path.exists():
        auto = load_json(automl_path)
        m = auto["test_metrics"]
        rows.append(
            {
                "model": f"AutoML Static ({auto['best_model']})",
                "accuracy": m["accuracy"],
                "precision": m["precision"],
                "recall": m["recall"],
                "f1": m["f1"],
                "macro_f1": m.get("macro_f1", m["f1"]),
                "roc_auc": m.get("roc_auc"),
                "eval_scope": "test_split",
            }
        )

    adaptive_path = results_dir / "adaptive_summary.json"
    if adaptive_path.exists():
        adap = load_json(adaptive_path)
        static_stream = adap["static_stream_metrics"]
        adaptive_stream = adap["adaptive_stream_metrics"]
        rows.append(
            {
                "model": "Static on Drift Stream",
                "accuracy": static_stream["accuracy"],
                "precision": static_stream["precision"],
                "recall": static_stream["recall"],
                "f1": static_stream["f1"],
                "macro_f1": static_stream.get("macro_f1", static_stream["f1"]),
                "roc_auc": static_stream.get("roc_auc"),
                "eval_scope": "dynamic_stream",
            }
        )
        rows.append(
            {
                "model": "Adaptive (AutoML + ADWIN)",
                "accuracy": adaptive_stream["accuracy"],
                "precision": adaptive_stream["precision"],
                "recall": adaptive_stream["recall"],
                "f1": adaptive_stream["f1"],
                "macro_f1": adaptive_stream.get("macro_f1", adaptive_stream["f1"]),
                "roc_auc": adaptive_stream.get("roc_auc"),
                "eval_scope": "dynamic_stream",
            }
        )

    if not rows:
        raise FileNotFoundError(
            "No evaluation inputs found in experiments/results/. "
            "Run baseline.py, model_selection.py, and adaptive_training.py first."
        )

    comp_df = pd.DataFrame(rows)
    csv_path = save_csv(comp_df, results_dir / "evaluation_comparison.csv")
    comp_plot = plot_model_comparison(comp_df, results_dir / "model_comparison.png")

    stream_plot = None
    history_path = results_dir / "adaptive_stream_history.csv"
    if history_path.exists() and adaptive_path.exists():
        history_df = pd.read_csv(history_path)
        adap = load_json(adaptive_path)
        drift_batches = [e["batch_id"] for e in adap.get("drift_events", [])]
        replace_batches = [e["batch_id"] for e in adap.get("drift_events", []) if e.get("replaced")]
        stream_plot = str(
            plot_stream_accuracy(
                history_df,
                drift_batches,
                replace_batches,
                results_dir / "stream_accuracy_comparison.png",
            )
        )

    summary = {
        "models": rows,
        "comparison_csv": str(csv_path),
        "comparison_plot": str(comp_plot),
        "stream_plot": stream_plot,
    }
    save_json(summary, results_dir / "evaluation_summary.json")
    log_message(f"Saved evaluation comparison to {csv_path}", log_name="evaluation")
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate cross-stage evaluation reports.")
    parser.add_argument("--results-dir", type=Path, default=config.RESULTS_DIR)
    args = parser.parse_args()
    try:
        generate_evaluation_report(args.results_dir)
    except FileNotFoundError as exc:
        print(exc)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
