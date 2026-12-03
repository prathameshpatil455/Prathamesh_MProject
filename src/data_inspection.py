"""Profile a traffic dataset: shape, types, quality issues, and class balance.

This is the first step toward ``data_preprocessing.py``. It does not change
the data; it only reports what the cleaning step must handle.

Usage (from the project root):
    python src/data_inspection.py                       # uses the default sample
    python src/data_inspection.py --input path/to/file.csv --label Label --benign 0 --name my_run
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # headless rendering; no GUI window

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import seaborn as sns  # noqa: E402

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import config  # noqa: E402
from src.utils import ensure_dirs, log_message, save_csv, save_json  # noqa: E402


def load_table(path: Path) -> pd.DataFrame:
    """Load a CSV or parquet file into a DataFrame with stripped column names."""
    if not path.exists():
        raise FileNotFoundError(f"Input file not found: {path}")
    if path.suffix.lower() in {".parquet", ".pq"}:
        frame = pd.read_parquet(path)
    else:
        frame = pd.read_csv(path, low_memory=False)
    frame.columns = frame.columns.str.strip()
    return frame


def profile_quality(frame: pd.DataFrame, label_column: str) -> dict:
    """Count missing, infinite, duplicate, and non-numeric feature problems."""
    feature_columns = [c for c in frame.columns if c != label_column]
    numeric = frame[feature_columns].select_dtypes(include=[np.number])
    non_numeric = [c for c in feature_columns if c not in numeric.columns]

    missing_per_column = frame.isna().sum()
    infinite_per_column = pd.Series(
        np.isinf(numeric.to_numpy(dtype=float)).sum(axis=0), index=numeric.columns
    )

    return {
        "missing_cells_total": int(missing_per_column.sum()),
        "columns_with_missing": {k: int(v) for k, v in missing_per_column.items() if v > 0},
        "infinite_values_total": int(infinite_per_column.sum()),
        "columns_with_infinite": {k: int(v) for k, v in infinite_per_column.items() if v > 0},
        "duplicate_rows": int(frame.duplicated().sum()),
        "non_numeric_feature_columns": non_numeric,
    }


def class_distribution(frame: pd.DataFrame, label_column: str, benign_label: str) -> dict:
    """Return per-class counts and the benign / attack split."""
    labels = frame[label_column].astype(str).str.strip()
    counts = labels.value_counts()
    benign_count = int((labels == str(benign_label)).sum())
    attack_count = int(len(labels) - benign_count)
    return {
        "per_class": {k: int(v) for k, v in counts.items()},
        "benign_label": str(benign_label),
        "benign_rows": benign_count,
        "attack_rows": attack_count,
        "attack_fraction": round(attack_count / len(labels), 6) if len(labels) else 0.0,
        "num_classes": int(counts.size),
        "imbalance_ratio_max_to_min": (
            round(counts.max() / counts.min(), 2) if counts.size and counts.min() > 0 else None
        ),
    }


def plot_class_distribution(counts: pd.Series, title: str, out_path: Path) -> Path:
    """Save a horizontal bar chart of class counts (log scale for large imbalance)."""
    fig_height = max(3.0, 0.3 * len(counts))
    fig, ax = plt.subplots(figsize=(9, fig_height))
    sns.barplot(x=counts.values, y=counts.index.astype(str), ax=ax, color="#4C72B0")
    ax.set_xscale("log")
    ax.set_xlabel("Rows (log scale)")
    ax.set_ylabel("Class label")
    ax.set_title(title)
    for bar_value, y in zip(counts.values, range(len(counts))):
        ax.text(bar_value, y, f" {bar_value:,}", va="center", fontsize=8)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def main() -> int:
    parser = argparse.ArgumentParser(description="Profile an IoT traffic dataset.")
    parser.add_argument("--input", type=Path, default=config.SAMPLE_FILE)
    parser.add_argument("--label", default=config.LABEL_COLUMN)
    parser.add_argument("--benign", default=config.BENIGN_LABEL)
    parser.add_argument("--name", default="data_profile", help="Prefix for output files in experiments/results")
    args = parser.parse_args()

    ensure_dirs()

    try:
        frame = load_table(args.input)
    except FileNotFoundError as error:
        print(error)
        print("Run src/sample_dataset.py after placing CICIoT2023 files in data/raw/.")
        return 1

    if args.label not in frame.columns:
        print(f"Label column '{args.label}' not found. Columns: {list(frame.columns)[:10]} ...")
        return 1

    log_message(f"Loaded {args.input.name}: {frame.shape[0]:,} rows x {frame.shape[1]} columns", log_name=args.name)

    profile = {
        "source_file": str(args.input),
        "shape": {"rows": int(frame.shape[0]), "columns": int(frame.shape[1])},
        "label_column": args.label,
        "columns": list(frame.columns),
        "dtypes": {k: str(v) for k, v in frame.dtypes.items()},
        "quality": profile_quality(frame, args.label),
        "classes": class_distribution(frame, args.label, args.benign),
    }

    dtype_counts = frame.dtypes.astype(str).value_counts().to_dict()
    profile["dtype_counts"] = {k: int(v) for k, v in dtype_counts.items()}

    counts = frame[args.label].astype(str).str.strip().value_counts()
    counts_csv = save_csv(
        counts.rename_axis("label").reset_index(name="count"),
        config.RESULTS_DIR / f"{args.name}_class_counts.csv",
    )
    plot_path = plot_class_distribution(
        counts,
        title=f"Class distribution: {args.input.name}",
        out_path=config.RESULTS_DIR / f"{args.name}_class_distribution.png",
    )
    json_path = save_json(profile, config.RESULTS_DIR / f"{args.name}_profile.json")

    quality = profile["quality"]
    classes = profile["classes"]
    log_message(f"Columns: {profile['shape']['columns']} (dtypes: {profile['dtype_counts']})", log_name=args.name)
    log_message(
        f"Missing cells: {quality['missing_cells_total']:,} | Infinite values: "
        f"{quality['infinite_values_total']:,} | Duplicate rows: {quality['duplicate_rows']:,}",
        log_name=args.name,
    )
    log_message(
        f"Classes: {classes['num_classes']} | Benign ({classes['benign_label']}): {classes['benign_rows']:,} "
        f"| Attack: {classes['attack_rows']:,} ({classes['attack_fraction']:.1%})",
        log_name=args.name,
    )
    log_message(f"Profile: {json_path}", log_name=args.name)
    log_message(f"Plot: {plot_path}", log_name=args.name)
    log_message(f"Counts: {counts_csv}", log_name=args.name)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
