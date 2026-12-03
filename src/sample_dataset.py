"""Build a class-capped stratified sample from the raw CICIoT2023 CSV files.

The raw CICIoT2023 files total tens of gigabytes, so they are streamed in
chunks instead of loaded at once. Each row gets a random priority; for every
class the rows with the lowest priorities are kept. This gives an exact
uniform sample of up to ``cap`` rows per class without holding the full
dataset in memory.

Usage (from the project root):
    python src/sample_dataset.py
    python src/sample_dataset.py --raw-dir data/raw --output data/processed/x.parquet --cap 5000
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import config  # noqa: E402
from src.utils import ensure_dirs, log_message, save_csv, set_seed  # noqa: E402

PRIORITY_COLUMN = "_priority"


def find_csv_files(raw_dir: Path) -> list[Path]:
    """Return every CSV file under ``raw_dir``, sorted for reproducibility."""
    return sorted(p for p in raw_dir.rglob("*.csv") if p.is_file())


def build_stratified_sample(
    files: list[Path],
    label_column: str,
    cap_per_class: int,
    chunk_rows: int,
    seed: int,
) -> pd.DataFrame:
    """Stream the CSV files and keep up to ``cap_per_class`` rows per label."""
    rng = np.random.default_rng(seed)
    kept: dict[str, pd.DataFrame] = {}
    total_rows = 0

    for file_path in files:
        log_message(f"Reading {file_path.name}", log_name="sample_dataset")
        for chunk in pd.read_csv(file_path, chunksize=chunk_rows, low_memory=False):
            chunk.columns = chunk.columns.str.strip()
            if label_column not in chunk.columns:
                raise KeyError(
                    f"Label column '{label_column}' not found in {file_path.name}. "
                    f"Columns found: {list(chunk.columns)[:10]} ..."
                )
            chunk = chunk.dropna(subset=[label_column]).copy()
            if chunk.empty:
                continue
            total_rows += len(chunk)
            chunk[label_column] = chunk[label_column].astype(str).str.strip()
            chunk[PRIORITY_COLUMN] = rng.random(len(chunk))

            for label, group in chunk.groupby(label_column, sort=False):
                pool = kept.get(label)
                merged = group if pool is None else pd.concat([pool, group], ignore_index=True)
                kept[label] = merged.nsmallest(cap_per_class, PRIORITY_COLUMN)

    if not kept:
        raise ValueError("No rows were read from the raw CSV files.")

    log_message(f"Scanned {total_rows:,} rows across {len(files)} file(s)", log_name="sample_dataset")
    sample = pd.concat(kept.values(), ignore_index=True)
    sample = sample.drop(columns=[PRIORITY_COLUMN])
    return sample.sample(frac=1.0, random_state=seed).reset_index(drop=True)


def main() -> int:
    parser = argparse.ArgumentParser(description="Create a stratified sample of raw IoT traffic CSVs.")
    parser.add_argument("--raw-dir", type=Path, default=config.RAW_DATA_DIR)
    parser.add_argument("--output", type=Path, default=config.SAMPLE_FILE)
    parser.add_argument("--label", default=config.LABEL_COLUMN)
    parser.add_argument("--cap", type=int, default=config.SAMPLE_CAP_PER_CLASS)
    parser.add_argument("--chunk-rows", type=int, default=config.CSV_CHUNK_ROWS)
    parser.add_argument("--seed", type=int, default=config.RANDOM_SEED)
    args = parser.parse_args()

    ensure_dirs()
    set_seed(args.seed)

    files = find_csv_files(args.raw_dir) if args.raw_dir.exists() else []
    if not files:
        print(
            f"No CSV files found under {args.raw_dir}.\n"
            "Download CICIoT2023 and place the CSV files there. "
            "See data/README_DATA.md for the download link and expected layout."
        )
        return 1

    sample = build_stratified_sample(files, args.label, args.cap, args.chunk_rows, args.seed)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    sample.to_parquet(args.output, index=False)

    summary = (
        sample[args.label]
        .value_counts()
        .rename_axis("label")
        .reset_index(name="count")
    )
    summary_path = save_csv(summary, config.RESULTS_DIR / "sample_class_counts.csv")

    log_message(
        f"Wrote {len(sample):,} rows, {sample[args.label].nunique()} classes to {args.output}",
        log_name="sample_dataset",
    )
    log_message(f"Class counts saved to {summary_path}", log_name="sample_dataset")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
