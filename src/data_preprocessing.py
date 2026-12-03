"""Preprocessing pipeline for IoT network traffic datasets.

Cleans raw or sampled traffic tables, handles missing/infinite values and
duplicates, encodes binary or multiclass labels, performs leak-free train /
validation / test splitting, and persists fitted transformers plus prepared
feature splits under ``data/processed/prepared/``.

Usage (from the project root):
    python src/data_preprocessing.py
    python src/data_preprocessing.py --input automl-reference/Data/IoT_2020_b_0.01.csv --label Label --benign 0
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.feature_selection import VarianceThreshold
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, OrdinalEncoder, RobustScaler

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import config  # noqa: E402
from src.data_inspection import load_table  # noqa: E402
from src.utils import (  # noqa: E402
    ensure_dirs,
    load_json,
    load_model,
    log_message,
    save_json,
    save_model,
    set_seed,
)


def encode_targets(
    raw_labels: pd.Series,
    task_mode: str,
    benign_label: str,
) -> tuple[np.ndarray, dict[int, str], LabelEncoder | None]:
    """Encode string/numeric labels into integer class IDs."""
    cleaned = raw_labels.astype(str).str.strip()
    if task_mode == "binary":
        benign_str = str(benign_label).strip()
        y = (cleaned != benign_str).astype(int).to_numpy()
        class_names = {0: f"Benign ({benign_str})", 1: "Attack"}
        return y, class_names, None

    if task_mode == "multiclass":
        encoder = LabelEncoder()
        y = encoder.fit_transform(cleaned)
        class_names = {int(idx): str(name) for idx, name in enumerate(encoder.classes_)}
        return y, class_names, encoder

    raise ValueError(f"Unsupported task_mode '{task_mode}'. Choose from {config.TASK_MODES}.")


def split_dataset(
    features: pd.DataFrame,
    y: np.ndarray,
    raw_labels: pd.Series,
    strategy: str,
    train_ratio: float,
    val_ratio: float,
    seed: int,
) -> tuple[dict[str, pd.DataFrame], dict[str, np.ndarray], dict[str, pd.Series], str]:
    """Split features, encoded targets, and raw labels into train/val/test."""
    if not np.isclose(train_ratio + val_ratio + config.TEST_RATIO, 1.0):
        val_ratio = max(0.05, min(0.4, val_ratio))
    test_ratio = max(0.05, 1.0 - train_ratio - val_ratio)

    n_rows = len(features)
    n_train = int(n_rows * train_ratio)
    n_val = int(n_rows * val_ratio)

    def _chronological() -> tuple[
        dict[str, pd.DataFrame], dict[str, np.ndarray], dict[str, pd.Series]
    ]:
        x_splits = {
            "train": features.iloc[:n_train].reset_index(drop=True),
            "val": features.iloc[n_train : n_train + n_val].reset_index(drop=True),
            "test": features.iloc[n_train + n_val :].reset_index(drop=True),
        }
        y_splits = {
            "train": y[:n_train],
            "val": y[n_train : n_train + n_val],
            "test": y[n_train + n_val :],
        }
        raw_splits = {
            "train": raw_labels.iloc[:n_train].reset_index(drop=True),
            "val": raw_labels.iloc[n_train : n_train + n_val].reset_index(drop=True),
            "test": raw_labels.iloc[n_train + n_val :].reset_index(drop=True),
        }
        return x_splits, y_splits, raw_splits

    if strategy == "chronological":
        x_s, y_s, r_s = _chronological()
        return x_s, y_s, r_s, "chronological"

    if strategy == "auto":
        x_s, y_s, r_s = _chronological()
        unique_total = len(np.unique(y))
        if (
            len(np.unique(y_s["train"])) == unique_total
            and len(np.unique(y_s["val"])) >= min(2, unique_total)
            and len(np.unique(y_s["test"])) >= min(2, unique_total)
        ):
            return x_s, y_s, r_s, "chronological"

    # Stratified fallback / explicit stratified split
    strat_arg = y if np.min(np.bincount(y)) >= 3 else None
    idx = np.arange(n_rows)
    idx_train, idx_temp, y_train, y_temp = train_test_split(
        idx, y, test_size=(val_ratio + test_ratio), random_state=seed, stratify=strat_arg
    )
    rel_test = test_ratio / (val_ratio + test_ratio)
    strat_temp = y_temp if np.min(np.bincount(y_temp)) >= 2 else None
    idx_val, idx_test = train_test_split(
        idx_temp, test_size=rel_test, random_state=seed, stratify=strat_temp
    )

    split_indices = {"train": idx_train, "val": idx_val, "test": idx_test}
    x_splits = {k: features.iloc[v].reset_index(drop=True) for k, v in split_indices.items()}
    y_splits = {k: y[v] for k, v in split_indices.items()}
    raw_splits = {k: raw_labels.iloc[v].reset_index(drop=True) for k, v in split_indices.items()}
    return x_splits, y_splits, raw_splits, "stratified"


def build_preprocessor(X_train: pd.DataFrame) -> Pipeline:
    """Create a leak-free sklearn preprocessing pipeline from training columns."""
    numeric_cols = list(X_train.select_dtypes(include=[np.number]).columns)
    categorical_cols = [c for c in X_train.columns if c not in numeric_cols]

    transformers: list[tuple[str, Pipeline, list[str]]] = []
    if numeric_cols:
        num_pipe = Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", RobustScaler()),
            ]
        )
        transformers.append(("num", num_pipe, numeric_cols))

    if categorical_cols:
        cat_pipe = Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="most_frequent")),
                (
                    "encoder",
                    OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1),
                ),
            ]
        )
        transformers.append(("cat", cat_pipe, categorical_cols))

    column_tf = ColumnTransformer(transformers=transformers, remainder="drop")
    return Pipeline(
        steps=[
            ("columns", column_tf),
            ("variance", VarianceThreshold(threshold=0.0)),
        ]
    )


def _extract_feature_names(
    preprocessor: Pipeline, input_columns: list[str]
) -> list[str]:
    """Resolve output feature names after ColumnTransformer and VarianceThreshold."""
    col_tf: ColumnTransformer = preprocessor.named_steps["columns"]
    ordered_cols: list[str] = []
    for _, _, cols in col_tf.transformers_:
        if isinstance(cols, list):
            ordered_cols.extend(cols)

    support = preprocessor.named_steps["variance"].get_support()
    if len(ordered_cols) == len(support):
        return [col for col, keep in zip(ordered_cols, support) if keep]
    return [f"f_{i}" for i in range(int(np.sum(support)))]


def prepare_dataset(
    input_path: Path = config.SAMPLE_FILE,
    label_column: str = config.LABEL_COLUMN,
    benign_label: str = config.BENIGN_LABEL,
    task_mode: str = "binary",
    split_strategy: str = "auto",
    drop_identifiers: bool = True,
    output_dir: Path = config.PREPROCESSED_DIR,
    seed: int = config.RANDOM_SEED,
    log_name: str = "data_preprocessing",
) -> dict[str, Any]:
    """Clean, split, transform, and save dataset splits and preprocessing artifacts."""
    ensure_dirs()
    set_seed(seed)
    output_dir.mkdir(parents=True, exist_ok=True)

    frame = load_table(input_path)
    if label_column not in frame.columns:
        raise KeyError(
            f"Label column '{label_column}' not found in {input_path}. "
            f"Available: {list(frame.columns)[:12]}"
        )

    initial_rows = len(frame)
    frame = frame.dropna(subset=[label_column]).copy()
    frame[label_column] = frame[label_column].astype(str).str.strip()

    # Drop duplicate rows and non-predictive flow identifiers
    frame = frame.drop_duplicates().reset_index(drop=True)
    duplicates_removed = initial_rows - len(frame)

    dropped_cols: list[str] = []
    if drop_identifiers:
        id_lookup = {c.lower() for c in config.DROP_IDENTIFIER_COLUMNS}
        dropped_cols = [c for c in frame.columns if c != label_column and c.lower() in id_lookup]
        if dropped_cols:
            frame = frame.drop(columns=dropped_cols)

    raw_labels = frame[label_column].copy()
    features = frame.drop(columns=[label_column]).copy()

    # Replace +/- inf with NaN so median imputation handles them cleanly
    numeric_cols = features.select_dtypes(include=[np.number]).columns
    if len(numeric_cols):
        features[numeric_cols] = features[numeric_cols].replace([np.inf, -np.inf], np.nan)

    # Drop columns that are 100% missing
    all_na_cols = [c for c in features.columns if features[c].isna().all()]
    if all_na_cols:
        features = features.drop(columns=all_na_cols)
        dropped_cols.extend(all_na_cols)

    y, class_names, label_encoder = encode_targets(raw_labels, task_mode, benign_label)

    x_splits, y_splits, raw_splits, used_strategy = split_dataset(
        features=features,
        y=y,
        raw_labels=raw_labels,
        strategy=split_strategy,
        train_ratio=config.TRAIN_RATIO,
        val_ratio=config.VALIDATION_RATIO,
        seed=seed,
    )

    preprocessor = build_preprocessor(x_splits["train"])
    x_train_arr = preprocessor.fit_transform(x_splits["train"])
    feature_names = _extract_feature_names(preprocessor, list(x_splits["train"].columns))

    transformed: dict[str, pd.DataFrame] = {}
    for split_name, split_df in x_splits.items():
        arr = x_train_arr if split_name == "train" else preprocessor.transform(split_df)
        transformed[split_name] = pd.DataFrame(arr, columns=feature_names)
        transformed[split_name].to_parquet(output_dir / f"X_{split_name}.parquet", index=False)

        label_df = pd.DataFrame(
            {"y": y_splits[split_name].astype(int), "raw_label": raw_splits[split_name].astype(str)}
        )
        label_df.to_parquet(output_dir / f"y_{split_name}.parquet", index=False)

    save_model(
        {"preprocessor": preprocessor, "label_encoder": label_encoder},
        output_dir / "preprocessor.joblib",
    )

    metadata = {
        "source_file": str(input_path),
        "label_column": label_column,
        "benign_label": str(benign_label),
        "task_mode": task_mode,
        "split_strategy": used_strategy,
        "seed": seed,
        "initial_rows": int(initial_rows),
        "cleaned_rows": int(len(frame)),
        "duplicates_or_invalid_removed": int(duplicates_removed),
        "dropped_columns": dropped_cols,
        "num_features": len(feature_names),
        "feature_names": feature_names,
        "class_names": {str(k): v for k, v in class_names.items()},
        "split_sizes": {k: int(len(v)) for k, v in transformed.items()},
        "split_attack_fractions": {
            k: round(float((y_splits[k] != 0).mean()), 4) if task_mode == "binary" else None
            for k in transformed
        },
        "output_dir": str(output_dir),
    }
    save_json(metadata, output_dir / "preprocessing_metadata.json")

    log_message(
        f"Prepared {input_path.name} ({task_mode}, {used_strategy}): "
        f"train={len(transformed['train']):,}, val={len(transformed['val']):,}, "
        f"test={len(transformed['test']):,}, features={len(feature_names)}",
        log_name=log_name,
    )
    return metadata


def load_prepared_data(
    prepared_dir: Path = config.PREPROCESSED_DIR,
) -> dict[str, Any]:
    """Load prepared train/val/test feature matrices, targets, and metadata."""
    meta_path = prepared_dir / "preprocessing_metadata.json"
    if not meta_path.exists():
        raise FileNotFoundError(
            f"Preprocessed data not found at {prepared_dir}. Run src/data_preprocessing.py first."
        )

    metadata = load_json(meta_path)
    bundle: dict[str, Any] = {"metadata": metadata}
    for split in ("train", "val", "test"):
        bundle[f"X_{split}"] = pd.read_parquet(prepared_dir / f"X_{split}.parquet")
        y_df = pd.read_parquet(prepared_dir / f"y_{split}.parquet")
        bundle[f"y_{split}"] = y_df["y"].to_numpy(dtype=int)
        bundle[f"raw_{split}"] = y_df["raw_label"]
    bundle["artifacts"] = load_model(prepared_dir / "preprocessor.joblib")
    return bundle


def main() -> int:
    parser = argparse.ArgumentParser(description="Preprocess an IoT traffic dataset.")
    parser.add_argument("--input", type=Path, default=config.SAMPLE_FILE)
    parser.add_argument("--label", default=config.LABEL_COLUMN)
    parser.add_argument("--benign", default=config.BENIGN_LABEL)
    parser.add_argument("--task", choices=config.TASK_MODES, default="binary")
    parser.add_argument(
        "--split-strategy", choices=("auto", "chronological", "stratified"), default="auto"
    )
    parser.add_argument("--keep-identifiers", action="store_true")
    parser.add_argument("--output-dir", type=Path, default=config.PREPROCESSED_DIR)
    parser.add_argument("--seed", type=int, default=config.RANDOM_SEED)
    args = parser.parse_args()

    try:
        prepare_dataset(
            input_path=args.input,
            label_column=args.label,
            benign_label=args.benign,
            task_mode=args.task,
            split_strategy=args.split_strategy,
            drop_identifiers=not args.keep_identifiers,
            output_dir=args.output_dir,
            seed=args.seed,
        )
    except FileNotFoundError as exc:
        print(exc)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
