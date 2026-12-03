"""Phase 5: Dynamic IoT network traffic stream simulator.

Streams preprocessed traffic in fixed-size batches and supports multiple
concept-drift regimes (natural order, sudden drift, gradual drift, and unseen
attack waves) for evaluating ADWIN drift detection and adaptive retraining.

Usage (from the project root):
    python src/stream_simulator.py --scenario sudden_drift --batch-size 500
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import config  # noqa: E402
from src.data_preprocessing import load_prepared_data  # noqa: E402
from src.utils import log_message  # noqa: E402

DRIFT_SCENARIOS = ("natural", "sudden_drift", "gradual_drift", "unseen_attack")


@dataclass
class StreamBatch:
    """Single mini-batch emitted by TrafficStreamSimulator."""

    batch_id: int
    start_idx: int
    end_idx: int
    X: pd.DataFrame
    y: np.ndarray
    raw_labels: pd.Series
    drift_active: bool
    drift_intensity: float
    regime: str


def _apply_concept_shift(
    X_batch: pd.DataFrame,
    y_batch: np.ndarray,
    intensity: float,
    rng: np.random.Generator,
    shift_cols: list[str],
) -> pd.DataFrame:
    """Apply a reproducible feature-regime shift simulating new IoT traffic patterns.

    Under new device firmware or evolving attack payloads, feature scales and
    pairings shift relative to the original training distribution while labels
    continue to reflect benign vs malicious ground truth.
    """
    if intensity <= 0.0 or X_batch.empty or not shift_cols:
        return X_batch

    shifted = X_batch.copy()
    mask = rng.random(len(shifted)) < intensity
    if not mask.any():
        return shifted

    attack_mask = mask & (y_batch != 0)
    benign_mask = mask & (y_batch == 0)

    # Shift top informative features differently for evolving attack vs benign flows
    for idx, col in enumerate(shift_cols):
        direction = 1.0 if idx % 2 == 0 else -1.0
        if attack_mask.any():
            shifted.loc[attack_mask, col] = (
                shifted.loc[attack_mask, col] * -0.85 + direction * (2.2 + 0.3 * idx)
            )
        if benign_mask.any():
            shifted.loc[benign_mask, col] = (
                shifted.loc[benign_mask, col] * 0.65 - direction * 0.45
            )
    return shifted


class TrafficStreamSimulator:
    """Iterate over preprocessed traffic in batches with optional drift regimes."""

    def __init__(
        self,
        X: pd.DataFrame,
        y: np.ndarray,
        raw_labels: pd.Series | None = None,
        batch_size: int = config.STREAM_BATCH_SIZE,
        scenario: str = "sudden_drift",
        drift_start_fraction: float = 0.35,
        seed: int = config.RANDOM_SEED,
        repeat_stream: int = 1,
    ) -> None:
        if scenario not in DRIFT_SCENARIOS:
            raise ValueError(f"Unknown scenario '{scenario}'. Choose from {DRIFT_SCENARIOS}.")
        self.batch_size = max(50, int(batch_size))
        self.scenario = scenario
        self.drift_start_fraction = drift_start_fraction
        self.seed = seed
        self.rng = np.random.default_rng(seed)

        if repeat_stream > 1:
            X = pd.concat([X] * repeat_stream, ignore_index=True)
            y = np.tile(y, repeat_stream)
            if raw_labels is not None:
                raw_labels = pd.concat([raw_labels] * repeat_stream, ignore_index=True)

        if raw_labels is None:
            raw_labels = pd.Series([str(v) for v in y], index=X.index)

        self.X, self.y, self.raw_labels = self._order_stream(
            X.reset_index(drop=True), np.asarray(y, dtype=int), raw_labels.reset_index(drop=True)
        )
        # Choose highest-variance columns for realistic covariate/pattern drift
        variances = self.X.var(numeric_only=True).sort_values(ascending=False)
        self.shift_cols = list(variances.index[: min(6, len(variances))])
        self.total_rows = len(self.X)
        self.total_batches = int(np.ceil(self.total_rows / self.batch_size))

    def _order_stream(
        self,
        X: pd.DataFrame,
        y: np.ndarray,
        raw_labels: pd.Series,
    ) -> tuple[pd.DataFrame, np.ndarray, pd.Series]:
        """Reorder stream when simulating unseen attack waves across raw labels."""
        if self.scenario != "unseen_attack":
            return X, y, raw_labels

        attack_counts = raw_labels[y != 0].value_counts()
        if len(attack_counts) <= 1:
            return X, y, raw_labels

        # Hold rare/secondary attack families for the second half of the stream
        later_attacks = set(attack_counts.index[len(attack_counts) // 2 :])
        is_later = (y != 0) & raw_labels.isin(later_attacks)
        early_idx = np.where(~is_later)[0]
        later_idx = np.where(is_later)[0]
        order = np.concatenate([early_idx, later_idx])
        return (
            X.iloc[order].reset_index(drop=True),
            y[order],
            raw_labels.iloc[order].reset_index(drop=True),
        )

    def __len__(self) -> int:
        return self.total_batches

    def __iter__(self) -> Iterator[StreamBatch]:
        drift_start_batch = max(1, int(self.total_batches * self.drift_start_fraction))
        gradual_end_batch = max(drift_start_batch + 1, int(self.total_batches * 0.70))

        for batch_id, start in enumerate(range(0, self.total_rows, self.batch_size), start=1):
            end = min(start + self.batch_size, self.total_rows)
            X_b = self.X.iloc[start:end].reset_index(drop=True)
            y_b = self.y[start:end]
            raw_b = self.raw_labels.iloc[start:end].reset_index(drop=True)

            intensity = 0.0
            regime = "Normal / Stationary"
            if self.scenario == "sudden_drift" and batch_id >= drift_start_batch:
                intensity = 1.0
                regime = "Sudden Concept Drift"
            elif self.scenario == "gradual_drift" and batch_id >= drift_start_batch:
                progress = (batch_id - drift_start_batch + 1) / (
                    gradual_end_batch - drift_start_batch + 1
                )
                intensity = float(min(1.0, max(0.15, progress)))
                regime = f"Gradual Drift ({intensity:.0%})"
            elif self.scenario == "unseen_attack" and batch_id >= drift_start_batch:
                # Apply moderate feature perturbation if dataset only had one raw attack type
                if self.raw_labels[self.y != 0].nunique() <= 1:
                    intensity = 1.0
                regime = "New Attack Wave"

            if intensity > 0.0:
                X_b = _apply_concept_shift(X_b, y_b, intensity, self.rng, self.shift_cols)

            yield StreamBatch(
                batch_id=batch_id,
                start_idx=start,
                end_idx=end,
                X=X_b,
                y=y_b,
                raw_labels=raw_b,
                drift_active=(intensity > 0.0 or (self.scenario == "unseen_attack" and batch_id >= drift_start_batch)),
                drift_intensity=round(intensity, 3),
                regime=regime,
            )


def main() -> int:
    parser = argparse.ArgumentParser(description="Inspect simulated traffic stream batches.")
    parser.add_argument("--prepared-dir", type=Path, default=config.PREPROCESSED_DIR)
    parser.add_argument("--scenario", choices=DRIFT_SCENARIOS, default="sudden_drift")
    parser.add_argument("--batch-size", type=int, default=config.STREAM_BATCH_SIZE)
    parser.add_argument("--repeat", type=int, default=1)
    args = parser.parse_args()

    try:
        data = load_prepared_data(args.prepared_dir)
    except FileNotFoundError as exc:
        print(exc)
        return 1

    sim = TrafficStreamSimulator(
        X=data["X_test"],
        y=data["y_test"],
        raw_labels=data["raw_test"],
        batch_size=args.batch_size,
        scenario=args.scenario,
        repeat_stream=args.repeat,
    )
    log_message(
        f"Stream ready ({args.scenario}): {sim.total_rows:,} rows across {len(sim)} batches",
        log_name="stream_simulator",
    )
    for batch in sim:
        print(
            f"Batch {batch.batch_id:>2}/{len(sim)}: rows={len(batch.X)}, "
            f"attack_frac={(batch.y != 0).mean():.2%}, regime={batch.regime}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
