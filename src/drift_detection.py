"""Phase 5: ADWIN concept-drift detection wrapper using River.

Monitors the active IDS prediction error stream (0 = correct, 1 = error) and
signals when ADWIN detects a statistically significant increase in error rate.

Usage (from the project root):
    python src/drift_detection.py --delta 0.002
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from river.drift import ADWIN

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import config  # noqa: E402
from src.utils import log_message  # noqa: E402


@dataclass
class DriftCheckResult:
    """Telemetry returned after feeding one traffic batch to ADWIN."""

    batch_id: int
    samples_seen: int
    batch_error_rate: float
    adwin_estimation: float
    adwin_width: int
    drift_detected: bool
    drift_sample_offset: int | None


class ADWINDriftDetector:
    """Stateful ADWIN monitor over binary classification errors."""

    def __init__(
        self,
        delta: float = config.ADWIN_DELTA,
        cooldown_batches: int = 1,
    ) -> None:
        self.delta = float(delta)
        self.cooldown_batches = max(0, int(cooldown_batches))
        self.adwin = ADWIN(delta=self.delta)
        self.samples_seen = 0
        self.last_drift_batch: int | None = None

    def reset(self) -> None:
        """Reset ADWIN state after a model replacement so old errors clear."""
        self.adwin = ADWIN(delta=self.delta)

    def update_batch(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray,
        batch_id: int,
    ) -> DriftCheckResult:
        """Feed sample-wise prediction errors into ADWIN and check for drift."""
        errors = (np.asarray(y_true) != np.asarray(y_pred)).astype(float)
        drift_detected = False
        drift_offset: int | None = None

        in_cooldown = (
            self.last_drift_batch is not None
            and (batch_id - self.last_drift_batch) <= self.cooldown_batches
        )

        for idx, err in enumerate(errors):
            self.adwin.update(float(err))
            self.samples_seen += 1
            if self.adwin.drift_detected and not in_cooldown and not drift_detected:
                drift_detected = True
                drift_offset = idx
                self.last_drift_batch = batch_id

        return DriftCheckResult(
            batch_id=batch_id,
            samples_seen=self.samples_seen,
            batch_error_rate=round(float(errors.mean()), 6) if len(errors) else 0.0,
            adwin_estimation=round(float(self.adwin.estimation), 6),
            adwin_width=int(self.adwin.width),
            drift_detected=drift_detected,
            drift_sample_offset=drift_offset,
        )


def main() -> int:
    parser = argparse.ArgumentParser(description="Smoke-test ADWIN drift detection on synthetic errors.")
    parser.add_argument("--delta", type=float, default=config.ADWIN_DELTA)
    args = parser.parse_args()

    rng = np.random.default_rng(config.RANDOM_SEED)
    detector = ADWINDriftDetector(delta=args.delta)
    for batch_id in range(1, 11):
        err_prob = 0.03 if batch_id <= 4 else 0.35
        y_true = np.zeros(500, dtype=int)
        y_pred = (rng.random(500) < err_prob).astype(int)
        res = detector.update_batch(y_true, y_pred, batch_id)
        log_message(
            f"Batch {batch_id}: err={res.batch_error_rate:.3f}, "
            f"est={res.adwin_estimation:.3f}, drift={res.drift_detected}",
            log_name="drift_detection",
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
