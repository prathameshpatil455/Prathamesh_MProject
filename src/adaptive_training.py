"""Phase 6: Controlled adaptive retraining and model replacement.

Runs a dynamic traffic stream side-by-side through:
1. A fixed static AutoML model (no updates after deployment), and
2. An adaptive IDS monitored by ADWIN that triggers controlled retraining on
   a sliding recent buffer and promotes the challenger only if it outperforms
   the incumbent on the validation window.

Usage (from the project root):
    python src/adaptive_training.py --scenario sudden_drift --batch-size 250
"""

from __future__ import annotations

import argparse
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import config  # noqa: E402
from src.data_preprocessing import load_prepared_data  # noqa: E402
from src.drift_detection import ADWINDriftDetector  # noqa: E402
from src.evaluation import compute_classification_metrics  # noqa: E402
from src.model_selection import get_candidate_specs  # noqa: E402
from src.stream_simulator import DRIFT_SCENARIOS, StreamBatch, TrafficStreamSimulator  # noqa: E402
from src.utils import (  # noqa: E402
    ensure_dirs,
    load_model,
    log_message,
    save_csv,
    save_json,
    save_model,
    set_seed,
)


@dataclass
class BatchStepOutcome:
    """Per-batch telemetry plus sample-level predictions for live dashboards."""

    metrics: dict[str, Any]
    y_true: np.ndarray
    static_pred: np.ndarray
    adaptive_pred: np.ndarray
    adaptive_conf: np.ndarray
    raw_labels: pd.Series
    drift_event: dict[str, Any] | None = None


class _AlignedEstimator:
    """Wrap an estimator trained on a class subset so labels and proba columns stay aligned."""

    def __init__(self, estimator: Any, fit_classes: np.ndarray, all_classes: list[int]) -> None:
        self.estimator = estimator
        self.fit_classes = np.asarray(fit_classes, dtype=int)
        self.all_classes = list(all_classes)
        self._col_indices = [self.all_classes.index(int(c)) for c in self.fit_classes]

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        raw = np.asarray(self.estimator.predict(X), dtype=int)
        return self.fit_classes[raw]

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        probs = self.estimator.predict_proba(X)
        full = np.zeros((len(X), len(self.all_classes)), dtype=float)
        full[:, self._col_indices] = probs
        return full


class AdaptiveIDSRunner:
    """Stateful stream processor comparing Static IDS vs ADWIN-Adaptive IDS."""

    def __init__(
        self,
        initial_model: Any,
        initial_model_name: str,
        class_names: dict[str, str],
        feature_names: list[str],
        adwin_delta: float = config.ADWIN_DELTA,
        retrain_buffer_size: int = config.RETRAIN_BUFFER_SIZE,
        retrain_val_window: int = config.RETRAIN_VALIDATION_WINDOW,
        candidates: list[str] | None = None,
        seed: int = config.RANDOM_SEED,
        min_retrain_samples: int = 200,
    ) -> None:
        self.static_model = initial_model
        self.static_model_name = initial_model_name
        self.active_model = initial_model
        self.active_model_name = initial_model_name
        self.class_names = class_names
        self.feature_names = feature_names

        self.detector = ADWINDriftDetector(delta=adwin_delta, cooldown_batches=1)
        self.retrain_buffer_size = max(300, int(retrain_buffer_size))
        self.retrain_val_window = max(60, int(retrain_val_window))
        self.candidates = candidates or list(config.CANDIDATE_MODELS)
        self.seed = seed
        self.min_retrain_samples = min_retrain_samples

        self._buffer_X: list[pd.DataFrame] = []
        self._buffer_y: list[np.ndarray] = []
        self._buffer_rows = 0

        self.history: list[dict[str, Any]] = []
        self.drift_events: list[dict[str, Any]] = []
        self.model_switch_history: list[dict[str, Any]] = []
        self.y_true_all: list[np.ndarray] = []
        self.static_pred_all: list[np.ndarray] = []
        self.adaptive_pred_all: list[np.ndarray] = []
        self.static_proba_all: list[np.ndarray] = []
        self.adaptive_proba_all: list[np.ndarray] = []

    def _append_buffer(self, X_batch: pd.DataFrame, y_batch: np.ndarray) -> None:
        self._buffer_X.append(X_batch)
        self._buffer_y.append(y_batch)
        self._buffer_rows += len(X_batch)

        while self._buffer_rows > self.retrain_buffer_size and len(self._buffer_X) > 1:
            dropped = self._buffer_X.pop(0)
            self._buffer_y.pop(0)
            self._buffer_rows -= len(dropped)

    def _get_buffer_arrays(self) -> tuple[pd.DataFrame, np.ndarray]:
        X_buf = pd.concat(self._buffer_X, ignore_index=True)
        y_buf = np.concatenate(self._buffer_y)
        if len(X_buf) > self.retrain_buffer_size:
            X_buf = X_buf.iloc[-self.retrain_buffer_size :].reset_index(drop=True)
            y_buf = y_buf[-self.retrain_buffer_size :]
        return X_buf, y_buf

    def _attempt_retrain(self, batch_id: int) -> dict[str, Any]:
        """Train challenger models on recent buffer and promote only if better."""
        X_buf, y_buf = self._get_buffer_arrays()
        if len(X_buf) < self.min_retrain_samples or len(np.unique(y_buf)) < 2:
            return {
                "batch_id": batch_id,
                "replaced": False,
                "reason": "insufficient_buffer_or_classes",
                "buffer_size": int(len(X_buf)),
                "incumbent_model": self.active_model_name,
            }

        val_size = min(self.retrain_val_window, max(50, int(len(X_buf) * 0.25)))
        train_end = len(X_buf) - val_size
        X_tr, y_tr = X_buf.iloc[:train_end], y_buf[:train_end]
        X_va, y_va = X_buf.iloc[train_end:], y_buf[train_end:]

        if len(np.unique(y_tr)) < 2 or len(np.unique(y_va)) < 2:
            return {
                "batch_id": batch_id,
                "replaced": False,
                "reason": "single_class_split",
                "buffer_size": int(len(X_buf)),
                "incumbent_model": self.active_model_name,
            }

        num_classes = len(np.unique(y_tr))
        avg = "binary" if num_classes <= 2 and set(np.unique(y_buf)).issubset({0, 1}) else "weighted"
        inc_pred = self.active_model.predict(X_va)
        inc_f1 = float(f1_score(y_va, inc_pred, average=avg, zero_division=0))
        inc_acc = float(accuracy_score(y_va, inc_pred))

        t0 = time.perf_counter()
        specs = get_candidate_specs(seed=self.seed + batch_id, num_classes=num_classes)
        best_name = None
        best_model = None
        best_f1 = -1.0
        best_acc = -1.0
        candidate_leaderboard: list[dict[str, Any]] = []

        # Ensure contiguous 0..K-1 labels during fit and keep proba columns aligned
        all_class_ids = sorted(int(k) for k in self.class_names)
        unique_tr = np.unique(y_tr)
        needs_align = not np.array_equal(unique_tr, np.arange(len(all_class_ids)))
        label_map = {int(c): i for i, c in enumerate(unique_tr)}
        y_tr_fit = np.array([label_map[int(v)] for v in y_tr])

        for name in self.candidates:
            if name not in specs:
                continue
            est, _ = specs[name]
            est.fit(X_tr, y_tr_fit)
            wrapped = _AlignedEstimator(est, unique_tr, all_class_ids) if needs_align else est
            va_pred = wrapped.predict(X_va)
            va_f1 = float(f1_score(y_va, va_pred, average=avg, zero_division=0))
            va_acc = float(accuracy_score(y_va, va_pred))
            candidate_leaderboard.append({
                "model": name,
                "validation_f1": round(va_f1, 4),
                "validation_accuracy": round(va_acc, 4),
            })
            if (va_f1, va_acc) > (best_f1, best_acc):
                best_f1 = va_f1
                best_acc = va_acc
                best_name = name
                best_model = wrapped

        retrain_ms = (time.perf_counter() - t0) * 1000.0
        prev_model_name = self.active_model_name
        replaced = (
            best_model is not None
            and ((best_f1 > inc_f1 + 1e-4) or (best_f1 >= inc_f1 - 1e-4 and best_acc > inc_acc))
        )

        if replaced and best_model is not None and best_name is not None:
            self.active_model = best_model
            self.active_model_name = best_name
            self.detector.reset()
            self.model_switch_history.append({
                "batch_id": int(batch_id),
                "old_model": prev_model_name,
                "new_model": best_name,
                "reason": "challenger_outperformed_incumbent_on_recent_validation_window",
                "old_validation_f1": round(inc_f1, 4),
                "new_validation_f1": round(best_f1, 4),
                "old_validation_accuracy": round(inc_acc, 4),
                "new_validation_accuracy": round(best_acc, 4),
            })

        return {
            "batch_id": int(batch_id),
            "buffer_size": int(len(X_buf)),
            "val_window": int(len(X_va)),
            "incumbent_model": prev_model_name,
            "incumbent_val_f1": round(inc_f1, 4),
            "incumbent_val_acc": round(inc_acc, 4),
            "challenger_model": best_name,
            "challenger_val_f1": round(best_f1, 4),
            "challenger_val_acc": round(best_acc, 4),
            "candidate_leaderboard": candidate_leaderboard,
            "replaced": bool(replaced),
            "reason": ("challenger_outperformed_incumbent" if replaced else "challenger_did_not_improve_incumbent"),
            "old_model": prev_model_name,
            "new_model": best_name if replaced else prev_model_name,
            "retrain_ms": round(retrain_ms, 2),
        }

    def step_batch(self, batch: StreamBatch) -> BatchStepOutcome:
        """Process a single incoming traffic batch and update drift/adaptation state."""
        t0 = time.perf_counter()
        static_pred = self.static_model.predict(batch.X)
        static_proba = (
            self.static_model.predict_proba(batch.X)
            if hasattr(self.static_model, "predict_proba")
            else None
        )

        adaptive_pred = self.active_model.predict(batch.X)
        adaptive_proba = (
            self.active_model.predict_proba(batch.X)
            if hasattr(self.active_model, "predict_proba")
            else None
        )
        inference_ms = (time.perf_counter() - t0) * 1000.0

        adaptive_conf = (
            adaptive_proba.max(axis=1)
            if adaptive_proba is not None
            else np.ones(len(batch.X), dtype=float)
        )

        self.y_true_all.append(batch.y)
        self.static_pred_all.append(static_pred)
        self.adaptive_pred_all.append(adaptive_pred)
        if static_proba is not None:
            self.static_proba_all.append(static_proba)
        if adaptive_proba is not None:
            self.adaptive_proba_all.append(adaptive_proba)

        static_acc = float(accuracy_score(batch.y, static_pred))
        adaptive_acc = float(accuracy_score(batch.y, adaptive_pred))
        avg = "binary" if len(self.class_names) <= 2 else "weighted"
        static_f1 = float(f1_score(batch.y, static_pred, average=avg, zero_division=0))
        adaptive_f1 = float(f1_score(batch.y, adaptive_pred, average=avg, zero_division=0))

        self._append_buffer(batch.X, batch.y)
        drift_res = self.detector.update_batch(batch.y, adaptive_pred, batch.batch_id)

        drift_event: dict[str, Any] | None = None
        replaced = False
        retrain_ms = 0.0
        if drift_res.drift_detected:
            drift_event = self._attempt_retrain(batch.batch_id)
            drift_event["adwin_estimation"] = drift_res.adwin_estimation
            drift_event["batch_error_rate"] = drift_res.batch_error_rate
            replaced = bool(drift_event.get("replaced", False))
            retrain_ms = float(drift_event.get("retrain_ms", 0.0))
            self.drift_events.append(drift_event)

        metrics = {
            "batch_id": batch.batch_id,
            "rows": int(len(batch.X)),
            "samples_seen": drift_res.samples_seen,
            "regime": batch.regime,
            "drift_active": batch.drift_active,
            "expected_drift_event": batch.expected_drift_event,
            "expected_drift_id": batch.expected_drift_id,
            "static_accuracy": round(static_acc, 4),
            "adaptive_accuracy": round(adaptive_acc, 4),
            "static_f1": round(static_f1, 4),
            "adaptive_f1": round(adaptive_f1, 4),
            "adwin_estimation": drift_res.adwin_estimation,
            "adwin_width": drift_res.adwin_width,
            "drift_detected": drift_res.drift_detected,
            "model_replaced": replaced,
            "active_model": self.active_model_name,
            "inference_ms": round(inference_ms, 2),
            "retrain_ms": round(retrain_ms, 2),
        }
        self.history.append(metrics)

        return BatchStepOutcome(
            metrics=metrics,
            y_true=batch.y,
            static_pred=static_pred,
            adaptive_pred=adaptive_pred,
            adaptive_conf=adaptive_conf,
            raw_labels=batch.raw_labels,
            drift_event=drift_event,
        )

    def summarize(self) -> dict[str, Any]:
        """Compute aggregate static vs adaptive stream metrics."""
        y_all = np.concatenate(self.y_true_all)
        s_pred = np.concatenate(self.static_pred_all)
        a_pred = np.concatenate(self.adaptive_pred_all)
        s_proba = np.concatenate(self.static_proba_all) if self.static_proba_all else None
        a_proba = np.concatenate(self.adaptive_proba_all) if self.adaptive_proba_all else None

        static_metrics = compute_classification_metrics(y_all, s_pred, s_proba, self.class_names)
        adaptive_metrics = compute_classification_metrics(y_all, a_pred, a_proba, self.class_names)

        expected = [int(row["batch_id"]) for row in self.history if row.get("expected_drift_event")]
        detected = [int(event["batch_id"]) for event in self.drift_events]
        unused = list(detected)
        event_details = []
        for expected_batch in expected:
            later_expected = [v for v in expected if v > expected_batch]
            next_expected = min(later_expected) if later_expected else None
            eligible = [v for v in unused if v >= expected_batch and (next_expected is None or v < next_expected)]
            found = min(eligible) if eligible else None
            if found is not None:
                unused.remove(found)
            event_details.append({
                "expected_batch": expected_batch,
                "detected_batch": found,
                "detection_delay_batches": found - expected_batch if found is not None else None,
            })
        drift_evaluation = {
            "expected_drift_events": len(expected),
            "matched_events": sum(x["detected_batch"] is not None for x in event_details),
            "missed_expected_events": sum(x["detected_batch"] is None for x in event_details),
            "detections_outside_expected_windows": len(unused),
            "event_details": event_details,
        }

        return {
            "total_batches": len(self.history),
            "total_samples": int(len(y_all)),
            "initial_model": self.static_model_name,
            "final_active_model": self.active_model_name,
            "num_drift_detections": len(self.drift_events),
            "num_model_replacements": sum(1 for e in self.drift_events if e.get("replaced")),
            "model_switch_history": self.model_switch_history,
            "drift_detection_evaluation": drift_evaluation,
            "static_stream_metrics": static_metrics,
            "adaptive_stream_metrics": adaptive_metrics,
            "drift_events": self.drift_events,
        }


def run_adaptive_pipeline(
    prepared_dir: Path = config.PREPROCESSED_DIR,
    automl_model_path: Path = config.AUTOML_MODEL_FILE,
    scenario: str = "sudden_drift",
    batch_size: int = config.STREAM_BATCH_SIZE,
    adwin_delta: float = config.ADWIN_DELTA,
    repeat_stream: int = 1,
    seed: int = config.RANDOM_SEED,
    log_name: str = "adaptive_training",
    randomize_chunks: bool = False,
) -> dict[str, Any]:
    """Execute the full Phase 5 & 6 adaptive IDS simulation and persist outputs."""
    ensure_dirs()
    set_seed(seed)

    data = load_prepared_data(prepared_dir)
    if not automl_model_path.exists():
        raise FileNotFoundError(
            f"AutoML model not found at {automl_model_path}. Run src/model_selection.py first."
        )
    bundle = load_model(automl_model_path)

    # Auto-scale batch size when running on small stand-in datasets so >= 8 batches exist
    effective_batch = min(batch_size, max(100, (len(data["X_test"]) * repeat_stream) // 10))
    simulator = TrafficStreamSimulator(
        X=data["X_test"],
        y=data["y_test"],
        raw_labels=data["raw_test"],
        batch_size=effective_batch,
        scenario=scenario,
        seed=seed,
        repeat_stream=repeat_stream,
        randomize_chunks=randomize_chunks,
    )

    runner = AdaptiveIDSRunner(
        initial_model=bundle["model"],
        initial_model_name=bundle["model_name"],
        class_names=data["metadata"]["class_names"],
        feature_names=bundle["feature_names"],
        adwin_delta=adwin_delta,
        seed=seed,
    )

    for batch in simulator:
        outcome = runner.step_batch(batch)
        m = outcome.metrics
        log_message(
            f"Batch {m['batch_id']:>2}/{len(simulator)} [{m['regime']}]: "
            f"static_acc={m['static_accuracy']:.3f}, adaptive_acc={m['adaptive_accuracy']:.3f}, "
            f"drift={m['drift_detected']}, replaced={m['model_replaced']}",
            log_name=log_name,
        )

    summary = runner.summarize()
    summary["scenario"] = scenario
    summary["batch_size"] = effective_batch
    summary["adwin_delta"] = adwin_delta

    save_csv(pd.DataFrame(runner.history), config.RESULTS_DIR / "adaptive_stream_history.csv")
    save_json(summary, config.RESULTS_DIR / "adaptive_summary.json")
    save_model(
        {
            "model": runner.active_model,
            "model_name": runner.active_model_name,
            "feature_names": bundle["feature_names"],
            "class_names": data["metadata"]["class_names"],
        },
        config.ADAPTIVE_MODEL_FILE,
    )

    log_message(
        f"Adaptive summary ({scenario}): static_acc={summary['static_stream_metrics']['accuracy']:.4f} -> "
        f"adaptive_acc={summary['adaptive_stream_metrics']['accuracy']:.4f} | "
        f"drifts={summary['num_drift_detections']}, replacements={summary['num_model_replacements']}",
        log_name=log_name,
    )
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description="Run ADWIN drift detection & adaptive IDS retraining.")
    parser.add_argument("--prepared-dir", type=Path, default=config.PREPROCESSED_DIR)
    parser.add_argument("--automl-model", type=Path, default=config.AUTOML_MODEL_FILE)
    parser.add_argument("--scenario", choices=DRIFT_SCENARIOS, default="sudden_drift")
    parser.add_argument("--batch-size", type=int, default=config.STREAM_BATCH_SIZE)
    parser.add_argument("--adwin-delta", type=float, default=config.ADWIN_DELTA)
    parser.add_argument("--repeat", type=int, default=1)
    parser.add_argument("--seed", type=int, default=config.RANDOM_SEED)
    parser.add_argument("--randomize-chunks", action="store_true")
    args = parser.parse_args()

    try:
        run_adaptive_pipeline(
            prepared_dir=args.prepared_dir,
            automl_model_path=args.automl_model,
            scenario=args.scenario,
            batch_size=args.batch_size,
            adwin_delta=args.adwin_delta,
            repeat_stream=args.repeat,
            seed=args.seed,
            randomize_chunks=args.randomize_chunks,
        )
    except FileNotFoundError as exc:
        print(exc)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
