"""Phase 8: Real-Time Adaptive IoT IDS Dashboard (Streamlit).

Interactive console for demonstrating data profiling, AutoML model selection,
live network traffic streaming, ADWIN concept-drift detection, and controlled
adaptive retraining in real time.

Usage (from the project root):
    streamlit run dashboard/app.py
"""

from __future__ import annotations

import sys
import time
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import config  # noqa: E402
from src.adaptive_training import AdaptiveIDSRunner  # noqa: E402
from src.baseline import train_baseline  # noqa: E402
from src.data_preprocessing import load_prepared_data, prepare_dataset  # noqa: E402
from src.evaluation import compute_classification_metrics  # noqa: E402
from src.model_selection import run_automl  # noqa: E402
from src.stream_simulator import DRIFT_SCENARIOS, TrafficStreamSimulator  # noqa: E402
from src.utils import ensure_dirs, load_json, load_model, save_csv, save_json, save_model  # noqa: E402

st.set_page_config(
    page_title="Adaptive IoT IDS — AutoML + ADWIN",
    page_icon="🛡️",
    layout="wide",
)

DATASET_PRESETS: dict[str, dict[str, str]] = {
    "CICIoT2023 Sample (Parquet)": {
        "path": str(config.SAMPLE_FILE),
        "label": config.LABEL_COLUMN,
        "benign": config.BENIGN_LABEL,
    },
    "CICIDS2017 Sample (56.6k flows, 7 classes)": {
        "path": str(config.ORIGINAL_IDS_REPO / "data" / "CICIDS2017_sample.csv"),
        "label": "Label",
        "benign": "BENIGN",
    },
    "IoTID20 Multiclass (31.2k flows, 5 classes)": {
        "path": str(config.ORIGINAL_IDS_REPO / "data" / "IoT_2020_multi_0.05.csv"),
        "label": "Label",
        "benign": "0",
    },
    "IoTID20 Binary Stand-in (6.2k flows)": {
        "path": str(config.AUTOML_REFERENCE_REPO / "Data" / "IoT_2020_b_0.01.csv"),
        "label": "Label",
        "benign": "0",
    },
}


def _available_presets() -> dict[str, dict[str, str]]:
    return {
        name: cfg for name, cfg in DATASET_PRESETS.items() if Path(cfg["path"]).exists()
    }


def _load_optional_json(path: Path) -> dict[str, Any] | None:
    return load_json(path) if path.exists() else None


def _build_stream_figure(history_df: pd.DataFrame) -> plt.Figure:
    """Create dual-panel matplotlib chart for live accuracy and ADWIN estimation."""
    fig, (ax1, ax2) = plt.subplots(
        2, 1, figsize=(10, 5.2), sharex=True, gridspec_kw={"height_ratios": [2.2, 1.0]}
    )

    ax1.plot(
        history_df["batch_id"],
        history_df["static_accuracy"] * 100.0,
        label="Static AutoML Model (%)",
        color="#D9534F",
        linestyle="--",
        linewidth=2.0,
        marker="o",
        markersize=4,
    )
    ax1.plot(
        history_df["batch_id"],
        history_df["adaptive_accuracy"] * 100.0,
        label="Adaptive IDS — AutoML + ADWIN (%)",
        color="#1E8449",
        linewidth=2.4,
        marker="o",
        markersize=4,
    )

    drift_rows = history_df[history_df["drift_detected"]]
    expected_rows = history_df[history_df["expected_drift_event"]]
    replace_rows = history_df[history_df["model_replaced"]]

    for i, b_id in enumerate(drift_rows["batch_id"]):
        ax1.axvline(
            b_id,
            color="#E67E22",
            linestyle=":",
            linewidth=1.6,
            label="ADWIN Drift Alert" if i == 0 else None,
        )
    for i, b_id in enumerate(expected_rows["batch_id"]):
        ax1.axvline(
            b_id, color="#7D3C98", linestyle="--", linewidth=1.2,
            label="Expected Drift Onset" if i == 0 else None,
        )
    for i, b_id in enumerate(replace_rows["batch_id"]):
        ax1.axvline(
            b_id,
            color="#2E86C1",
            linestyle="-.",
            linewidth=1.5,
            label="Controlled Model Replacement" if i == 0 else None,
        )

    ax1.set_ylim(0, 105)
    ax1.set_ylabel("Accuracy (%)")
    ax1.set_title("Real-Time Detection Accuracy: Static vs. Adaptive IDS")
    ax1.grid(alpha=0.25)
    ax1.legend(loc="lower left", fontsize=8)

    ax2.plot(
        history_df["batch_id"],
        history_df["adwin_estimation"],
        color="#8E44AD",
        linewidth=1.8,
        label="ADWIN Moving Error Rate",
    )
    ax2.fill_between(
        history_df["batch_id"],
        history_df["adwin_estimation"],
        alpha=0.18,
        color="#8E44AD",
    )
    ax2.set_xlabel("Incoming Traffic Batch #")
    ax2.set_ylabel("Error Est.")
    ax2.grid(alpha=0.25)
    ax2.legend(loc="upper left", fontsize=8)

    fig.tight_layout()
    return fig


def _build_cm_figure(
    y_true: np.ndarray,
    static_pred: np.ndarray,
    adaptive_pred: np.ndarray,
    class_names: dict[str, str],
) -> plt.Figure:
    labels = sorted(int(v) for v in np.unique(np.concatenate([y_true, static_pred, adaptive_pred])))
    tick_names = [str(class_names.get(str(l), l))[:16] for l in labels]
    static_m = compute_classification_metrics(y_true, static_pred, class_names=class_names)
    adaptive_m = compute_classification_metrics(y_true, adaptive_pred, class_names=class_names)

    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.0))
    for ax, title, metrics_dict, cmap in (
        (axes[0], f"Static Model (Acc {static_m['accuracy']:.2%})", static_m, "Reds"),
        (axes[1], f"Adaptive Model (Acc {adaptive_m['accuracy']:.2%})", adaptive_m, "Greens"),
    ):
        cm = np.asarray(metrics_dict["confusion_matrix"])
        sns.heatmap(
            cm,
            annot=True,
            fmt="d",
            cmap=cmap,
            xticklabels=tick_names,
            yticklabels=tick_names,
            cbar=False,
            ax=ax,
        )
        ax.set_title(title)
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Actual")
    fig.tight_layout()
    return fig


def _init_stream_state(
    scenario: str,
    batch_size: int,
    adwin_delta: float,
    repeat_stream: int,
    randomize_chunks: bool = False,
) -> None:
    """Create or reset the live simulator + AdaptiveIDSRunner in session_state."""
    data = load_prepared_data(config.PREPROCESSED_DIR)
    automl_bundle = load_model(config.AUTOML_MODEL_FILE)

    sim = TrafficStreamSimulator(
        X=data["X_test"],
        y=data["y_test"],
        raw_labels=data["raw_test"],
        batch_size=batch_size,
        scenario=scenario,
        seed=config.RANDOM_SEED,
        repeat_stream=repeat_stream,
        randomize_chunks=randomize_chunks,
    )
    runner = AdaptiveIDSRunner(
        initial_model=automl_bundle["model"],
        initial_model_name=automl_bundle["model_name"],
        class_names=data["metadata"]["class_names"],
        feature_names=automl_bundle["feature_names"],
        adwin_delta=adwin_delta,
        seed=config.RANDOM_SEED,
    )
    st.session_state["stream_batches"] = list(sim)
    st.session_state["stream_cursor"] = 0
    st.session_state["stream_runner"] = runner
    st.session_state["latest_flows"] = pd.DataFrame()
    st.session_state["stream_config"] = (scenario, batch_size, adwin_delta, repeat_stream, randomize_chunks)


def _format_flow_table(outcome: Any, class_names: dict[str, str]) -> pd.DataFrame:
    """Build a human-readable recent flow inspection table from the latest batch."""
    n_show = min(15, len(outcome.y_true))
    rows = []
    start_flow = outcome.metrics["samples_seen"] - len(outcome.y_true) + 1
    for i in range(n_show):
        yt = int(outcome.y_true[i])
        sp = int(outcome.static_pred[i])
        ap = int(outcome.adaptive_pred[i])
        true_lbl = str(class_names.get(str(yt), yt))
        static_lbl = str(class_names.get(str(sp), sp))
        adap_lbl = str(class_names.get(str(ap), ap))
        conf = float(outcome.adaptive_conf[i]) * 100.0

        if yt == 0 and ap == 0:
            verdict = "✅ Benign Allowed"
        elif yt != 0 and ap == yt:
            verdict = "🛡️ Attack Blocked"
        elif yt != 0 and ap == 0:
            verdict = "⚠️ Attack Missed"
        else:
            verdict = "🔶 Misclassified"

        rows.append(
            {
                "Flow #": start_flow + i,
                "Raw Traffic": str(outcome.raw_labels.iloc[i]),
                "Actual": true_lbl,
                "Static Pred": static_lbl,
                "Adaptive Pred": adap_lbl,
                "Confidence": f"{conf:.1f}%",
                "Verdict": verdict,
            }
        )
    return pd.DataFrame(rows)


def _render_live_snapshot(
    banner_ph: Any,
    kpi_ph: Any,
    chart_ph: Any,
    flows_ph: Any,
    events_ph: Any,
) -> None:
    """Render the current stream state with clearly separated drift and adaptation metrics."""
    runner: AdaptiveIDSRunner = st.session_state["stream_runner"]
    batches = st.session_state["stream_batches"]
    cursor = st.session_state["stream_cursor"]

    if not runner.history:
        banner_ph.info(
            f"Stream ready: **{len(batches)} batches** queued. "
            "Click **Start Live Stream** or **Step 1 Batch** to begin."
        )
        return

    latest = runner.history[-1]
    history_df = pd.DataFrame(runner.history)
    completed = cursor >= len(batches)

    if latest["model_replaced"]:
        banner_ph.success(
            f"MODEL REPLACED — Batch {latest['batch_id']}: "
            f"the active model is now **{latest['active_model']}**."
        )
    elif latest["drift_detected"]:
        banner_ph.warning(
            f"ADWIN DRIFT ALERT — Batch {latest['batch_id']}. "
            "Candidate models were evaluated; check the retraining log below."
        )
    elif completed:
        banner_ph.success(
            f"SIMULATION COMPLETE — All {len(batches)} batches processed."
        )
    elif latest["drift_active"]:
        banner_ph.warning(
            f"Regime: **{latest['regime']}** — "
            f"Batch {cursor}/{len(batches)} processed."
        )
    else:
        banner_ph.info(
            f"Regime: **{latest['regime']}** — "
            f"Batch {cursor}/{len(batches)} processed."
        )

    y_all = np.concatenate(runner.y_true_all)
    s_all = np.concatenate(runner.static_pred_all)
    a_all = np.concatenate(runner.adaptive_pred_all)

    cumulative_static = float((y_all == s_all).mean())
    cumulative_adaptive = float((y_all == a_all).mean())

    attacks_total = int((y_all != 0).sum())
    attacks_flagged = int(((y_all != 0) & (a_all != 0)).sum())
    attacks_missed = attacks_total - attacks_flagged
    attack_recall = attacks_flagged / attacks_total if attacks_total else 0.0

    drift_alerts = len(runner.drift_events)
    replacements = sum(
        1 for event in runner.drift_events if event.get("replaced", False)
    )

    with kpi_ph.container():
        st.subheader("Live Stream Performance")
        c1, c2, c3 = st.columns(3)
        c1.metric(
            "Flows Processed",
            f"{len(y_all):,}",
            f"Batch {cursor}/{len(batches)}",
        )
        c2.metric("Active Model", latest["active_model"])
        c3.metric(
            "Adaptive Accuracy",
            f"{cumulative_adaptive:.2%}",
            f"{cumulative_adaptive - cumulative_static:+.2%} vs Static",
        )

        c4, c5, c6 = st.columns(3)
        c4.metric("Static Accuracy", f"{cumulative_static:.2%}")
        c5.metric("ADWIN Alerts / Model Replacements", f"{drift_alerts} / {replacements}")
        c6.metric("Attack Flows Flagged", f"{attacks_flagged:,} / {attacks_total:,}")

        st.caption(
            f"Attack flows missed: {attacks_missed:,} | "
            f"Attack detection recall: {attack_recall:.2%}. "
            "Flagged means the adaptive model predicted a non-benign class."
        )

        if completed:
            st.success("All stream batches have been processed.")
        else:
            st.caption(f"Simulation progress: {cursor} of {len(batches)} batches.")

    fig = _build_stream_figure(history_df)
    chart_ph.pyplot(fig, width="stretch")
    plt.close(fig)

    latest_flows = st.session_state.get("latest_flows")
    if latest_flows is not None and not latest_flows.empty:
        with flows_ph.container():
            st.subheader("Live Network Flow Inspection — Latest Batch")
            st.dataframe(latest_flows, width="stretch", hide_index=True)

    with events_ph.container():
        st.subheader("Expected vs. Detected Drift")

        summary = runner.summarize()
        drift_eval = summary.get("drift_detection_evaluation", {})

        d1, d2, d3, d4 = st.columns(4)
        d1.metric("Expected Drift Events", drift_eval.get("expected_drift_events", 0))
        d2.metric("Matched Events", drift_eval.get("matched_events", 0))
        d3.metric("Missed Expected Events", drift_eval.get("missed_expected_events", 0))
        d4.metric(
            "ADWIN Alerts Outside Expected Windows",
            drift_eval.get("detections_outside_expected_windows", 0),
        )

        st.caption(
            "A matched event means an ADWIN alert was associated with an expected "
            "synthetic drift event. Alerts outside expected windows are reported "
            "separately and are not counted as matched events."
        )

        event_details = drift_eval.get("event_details", [])
        if event_details:
            st.subheader("Drift Detection Delays")
            st.dataframe(
                pd.DataFrame(event_details),
                width="stretch",
                hide_index=True,
            )
        else:
            st.info("No expected drift-event details are available yet.")

        st.divider()
        st.subheader("ADWIN Alerts and Candidate Retraining")

        if runner.drift_events:
            for index, event in enumerate(runner.drift_events, start=1):
                old_model = event.get(
                    "old_model",
                    event.get("incumbent_model", "Unknown"),
                )
                new_model = event.get(
                    "new_model",
                    event.get("incumbent_model", "Unknown"),
                )
                replaced = event.get("replaced", False)

                title = (
                    f"Alert {index} — Batch {event.get('batch_id')} | "
                    f"{old_model} → {new_model} | "
                    f"{'Model replaced' if replaced else 'No replacement'}"
                )

                with st.expander(title, expanded=False):
                    st.write("**Retraining decision**")
                    st.write(event.get("reason", "No reason recorded."))

                    leaderboard = event.get("candidate_leaderboard", [])
                    if leaderboard:
                        st.write("**Candidate model validation scores**")
                        st.dataframe(
                            pd.DataFrame(leaderboard),
                            width="stretch",
                            hide_index=True,
                        )
                    else:
                        st.caption("No candidate leaderboard was recorded for this alert.")

            if runner.model_switch_history:
                st.subheader("Successful Model Switch History")
                st.dataframe(
                    pd.DataFrame(runner.model_switch_history),
                    width="stretch",
                    hide_index=True,
                )
            else:
                st.info(
                    "ADWIN alerts occurred, but no model replacement has been recorded."
                )
        else:
            st.info("No ADWIN drift alerts have been triggered in the processed stream.")




def _persist_stream_results(runner: AdaptiveIDSRunner, scenario: str, batch_size: int, adwin_delta: float) -> None:
    """Save live UI stream results to disk so Evaluation tab & artifacts stay in sync."""
    if not runner.history:
        return
    summary = runner.summarize()
    summary["scenario"] = scenario
    summary["batch_size"] = batch_size
    summary["adwin_delta"] = adwin_delta
    save_csv(pd.DataFrame(runner.history), config.RESULTS_DIR / "adaptive_stream_history.csv")
    save_json(summary, config.RESULTS_DIR / "adaptive_summary.json")
    save_model(
        {
            "model": runner.active_model,
            "model_name": runner.active_model_name,
            "feature_names": runner.feature_names,
            "class_names": runner.class_names,
        },
        config.ADAPTIVE_MODEL_FILE,
    )


def main() -> None:
    ensure_dirs()
    st.title("🛡️ Adaptive IoT Intrusion Detection System")
    st.caption(
        "Automated Model Selection (Random Forest, Extra Trees, XGBoost) + "
        "ADWIN Concept Drift Detection + Controlled Retraining"
    )

    presets = _available_presets()
    with st.sidebar:
        st.header("1. Dataset & Training")
        if not config.SAMPLE_FILE.exists():
            st.info(
                "CICIoT2023 parquet not found yet. Using bundled dataset presets until "
                "`data/raw/` CSVs are sampled."
            )
        selected_name = st.selectbox("Select Dataset", list(presets.keys()))
        selected_cfg = presets[selected_name]
        task_mode = st.radio("Classification Task", ["binary", "multiclass"], horizontal=True)
        n_iter = st.slider("AutoML Tuning Trials / Model", min_value=2, max_value=12, value=4)

        if st.button("⚙️ Prepare & Train AutoML", width="stretch", type="primary"):
            with st.status("Running Phases 3 & 4...", expanded=True) as status:
                st.write("Preprocessing & splitting dataset...")
                prepare_dataset(
                    input_path=Path(selected_cfg["path"]),
                    label_column=selected_cfg["label"],
                    benign_label=selected_cfg["benign"],
                    task_mode=task_mode,
                )
                st.write("Training static baseline classifier...")
                train_baseline()
                st.write("Running AutoML candidate search (RF, ExtraTrees, XGBoost)...")
                run_automl(n_iter=n_iter, cv_folds=3)
                status.update(label="Baseline & AutoML ready!", state="complete")
            st.session_state.pop("stream_runner", None)
            st.rerun()

        st.divider()
        st.header("2. Live Stream Settings")
        scenario = st.selectbox("Drift Scenario", list(DRIFT_SCENARIOS), index=1)
        batch_size = st.slider("Batch Size (flows/step)", min_value=100, max_value=1000, value=300, step=50)
        adwin_delta = st.select_slider(
            "ADWIN Sensitivity (delta)", options=[0.0005, 0.001, 0.002, 0.005, 0.01], value=0.002
        )
        repeat_stream = st.slider("Stream Length Multiplier", min_value=1, max_value=4, value=2)
        randomize_chunks = st.checkbox(
            "Randomize stream chunk order (experimental)", value=False,
            help="Shuffles whole batches with a fixed seed; this does not itself create concept drift."
        )
        delay_sec = st.slider("Live Playback Delay (sec/batch)", min_value=0.0, max_value=1.0, value=0.25, step=0.05)

    ready = config.PREPROCESSED_DIR.joinpath("preprocessing_metadata.json").exists() and config.AUTOML_MODEL_FILE.exists()
    prep_meta = _load_optional_json(config.PREPROCESSED_DIR / "preprocessing_metadata.json")
    baseline_res = _load_optional_json(config.RESULTS_DIR / "baseline_metrics.json")
    automl_res = _load_optional_json(config.RESULTS_DIR / "automl_summary.json")

    tab_live, tab_data, tab_automl, tab_eval = st.tabs(
        [
            "📡 Live Traffic & Drift Monitor",
            "📊 Dataset & Preprocessing",
            "🤖 AutoML Leaderboard",
            "📈 Evaluation & Confusion Matrices",
        ]
    )

    with tab_live:
        if not ready:
            st.warning(
                "No trained AutoML model found yet. Click **⚙️ Prepare & Train AutoML** in the "
                "left sidebar to initialize the IDS before starting the live stream."
            )
        else:
            desired_cfg = (scenario, batch_size, adwin_delta, repeat_stream, randomize_chunks)
            if (
                "stream_runner" not in st.session_state
                or st.session_state.get("stream_config") != desired_cfg
            ):
                _init_stream_state(scenario, batch_size, adwin_delta, repeat_stream, randomize_chunks)

            col_a, col_b, col_c, _ = st.columns([1.4, 1.2, 1.0, 3.0])
            run_clicked = col_a.button("▶ Start Live Stream", type="primary", width="stretch")
            step_clicked = col_b.button("⏭ Step 1 Batch", width="stretch")
            reset_clicked = col_c.button("↺ Reset", width="stretch")

            if reset_clicked:
                _init_stream_state(scenario, batch_size, adwin_delta, repeat_stream, randomize_chunks)
                st.rerun()

            banner_ph = st.empty()
            kpi_ph = st.empty()
            chart_ph = st.empty()
            flows_ph = st.empty()
            events_ph = st.empty()

            runner: AdaptiveIDSRunner = st.session_state["stream_runner"]
            batches = st.session_state["stream_batches"]

            if step_clicked and st.session_state["stream_cursor"] < len(batches):
                idx = st.session_state["stream_cursor"]
                outcome = runner.step_batch(batches[idx])
                st.session_state["stream_cursor"] = idx + 1
                st.session_state["latest_flows"] = _format_flow_table(outcome, runner.class_names)
                _persist_stream_results(runner, scenario, batch_size, adwin_delta)

            if run_clicked:
                while st.session_state["stream_cursor"] < len(batches):
                    idx = st.session_state["stream_cursor"]
                    outcome = runner.step_batch(batches[idx])
                    st.session_state["stream_cursor"] = idx + 1
                    st.session_state["latest_flows"] = _format_flow_table(outcome, runner.class_names)
                    _render_live_snapshot(banner_ph, kpi_ph, chart_ph, flows_ph, events_ph)
                    if delay_sec > 0:
                        time.sleep(delay_sec)
                _persist_stream_results(runner, scenario, batch_size, adwin_delta)
            else:
                _render_live_snapshot(banner_ph, kpi_ph, chart_ph, flows_ph, events_ph)

    with tab_data:
        if not prep_meta:
            st.info("Run preprocessing to inspect dataset splits and features.")
        else:
            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Source Dataset", Path(prep_meta["source_file"]).name)
            c2.metric("Cleaned Rows", f"{prep_meta['cleaned_rows']:,}")
            c3.metric("Selected Features", prep_meta["num_features"])
            c4.metric("Task / Split", f"{prep_meta['task_mode']} / {prep_meta['split_strategy']}")

            st.subheader("Train / Validation / Test Splits")
            split_df = pd.DataFrame(
                [
                    {"Split": k, "Rows": v}
                    for k, v in prep_meta["split_sizes"].items()
                ]
            )
            st.dataframe(split_df, width="stretch", hide_index=True)

            st.subheader("Class Labels & Feature Columns")
            st.json({"classes": prep_meta["class_names"], "dropped_identifiers": prep_meta["dropped_columns"]})
            with st.expander("View all preprocessed feature names"):
                st.write(prep_meta["feature_names"])

    with tab_automl:
        if not automl_res:
            st.info("Train Baseline & AutoML from the sidebar to view the model leaderboard.")
        else:
            st.subheader("Winning AutoML Classifier")
            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Best Model", automl_res["best_model"])
            c2.metric("Test Accuracy", f"{automl_res['test_metrics']['accuracy']:.2%}")
            c3.metric("Test F1", f"{automl_res['test_metrics']['f1']:.4f}")
            if baseline_res:
                delta_f1 = automl_res["test_metrics"]["f1"] - baseline_res["test_metrics"]["f1"]
                c4.metric("Baseline F1", f"{baseline_res['test_metrics']['f1']:.4f}", f"{delta_f1:+.4f}")

            st.subheader("Candidate Model Leaderboard")
            lb_df = pd.DataFrame(automl_res["leaderboard"])
            st.dataframe(lb_df, width="stretch", hide_index=True)

            if automl_res.get("feature_importances"):
                st.subheader("Top 15 Feature Importances")
                imp_df = pd.DataFrame(automl_res["feature_importances"])
                fig, ax = plt.subplots(figsize=(8, 4.2))
                sns.barplot(data=imp_df, x="importance", y="feature", color="#2E86C1", ax=ax)
                ax.set_title(f"Top Features — {automl_res['best_model']}")
                fig.tight_layout()
                st.pyplot(fig, width="stretch")
                plt.close(fig)

    with tab_eval:
        runner_state: AdaptiveIDSRunner | None = st.session_state.get("stream_runner")
        if runner_state and runner_state.history:
            summary = runner_state.summarize()
            y_all = np.concatenate(runner_state.y_true_all)
            s_all = np.concatenate(runner_state.static_pred_all)
            a_all = np.concatenate(runner_state.adaptive_pred_all)

            st.subheader("Static vs. Adaptive Confusion Matrices (Dynamic Stream)")
            cm_fig = _build_cm_figure(y_all, s_all, a_all, runner_state.class_names)
            st.pyplot(cm_fig, width="stretch")
            plt.close(cm_fig)

            st.subheader("Stream Summary Metrics")
            comp_rows = [
                {"Stage": "Static AutoML on Stream", **{k: summary["static_stream_metrics"][k] for k in ("accuracy", "precision", "recall", "f1", "roc_auc")}},
                {"Stage": "Adaptive (AutoML + ADWIN)", **{k: summary["adaptive_stream_metrics"][k] for k in ("accuracy", "precision", "recall", "f1", "roc_auc")}},
            ]
            st.dataframe(pd.DataFrame(comp_rows), width="stretch", hide_index=True)
        else:
            st.info("Run the live stream in Tab 1 to populate stream evaluation and confusion matrices.")


if __name__ == "__main__":
    main()
