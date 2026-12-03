# Adaptive Intrusion Detection System for IoT Networks Using AutoML and Concept Drift Detection

An intrusion detection system that classifies IoT network traffic as normal or
malicious, selects and tunes machine-learning models automatically, detects
changes in traffic patterns with ADWIN, and adapts by controlled retraining.

## Status

| Phase | Description | Status |
| ----- | ----------- | ------ |
| 1 | Research and project analysis | Done |
| 2 | Environment and dataset setup | Done (CICIoT2023 sample pending raw download) |
| 3 | Preprocessing pipeline and baseline IDS | Done |
| 4 | AutoML model selection | Done |
| 5 | Dynamic traffic simulation and ADWIN drift detection | Done |
| 6 | Adaptive retraining and model replacement | Done |
| 7 | Evaluation, comparison, and experiment logs | Done |
| 8 | Streamlit dashboard | Done |

## Setup

Requires Python 3.12.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Verify the core imports, including River's ADWIN:

```powershell
python -c "import pandas, sklearn, xgboost, river, streamlit; from river.drift import ADWIN; print('ok')"
```

## Dataset

The main dataset is CICIoT2023. See [data/README_DATA.md](data/README_DATA.md)
for the download link, the expected layout, and the sampling step.

Raw CSV files go in `data/raw/` (not tracked by git). Then run:

```powershell
python src\sample_dataset.py          # builds data/processed/ciciot2023_sample.parquet
python src\data_inspection.py         # profiles the sample into experiments/results/
```

`data_inspection.py` also accepts any other CSV or parquet file:

```powershell
python src\data_inspection.py --input automl-reference\Data\IoT_2020_b_0.01.csv --label Label --benign 0 --name iotid20
```

## Running the full pipeline & real-time dashboard

Once `data/processed/ciciot2023_sample.parquet` exists (or using `--input` with a stand-in CSV):

```bash
python src/data_preprocessing.py
python src/baseline.py
python src/model_selection.py
python src/adaptive_training.py --scenario sudden_drift
python src/evaluation.py
streamlit run dashboard/app.py
```

## Project structure

```
adaptive-ids-automl/
├── config.py                 # paths, seed, label names, sampling and drift settings
├── requirements.txt          # pinned dependencies (Python 3.12)
├── data/
│   ├── README_DATA.md        # dataset download and layout guide
│   ├── raw/                  # downloaded CSVs (git-ignored)
│   └── processed/            # sampled and cleaned outputs (git-ignored)
├── models/
│   ├── baseline/
│   ├── automl/
│   └── adaptive/
├── experiments/
│   ├── results/              # profiles, class counts, plots, metrics
│   └── logs/                 # run logs
├── src/
│   ├── utils.py              # seed, paths, JSON/CSV/log helpers
│   ├── sample_dataset.py     # streaming, class-capped stratified sampler
│   ├── data_inspection.py    # dataset profile: shape, quality, class balance
│   ├── data_preprocessing.py # (Phase 3)
│   ├── baseline.py           # (Phase 3)
│   ├── model_selection.py    # (Phase 4)
│   ├── evaluation.py         # (Phase 7)
│   ├── stream_simulator.py   # (Phase 5)
│   ├── drift_detection.py    # (Phase 5)
│   └── adaptive_training.py  # (Phase 6)
├── dashboard/
│   └── app.py                # (Phase 8)
├── original-ids/             # reference clone (not modified, git-ignored here)
└── automl-reference/         # reference clone (not modified, git-ignored here)
```

## Reference repositories

- `original-ids/`: [Intrusion-Detection-System-Using-Machine-Learning](https://github.com/Western-OC2-Lab/Intrusion-Detection-System-Using-Machine-Learning). Source of tree-based classifiers and evaluation ideas. Its README lists scikit-learn, XGBoost, LightGBM, CatBoost, and scikit-optimize. LightGBM, CatBoost, and scikit-optimize are not in `requirements.txt` yet.
- `automl-reference/`: [AutoML-Implementation-for-Static-and-Dynamic-Data-Analytics](https://github.com/Western-OC2-Lab/AutoML-Implementation-for-Static-and-Dynamic-Data-Analytics). Source of AutoML and model-updating ideas. Its README lists Keras, which this project does not use. Its `Data/` folder ships small sampled datasets (`IoT_2020_b_0.01.csv`, the IoTID20 sample, and `cic_0.01km.csv`), which are used to test the scripts before CICIoT2023 is available.

Neither repository is modified. Both are cloned as plain folders and are excluded from this project's git tracking.

## Reproducibility

The random seed is set in `config.RANDOM_SEED` (default 42) and applied by
`src/utils.set_seed`. Sampling uses that seed, so the same raw files give the
same sample.
