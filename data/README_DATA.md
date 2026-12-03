# Dataset setup

This project uses **CICIoT2023** as the main IoT intrusion dataset. The full
dataset is tens of gigabytes, so it is not stored in the repository.

## 1. Download

- Dataset page: https://www.unb.ca/cic/datasets/iotdataset-2023.html
- Download the CSV version of the dataset (the flow-level CSV files, not the PCAP files).

## 2. Place the files

Copy the downloaded CSV files into `data/raw/`. Sub-folders are allowed; the
sampler searches recursively for every `*.csv` file under `data/raw/`.

```
data/
├── raw/            <- place CICIoT2023 CSV files here (not tracked by git)
│   ├── ...csv
│   └── ...csv
└── processed/      <- sampled and cleaned outputs are written here
```

## 3. Verify the label column

The sampler and the inspection script read the label from `config.LABEL_COLUMN`
(default `label`) and treat `config.BENIGN_LABEL` (default `BenignTraffic`) as
normal traffic. Before running the full sampler, check the first CSV header
and the label values:

```powershell
Get-Content data\raw\<one-file>.csv -TotalCount 1
```

If the column or benign label name differs, update `LABEL_COLUMN` and
`BENIGN_LABEL` in `config.py`.

## 4. Create the stratified sample

```powershell
.\.venv\Scripts\python.exe src\sample_dataset.py
```

This writes:

- `data/processed/ciciot2023_sample.parquet`: class-capped sample (default 20,000 rows per class)
- `experiments/results/sample_class_counts.csv`: rows per class in the sample
- `experiments/logs/sample_dataset.log`: run log

The sample is uniform within each class. Rare attack classes keep all of their
rows if they have fewer than the cap.
