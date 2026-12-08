from pathlib import Path
import ast
import csv
import json
import os
import platform
import subprocess
import sys
import traceback

ROOT = Path.cwd()
OUTPUT = ROOT / "development_output.txt"

IGNORE_DIRS = {
    ".git", ".venv", "venv", "env", "__pycache__",
    ".idea", ".vscode", "node_modules", ".ipynb_checkpoints",
    "site-packages", "dist", "build"
}

SOURCE_EXTENSIONS = {".py", ".ipynb"}
MAX_SOURCE_BYTES = 200_000
MAX_SAMPLE_ROWS = 5

REPORT = []

def add(text=""):
    REPORT.append(str(text))

def heading(title):
    add("\n" + "=" * 85)
    add(title)
    add("=" * 85)

def run_command(command):
    try:
        result = subprocess.run(
            command,
            cwd=ROOT,
            capture_output=True,
            text=True,
            timeout=30,
            shell=False
        )
        return result.stdout + result.stderr
    except Exception as exc:
        return f"Command unavailable: {exc}"

def files_under(root):
    for current, dirs, files in os.walk(root):
        dirs[:] = [
            d for d in dirs
            if d not in IGNORE_DIRS
        ]
        for filename in files:
            yield Path(current) / filename

def safe_read(path):
    try:
        if path.stat().st_size > MAX_SOURCE_BYTES:
            return None
        return path.read_text(encoding="utf-8", errors="replace")
    except Exception:
        return None

def inspect_csv(path):
    add(f"\nFILE: {path.relative_to(ROOT)}")
    add(f"Size: {path.stat().st_size / (1024 * 1024):.2f} MB")

    try:
        import pandas as pd

        # Read only a small sample for initial metadata inspection.
        sample = pd.read_csv(path, nrows=MAX_SAMPLE_ROWS)
        add(f"Columns ({len(sample.columns)}): {list(sample.columns)}")
        add(f"Sample rows: {len(sample)}")
        add(f"Data types: {sample.dtypes.astype(str).to_dict()}")

        # Read the label column in chunks, without loading all features.
        label_candidates = [
            c for c in sample.columns
            if c.lower() in {
                "label", "labels", "class", "attack",
                "attack_type", "category", "target"
            }
        ]

        if label_candidates:
            label = label_candidates[0]
            add(f"Detected label column: {label}")

            try:
                counts = {}
                total = 0

                for chunk in pd.read_csv(
                    path,
                    usecols=[label],
                    chunksize=200_000
                ):
                    values = chunk[label].fillna("<MISSING>").astype(str)
                    for key, value in values.value_counts().items():
                        counts[key] = counts.get(key, 0) + int(value)
                    total += len(chunk)

                add(f"Total rows: {total}")
                add(f"Class distribution: {counts}")
            except Exception as exc:
                add(f"Label statistics unavailable: {exc}")
        else:
            add("No standard label column detected; verify manually.")

        add("Note: Missing values and duplicates were not calculated.")

    except Exception as exc:
        add(f"CSV inspection error: {exc}")

def inspect_ipynb(path):
    try:
        notebook = json.loads(path.read_text(encoding="utf-8"))
        add(f"\nNOTEBOOK: {path.relative_to(ROOT)}")

        for i, cell in enumerate(notebook.get("cells", [])):
            if cell.get("cell_type") != "code":
                continue

            source = "".join(cell.get("source", []))
            if source.strip():
                add(f"\n--- Code cell {i + 1} ---")
                add(source[:5000])
    except Exception as exc:
        add(f"Notebook inspection error: {exc}")

def inspect_python(path):
    source = safe_read(path)
    if source is None:
        add(f"\nSkipped large/unreadable source: {path.relative_to(ROOT)}")
        return

    add(f"\nSOURCE FILE: {path.relative_to(ROOT)}")
    try:
        tree = ast.parse(source)

        for node in ast.walk(tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                add(f"Function: {node.name} (line {node.lineno})")
            elif isinstance(node, ast.ClassDef):
                add(f"Class: {node.name} (line {node.lineno})")
            elif isinstance(node, (ast.Import, ast.ImportFrom)):
                add(f"Import: {ast.get_source_segment(source, node)}")

        # Include relevant source for understanding implementation.
        keywords = [
            "adwin", "drift", "stream", "batch", "retrain",
            "adaptive", "predict", "dataset", "read_csv",
            "shuffle", "random", "partial_fit", "train_test_split",
            "StandardScaler", "LabelEncoder"
        ]

        lines = source.splitlines()
        relevant = set()

        for index, line in enumerate(lines):
            if any(word in line.lower() for word in keywords):
                for j in range(max(0, index - 3), min(len(lines), index + 7)):
                    relevant.add(j)

        if relevant:
            add("\nRelevant implementation excerpts:")
            previous = -2
            for index in sorted(relevant):
                if index > previous + 1:
                    add("...")
                add(f"{index + 1}: {lines[index]}")
                previous = index
        else:
            add("No matching implementation keywords found.")

    except SyntaxError as exc:
        add(f"Python syntax inspection error: {exc}")

def main():
    heading("PROJECT INSPECTION REPORT")
    add(f"Project root: {ROOT}")
    add(f"Python executable: {sys.executable}")
    add(f"Python version: {sys.version}")
    add(f"Platform: {platform.platform()}")

    all_files = list(files_under(ROOT))

    heading("1. PROJECT STRUCTURE")
    for path in sorted(all_files):
        try:
            size = path.stat().st_size
            add(f"{path.relative_to(ROOT)} ({size / 1024:.1f} KB)")
        except Exception:
            pass

    heading("2. GIT INFORMATION")
    add(run_command(["git", "status", "--short"]))
    add("Recent commits:")
    add(run_command(["git", "log", "-5", "--oneline"]))

    heading("3. CONFIGURATION AND DEPENDENCIES")
    config_names = {
        "requirements.txt", "pyproject.toml", "setup.py",
        "Pipfile", "environment.yml", "config.py", ".env.example"
    }

    for path in all_files:
        if path.name in config_names:
            add(f"\n--- {path.relative_to(ROOT)} ---")
            content = safe_read(path)
            if content is not None:
                # Avoid exposing credentials.
                for line in content.splitlines():
                    if any(secret in line.lower() for secret in
                           ["password", "secret", "api_key", "token"]):
                        add("[REDACTED CONFIGURATION LINE]")
                    else:
                        add(line[:500])

    heading("4. INSTALLED PACKAGE VERSIONS")
    try:
        import importlib.metadata as metadata
        packages = [
            "pandas", "numpy", "scikit-learn", "river",
            "streamlit", "xgboost", "joblib",
            "matplotlib", "seaborn", "imbalanced-learn"
        ]
        for package in packages:
            try:
                add(f"{package}: {metadata.version(package)}")
            except metadata.PackageNotFoundError:
                add(f"{package}: NOT INSTALLED")
    except Exception as exc:
        add(f"Package inspection error: {exc}")

    heading("5. DATASET FILES")
    data_files = [
        p for p in all_files
        if p.suffix.lower() in {".csv", ".parquet", ".feather"}
        and ("data" in str(p.relative_to(ROOT)).lower()
             or "dataset" in str(p.relative_to(ROOT)).lower())
    ]

    if not data_files:
        add("No CSV/Parquet files found in paths containing data or dataset.")

    for path in data_files:
        if path.suffix.lower() == ".csv":
            inspect_csv(path)
        else:
            add(f"\nDataset: {path.relative_to(ROOT)}")
            add(f"Size: {path.stat().st_size / (1024 * 1024):.2f} MB")
            add("Detailed inspection skipped.")

    heading("6. PYTHON SOURCE ANALYSIS")
    for path in all_files:
        if path.suffix.lower() == ".py":
            inspect_python(path)

    heading("7. NOTEBOOK ANALYSIS")
    notebooks = [p for p in all_files if p.suffix.lower() == ".ipynb"]
    for path in notebooks:
        inspect_ipynb(path)

    heading("8. EXISTING TEST FILES")
    test_files = [
        p for p in all_files
        if "test" in p.name.lower()
    ]
    for path in test_files:
        add(str(path.relative_to(ROOT)))

    if not test_files:
        add("No obvious test files found.")

    heading("9. INSPECTION LIMITATIONS")
    add("- No source files were modified.")
    add("- No dependencies were installed or upgraded.")
    add("- CSV feature data was not fully loaded.")
    add("- CSV class counts were calculated by reading only label columns.")
    add("- Missing-value and duplicate statistics were not calculated.")
    add("- Notebook outputs were not included.")
    add("- Review source excerpts against the actual implementation.")

    OUTPUT.write_text("\n".join(REPORT), encoding="utf-8")
    print(f"\nInspection completed.")
    print(f"Report saved to: {OUTPUT}")
    print(f"Report size: {OUTPUT.stat().st_size / 1024:.1f} KB")
    print("No project source files were modified.")

if __name__ == "__main__":
    main()
