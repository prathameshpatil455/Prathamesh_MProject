from pathlib import Path
import subprocess
import sys
import importlib.metadata as metadata

ROOT = Path.cwd()
OUT = ROOT / "development_output.txt"
lines = []

def add(title, value=""):
    lines.append("\n" + "=" * 78)
    lines.append(title)
    lines.append("=" * 78)
    if value:
        lines.append(str(value))

def run_command(command):
    try:
        result = subprocess.run(
            command, cwd=ROOT, capture_output=True, text=True, timeout=30
        )
        return (result.stdout or "") + (result.stderr or "")
    except Exception as exc:
        return f"Could not run {command}: {exc}"

add("PROJECT ROOT", ROOT)
add("PYTHON", sys.version)
add("GIT STATUS", run_command(["git", "status", "--short"]))
add("GIT DIFF SUMMARY", run_command(["git", "diff", "--stat"]))
add("GIT DIFF (UNSTAGED)", run_command(["git", "diff", "--"]))
add("GIT DIFF (STAGED)", run_command(["git", "diff", "--cached", "--"]))

add("TEST FILE INVENTORY")
test_files = []
for path in ROOT.rglob("*"):
    if not path.is_file():
        continue
    if any(part in {".git", ".venv", "venv", "__pycache__", "node_modules"}
           for part in path.parts):
        continue
    name = path.name.lower()
    if name.startswith("test_") or name.endswith("_test.py") or \
       path.parts[-1] in {"pytest.ini", "tox.ini", "conftest.py"}:
        test_files.append(str(path.relative_to(ROOT)))
lines.extend(sorted(test_files) if test_files else ["No obvious test files found."])

add("PROJECT CONFIGURATION FILES")
config_names = {
    "requirements.txt", "pyproject.toml", "setup.py", "setup.cfg",
    "Pipfile", "environment.yml", "pytest.ini", "tox.ini"
}
for path in sorted(ROOT.rglob("*")):
    if path.is_file() and path.name in config_names:
        if any(part in {".git", ".venv", "venv", "__pycache__", "node_modules"}
               for part in path.parts):
            continue
        lines.append(f"\n--- {path.relative_to(ROOT)} ---")
        try:
            lines.append(path.read_text(errors="replace"))
        except Exception as exc:
            lines.append(f"Could not read: {exc}")

add("INSTALLED DEPENDENCY VERSIONS")
for package in [
    "pandas", "numpy", "scikit-learn", "xgboost",
    "river", "streamlit", "joblib", "pytest"
]:
    try:
        lines.append(f"{package}: {metadata.version(package)}")
    except metadata.PackageNotFoundError:
        lines.append(f"{package}: NOT INSTALLED")

add("RELEVANT SOURCE FILE PRESENCE")
for name in [
    "config.py",
    "src/model_selection.py",
    "src/adaptive_training.py",
    "src/stream_simulator.py",
    "src/drift_detection.py",
    "dashboard/app.py",
]:
    path = ROOT / name
    lines.append(f"{name}: {'FOUND' if path.exists() else 'NOT FOUND'}")

OUT.write_text("\n".join(lines), encoding="utf-8")
print(OUT.read_text(encoding="utf-8"))
print(f"\nSaved inspection output to: {OUT}")
