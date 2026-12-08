from pathlib import Path
import subprocess
import sys

ROOT = Path.cwd()
OUTPUT = ROOT / "development_output.txt"

targets = [
    ROOT / "src" / "model_selection.py",
    ROOT / "src" / "adaptive_training.py",
    ROOT / "dashboard" / "app.py",
    ROOT / "config.py",
    ROOT / "requirements.txt",
]

test_dirs = [ROOT / "tests", ROOT / "test"]

with OUTPUT.open("w", encoding="utf-8") as out:
    def write(title, content):
        out.write(f"\n{'=' * 80}\n{title}\n{'=' * 80}\n")
        out.write(content)
        out.write("\n")

    write("PYTHON VERSION", sys.version)

    for path in targets:
        if path.exists():
            write(
                f"SOURCE: {path.relative_to(ROOT)}",
                path.read_text(encoding="utf-8", errors="replace"),
            )
        else:
            write(f"MISSING: {path}", "File not found.")

    for folder in test_dirs:
        if folder.exists():
            files = sorted(
                p for p in folder.rglob("*")
                if p.is_file() and "__pycache__" not in p.parts
            )
            write(
                f"TEST FILE INVENTORY: {folder.relative_to(ROOT)}",
                "\n".join(str(p.relative_to(ROOT)) for p in files)
                or "No test files found.",
            )

    for package in ("scikit-learn", "xgboost", "river", "streamlit"):
        command = [sys.executable, "-m", "pip", "show", package]
        result = subprocess.run(command, capture_output=True, text=True)
        write(
            f"DEPENDENCY: {package}",
            result.stdout + result.stderr
            + f"\nExit code: {result.returncode}",
        )

print(f"Inspection saved to: {OUTPUT}")
print(OUTPUT.read_text(encoding="utf-8"))
