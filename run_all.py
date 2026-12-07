"""End-to-end reproduction: data -> preprocessing -> training -> ablation -> figures -> artifact."""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).parent
PY = sys.executable


def step(label: str, cmd: list[str]) -> None:
    print(f"\n{'='*70}\n{label}\n{'='*70}", flush=True)
    subprocess.run(cmd, cwd=ROOT, check=True)


def main() -> None:
    if not (ROOT / "data/raw/studentInfo.csv").exists():
        step("Downloading OULAD", [PY, "src/download.py"])

    step("Preprocessing -> weekly sequences", [PY, "-u", "src/preprocess.py"])
    step("Training all models", [PY, "-u", "src/train.py", "--out", "results/main.json"])
    step("Ablation + feature contribution", [PY, "-u", "src/ablation.py"])
    step("Figures", [PY, "-u", "src/plots.py"])
    step("Export inference artifact", [PY, "-u", "src/predict.py"])
    print("\nDone. Start the dashboard with:  python app.py")


if __name__ == "__main__":
    main()
