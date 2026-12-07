"""Fetch the Open University Learning Analytics Dataset (OULAD) from UCI."""
from __future__ import annotations

import io
import sys
import urllib.request
import zipfile
from pathlib import Path

URL = ("https://archive.ics.uci.edu/static/public/349/"
       "open+university+learning+analytics+dataset.zip")
RAW = Path("data/raw")
FILES = ["studentInfo.csv", "studentAssessment.csv", "studentRegistration.csv",
         "studentVle.csv", "vle.csv", "courses.csv", "assessments.csv"]


def main() -> None:
    RAW.mkdir(parents=True, exist_ok=True)
    if all((RAW / f).exists() for f in FILES):
        print("OULAD already present in data/raw/")
        return

    print(f"Downloading OULAD from {URL} ...")
    with urllib.request.urlopen(URL) as resp:
        payload = resp.read()
    print(f"  {len(payload)/1e6:.1f} MB")

    with zipfile.ZipFile(io.BytesIO(payload)) as zf:
        for member in zf.namelist():
            name = Path(member).name
            if name in FILES or name == "OULAD.names":
                (RAW / name).write_bytes(zf.read(member))
                print(f"  extracted {name}")

    missing = [f for f in FILES if not (RAW / f).exists()]
    if missing:
        sys.exit(f"missing after extraction: {missing}")


if __name__ == "__main__":
    main()
