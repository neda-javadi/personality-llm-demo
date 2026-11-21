"""Save the questionnaire score distribution of the reference respondents.

The web UI ranks a text inside this distribution (a percentile) because the
absolute 0-100 number is dominated by the sample mean: with a mean of ~77 on
agreeableness, almost any calibrated score reads as "high". The file is
metadata only; it changes no model and no calibration.
"""

import argparse
import csv
import json
from pathlib import Path

from personality_llm.schema import REFERENCE_DISTRIBUTION_FILE, TRAITS

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_LABELED = PROJECT_ROOT / "data/processed/bigfive_labeled.csv"
DEFAULT_OUTPUT = PROJECT_ROOT / "models" / REFERENCE_DISTRIBUTION_FILE


def build(labeled: Path):
    """``{"n", "source", "traits": {key: sorted 0..1 values}}`` from the labeled CSV."""
    with Path(labeled).open(encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        raise ValueError("فایل برچسب‌خورده خالی است.")
    traits = {key: sorted(round(float(row[key]), 4) for row in rows) for key in TRAITS}
    return {"n": len(rows), "source": Path(labeled).name, "traits": traits}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--labeled", type=Path, default=DEFAULT_LABELED)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    data = build(args.labeled)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    print("saved to", args.output, "| n =", data["n"])


if __name__ == "__main__":
    main()
