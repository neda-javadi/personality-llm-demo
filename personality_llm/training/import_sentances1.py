"""Import questionnaire-linked English free responses from SENTANCES1.

Only data1.csv is linked to the IPIP Big Five test. data2.csv belongs to the
RIASEC test and must never be treated as Big Five ground truth.
"""

import argparse
import csv
import io
import json
import math
import re
import zipfile
from pathlib import Path

from personality_llm.schema import TRAITS
from personality_llm.text import MAX_TEXT, normalize


PROJECT_ROOT = Path(__file__).resolve().parents[2]
SOURCE_NAME = "SENTANCES1/data1.csv"
STEMS = ("S1", "S2", "S3", "S4", "S5", "S6")
SCORE_COLUMNS = {
    "openness": "OP",
    "conscientiousness": "CN",
    "extraversion": "EX",
    "agreeableness": "AG",
    "neuroticism": "NR",
}


def prepare_rows(source, min_chars=50):
    """Yield distinct responses with questionnaire scores normalized from 1–5 to 0–1."""
    accepted = {}
    conflicts = set()
    counts = {"source_rows": 0, "short_or_empty": 0, "invalid_score": 0,
              "conflicting_duplicates": 0, "identical_duplicates": 0}
    with zipfile.ZipFile(source) as archive:
        with archive.open(SOURCE_NAME) as raw:
            reader = csv.DictReader(io.TextIOWrapper(raw, encoding="utf-8-sig", newline=""))
            required = {*STEMS, *SCORE_COLUMNS.values()}
            if not required.issubset(reader.fieldnames or []):
                raise ValueError("SENTANCES1/data1.csv lacks the expected text or Big Five columns")
            for row in reader:
                counts["source_rows"] += 1
                text = normalize(". ".join(part.strip() for key in STEMS
                                            if (part := row[key] or "").strip()))
                # The public free responses may contain contact details.
                text = re.sub(r"\b[\w.+-]+@[\w.-]+\.[A-Za-z]{2,}\b", "[email]", text)
                text = re.sub(r"https?://\S+", "[url]", text)
                if len(text) < min_chars or len(text) > MAX_TEXT:
                    counts["short_or_empty"] += 1
                    continue
                try:
                    values = tuple(float(row[SCORE_COLUMNS[key]]) for key in TRAITS)
                except (ValueError, TypeError):
                    counts["invalid_score"] += 1
                    continue
                if not all(math.isfinite(value) and 1 <= value <= 5 for value in values):
                    counts["invalid_score"] += 1
                    continue
                scores = tuple(round((value - 1) / 4, 6) for value in values)
                if text in accepted:
                    if accepted[text] != scores:
                        conflicts.add(text)
                    else:
                        counts["identical_duplicates"] += 1
                else:
                    accepted[text] = scores
    for text in conflicts:
        del accepted[text]
    counts["conflicting_duplicates"] = len(conflicts)
    counts["output_rows"] = len(accepted)
    return ((text, scores) for text, scores in accepted.items()), counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path,
                        default=PROJECT_ROOT / "data/raw/openpsychometrics/SENTANCES1.zip")
    parser.add_argument("--output", type=Path,
                        default=PROJECT_ROOT / "data/processed/bigfive_english_reference.csv")
    args = parser.parse_args()
    rows, counts = prepare_rows(args.source)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["text", *TRAITS])
        for text, scores in rows:
            writer.writerow([text, *scores])
    print(json.dumps(counts, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
