"""Convert the Google Sheet export (.xlsx) into the labeled CSV used for training.

Uses only the standard library. Scores are recomputed from the raw answers with
the same scoring as the server and compared with the scores stored in the sheet.
Only counts are printed; respondent text is never shown.

    python -m personality_llm.training.import_survey_export
"""

import argparse
import csv
import json
import re
import zipfile
from decimal import Decimal, InvalidOperation
from pathlib import Path
from xml.etree import ElementTree

from personality_llm.config import MIN_PARTICIPANTS
from personality_llm.schema import TRAITS
from personality_llm.survey.store import SurveyError, inventory, score_answers

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_INPUT = ROOT / "data/raw/survey_export/Export_pilot.xlsx"
DEFAULT_OUTPUT = ROOT / "data/processed/bigfive_labeled.csv"
MAIN = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"
TOLERANCE = 1e-4


def _column_index(reference):
    letters = re.match(r"[A-Z]+", reference).group(0)
    index = 0
    for letter in letters:
        index = index * 26 + ord(letter) - 64
    return index - 1


def read_xlsx(path):
    """Return the first worksheet as a list of rows (lists of strings)."""
    with zipfile.ZipFile(path) as archive:
        shared = []
        if "xl/sharedStrings.xml" in archive.namelist():
            root = ElementTree.fromstring(archive.read("xl/sharedStrings.xml"))
            for item in root.iter(MAIN + "si"):
                shared.append("".join(node.text or "" for node in item.iter(MAIN + "t")))
        sheet = ElementTree.fromstring(archive.read("xl/worksheets/sheet1.xml"))
    rows = []
    for row in sheet.iter(MAIN + "row"):
        values = {}
        for cell in row.iter(MAIN + "c"):
            kind = cell.get("t")
            if kind == "inlineStr":
                value = "".join(node.text or "" for node in cell.iter(MAIN + "t"))
            else:
                node = cell.find(MAIN + "v")
                value = "" if node is None or node.text is None else node.text
                if kind == "s" and value != "":
                    value = shared[int(value)]
            values[_column_index(cell.get("r"))] = value
        if values:
            rows.append([values.get(i, "") for i in range(max(values) + 1)])
    return rows


def parse_option(text):
    try:
        value = Decimal(text)
    except InvalidOperation as exc:
        raise ValueError("Invalid questionnaire option") from exc
    if value not in (1, 2, 3, 4, 5):
        raise ValueError("Questionnaire option must be an integer from 1 through 5")
    return int(value)


def convert(source, output, *, write=True):
    rows = read_xlsx(source)
    if not rows:
        raise ValueError("فایل خروجی خالی است.")
    header = rows[0]
    needed = ["participant_id", "text", *TRAITS, "questionnaire_id"]
    missing = [name for name in needed if name not in header]
    if missing:
        raise ValueError("ستون‌های لازم در خروجی نیست: " + ", ".join(missing))
    position = {name: header.index(name) for name in header if name}
    questionnaire = inventory()
    item_ids = [str(item["id"]) for item in questionnaire["items"]]
    answer_columns = ["Q%03d" % int(item_id) for item_id in item_ids]
    if any(column not in position for column in answer_columns):
        raise ValueError("ستون‌های پاسخ گویه‌ها (Q001..Q050) کامل نیست.")

    def cell(row, name):
        index = position[name]
        return row[index].strip() if index < len(row) else ""

    kept, skipped, mismatches, seen = [], {"incomplete": 0, "duplicate": 0, "wrong_version": 0}, 0, set()
    versions = set()
    for row in rows[1:]:
        participant = cell(row, "participant_id")
        if not participant:
            continue
        version = cell(row, "questionnaire_id")
        versions.add(version)
        if version != questionnaire["id"]:
            skipped["wrong_version"] += 1
            continue
        if participant in seen:
            skipped["duplicate"] += 1
            continue
        try:
            answers = {item_id: parse_option(cell(row, column))
                       for item_id, column in zip(item_ids, answer_columns)}
            scores = score_answers(answers, questionnaire)
        except (ValueError, SurveyError):
            skipped["incomplete"] += 1
            continue
        seen.add(participant)
        stored = [cell(row, trait) for trait in TRAITS]
        try:
            if any(abs(float(value) - scores[trait]) > TOLERANCE
                   for value, trait in zip(stored, TRAITS)):
                mismatches += 1
        except ValueError:
            mismatches += 1
        kept.append({"participant_id": participant, "text": cell(row, "text"),
                     **{trait: scores[trait] for trait in TRAITS},
                     "questionnaire_id": cell(row, "questionnaire_id")})
    report = {"source_rows": len(rows) - 1, "written": len(kept), "skipped": skipped,
              "score_mismatches_with_sheet": mismatches,
              "questionnaire_versions": sorted(versions),
              "matches_inventory_id": versions <= {questionnaire["id"]},
              "pilot": len(kept) < MIN_PARTICIPANTS,
              "note": ("pilot: fewer than %d respondents; not a reportable result" % MIN_PARTICIPANTS
                       if len(kept) < MIN_PARTICIPANTS else "sample size reaches the minimum")}
    if write:
        output = Path(output)
        output.parent.mkdir(parents=True, exist_ok=True)
        with output.open("w", encoding="utf-8", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=needed)
            writer.writeheader()
            writer.writerows(kept)
        report["output"] = str(output)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--dry-run", action="store_true", help="Validate only; do not write the CSV")
    args = parser.parse_args()
    print(json.dumps(convert(args.input, args.output, write=not args.dry_run),
                     ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
