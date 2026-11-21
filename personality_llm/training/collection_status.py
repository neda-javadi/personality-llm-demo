r"""Read-only progress report for the questionnaire collection.

Point it at the Google Sheet export (.xlsx). Only counts and reliability are
printed; respondent text is never shown and nothing is written.

    python -m personality_llm.training.collection_status path\to\export.xlsx --target 30
"""

import argparse
import json
import sys
from pathlib import Path

from personality_llm.evaluation.reliability import answers_from_export, reliability
from personality_llm.survey.store import inventory
from personality_llm.training.import_survey_export import DEFAULT_INPUT, convert


def status(source, target):
    report = convert(source, None, write=False)
    questionnaire = inventory()
    valid = report["written"]
    result = {"target": target, "valid_respondents": valid,
              "remaining": max(0, target - valid),
              "progress_percent": round(min(valid, target) / target * 100, 1),
              "source_rows": report["source_rows"], "skipped": report["skipped"],
              "score_mismatches_with_sheet": report["score_mismatches_with_sheet"],
              "questionnaire_versions": report["questionnaire_versions"],
              "matches_inventory_id": report["matches_inventory_id"]}
    result["warnings"] = []
    if not report["matches_inventory_id"]:
        result["warnings"].append("نسخهٔ پرسش‌نامهٔ فایل با inventory.json یکی نیست.")
    if report["score_mismatches_with_sheet"]:
        result["warnings"].append("نمرهٔ ذخیره‌شده در شیت با نمرهٔ محاسبه‌شده فرق دارد.")
    if report["skipped"]["duplicate"]:
        result["warnings"].append("ردیف تکراری با participant_id یکسان وجود دارد.")
    if valid >= 3:
        result["reliability"] = reliability(answers_from_export(source, questionnaire),
                                            questionnaire["items"])
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("export", type=Path, nargs="?", default=DEFAULT_INPUT)
    parser.add_argument("--target", type=int, default=30)
    args = parser.parse_args()
    if args.target < 1:
        parser.error("--target must be positive")
    sys.stdout.reconfigure(encoding="utf-8")
    print(json.dumps(status(args.export, args.target), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
