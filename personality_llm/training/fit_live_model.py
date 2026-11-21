"""Train the live Persian model after questionnaire-linked responses arrive.

A stable participant-level hash reserves 15% for the final study test. The
live report uses validation data only; final test results must be reported once
after data collection is closed.
"""

import argparse
import json
import os
import tempfile
from pathlib import Path

import joblib
import numpy as np

from personality_llm.config import MIN_PARTICIPANTS
from personality_llm.evaluation.metrics import constant_baseline, evaluate
from personality_llm.training.labels import read_participants, rebalance_pilot, split_summary
from personality_llm.training.bigfive import fit


ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = Path(os.environ.get("SURVEY_DATA_DIR", ROOT / "data/processed"))
MODEL_DIR = Path(os.environ.get("SURVEY_MODEL_DIR", ROOT / "models"))


def atomic_model(model, path):
    handle, temporary = tempfile.mkstemp(prefix="new_model_", suffix=".joblib", dir=path.parent)
    os.close(handle)
    try:
        joblib.dump(model, temporary)
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def atomic_report(report, path):
    handle, temporary = tempfile.mkstemp(prefix="new_report_", suffix=".json", dir=path.parent)
    try:
        with os.fdopen(handle, "w", encoding="utf-8") as file:
            json.dump(report, file, ensure_ascii=False, indent=2)
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def train(path, output, *, min_participants=MIN_PARTICIPANTS, allow_small=False):
    """Train the live model, or report which split requirement blocks training.

    ``allow_small`` opens a pilot path for small collections (for example the
    first ten respondents) so the whole pipeline can be exercised end to end.
    A pilot fit still keeps the reserved test set untouched and is explicitly
    marked ``pilot`` so it can never be mistaken for a final result.
    When the sample is already at the ceiling, ``collecting`` means the frozen
    hash split is short, not that more respondents are wanted; ``blockers`` and
    ``hint`` say which.
    """
    groups, metadata = read_participants(path, with_meta=True)
    if allow_small:
        groups = rebalance_pilot(groups)
    questionnaire_id = metadata["questionnaire_ids"][0]
    counts = {key: len(rows) for key, rows in groups.items()}
    if allow_small:
        sufficient = counts["train"] >= 2 and counts["validation"] >= 1
        needed = "pilot: 2 train, 1 validation (never report as a final study)"
        requirements = {"total": 3, "train": 2, "validation": 1, "test_reserved": 0}
    else:
        minimum_train = max(2, min_participants // 2)
        sufficient = (sum(counts.values()) >= min_participants and counts["train"] >= minimum_train
                      and counts["validation"] >= 2 and counts["test_reserved"] >= 2)
        needed = (f"{min_participants} total, {minimum_train} train, "
                  "2 validation, 2 reserved test")
        requirements = {"total": min_participants, "train": minimum_train,
                        "validation": 2, "test_reserved": 2}
    if not sufficient:
        short = {name: (sum(counts.values()) if name == "total" else counts[name], floor)
                 for name, floor in requirements.items()
                 if floor and (sum(counts.values()) if name == "total" else counts[name]) < floor}
        blockers = [f"{name} {have}/{floor}" for name, (have, floor) in short.items()]
        # Reaching the sample ceiling means the frozen split is what blocks training,
        # not a low respondent count; saying "collect more" there would mislead.
        if sum(counts.values()) >= requirements["total"]:
            hint = ("sample size is complete; only the fixed hash split is short "
                    "(see blockers). Do not collect more respondents: report the frozen "
                    "split, or run with --pilot for a deliberate small-N dry run.")
        else:
            hint = "more respondents are still needed to reach the sample threshold."
        return {"status": "collecting", "counts": counts,
                "needed": needed,
                "blockers": blockers,
                "hint": hint,
                "origins": split_summary(groups)}
    train_rows, validation_rows = groups["train"], groups["validation"]
    train_texts = [row.text for row in train_rows]
    train_targets = np.array([row.scores for row in train_rows])
    val_texts = [row.text for row in validation_rows]
    val_targets = np.array([row.scores for row in validation_rows])
    preliminary = fit(train_texts, train_targets)
    validation = evaluate(val_targets, np.clip(preliminary.predict(val_texts), 0, 1))
    baseline = constant_baseline(train_targets, val_targets)
    model_mae = validation["mean"]["mae"]
    constant_mae = baseline["mean"]["mae"]
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    if not model_mae < constant_mae:
        rejected = {"status": "not_better_than_baseline",
                    "task": "questionnaire_linked_persian_big_five",
                    "mode": "pilot" if allow_small else "development",
                    "questionnaire_id": questionnaire_id, "counts": counts,
                    "validation_mae": round(model_mae, 4),
                    "constant_mean_validation_mae": round(constant_mae, 4),
                    "kept_previous_model": (output / "bigfive.joblib").exists(),
                    "warning": "Validation MAE is not below the constant-mean baseline; "
                               "the saved model was left unchanged."}
        atomic_report(rejected, output / "bigfive_last_rejected.json")
        return rejected
    # Fit the live model on training and validation only. The final test remains unseen.
    fitting = train_rows + validation_rows
    model = fit([row.text for row in fitting], np.array([row.scores for row in fitting]))
    report = {"status": "trained", "task": "questionnaire_linked_persian_big_five",
              "mode": "pilot" if allow_small else "development",
              "questionnaire_id": questionnaire_id, "counts": counts,
              "origins": split_summary(groups),
              "validation_mae": round(model_mae, 4),
              "constant_mean_validation_mae": round(constant_mae, 4),
              "validation_metrics": validation,
              "constant_mean_validation_metrics": baseline,
              "primary_metrics": ["mae", "pearson"],
              "warning": "Live validation only. Reserved test was not evaluated or trained on."
              + (" This is a small-N pilot run, not a reportable result." if allow_small else "")}
    atomic_model(model, output / "bigfive.joblib")
    atomic_report(report, output / "bigfive_metrics.json")
    rejected_path = output / "bigfive_last_rejected.json"
    if rejected_path.exists():
        rejected_path.unlink()
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--labeled", type=Path,
                        default=DATA_DIR / "bigfive_labeled.csv")
    parser.add_argument("--output", type=Path, default=MODEL_DIR)
    parser.add_argument("--pilot", action="store_true",
                        help="Small-N dry run to exercise the pipeline; never a final result")
    args = parser.parse_args()
    print(json.dumps(train(args.labeled, args.output, allow_small=args.pilot),
                     ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

