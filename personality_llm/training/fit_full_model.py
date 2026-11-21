"""Train the questionnaire-labelled Persian Big Five model (method 3).

Fits TF-IDF + Ridge on every respondent in the labelled table and saves it to
``models/questionnaire_30``. This is an exploratory model while the sample is
small; its honest accuracy is the leave-one-out figure written next to it.

    python -m personality_llm.training.fit_full_model
"""

import argparse
import json
from pathlib import Path

import joblib
import numpy as np

from personality_llm.evaluation.compare_methods import trained_loo_predictions
from personality_llm.evaluation.metrics import evaluate
from personality_llm.schema import QUESTIONNAIRE_DIRS, QUESTIONNAIRE_METRICS_FILE, QUESTIONNAIRE_MODEL_FILE
from personality_llm.training.bigfive import fit
from personality_llm.training.labels import read_participants

ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--labeled", type=Path, default=ROOT / "data/processed/bigfive_labeled.csv")
    parser.add_argument("--output", type=Path,
                        default=ROOT / "models" / QUESTIONNAIRE_DIRS[0])
    args = parser.parse_args()
    groups, _ = read_participants(args.labeled)
    rows = [row for group in groups.values() for row in group]
    model = fit([row.text for row in rows], np.array([row.scores for row in rows], float))
    predictions, _ = trained_loo_predictions(rows)
    truth = np.array([row.scores for row in rows], float)
    loo = np.array([predictions[row.participant_id] for row in rows], float)
    evaluation = evaluate(truth, loo)
    # With a constant predictor, accuracy is just the share of respondents above the
    # 0.5 cut. Report that reference next to accuracy so nobody quotes 0.87 as skill.
    always_high = float(np.mean([row["true_high_share"] for row in evaluation["per_trait"].values()]))
    report = {"task": "questionnaire_labelled_persian_big_five", "participants": len(rows),
              "status": "exploratory", "leave_one_out": evaluation["mean"],
              "always_high_accuracy": round(always_high, 4),
              "accuracy_note": ("Accuracy only reflects the share of respondents at or above "
                                "0.5 because the model predicts a near-constant score; compare "
                                "it with always_high_accuracy instead of reading it as skill."),
              "warning": (f"n={len(rows)}; exploratory model, not a validated assessment.")}
    args.output.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, args.output / QUESTIONNAIRE_MODEL_FILE)
    (args.output / QUESTIONNAIRE_METRICS_FILE).write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
