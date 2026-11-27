"""Calibrate the SENTANCES1 (English) model onto the questionnaire scale.

The English model ranks respondents reasonably well (positive Pearson on four
of five traits) but its raw scores are badly compressed: the standard deviation
of its predictions is roughly one fifth of the questionnaire's. MAE therefore
looks worse than a constant guess even though the ranking carries information.
A shrunken per-trait line (see :mod:`personality_llm.training.llm_calibration`)
fixes the scale without inventing new signal.

    python -m personality_llm.training.dataset_calibration --offline

The saved file is ``models/dataset_calibration.json``; the running app applies
it automatically when it is present.
"""

import argparse
import json
from pathlib import Path

import numpy as np

from personality_llm.schema import DATASET_CALIBRATION_FILE
from personality_llm.training.llm_calibration import DEFAULT_SHRINKAGE, evaluation, fit

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def main():
    from personality_llm.evaluation import compare_methods

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--labeled", type=Path, default=compare_methods.DEFAULT_LABELED)
    parser.add_argument("--cache", type=Path, default=compare_methods.DEFAULT_CACHE)
    parser.add_argument("--model", type=Path, default=compare_methods.DEFAULT_DATASET_MODEL)
    parser.add_argument("--shrinkage", type=float, default=DEFAULT_SHRINKAGE)
    parser.add_argument("--offline", action="store_true",
                        help="Use only cached translations/scores (no network)")
    parser.add_argument("--output", type=Path,
                        default=PROJECT_ROOT / "models" / DATASET_CALIBRATION_FILE)
    args = parser.parse_args()
    rows, _, _ = compare_methods.load_reference(args.labeled)
    predictions, status = compare_methods.dataset_predictions(
        rows, model_path=args.model, cache_path=args.cache, offline=args.offline)
    rows = [row for row in rows if row.participant_id in predictions]
    if len(rows) < 4:
        parser.error("برای ارزیابی کالیبراسیون دست‌کم چهار نمونه لازم است؛ کش/مدل دیتاست را بررسی کنید.")
    raw = np.array([predictions[row.participant_id] for row in rows], float)
    truth = np.array([row.scores for row in rows], float)
    params = fit(raw, truth, args.shrinkage)
    params["source"] = "dataset_model"
    params["evaluation"] = evaluation(raw, truth, args.shrinkage)
    params["warning"] = ("کالیبراسیون روی همان ۳۰ پاسخ‌دهندهٔ پرسش‌نامه برازش شده و ارزیابی آن "
                         "درون‌نمونه‌ای/اکتشافی است؛ مقیاس را اصلاح می‌کند، نه قدرت تفکیک را.")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(params, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(params["evaluation"], ensure_ascii=False, indent=2))
    print("saved to", args.output, "| n =", len(rows), "| offline:", args.offline,
          "| cached:", status.get("from_cache"))


if __name__ == "__main__":
    main()
