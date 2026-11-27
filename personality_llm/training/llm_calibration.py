"""Calibrate raw Big Five scores against questionnaire scores (shrunken per-trait line).

The same fit is used for the online LLM and for the SENTANCES1 model. Their raw
scores live on very different scales (the LLM spreads widely, the English model
is compressed into a narrow band), so the shrinkage penalty is **relative** to
the spread of each predictor: ``slope = cov / (var * (1 + shrinkage))``. A fixed
absolute penalty would erase the signal of a narrow-scale predictor entirely
while barely touching a wide-scale one.
"""

import argparse
import json
from pathlib import Path

import numpy as np

from personality_llm.schema import TRAITS

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_SHRINKAGE = 0.5
FILE_NAME = "llm_calibration.json"


def fit(raw, truth, shrinkage=DEFAULT_SHRINKAGE):
    """Per-trait line that maps raw LLM scores onto the questionnaire scale.

    A negative slope is replaced by zero: it would invert the trait's direction
    (reporting an introvert as extraverted), and on this sample such slopes are
    noise rather than a reproducible reversal.

    ``shrinkage`` is a relative ridge penalty: 0 is ordinary least squares and
    0.5 multiplies the slope by two thirds before the nonnegative constraint.
    """
    raw = np.asarray(raw, float)
    truth = np.asarray(truth, float)
    if raw.shape != truth.shape or raw.ndim != 2 or raw.shape[1] != len(TRAITS) or len(raw) < 3:
        raise ValueError("برای کالیبراسیون دست‌کم سه نمونهٔ پنج‌بعدی لازم است.")
    params = {"shrinkage": shrinkage, "n": int(len(raw)), "traits": {}}
    for index, key in enumerate(TRAITS):
        centered = raw[:, index] - raw[:, index].mean()
        covariance = float((centered * (truth[:, index] - truth[:, index].mean())).sum())
        variance = float((centered ** 2).sum())
        slope = covariance / (variance * (1 + shrinkage) + 1e-12)
        slope = max(0.0, slope)
        params["traits"][key] = {"raw_mean": float(raw[:, index].mean()),
                                 "truth_mean": float(truth[:, index].mean()), "slope": slope}
    return params


def apply(raw, params):
    values = []
    for key, value in zip(TRAITS, raw):
        trait = params["traits"][key]
        values.append(float(np.clip(trait["truth_mean"] + trait["slope"] * (value - trait["raw_mean"]), 0, 1)))
    return values


def leave_one_out(raw, truth, shrinkage=DEFAULT_SHRINKAGE):
    """Predict each respondent using slope and centers fitted on the others."""
    raw = np.asarray(raw, float)
    truth = np.asarray(truth, float)
    if len(raw) < 4:
        raise ValueError("برای ارزیابی کنارگذاری تک‌نفرهٔ کالیبراسیون دست‌کم چهار نمونه لازم است.")
    predictions = []
    for index in range(len(raw)):
        keep = np.arange(len(raw)) != index
        params = fit(raw[keep], truth[keep], shrinkage)
        predictions.append(apply(raw[index], params))
    return np.asarray(predictions)


def evaluation(raw, truth, shrinkage=DEFAULT_SHRINKAGE):
    """Leave-one-out summary of a calibration, for the JSON file and the console."""
    from personality_llm.evaluation.metrics import correlation, leave_one_out_baseline

    raw = np.asarray(raw, float)
    truth = np.asarray(truth, float)
    calibrated = leave_one_out(raw, truth, shrinkage)
    return {
        "mode": "strict_leave_one_out",
        "raw_mae": round(float(np.abs(raw - truth).mean()), 4),
        "calibrated_mae": round(float(np.abs(calibrated - truth).mean()), 4),
        "constant_baseline_mae": leave_one_out_baseline(truth, 0.5)["mean"]["mae"],
        "raw_sd_per_trait": {key: round(float(raw[:, index].std()), 4)
                             for index, key in enumerate(TRAITS)},
        "raw_pearson_per_trait": {key: round(float(correlation(truth[:, index], raw[:, index])), 3)
                                  for index, key in enumerate(TRAITS)},
    }


def main():
    from personality_llm.evaluation import compare_methods

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--labeled", type=Path, default=compare_methods.DEFAULT_LABELED)
    parser.add_argument("--cache", type=Path, default=compare_methods.DEFAULT_CACHE)
    parser.add_argument("--shrinkage", type=float, default=DEFAULT_SHRINKAGE)
    parser.add_argument("--output", type=Path, default=PROJECT_ROOT / "models" / FILE_NAME)
    args = parser.parse_args()
    rows, _, _ = compare_methods.load_reference(args.labeled)
    predictions, status = compare_methods.llm_predictions(rows, cache_path=args.cache, offline=True)
    rows = [row for row in rows if row.participant_id in predictions]
    if len(rows) < 4:
        parser.error("برای ارزیابی کالیبراسیون دست‌کم چهار نمونهٔ ذخیره‌شده لازم است.")
    raw = np.array([predictions[row.participant_id] for row in rows], float)
    truth = np.array([row.scores for row in rows], float)
    params = fit(raw, truth, args.shrinkage)
    params["evaluation"] = evaluation(raw, truth, args.shrinkage)
    params["warning"] = ("کالیبراسیون با تعداد کمی پاسخ‌دهنده برازش شده است؛ بیشتر خطای سوگیری میانگین را "
                         "اصلاح می‌کند و توان تفکیک افراد را بهتر نمی‌کند.")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(params, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(params["evaluation"], ensure_ascii=False, indent=2))
    print("saved to", args.output, "| n =", len(rows), "| llm cache:", status["from_cache"])


if __name__ == "__main__":
    main()
