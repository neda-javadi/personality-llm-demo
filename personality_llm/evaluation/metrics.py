"""Evaluation metrics for Big Five score estimates on a 0-1 scale.

Primary metrics (continuous): MAE and correlation (Pearson, Spearman) per trait
and averaged over traits. Scale-free MAE (``z_mae``) and a skill score against
the constant-mean baseline make methods with different score scales comparable.
Low/high classification metrics (Accuracy, Precision, Recall, F1) are still
computed for compatibility, but the fixed 0.5 cut is arbitrary for a pilot
sample, so reports do not rely on them. A constant-mean baseline is provided so
a model is never reported without its trivial reference.

Correlation is only meaningful when predictions actually vary between people.
``SPREAD_RATIO_MIN`` gates it: if the standard deviation of the predictions is
below that fraction of the truth standard deviation, the method is treated as
producing a (near-)constant output and Pearson/Spearman are reported as
undefined instead of a number. Without this gate a model that always answers
the sample mean still collects a large correlation, because under
leave-one-out its prediction is the mean of the other respondents and is
therefore mechanically anti-correlated with the held-out person.
"""

from __future__ import annotations

import math

import numpy as np
from scipy.stats import pearsonr, spearmanr
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score

from personality_llm.config import SEED
from personality_llm.schema import TRAITS

HIGH_THRESHOLD = 0.5
MIN_CORRELATION_N = 3
PERMUTATIONS = 5000
ARTIFACT_CORRELATION = -0.3
ARTIFACT_MAE_GAP = 0.15
SPREAD_RATIO_MIN = 0.10
MIN_TRAITS_FOR_MEAN = 3


def _clean(value):
    value = float(value)
    return None if math.isnan(value) else round(value, 4)


def to_binary(values, threshold=HIGH_THRESHOLD):
    """Map scores to 0 (low) / 1 (high); a score equal to the threshold is high."""
    return (np.asarray(values, dtype=float) >= threshold).astype(int)


def mae(y_true, y_pred):
    return float(np.mean(np.abs(np.asarray(y_true, float) - np.asarray(y_pred, float))))


def correlation(y_true, y_pred, kind="pearson"):
    """Correlation, or ``nan`` when it is undefined (too few or constant values)."""
    y_true, y_pred = np.asarray(y_true, float), np.asarray(y_pred, float)
    if len(y_true) < MIN_CORRELATION_N or np.ptp(y_true) == 0 or np.ptp(y_pred) == 0:
        return float("nan")
    function = pearsonr if kind == "pearson" else spearmanr
    return float(function(y_true, y_pred)[0])


def standardized_mae(y_true, y_pred):
    """MAE after z-scoring both vectors; ``nan`` when either has no spread."""
    y_true, y_pred = np.asarray(y_true, float), np.asarray(y_pred, float)
    if len(y_true) < 2 or np.ptp(y_true) == 0 or np.ptp(y_pred) == 0:
        return float("nan")
    true_z = (y_true - y_true.mean()) / y_true.std()
    pred_z = (y_pred - y_pred.mean()) / y_pred.std()
    return float(np.mean(np.abs(true_z - pred_z)))


def trait_metrics(y_true, y_pred, threshold=HIGH_THRESHOLD):
    y_true, y_pred = np.asarray(y_true, float), np.clip(np.asarray(y_pred, float), 0, 1)
    real, predicted = to_binary(y_true, threshold), to_binary(y_pred, threshold)
    truth_sd, pred_sd = float(np.std(y_true)), float(np.std(y_pred))
    spread_ratio = pred_sd / truth_sd if truth_sd > 0 else float("nan")
    rankable = bool(spread_ratio >= SPREAD_RATIO_MIN)
    return {"n": int(len(y_true)),
            "mae": _clean(mae(y_true, y_pred)),
            "z_mae": _clean(standardized_mae(y_true, y_pred)),
            "pearson": _clean(correlation(y_true, y_pred, "pearson")) if rankable else None,
            "spearman": _clean(correlation(y_true, y_pred, "spearman")) if rankable else None,
            "accuracy": _clean(accuracy_score(real, predicted)),
            "precision_macro": _clean(precision_score(real, predicted, average="macro", zero_division=0)),
            "recall_macro": _clean(recall_score(real, predicted, average="macro", zero_division=0)),
            "f1_macro": _clean(f1_score(real, predicted, average="macro", zero_division=0)),
            "true_high_share": _clean(real.mean()),
            "spread_ratio": _clean(spread_ratio), "rankable": rankable}


def evaluate(y_true, y_pred, threshold=HIGH_THRESHOLD):
    """Return per-trait metrics plus their mean; ``y_*`` have shape (n, 5)."""
    y_true, y_pred = np.asarray(y_true, float), np.asarray(y_pred, float)
    if y_true.shape != y_pred.shape or y_true.ndim != 2 or y_true.shape[1] != len(TRAITS):
        raise ValueError("y_true and y_pred must both have shape (n, 5)")
    if len(y_true) == 0:
        raise ValueError("At least one sample is required")
    per_trait = {trait: trait_metrics(y_true[:, i], y_pred[:, i], threshold)
                 for i, trait in enumerate(TRAITS)}
    keys = [key for key in next(iter(per_trait.values()))
            if key not in {"n", "true_high_share", "spread_ratio", "rankable"}]
    mean = {}
    for key in keys:
        values = [row[key] for row in per_trait.values() if row[key] is not None]
        mean[key] = round(sum(values) / len(values), 4) if values else None
    ranked = [row for row in per_trait.values() if row["pearson"] is not None]
    if len(ranked) < MIN_TRAITS_FOR_MEAN:
        mean["pearson"] = mean["spearman"] = None
    if len(ranked) < len(per_trait):
        mean["ranked_traits"] = len(ranked)
    return {"threshold": threshold, "n": int(len(y_true)), "mean": mean, "per_trait": per_trait}


def constant_baseline(train_targets, y_true, threshold=HIGH_THRESHOLD):
    """Evaluate predicting the training mean for every sample."""
    train_targets = np.asarray(train_targets, float)
    prediction = np.tile(train_targets.mean(axis=0), (len(y_true), 1))
    return evaluate(y_true, prediction, threshold)


def correlation_p_value(y_true, y_pred):
    """Two-sided p-value of the Pearson correlation, or ``nan`` when undefined."""
    y_true, y_pred = np.asarray(y_true, float), np.asarray(y_pred, float)
    if len(y_true) < MIN_CORRELATION_N or np.ptp(y_true) == 0 or np.ptp(y_pred) == 0:
        return float("nan")
    return float(pearsonr(y_true, y_pred)[1])


def holm_adjust(p_values):
    """Holm step-down correction; ``None`` entries are left out of the family."""
    indexed = sorted((value, index) for index, value in enumerate(p_values) if value is not None)
    adjusted = [None] * len(p_values)
    running = 0.0
    for rank, (value, index) in enumerate(indexed):
        running = max(running, min(1.0, value * (len(indexed) - rank)))
        adjusted[index] = round(running, 4)
    return adjusted


def permutation_p_value(y_true, y_pred, *, n_perm=PERMUTATIONS, seed=SEED):
    """One-sided permutation p-value for a positive Pearson correlation.

    The truth is shuffled ``n_perm`` times; the p-value is the share of shuffles
    whose correlation is at least the observed one. One-sided on purpose: a
    strongly negative correlation (typical of leave-one-out mean predictions)
    is an artifact, never evidence of a useful method.
    """
    y_true, y_pred = np.asarray(y_true, float), np.asarray(y_pred, float)
    if len(y_true) < MIN_CORRELATION_N or np.ptp(y_true) == 0 or np.ptp(y_pred) == 0:
        return float("nan")
    observed = correlation(y_true, y_pred)
    truth_centered = y_true - y_true.mean()
    pred_centered = y_pred - y_pred.mean()
    scale = math.sqrt(float(truth_centered @ truth_centered) * float(pred_centered @ pred_centered))
    rng = np.random.default_rng(seed)
    shuffled = rng.permuted(np.tile(truth_centered, (n_perm, 1)), axis=1)
    permuted = shuffled @ pred_centered / scale
    return float((1 + np.sum(permuted >= observed - 1e-12)) / (n_perm + 1))


def skill_score(y_true, y_pred, y_baseline):
    """``1 - MSE_model / MSE_baseline`` per trait and averaged; positive beats the baseline."""
    y_true = np.asarray(y_true, float)
    y_pred = np.clip(np.asarray(y_pred, float), 0, 1)
    y_baseline = np.asarray(y_baseline, float)
    per_trait = {}
    for index, trait in enumerate(TRAITS):
        baseline_error = float(np.mean((y_true[:, index] - y_baseline[:, index]) ** 2))
        model_error = float(np.mean((y_true[:, index] - y_pred[:, index]) ** 2))
        per_trait[trait] = None if baseline_error == 0 else round(1 - model_error / baseline_error, 4)
    values = [value for value in per_trait.values() if value is not None]
    return {"mean": round(sum(values) / len(values), 4) if values else None, "per_trait": per_trait}


def _skill_by_trait(y_true, y_pred, y_baseline):
    """Skill per trait for stacked samples; trailing axes are ``(..., n, 5)``."""
    baseline_error = np.mean((y_true - y_baseline) ** 2, axis=-2)
    model_error = np.mean((y_true - y_pred) ** 2, axis=-2)
    with np.errstate(divide="ignore", invalid="ignore"):
        skill = 1 - model_error / baseline_error
    return np.where(baseline_error > 0, skill, np.nan)


def skill_uncertainty(y_true, y_pred, y_baseline, *, n_boot=2000, seed=SEED, level=0.95,
                      n_perm=PERMUTATIONS):
    """Bootstrap intervals and one-sided permutation p-values for the skill score.

    A skill point estimate alone cannot show that a method beats the baseline on
    30 people. The interval answers how large the gain could plausibly be; the
    permutation test keeps the baseline errors fixed and shuffles the model's
    predictions between respondents, which is the null of "the model's scores
    carry no information about who is who". p-values are Holm-corrected across
    traits; the mean entry uses its own (uncorrected) permutation distribution.
    """
    y_true = np.asarray(y_true, float)
    y_pred = np.clip(np.asarray(y_pred, float), 0, 1)
    y_baseline = np.asarray(y_baseline, float)
    columns = list(range(len(TRAITS)))
    options = {"n_boot": n_boot, "seed": seed, "level": level}

    size = len(y_true)

    def summarise(block, selected):
        """Mean skill over the selected traits for every row of ``block``."""
        with np.errstate(invalid="ignore"):
            return np.nanmean(block[:, selected], axis=1)

    def interval(selected):
        rng = np.random.default_rng(seed)
        index = rng.integers(0, size, (n_boot, size))
        block = _skill_by_trait(y_true[index], y_pred[index], y_baseline[index])
        values = summarise(block.reshape(n_boot, len(TRAITS)), selected)
        values = values[~np.isnan(values)]
        if len(values) < n_boot / 2:
            return [None, None]
        low, high = np.percentile(values, [(1 - level) / 2 * 100, (1 + level) / 2 * 100])
        return [_clean(low), _clean(high)]

    def permutation(selected):
        observed = summarise(_skill_by_trait(y_true[None], y_pred[None], y_baseline[None]),
                             selected)[0]
        if math.isnan(observed):
            return None
        rng = np.random.default_rng(seed)
        order = np.argsort(rng.random((n_perm, size)), axis=1)
        block = _skill_by_trait(y_true[None], y_pred[order], y_baseline[None])
        values = summarise(block, selected)
        hits = int(np.sum(values[~np.isnan(values)] >= observed))
        return round((hits + 1) / (n_perm + 1), 4)

    per_trait, p_values = {}, []
    for index, trait in enumerate(TRAITS):
        spread = float(np.std(y_true[:, index]))
        rankable = bool(spread > 0 and np.std(y_pred[:, index]) / spread >= SPREAD_RATIO_MIN)
        entry = {"skill_ci": interval([index]), "skill_perm_p": permutation([index]),
                 "rankable": rankable}
        per_trait[trait] = entry
        if entry["skill_perm_p"] is not None:
            p_values.append(entry["skill_perm_p"])
    if p_values:
        for trait, adjusted in zip([trait for trait in TRAITS
                                    if per_trait[trait]["skill_perm_p"] is not None],
                                   holm_adjust(p_values)):
            per_trait[trait]["skill_perm_p_holm"] = adjusted
    rankable_mean = bool(sum(entry["rankable"] for entry in per_trait.values()) >= MIN_TRAITS_FOR_MEAN)
    return {**options, "n": int(len(y_true)),
            "mean": {"skill_ci": interval(columns), "skill_perm_p": permutation(columns),
                     "rankable": rankable_mean},
            "per_trait": per_trait}


def diagnose(mean_pearson, mean_mae, baseline_mae, skill):
    """Label a method as informative, uninformative or a leave-one-out artifact."""
    near_baseline = (baseline_mae is not None and baseline_mae > 0
                     and abs(mean_mae - baseline_mae) / baseline_mae <= ARTIFACT_MAE_GAP)
    if mean_pearson is None:
        return "no_information"
    if mean_pearson is not None and mean_pearson <= ARTIFACT_CORRELATION and near_baseline:
        return "artificial_anticorrelation"
    if skill is None or skill <= 0:
        return "no_information"
    return "above_baseline"


def bootstrap_interval(statistic, y_true, y_pred, *, n_boot, seed, level):
    """Percentile bootstrap interval over respondents; ``[None, None]`` if unstable."""
    rng = np.random.default_rng(seed)
    size = len(y_true)
    values = []
    for _ in range(n_boot):
        index = rng.integers(0, size, size)
        value = statistic(y_true[index], y_pred[index])
        if not math.isnan(value):
            values.append(value)
    if len(values) < n_boot / 2:
        return [None, None]
    low, high = np.percentile(values, [(1 - level) / 2 * 100, (1 + level) / 2 * 100])
    return [_clean(low), _clean(high)]


def _mean_over_traits(function, columns=None):
    """Average a per-trait statistic; ``columns`` restricts it to rankable traits.

    Restricting matters for the bootstrap: the point estimate in ``evaluate``
    averages only rankable traits, so an interval averaged over all five would
    describe a different quantity and can even exclude the point estimate.
    """
    def statistic(y_true, y_pred):
        indices = range(y_true.shape[1]) if columns is None else columns
        values = [function(y_true[:, i], y_pred[:, i]) for i in indices]
        values = [value for value in values if not math.isnan(value)]
        return float(np.mean(values)) if values else float("nan")
    return statistic


def uncertainty(y_true, y_pred, *, n_boot=2000, seed=SEED, level=0.95, with_correlation=True,
                n_perm=PERMUTATIONS):
    """Bootstrap intervals for MAE and Pearson r, plus p-values with Holm correction.

    Meant for small samples, where a point estimate alone is misleading. Every
    resample draws respondents with replacement and keeps all five traits together.
    Besides the parametric p-value, a one-sided permutation p-value is reported.
    """
    y_true = np.asarray(y_true, float)
    y_pred = np.clip(np.asarray(y_pred, float), 0, 1)
    options = {"n_boot": n_boot, "seed": seed, "level": level}
    per_trait, ranked_traits, p_values, permutation_values = {}, [], [], []
    for i, trait in enumerate(TRAITS):
        truth, predicted = y_true[:, i], y_pred[:, i]
        entry = {"mae_ci": bootstrap_interval(mae, truth, predicted, **options)}
        spread = float(np.std(truth))
        rankable = bool(spread > 0 and np.std(predicted) / spread >= SPREAD_RATIO_MIN)
        entry["rankable"] = rankable
        if with_correlation and rankable:
            entry["pearson_ci"] = bootstrap_interval(correlation, truth, predicted, **options)
            entry["pearson_p"] = _clean(correlation_p_value(truth, predicted))
            ranked_traits.append(trait)
            p_values.append(entry["pearson_p"])
            entry["pearson_perm_p"] = _clean(permutation_p_value(truth, predicted,
                                                                 n_perm=n_perm, seed=seed))
            permutation_values.append(entry["pearson_perm_p"])
        per_trait[trait] = entry
    if with_correlation and p_values:
        for trait, adjusted, adjusted_perm in zip(ranked_traits, holm_adjust(p_values),
                                                  holm_adjust(permutation_values)):
            per_trait[trait]["pearson_p_holm"] = adjusted
            per_trait[trait]["pearson_perm_p_holm"] = adjusted_perm
    mean = {"mae_ci": bootstrap_interval(_mean_over_traits(mae), y_true, y_pred, **options)}
    if with_correlation and sum(entry["rankable"] for entry in per_trait.values()) >= MIN_TRAITS_FOR_MEAN:
        ranked_columns = [index for index, trait in enumerate(TRAITS) if per_trait[trait]["rankable"]]
        mean["pearson_ci"] = bootstrap_interval(_mean_over_traits(correlation, ranked_columns),
                                                y_true, y_pred, **options)
    return {**options, "n": int(len(y_true)), "mean": mean, "per_trait": per_trait}


def leave_one_out_predictions(y_true):
    """Predict each respondent with the mean of all the others."""
    y_true = np.asarray(y_true, float)
    if len(y_true) < 2:
        raise ValueError("At least two samples are required")
    return (y_true.sum(axis=0) - y_true) / (len(y_true) - 1)


def leave_one_out_baseline(y_true, threshold=HIGH_THRESHOLD):
    """Fair constant-mean baseline when no separate training group exists.

    The leave-one-out mean is perfectly anti-correlated with the truth by
    construction, so correlation and the scale-free MAE are reported as undefined.
    """
    report = evaluate(y_true, leave_one_out_predictions(y_true), threshold)
    for row in report["per_trait"].values():
        row["pearson"] = row["spearman"] = row["z_mae"] = None
    report["mean"]["pearson"] = report["mean"]["spearman"] = report["mean"]["z_mae"] = None
    return report


def summary_line(report):
    mean = report["mean"]
    return (f"MAE={mean['mae']} zMAE={mean['z_mae']} r={mean['pearson']} "
            f"rho={mean['spearman']}")
