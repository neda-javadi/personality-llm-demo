"""Presentation charts for the three-method comparison (needs matplotlib).

Run after ``compare_methods``: python -m personality_llm.evaluation.plots
Writes ``metrics.png`` (MAE and Pearson with 95% intervals) and ``scatter.png``
(true versus predicted scores per trait) into ``models/comparison/``.
"""

import argparse
import json
from pathlib import Path

import numpy as np

from personality_llm.schema import TRAITS
from personality_llm.evaluation.compare_methods import (DEFAULT_CACHE, DEFAULT_LABELED, DEFAULT_OUTPUT,
                                                        llm_predictions, load_reference,
                                                        trained_loo_predictions)
from personality_llm.evaluation.metrics import SPREAD_RATIO_MIN

METHOD_LABELS = {"constant_mean_baseline": "Constant mean", "llm": "LLM (API)",
                 "trained_model": "Questionnaire model (LOO)",
                 "llm_calibrated": "LLM, calibrated", "parsbert_loo": "ParsBERT + Ridge (LOO)",
                 "dataset_model": "SENTANCES1 model",
                 "dataset_calibrated": "SENTANCES1, calibrated"}
METHOD_COLORS = {"constant_mean_baseline": "#8a8f98", "llm": "#d9822b", "trained_model": "#2f6db5",
                 "llm_calibrated": "#b5322f", "parsbert_loo": "#5c8a3a", "dataset_model": "#7a5ca8",
                 "dataset_calibrated": "#1f7a6b"}
SCATTER_METHODS = ("llm", "llm_calibrated", "dataset_model", "dataset_calibrated",
                   "trained_model")


def _pyplot():
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot
    return pyplot


def _interval(report, method, metric):
    section = report.get("uncertainty", {}).get(method, {}).get("mean", {})
    value = report["methods"][method]["mean"].get(metric)
    bounds = section.get(metric + "_ci")
    if value is None or not bounds:
        return value, None
    return value, (value - bounds[0], bounds[1] - value)


def plot_metrics(report, path):
    pyplot = _pyplot()
    figure, axes = pyplot.subplots(1, 2, figsize=(10, 4.2))
    for axis, metric, title in ((axes[0], "mae", "MAE (lower is better)"),
                                (axes[1], "pearson", "Pearson r (higher is better)")):
        for position, method in enumerate(report["methods"]):
            value, error = _interval(report, method, metric)
            if value is None:
                axis.text(position, 0.5, "no\nsignal", ha="center", va="center",
                          transform=axis.get_xaxis_transform(), color="#555555", fontsize=8)
                continue
            bars = axis.bar(position, value, color=METHOD_COLORS.get(method, "#444444"))
            if error:
                axis.errorbar(position, value, yerr=[[error[0]], [error[1]]], color="black", capsize=4)
            top = value + (error[1] if error else 0)
            axis.annotate(f"{value:.3f}", (position, top), textcoords="offset points",
                          xytext=(0, 4), ha="center", fontsize=8)
        axis.set_xticks(range(len(report["methods"])))
        axis.set_xticklabels([METHOD_LABELS.get(name, name) for name in report["methods"]],
                             rotation=22, ha="right", fontsize=8)
        axis.axhline(0, color="black", linewidth=0.8)
        axis.set_title(title)
    figure.suptitle(f"Method comparison, n={report['n_compared']} (exploratory, 95% bootstrap intervals)")
    figure.tight_layout()
    figure.savefig(path, dpi=160)
    pyplot.close(figure)


def trait_label(actual, predicted):
    """Subtitle for one scatter panel, using the report's spread gate.

    A near-constant prediction has no rank information, so printing its
    correlation would contradict ``comparison.json`` (which reports ``null``).
    """
    actual, predicted = np.asarray(actual, float), np.asarray(predicted, float)
    spread_ratio = predicted.std() / actual.std() if actual.std() > 0 else 0.0
    if len(actual) > 2 and spread_ratio >= SPREAD_RATIO_MIN:
        return f"r={np.corrcoef(actual, predicted)[0, 1]:.2f}"
    return f"no signal\n(spread {spread_ratio:.2f}×)"


def plot_scatter(rows, predictions, path):
    pyplot = _pyplot()
    methods = [name for name in SCATTER_METHODS if predictions.get(name)]
    figure, axes = pyplot.subplots(len(methods), len(TRAITS), figsize=(14, 3.2 * len(methods)),
                                   squeeze=False)
    for row_index, method in enumerate(methods):
        for column, trait in enumerate(TRAITS):
            axis = axes[row_index][column]
            people = [row for row in rows if row.participant_id in predictions[method]]
            actual = np.array([row.scores[column] for row in people], float)
            predicted = np.array([predictions[method][row.participant_id][column] for row in people], float)
            axis.scatter(actual, predicted, color=METHOD_COLORS[method], alpha=0.8)
            axis.plot([0, 1], [0, 1], color="#aaaaaa", linestyle="--", linewidth=1)
            axis.set_title(f"{trait}\n{trait_label(actual, predicted)}", fontsize=10)
            axis.set_xlim(0, 1)
            axis.set_ylim(0, 1)
            if column == 0:
                axis.set_ylabel(METHOD_LABELS[method] + "\npredicted")
            if row_index == len(methods) - 1:
                axis.set_xlabel("questionnaire score")
    figure.suptitle("Questionnaire score versus text-based prediction (dashed: perfect agreement)")
    figure.tight_layout()
    figure.savefig(path, dpi=160)
    pyplot.close(figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--comparison", type=Path, default=DEFAULT_OUTPUT / "comparison.json")
    parser.add_argument("--labeled", type=Path, default=DEFAULT_LABELED)
    parser.add_argument("--cache", type=Path, default=DEFAULT_CACHE)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    report = json.loads(args.comparison.read_text(encoding="utf-8"))
    sample = (report.get("methods", {}).get("trained_model") or {}).get("n")
    if isinstance(sample, int):
        METHOD_LABELS["trained_model"] = f"Trained (n={sample}, LOO)"
    args.output.mkdir(parents=True, exist_ok=True)
    plot_metrics(report, args.output / "metrics.png")
    rows, _, _ = load_reference(args.labeled, report.get("split", "all"))
    llm, _ = llm_predictions(rows, cache_path=args.cache, offline=True)
    trained, _ = trained_loo_predictions(rows)
    available = report.get("methods", {})
    predictions = {"llm": llm, "trained_model": trained}
    if "llm_calibrated" in available:
        # Must be the leave-one-out predictions the report scored, not a calibration
        # fitted on all respondents: the latter is in-sample and changes both r and
        # which traits clear the spread gate.
        from personality_llm.training.llm_calibration import leave_one_out
        calibrated = leave_one_out([llm[row.participant_id] for row in rows],
                                   [row.scores for row in rows])
        predictions["llm_calibrated"] = {row.participant_id: list(values)
                                         for row, values in zip(rows, calibrated)}
    if "dataset_model" in available:
        from personality_llm.evaluation.compare_methods import dataset_predictions
        predictions["dataset_model"], _ = dataset_predictions(rows, offline=True)
    if "dataset_calibrated" in available and "dataset_model" in predictions:
        from personality_llm.training.llm_calibration import leave_one_out
        raw = [predictions["dataset_model"][row.participant_id] for row in rows]
        calibrated = leave_one_out(raw, [row.scores for row in rows])
        predictions["dataset_calibrated"] = {row.participant_id: list(values)
                                             for row, values in zip(rows, calibrated)}
    plot_scatter(rows, predictions, args.output / "scatter.png")
    print("Saved:", args.output / "metrics.png", args.output / "scatter.png")


if __name__ == "__main__":
    main()
