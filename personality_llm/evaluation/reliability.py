"""Internal-consistency reliability (Cronbach alpha, McDonald omega) per trait.

Reverse-keyed items are flipped with the same rule as ``survey.store.score_answers``
before any statistic is computed. With very small samples the estimates are
unstable, so every report carries an explicit warning.

    python -m personality_llm.evaluation.reliability data/raw/survey_export/Export_pilot.xlsx
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

from personality_llm.schema import TRAITS
from personality_llm.survey.store import inventory
from personality_llm.training.import_survey_export import read_xlsx

MIN_RELIABLE_N = 100
OMEGA_ITERATIONS = 200
BOOTSTRAP_SAMPLES = 2000
BOOTSTRAP_SEED = 42


def keyed_matrix(rows, items):
    """Return ``{trait: array (respondents, items)}`` with reverse items flipped."""
    matrices = {}
    for trait in TRAITS:
        group = [item for item in items if item["trait"] == trait]
        matrices[trait] = np.array(
            [[6 - row[str(item["id"])] if item["reverse"] else row[str(item["id"])]
              for item in group] for row in rows], float)
    return matrices


def cronbach_alpha(matrix):
    matrix = np.asarray(matrix, float)
    count = matrix.shape[1]
    if matrix.shape[0] < 2 or count < 2:
        return None
    total_variance = matrix.sum(axis=1).var(ddof=1)
    if total_variance == 0:
        return None
    item_variance = matrix.var(axis=0, ddof=1).sum()
    return round(float(count / (count - 1) * (1 - item_variance / total_variance)), 4)


def mcdonald_omega(matrix):
    """Omega total from a one-factor model fitted by iterated principal axes."""
    matrix = np.asarray(matrix, float)
    if matrix.shape[0] < 3 or matrix.shape[1] < 3:
        return None
    if np.any(matrix.std(axis=0, ddof=1) == 0):
        return None
    correlation = np.corrcoef(matrix, rowvar=False)
    communality = np.clip(1 - 1 / np.diag(np.linalg.pinv(correlation)), 0.05, 0.995)
    loadings = np.sqrt(communality)
    for _ in range(OMEGA_ITERATIONS):
        reduced = correlation.copy()
        np.fill_diagonal(reduced, communality)
        values, vectors = np.linalg.eigh(reduced)
        top = int(np.argmax(values))
        loadings = vectors[:, top] * np.sqrt(max(values[top], 0))
        updated = np.clip(loadings ** 2, 0.005, 0.995)
        converged = np.max(np.abs(updated - communality)) < 1e-8
        communality = updated
        if converged:
            break
    if loadings.sum() < 0:
        loadings = -loadings
    common = float(loadings.sum() ** 2)
    unique = float(np.sum(1 - np.clip(loadings ** 2, 0, 0.995)))
    return round(common / (common + unique), 4)


def _alpha_interval(matrix, samples=BOOTSTRAP_SAMPLES, seed=BOOTSTRAP_SEED):
    """Percentile bootstrap CI for alpha that resamples respondents, not items."""
    matrix = np.asarray(matrix, float)
    point = cronbach_alpha(matrix)
    if point is None or matrix.shape[0] < 3:
        return None
    rng = np.random.default_rng(seed)
    count = matrix.shape[0]
    values = []
    for _ in range(samples):
        drawn = matrix[rng.integers(0, count, count)]
        value = cronbach_alpha(drawn)
        if value is not None:
            values.append(value)
    if len(values) < samples // 2:
        return None
    lower, upper = np.percentile(values, [2.5, 97.5])
    return [round(float(lower), 4), round(float(upper), 4)]


def reliability(rows, items):
    matrices = keyed_matrix(rows, items)
    per_trait = {trait: {"items": int(matrix.shape[1]), "alpha": cronbach_alpha(matrix),
                         "omega": mcdonald_omega(matrix),
                         "alpha_ci": _alpha_interval(matrix)}
                 for trait, matrix in matrices.items()}
    mean = {}
    for key in ("alpha", "omega"):
        values = [entry[key] for entry in per_trait.values() if entry[key] is not None]
        mean[key] = round(sum(values) / len(values), 4) if values else None
    report = {"n": len(rows), "mean": mean, "per_trait": per_trait}
    intervals = [entry["alpha_ci"] for entry in per_trait.values() if entry["alpha_ci"]]
    report["mean"]["alpha_ci"] = (
        [round(float(np.mean([low for low, _ in intervals])), 4),
         round(float(np.mean([high for _, high in intervals])), 4)] if intervals else None)
    if len(rows) < MIN_RELIABLE_N:
        report["warning"] = (f"n={len(rows)} کمتر از {MIN_RELIABLE_N} است؛ آلفا و امگا ناپایدارند و فقط "
                             "اکتشافی‌اند. پهنای بازهٔ اطمینان کنار هر آلفا همین ناپایداری را نشان می‌دهد.")
    return report


def answers_from_export(path, questionnaire=None):
    questionnaire = questionnaire or inventory()
    sheet = read_xlsx(path)
    if not sheet:
        raise ValueError("فایل خروجی خالی است.")
    header = sheet[0]
    columns = {item["id"]: "Q%03d" % int(item["id"]) for item in questionnaire["items"]}
    if any(column not in header for column in columns.values()):
        raise ValueError("ستون‌های پاسخ گویه‌ها (Q001..Q050) کامل نیست.")
    position = {name: header.index(name) for name in columns.values()}
    rows = []
    for row in sheet[1:]:
        try:
            answers = {str(item_id): int(float(row[position[column]]))
                       for item_id, column in columns.items()}
        except (ValueError, IndexError):
            continue
        if all(value in range(1, 6) for value in answers.values()):
            rows.append(answers)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("export", type=Path)
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()
    questionnaire = inventory()
    report = reliability(answers_from_export(args.export, questionnaire), questionnaire["items"])
    report["questionnaire_id"] = questionnaire["id"]
    text = json.dumps(report, ensure_ascii=False, indent=2)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text, encoding="utf-8")
    sys.stdout.reconfigure(encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
