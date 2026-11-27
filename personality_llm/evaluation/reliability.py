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
from personality_llm.training.import_survey_export import parse_option, read_xlsx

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


def _alpha_draws(matrix, indices):
    if cronbach_alpha(matrix) is None:
        return np.full(len(indices), np.nan)
    draws = matrix[indices]
    total = draws.sum(axis=-1).var(axis=-1, ddof=1)
    items = draws.var(axis=1, ddof=1).sum(axis=-1)
    ratio = np.divide(items, total, out=np.full_like(total, np.nan), where=total > 0)
    count = matrix.shape[1]
    return count / (count - 1) * (1 - ratio)


def _interval(values):
    finite = values[np.isfinite(values)]
    if not len(finite) or len(finite) * 2 < len(values):
        return None
    lower, upper = np.percentile(finite, [2.5, 97.5])
    return [round(float(lower), 4), round(float(upper), 4)]


def reliability(rows, items):
    matrices = keyed_matrix(rows, items)
    count = len(rows)
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    indices = rng.integers(0, count, (BOOTSTRAP_SAMPLES, count)) if count >= 3 else None
    draws = {trait: _alpha_draws(matrix, indices) for trait, matrix in matrices.items()} if indices is not None else {}
    per_trait = {trait: {"items": int(matrix.shape[1]), "alpha": cronbach_alpha(matrix),
                         "omega": mcdonald_omega(matrix),
                         "alpha_ci": _interval(draws[trait]) if trait in draws else None}
                 for trait, matrix in matrices.items()}
    mean = {}
    for key in ("alpha", "omega"):
        values = [entry[key] for entry in per_trait.values() if entry[key] is not None]
        mean[key] = round(sum(values) / len(values), 4) if values else None
    report = {"n": len(rows), "mean": mean, "per_trait": per_trait}
    defined = [draws[trait] for trait, entry in per_trait.items()
               if trait in draws and entry["alpha"] is not None]
    report["mean"]["alpha_ci"] = _interval(np.mean(defined, axis=0)) if defined else None
    if len(rows) < MIN_RELIABLE_N:
        report["warning"] = (f"n={len(rows)} کمتر از {MIN_RELIABLE_N} است؛ آلفا و امگا ناپایدارند و فقط "
                             "اکتشافی‌اند. پهنای بازهٔ اطمینان کنار هر آلفا همین ناپایداری را نشان می‌دهد.")
    return report


def answers_from_export(path, questionnaire=None, *, participant_ids=None):
    questionnaire = questionnaire or inventory()
    sheet = read_xlsx(path)
    if not sheet:
        raise ValueError("فایل خروجی خالی است.")
    header = sheet[0]
    columns = {item["id"]: "Q%03d" % int(item["id"]) for item in questionnaire["items"]}
    required = {*columns.values(), "participant_id", "questionnaire_id"}
    if not required.issubset(header):
        raise ValueError("ستون‌های پاسخ گویه‌ها یا شناسه‌های پرسش‌نامه کامل نیست.")
    position = {name: header.index(name) for name in required}
    rows, seen = [], set()
    for row in sheet[1:]:
        try:
            participant = row[position["participant_id"]].strip()
            if (not participant or participant in seen or
                    row[position["questionnaire_id"]].strip() != questionnaire["id"] or
                    (participant_ids is not None and participant not in participant_ids)):
                continue
            answers = {str(item_id): parse_option(row[position[column]])
                       for item_id, column in columns.items()}
        except (ValueError, IndexError):
            continue
        seen.add(participant)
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
