"""Compare three ways of estimating Big Five scores from Persian text.

* reference - the questionnaire score (ground truth for every respondent);
* llm       - an online LLM through GapGPT (scores cached by text hash);
* dataset   - the SENTANCES1-trained English model; the text is translated through the
  API first and only the resulting scores are cached by text hash;
* trained   - the locally trained model (``models/questionnaire_30/bigfive.joblib``);
  for ``--split all`` it is always evaluated leave-one-out so the saved model never scores
  respondents it was fitted on.

Every method is scored against the questionnaire with the same metrics
(MAE, scale-free z-MAE and correlation) next to a constant-mean baseline, plus
a skill score against that baseline and a one-sided permutation test. The
LLM can be queried several times per text (``--repeats``); scores are averaged
and their spread is reported. Only respondents that every available method
could score are compared, so the table is fair.

    python -m personality_llm.evaluation.compare_methods --offline
    python -m personality_llm.evaluation.compare_methods --repeats 3
    python -m personality_llm.evaluation.compare_methods --split test_reserved
"""

import argparse
import hashlib
import json
import os
import tempfile
from pathlib import Path

import numpy as np

from personality_llm.config import MIN_PARTICIPANTS, SEED, settings
from personality_llm.schema import (COMPARISON_DIR, DATASET_MODEL_DIR, PARSBERT_DIR,
                                    QUESTIONNAIRE_DIRS, QUESTIONNAIRE_MODEL_FILE, TRAITS)
from personality_llm.text import normalize, persian_number
from personality_llm.evaluation.metrics import (constant_baseline, evaluate,
                                                leave_one_out_predictions, diagnose, skill_score,
                                                skill_uncertainty, summary_line, uncertainty)
from personality_llm.privacy import redact_contacts
from personality_llm.training.labels import read_participants

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_LABELED = ROOT / "data/processed/bigfive_labeled.csv"
DEFAULT_CACHE = ROOT / "data/processed/llm_scores_cache.json"
DEFAULT_MODEL = ROOT / "models" / QUESTIONNAIRE_DIRS[0] / QUESTIONNAIRE_MODEL_FILE
DEFAULT_DATASET_MODEL = ROOT / "models" / DATASET_MODEL_DIR / QUESTIONNAIRE_MODEL_FILE
DEFAULT_PARSBERT_LOO = ROOT / "models" / PARSBERT_DIR / "loo_predictions.json"
DEFAULT_OUTPUT = ROOT / "models" / COMPARISON_DIR
DEFAULT_EXPORT = ROOT / "data/raw/survey_export/Export_pilot.xlsx"
SPLITS = ("all", "train", "validation", "test_reserved")
PRIMARY = ("mae", "pearson")
SECONDARY = ("z_mae", "spearman")
DIAGNOSIS_LABELS = {"above_baseline": "بهتر از baseline",
                    "no_information": "بدون اطلاعات (بهبود نسبت به baseline ندارد)",
                    "artificial_anticorrelation": "همبستگی منفی مصنوعی (اثر leave-one-out؛ نه معنادار)"}


def load_reference(path, split="all"):
    groups, metadata = read_participants(path, with_meta=True)
    if split == "all":
        rows = [row for group in groups.values() for row in group]
        others = []
    else:
        rows = list(groups[split])
        others = [row for name, group in groups.items() if name != split for row in group]
    return rows, others, metadata


def _cache_key(model, text):
    return hashlib.sha256((model + "\n" + normalize(text)).encode("utf-8")).hexdigest()


def _repeat_name(model, repeat):
    return model if repeat == 0 else f"{model}#repeat{repeat}"


def _read_cache(path):
    path = Path(path)
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}


def _write_cache(path, cache):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    handle, temporary = tempfile.mkstemp(prefix="llm_cache_", suffix=".json", dir=path.parent)
    try:
        with os.fdopen(handle, "w", encoding="utf-8") as file:
            json.dump(cache, file, ensure_ascii=False, indent=1, sort_keys=True)
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def llm_predictions(rows, *, cache_path=DEFAULT_CACHE, offline=False, analyze=None, model=None,
                    repeats=1):
    """Return ``{participant_id: [five scores]}`` and a status dictionary.

    Contact details are removed before a text is sent or hashed. The cache stores
    scores only, keyed by a hash of the model name, repeat number and the redacted
    text, so no respondent text is written to disk. ``repeats`` queries each text
    several times; the prediction is the mean and the status reports the spread.
    ``offline`` never calls the network and uses whichever repeats are cached.
    """
    repeats = max(1, int(repeats))
    model = model or settings()["GAPGPT_MODEL"] or "unconfigured"
    cache = _read_cache(cache_path)
    predictions, spreads = {}, []
    errors = fresh = served = 0
    if analyze is None and not offline:
        from personality_llm.gapgpt import analyze
        # Measure the provider's spread, not the cache: repeats are real calls.
        def analyze(text, _analyze=analyze):
            return _analyze(text, use_cache=False)
    for row in rows:
        text = redact_contacts(row.text)
        collected = []
        for repeat in range(repeats):
            key = _cache_key(_repeat_name(model, repeat), text)
            if key not in cache and not offline:
                try:
                    result = analyze(text)
                except Exception:
                    errors += 1
                    continue
                cache[key] = {trait: result[trait] for trait in TRAITS}
                fresh += 1
            elif key in cache:
                served += 1
            if key in cache:
                collected.append([cache[key][trait] for trait in TRAITS])
        if collected:
            values = np.array(collected, float)
            predictions[row.participant_id] = [float(value) for value in values.mean(axis=0)]
            if len(collected) > 1:
                spreads.append(values.std(axis=0, ddof=1))
    if fresh:
        _write_cache(cache_path, cache)
    dispersion = None
    if spreads:
        dispersion = {trait: round(float(np.mean([spread[index] for spread in spreads])), 4)
                      for index, trait in enumerate(TRAITS)}
    return predictions, {"model": model, "from_cache": served, "new_calls": fresh,
                         "failed_calls": errors, "offline": offline, "repeats": repeats,
                         "respondents_with_repeats": len(spreads),
                         "mean_sd_across_repeats": dispersion}


def trained_predictions(rows, model_path=DEFAULT_MODEL):
    model_path = Path(model_path)
    if not model_path.is_file():
        return {}, {"available": False,
                    "reason": "مدل آموزش‌دیدهٔ فارسی هنوز وجود ندارد: " + model_path.name}
    import joblib
    model = joblib.load(model_path)
    predicted = np.clip(np.asarray(model.predict([row.text for row in rows]), float), 0, 1)
    return ({row.participant_id: list(values) for row, values in zip(rows, predicted)},
            {"available": True, "model_path": str(model_path)})


def dataset_predictions(rows, *, model_path=DEFAULT_DATASET_MODEL, cache_path=DEFAULT_CACHE,
                        offline=False, translate=None):
    """Scores of the SENTANCES1 model for each respondent (translated text, scores-only cache)."""
    model_path = Path(model_path)
    if not model_path.is_file():
        return {}, {"available": False, "reason": "مدل دیتاست آموزش‌دیده وجود ندارد: " + model_path.name}
    cache = _read_cache(cache_path)
    model = None
    predictions, errors, fresh = {}, 0, 0
    if translate is None and not offline:
        from personality_llm.gapgpt import translate_to_english as translate
    for row in rows:
        text = redact_contacts(row.text)
        key = _cache_key("dataset:" + model_path.name, text)
        if key not in cache and not offline:
            try:
                if model is None:
                    import joblib
                    model = joblib.load(model_path)
                values = np.clip(np.asarray(model.predict([translate(text)])[0], float), 0, 1)
            except Exception:
                errors += 1
                continue
            cache[key] = {trait: float(value) for trait, value in zip(TRAITS, values)}
            fresh += 1
        if key in cache:
            predictions[row.participant_id] = [cache[key][trait] for trait in TRAITS]
    if fresh:
        _write_cache(cache_path, cache)
    return predictions, {"available": bool(predictions), "from_cache": len(predictions) - fresh,
                         "new_calls": fresh, "failed_calls": errors, "offline": offline,
                         "model_path": str(model_path)}


def trained_loo_predictions(rows):
    """Leave-one-out predictions of the TF-IDF + Ridge model (no leakage, nothing saved).

    Each respondent is predicted by a model fitted on all the other respondents,
    so the numbers are honest even though only the pilot sample exists.
    """
    from personality_llm.training.bigfive import fit
    if len(rows) < 3:
        return {}, {"available": False, "reason": "برای leave-one-out دست‌کم سه نفر لازم است."}
    texts = [row.text for row in rows]
    targets = np.array([row.scores for row in rows], float)
    predictions = {}
    for index, row in enumerate(rows):
        keep = [other for other in range(len(rows)) if other != index]
        model = fit([texts[other] for other in keep], targets[keep])
        predictions[row.participant_id] = list(np.clip(model.predict([texts[index]])[0], 0, 1))
    return predictions, {"available": True, "mode": "leave_one_out_cv", "folds": len(rows),
                         "features": "char TF-IDF (2-5) + Ridge(alpha=3)"}


def compare(rows, baseline_rows, methods, *, threshold=0.5, n_boot=2000):
    """Evaluate every method on the respondents that all methods can score."""
    available = {name: found for name, found in methods.items() if found}
    common_indices = [index for index, row in enumerate(rows)
                      if all(row.participant_id in found for found in available.values())]
    common = [rows[index] for index in common_indices]
    report = {"n_requested": len(rows), "n_compared": len(common), "methods": {},
              "coverage": {name: len(found) for name, found in methods.items()},
              "baseline_source": None,
              "unavailable": sorted(set(methods) - set(available))}
    if not common:
        return report
    truth = np.array([row.scores for row in common], float)
    if baseline_rows:
        report["baseline_source"] = "other_participants"
        report["methods"]["constant_mean_baseline"] = constant_baseline(
            np.array([row.scores for row in baseline_rows], float), truth, threshold)
        baseline_predictions = np.tile(np.array([row.scores for row in baseline_rows], float).mean(axis=0),
                                       (len(common), 1))
    elif len(rows) >= 2:
        report["baseline_source"] = "leave_one_out"
        baseline_predictions = leave_one_out_predictions([row.scores for row in rows])[common_indices]
        baseline_result = evaluate(truth, baseline_predictions, threshold)
        for entry in [baseline_result["mean"], *baseline_result["per_trait"].values()]:
            entry["pearson"] = entry["spearman"] = entry["z_mae"] = None
        report["methods"]["constant_mean_baseline"] = baseline_result
    else:
        baseline_predictions = None
    report["uncertainty"] = {}
    report["skill_vs_baseline"] = {}
    report["skill_uncertainty"] = {}
    report["diagnosis"] = {}
    if baseline_predictions is not None and len(common) >= 2:
        report["uncertainty"]["constant_mean_baseline"] = uncertainty(
            truth, baseline_predictions, n_boot=n_boot, with_correlation=False)
    baseline_mae = (report["methods"]["constant_mean_baseline"]["mean"]["mae"]
                    if baseline_predictions is not None else None)
    for name, found in available.items():
        predicted = np.array([found[row.participant_id] for row in common], float)
        report["methods"][name] = evaluate(truth, predicted, threshold)
        if len(common) >= 3:
            report["uncertainty"][name] = uncertainty(truth, predicted, n_boot=n_boot)
        if baseline_predictions is not None:
            skill = skill_score(truth, predicted, baseline_predictions)
            mean = report["methods"][name]["mean"]
            report["skill_vs_baseline"][name] = skill
            if len(common) >= 3:
                report["skill_uncertainty"][name] = skill_uncertainty(
                    truth, predicted, baseline_predictions, n_boot=n_boot)
            report["diagnosis"][name] = diagnose(mean["pearson"], mean["mae"], baseline_mae,
                                                 skill["mean"])
    return report


def to_markdown(report, notes=()):
    lines = ["# مقایسهٔ سه روش برآورد Big Five", "",
             f"تعداد شرکت‌کنندهٔ مقایسه‌شده: {persian_number(report['n_compared'])} از {persian_number(report['n_requested'])}", ""]
    if report["unavailable"]:
        lines += ["روش‌های در دسترس نبود: " + ", ".join(report["unavailable"]), ""]
    lines += [f"- {note}" for note in notes] + ([""] if notes else [])
    columns = [*PRIMARY, *SECONDARY]
    lines += ["## میانگین پنج بُعد", "",
              "| method | " + " | ".join(columns) + " |",
              "|---|" + "---|" * len(columns)]
    for name, result in report["methods"].items():
        lines.append(f"| {name} | " + " | ".join(str(result["mean"][key]) for key in columns) + " |")
    for trait in TRAITS:
        lines += ["", f"## {trait}", "", "| method | " + " | ".join(columns) + " |",
                  "|---|" + "---|" * len(columns)]
        for name, result in report["methods"].items():
            lines.append(f"| {name} | " + " | ".join(
                str(result["per_trait"][trait][key]) for key in columns) + " |")
    if report.get("skill_vs_baseline"):
        lines += ["", "## مهارت نسبت به baseline و تشخیص", "",
                  "skill = 1 − MSE_model / MSE_baseline؛ مقدار مثبت یعنی بهتر از baseline.", "",
                  "| method | skill (mean) | " + " | ".join(TRAITS) + " | diagnosis |",
                  "|---|---|" + "---|" * len(TRAITS) + "---|"]
        for name, skill in report["skill_vs_baseline"].items():
            label = DIAGNOSIS_LABELS[report["diagnosis"][name]]
            lines.append(f"| {name} | {skill['mean']} | "
                         + " | ".join(str(skill["per_trait"][trait]) for trait in TRAITS)
                         + f" | {label} |")
        if report.get("skill_uncertainty"):
            lines += ["", "## فاصلهٔ اطمینان skill و آزمون جایگشتی", "",
                      "skill مثبت یعنی خطای مربعی کمتر از baseline. بازهٔ اطمینان از بوت‌استرپ افراد و "
                      "p یک‌طرفه از جایگشت پیش‌بینی‌ها میان افراد به‌دست آمده است. این بازه از "
                      "پیش‌بینی‌های موجود به دست می‌آید و عدم‌قطعیتِ آموزش مجدد را پوشش نمی‌دهد.",
                      "",
                      "این آزمون دربارهٔ «اطلاعات رتبه‌ای» است، نه دربارهٔ درستی مقیاس. سه حالت را جدا بخوانید:",
                      "",
                      "1. p کوچک و بازهٔ skill بالای صفر: شواهدی از ارتباط با ترتیب افراد و خطای کمتر در این نمونه.",
                      "2. p کوچک ولی بازهٔ skill زیر صفر: ترتیب پیش‌بینی اطلاعات دارد، اما مقیاسش جابه‌جاست "
                      "(مثل مدل انگلیسی که خروجی‌اش با مقیاس پرسش‌نامه هم‌تراز نیست)؛ کالیبراسیون لازم است.",
                      "3. بازهٔ skill بالای صفر بدون شواهد جایگشتی: کاهش خطا به‌تنهایی توان رتبه‌بندی افراد را نشان نمی‌دهد.",
                      "",
                      "ستون قابل‌رتبه‌بندی همان گیت پراکندگی ۰٫۱۰ است.", "",
                      "| method | trait | skill [CI] | p جایگشتی | p (Holm) | قابل‌رتبه‌بندی |",
                      "|---|---|---|---|---|---|"]
            for name, result in report["skill_uncertainty"].items():
                rows = {"mean": result["mean"], **result["per_trait"]}
                for label, entry in rows.items():
                    lines.append(f"| {name} | {label} | {entry['skill_ci']} | "
                                 f"{entry.get('skill_perm_p', '-')} | "
                                 f"{entry.get('skill_perm_p_holm', '-')} | "
                                 f"{'بله' if entry.get('rankable') else 'خیر'} |")
            positive_intervals = [name for name, result in report["skill_uncertainty"].items()
                                  if (result["mean"]["skill_ci"][0] or 0) > 0]
            lines += ["", "**روش‌هایی که بازهٔ اکتشافی مهارت آن‌ها بالای صفر است:** "
                      + ("، ".join(f"`{name}`" for name in positive_intervals) if positive_intervals else "هیچ روشی") + "."]
            passing = {name: [trait for trait in TRAITS
                              if (result["per_trait"][trait].get("skill_perm_p_holm") or 1) < 0.05]
                       for name, result in report["skill_uncertainty"].items()}
            lines += ["", "**اثر انتخاب:** p مقدار میانگین برای هر روش جداگانه محاسبه شده و بین روش‌ها "
                      "تصحیح نشده است؛ چون چند روش با هم مقایسه شده‌اند، تفسیر سخت‌گیرانه ستون "
                      "«p (Holm)» در سطح ویژگی است."]
            for name, traits in passing.items():
                lines.append(f"- `{name}`: " + ("ویژگی‌های عبورکرده از Holm: " + "، ".join(traits)
                                                if traits else "هیچ ویژگی‌ای از تصحیح Holm عبور نمی‌کند."))
    if report.get("uncertainty"):
        lines += ["", "## فاصلهٔ اطمینان ۹۵٪ (بوت‌استرپ) و معناداری", "",
                  "| method | trait | MAE [CI] | Pearson r [CI] | p | p (Holm) | p جایگشتی (یک‌طرفه) | p جایگشتی (Holm) |",
                  "|---|---|---|---|---|---|---|---|"]
        for name, result in report["uncertainty"].items():
            rows = {"mean": result["mean"], **result["per_trait"]}
            for label, entry in rows.items():
                lines.append(f"| {name} | {label} | {entry['mae_ci']} | {entry.get('pearson_ci', '-')} | "
                             f"{entry.get('pearson_p', '-')} | {entry.get('pearson_p_holm', '-')} | "
                             f"{entry.get('pearson_perm_p', '-')} | {entry.get('pearson_perm_p_holm', '-')} |")
    if report.get("reliability"):
        rel = report["reliability"]
        lines += ["", "## پایایی پرسش‌نامه (سقف دست‌یافتنی همبستگی)", "",
                  "همبستگی پیش‌بینی با نمرهٔ پرسش‌نامه از پایایی خودِ پرسش‌نامه سقف می‌خورد؛ "
                  "سقف تقریبی برابر جذر آلفا است. آلفای پایین یعنی حتی یک پیش‌بینی درست هم نمی‌تواند "
                  "همبستگی بزرگی بگیرد، پس تفسیر همبستگی‌های کوچک بدون این جدول گمراه‌کننده است.",
                  "", f"n = {rel['n']}", "",
                  "| trait | α کرونباخ | α [CI 95%] | ω مک‌دونالد | سقف همبستگی (√α) |", "|---|---|---|---|---|"]
        for trait, entry in rel["per_trait"].items():
            alpha = entry.get("alpha")
            ceiling = round(alpha ** 0.5, 4) if alpha is not None and alpha >= 0 else "-"
            lines.append(f"| {trait} | {entry.get('alpha', '-')} | {entry.get('alpha_ci', '-')} | "
                         f"{entry.get('omega', '-')} | {ceiling} |")
        lines.append(f"| mean | {rel['mean'].get('alpha', '-')} | {rel['mean'].get('alpha_ci', '-')} | "
                     f"{rel['mean'].get('omega', '-')} | - |")
        if rel.get("warning"):
            lines += ["", f"هشدار: {rel['warning']}"]
    return "\n".join(lines) + "\n"


def scored_predictions(labeled, *, split, offline, cache_path, model_path, analyze=None,
                       trained_cv=True, dataset_model_path=None, translate=None, repeats=1, llm_model=None):
    rows, others, metadata = load_reference(labeled, split)
    if not rows:
        raise ValueError("برای بخش انتخاب‌شده شرکت‌کننده‌ای وجود ندارد.")
    llm, llm_status = llm_predictions(rows, cache_path=cache_path, offline=offline, analyze=analyze,
                                      repeats=repeats, model=llm_model)
    if split == "all" and trained_cv:
        trained, trained_status = trained_loo_predictions(rows)
    elif split != "all" and trained_cv:
        from personality_llm.training.bigfive import fit

        groups, _ = read_participants(labeled)
        development = [row for name, group in groups.items()
                       if name not in {split, "test_reserved"} for row in group]
        if len(development) >= 2:
            fitted = fit([row.text for row in development], [row.scores for row in development])
            values = np.clip(fitted.predict([row.text for row in rows]), 0, 1)
            trained = {row.participant_id: list(scores) for row, scores in zip(rows, values)}
            trained_status = {"available": True, "mode": "disjoint_fit",
                              "n_train": len(development)}
            others = development
        else:
            trained, trained_status = {}, {"available": False, "reason": "Insufficient development participants"}
            others = development
    else:
        trained, trained_status = trained_predictions(rows, model_path)
        if trained_status.get("available"):
            trained_status["mode"] = "unverified_saved_model"
    methods = {"llm": llm, "trained_model": trained}
    if split == "all" and len(llm) >= 4 and len(llm) == len(rows):
        from personality_llm.training.llm_calibration import leave_one_out as calibrated_loo
        calibrated = calibrated_loo([llm[row.participant_id] for row in rows],
                                    [row.scores for row in rows])
        methods["llm_calibrated"] = {row.participant_id: list(values)
                                     for row, values in zip(rows, calibrated)}
    if split == "all" and DEFAULT_PARSBERT_LOO.is_file():
        stored = _read_cache(DEFAULT_PARSBERT_LOO)
        if stored.get("labeled_sha256") == hashlib.sha256(Path(labeled).read_bytes()).hexdigest():
            values = stored["predictions"]
            if set(values) == {row.participant_id for row in rows}:
                methods["parsbert_loo"] = values
    dataset_status = {"available": False, "reason": "not requested"}
    if dataset_model_path is not None:
        dataset, dataset_status = dataset_predictions(
            rows, model_path=dataset_model_path, cache_path=cache_path, offline=offline, translate=translate)
        methods["dataset_model"] = dataset
        if split == "all" and len(dataset) == len(rows) and len(rows) >= 4:
            from personality_llm.training.llm_calibration import leave_one_out as calibrated_loo
            calibrated = calibrated_loo([dataset[row.participant_id] for row in rows],
                                        [row.scores for row in rows])
            methods["dataset_calibrated"] = {row.participant_id: list(values)
                                             for row, values in zip(rows, calibrated)}
    return rows, others, metadata, methods, (llm_status, trained_status, dataset_status)


def run(labeled=DEFAULT_LABELED, *, split="all", offline=False, cache_path=DEFAULT_CACHE,
        model_path=DEFAULT_MODEL, output=DEFAULT_OUTPUT, analyze=None, trained_cv=True,
        dataset_model_path=None, translate=None, repeats=1):
    rows, others, metadata, methods, statuses = scored_predictions(
        labeled, split=split, offline=offline, cache_path=cache_path, model_path=model_path,
        analyze=analyze, trained_cv=trained_cv, dataset_model_path=dataset_model_path,
        translate=translate, repeats=repeats)
    llm_status, trained_status, dataset_status = statuses
    report = compare(rows, others, methods)
    if split == "all":
        from personality_llm.evaluation.reliability import answers_from_export, reliability
        from personality_llm.survey.store import inventory
        questionnaire = inventory()
        export = Path(DEFAULT_EXPORT)
        if export.is_file() and metadata["questionnaire_ids"] == [questionnaire["id"]]:
            try:
                answers = answers_from_export(export, questionnaire,
                                              participant_ids={row.participant_id for row in rows})
            except (ValueError, OSError):
                answers = []
            if len(answers) == len(rows):
                report["reliability"] = reliability(answers, questionnaire["items"])
    report.update({"split": split, "questionnaire_ids": metadata["questionnaire_ids"],
                   "labeled_sha256": hashlib.sha256(Path(labeled).read_bytes()).hexdigest(),
                   "inference_scope": "exploratory",
                   "primary_metrics": list(PRIMARY), "secondary_metrics": list(SECONDARY),
                   "threshold": 0.5, "seed": SEED, "bootstrap_samples": 2000,
                   "permutations": 5000,
                   "llm_status": llm_status, "trained_status": trained_status,
                   "dataset_status": dataset_status})
    notes = ["MAE، z-MAE (بی‌نیاز از مقیاس؛ برای مقایسهٔ روش‌هایی که مقیاس نمره‌شان فرق دارد) و همبستگی معیار اصلی‌اند. Accuracy/F1 با آستانهٔ ثابت ۰٫۵ در گزارش نیامده‌اند، چون آستانه برای نمونهٔ پایلوت دلخواه است."]
    if len(rows) < MIN_PARTICIPANTS:
        notes.append(f"محدودیت: حجم نمونه n={len(rows)} است؛ نتایج اکتشافی‌اند و باید همراه با فاصلهٔ اطمینان و با ذکر این محدودیت گزارش شوند.")
    if report["baseline_source"] == "leave_one_out":
        notes.append("baseline میانگین ثابت به‌صورت leave-one-out محاسبه شده است (میانگین بقیهٔ افراد)؛ همبستگی آن تعریف‌نشده است.")
    notes.append("p-valueها برای پنج عامل با روش Holm اصلاح شده‌اند؛ فاصلهٔ اطمینان از ۲۰۰۰ بازنمونه‌گیری افراد و p جایگشتی از ۵۰۰۰ جایگشت یک‌طرفه (فقط همبستگی مثبت) به‌دست آمده است.")
    if split == "all":
        notes.append("بازه‌ها و p-valueها روی پیش‌بینی‌های ثابت محاسبه شده‌اند؛ برازش مدل در هر بازنمونه یا جایگشت تکرار نشده است. به‌دلیل اشتراک داده‌های آموزش بین چین‌های leave-one-out، این مقادیر صرفاً اکتشافی‌اند و آزمون تأییدی فرضیه نیستند.")
    notes.append("skill = 1 − MSE_model/MSE_baseline. در حالت leave-one-out، baseline و پیش‌بینی‌هایی که به میانگین نزدیک‌اند با truth همبستگی منفی شدید و مصنوعی می‌گیرند؛ چنین p-valueهای دوطرفه معنادار نیستند و ستون diagnosis آن‌ها را «همبستگی منفی مصنوعی» می‌نامد.")
    notes.append("همبستگی فقط وقتی گزارش می‌شود که انحراف معیار پیش‌بینی دست‌کم ۰٫۱۰ انحراف معیار نمرات واقعی باشد؛ برای پیش‌بینی ثابت، همبستگی null می‌ماند و تعداد ویژگی‌های قابل‌رتبه‌بندی در mean.ranked_traits می‌آید.")
    if llm_status.get("repeats", 1) > 1:
        notes.append(f"برای LLM حداکثر {llm_status['repeats']} تکرار درخواست شده؛ در حالت آفلاین، میانگین تکرارهای موجود استفاده می‌شود. پراکندگی در llm_status.mean_sd_across_repeats آمده است.")
    else:
        notes.append("LLM برای هر متن فقط یک بار فراخوانی شده؛ پراکندگی تصادفی خروجی مدل زبانی سنجیده نشده است (از --repeats استفاده کنید).")
    if "llm_calibrated" in methods:
        notes.append("llm_calibrated: برای هر فرد، شیب و هر دو میانگین واسنجی فقط روی بقیهٔ شرکت‌کنندگان برازش شده‌اند.")
    if "dataset_calibrated" in methods:
        notes.append("dataset_calibrated: نمرات خام مدل انگلیسی پس از واسنجیِ کاملاً خارج از آموزش برای هر فرد. کاهش MAE به‌تنهایی نشانهٔ تفکیک بهتر افراد نیست؛ بوت‌استرپِ پیش‌بینی‌ها عدم‌قطعیتِ برازش دوبارهٔ واسنجی را پوشش نمی‌دهد.")
    if "parsbert_loo" in methods:
        notes.append("parsbert_loo: بردارهای ParsBERT فارسی (بدون ترجمه، بدون fine-tune کامل) با Ridge روی پاسخ‌های پرسش‌نامه و ارزیابی leave-one-out.")
    if trained_status.get("mode") == "leave_one_out_cv":
        notes.append("مدل آموزش‌دیده با leave-one-out ارزیابی شده است: برای هر فرد، مدل روی بقیهٔ افراد آموزش دیده و همان فرد را پیش‌بینی کرده است (بدون نشت داده).")
    elif trained_status.get("mode") == "disjoint_fit":
        notes.append("مدل محلی و خط مبنا فقط بر شرکت‌کنندگان بخش توسعه خارج از بخش انتخاب‌شده برازش شدند؛ این تقسیم به‌تنهایی آزمون مستقل گردآوری‌شده نیست.")
    elif trained_status.get("mode") == "unverified_saved_model":
        notes.append("جدایی داده‌های آموزش مدل ذخیره‌شده قابل‌اثبات نیست؛ این سطر را فقط به‌عنوان نتیجهٔ اکتشافی بخوانید.")
    report["notes"] = notes
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    (output / "comparison.json").write_text(json.dumps(report, ensure_ascii=False, indent=2),
                                            encoding="utf-8")
    (output / "comparison.md").write_text(to_markdown(report, notes), encoding="utf-8")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--labeled", type=Path, default=DEFAULT_LABELED)
    parser.add_argument("--split", choices=SPLITS, default="all")
    parser.add_argument("--offline", action="store_true", help="Use cached LLM scores only; no network")
    parser.add_argument("--repeats", type=int, default=1, help="LLM calls per text (scores averaged)")
    parser.add_argument("--cache", type=Path, default=DEFAULT_CACHE)
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--dataset-model", type=Path, default=DEFAULT_DATASET_MODEL)
    parser.add_argument("--no-dataset", action="store_true", help="Skip the SENTANCES1 dataset method")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    report = run(args.labeled, split=args.split, offline=args.offline, cache_path=args.cache,
                 model_path=args.model, output=args.output,
                 dataset_model_path=None if args.no_dataset else args.dataset_model,
                 repeats=args.repeats)
    print(f"compared {report['n_compared']}/{report['n_requested']} | unavailable: "
          f"{report['unavailable'] or 'none'}")
    for name, result in report["methods"].items():
        print(f"{name:24s} {summary_line(result)}")
    print("saved to", args.output)


if __name__ == "__main__":
    main()
