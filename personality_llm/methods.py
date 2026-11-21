"""The three estimation methods and their combination.

``predict_three_methods`` runs all three concurrently and never lets one
failure hide the others; each entry carries its own scores, warning and trust
block so the UI can show them side by side.
"""

from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import joblib
import numpy as np

from personality_llm.model_paths import (calibration_path, dataset_calibration_path,
                                         dataset_model_path, questionnaire_warning,
                                         trained_model_path)
from personality_llm.privacy import redact_contacts
from personality_llm.schema import TRAITS
from personality_llm.text import persian_number
from personality_llm.trust import (agreement, ensemble_reliability, method_reliability,
                                   mean_ranges, method_ranges, reference_distribution,
                                   reference_means, relative_profile, sample_note,
                                   text_length_warning, with_llm_confidence)

LLM_INSUFFICIENT_CONFIDENCE = 0.45


def scores_payload(values):
    """Clamp five 0..1 scores into the ``{key,label,score}`` payload the UI expects."""
    return [{"key": key, "label": label, "score": round(float(max(0, min(1, value))) * 100, 1)}
            for (key, label), value in zip(TRAITS.items(), values)]


def _is_verified(methods):
    return any(method.get("reliability", {}).get("skill") is not None for method in methods)


def _evaluate(method, verified):
    """``(eligible, reason)`` for including a method in the combined estimate."""
    info = method.get("reliability") or {}
    skill = info.get("skill")
    if skill is None:
        if verified:
            return False, ("این روش در گزارش مقایسه ارزیابی نشده است؛ تا سنجیده نشود "
                           "به ترکیب اضافه نمی‌شود.")
        return True, None
    if skill <= 0:
        return False, ("در ارزیابی، مهارت این روش نسبت به حدس میانگین مثبت نبود؛ "
                       "میانگین‌گرفتن با آن سیگنال بقیه را رقیق می‌کند.")
    return True, None


def ensemble(methods):
    """Combine the methods that carry information.

    Averaging a method that is no better than the constant mean does not add
    information; it dilutes the methods that do have some. Measured on the 30
    respondents, the plain three-way mean was worse than a constant guess
    (skill -0.44) while the two informative methods averaged to +0.03. So the
    combination keeps only methods with a positive skill score. With no
    comparison report every successful method is used and the result is marked
    ``unverified``; with exactly one eligible method that method is returned
    as-is instead of being averaged with nothing.
    """
    available = [method for method in methods if method.get("available")]
    verified = _is_verified(methods)
    decisions = {method["key"]: _evaluate(method, verified) for method in available}
    eligible = [method for method in available if decisions.get(method["key"], (True, None))[0]]
    if verified and not eligible:
        return None
    if len(eligible) < 2:
        if not verified or len(eligible) != 1:
            return None
        only = eligible[0]
        return {"title": "بهترین روش در دسترس (تنها روش با مهارت مثبت)",
                "methods": [only["key"]], "single": True, "unverified": False,
                "excluded": _excluded(methods, decisions),
                "scores": [dict(item) for item in only["scores"]]}
    scores = []
    for index, (key, label) in enumerate(TRAITS.items()):
        mean = sum(method["scores"][index]["score"] for method in eligible) / len(eligible)
        scores.append({"key": key, "label": label, "score": round(mean, 1)})
    total = persian_number(len(methods))
    title = (f"میانگین روش‌های معتبر "
             f"({persian_number(len(eligible))} از {total})")
    return {"title": title, "methods": [method["key"] for method in eligible],
            "single": False, "unverified": not verified,
            "excluded": _excluded(methods, decisions), "scores": scores}


def _excluded(methods, decisions):
    rows = []
    for method in methods:
        if not method.get("available"):
            continue
        eligible, reason = decisions.get(method["key"], (True, None))
        if not eligible:
            rows.append({"key": method["key"], "title": method["title"], "reason": reason})
    return rows


def llm_scores_from(result, model_dir: Path):
    """Return ``(scores, raw_scores)``; ``raw_scores`` is ``None`` without calibration."""
    raw = [result[key] for key in TRAITS]
    return _calibrated(raw, calibration_path(model_dir))


def _calibrated(raw, path: Path):
    """Apply a saved calibration when the file exists; otherwise return the raw scores."""
    if not path.is_file():
        return raw, None
    from personality_llm.training.llm_calibration import apply
    return apply(raw, json.loads(path.read_text(encoding="utf-8"))), raw


def llm_scores(text: str, model_dir: Path):
    from personality_llm.gapgpt import analyze
    return llm_scores_from(analyze(redact_contacts(text)), model_dir)


def predict_three_methods(text: str, model_dir: Path):
    """Estimate Big Five for one Persian text with all three methods.

    1. dataset       - model trained on the SENTANCES1 dataset (English); the text is
                       translated through the API first.
    2. llm           - online LLM through the API.
    3. questionnaire - model trained on the questionnaire-labelled Persian respondents.
    A method that fails reports its own error and never blocks the others.
    """
    from personality_llm.gapgpt import translate_to_english

    reliability = method_reliability(model_dir)
    llm_evidence = {}

    def run(key, title, source, job, warning=None):
        entry = {"key": key, "title": title, "source": source}
        if warning:
            entry["warning"] = warning
        try:
            entry["scores"] = scores_payload(job())
            entry["available"] = True
        except Exception as exc:
            entry.update(available=False, scores=[], error=str(exc) or type(exc).__name__)
        entry["reliability"] = reliability[key]
        confidence = llm_evidence.get("confidence") if key == "llm" else None
        if entry["available"] and isinstance(confidence, (int, float)):
            entry["confidence"] = round(confidence * 100, 1)
            entry["reliability"] = with_llm_confidence(
                reliability[key], entry["confidence"], confidence < LLM_INSUFFICIENT_CONFIDENCE)
            if llm_evidence.get("raw_scores") is not None:
                entry["raw_scores"] = scores_payload(llm_evidence["raw_scores"])
        return entry

    def dataset():
        path = dataset_model_path(model_dir)
        if path is None:
            raise FileNotFoundError("مدل دیتاست آموزش‌دیده پیدا نشد.")
        raw = joblib.load(path).predict([translate_to_english(redact_contacts(text))])[0]
        return _calibrated(list(np.clip(np.asarray(raw, float), 0, 1)),
                           dataset_calibration_path(model_dir))[0]

    def llm():
        from personality_llm.gapgpt import analyze
        result = analyze(redact_contacts(text))
        llm_evidence["confidence"] = result.get("confidence")
        calibrated, llm_evidence["raw_scores"] = llm_scores_from(result, model_dir)
        return calibrated

    def questionnaire():
        path = trained_model_path(model_dir)
        if path is None:
            raise FileNotFoundError("مدل پرسش‌نامه آموزش ندیده است.")
        return joblib.load(path).predict([text])[0]

    calibrated_note = " + کالیبراسیون با پرسش‌نامه" if calibration_path(model_dir).is_file() else ""
    dataset_note = (" + کالیبراسیون مقیاس" if dataset_calibration_path(model_dir).is_file() else "")
    jobs = [
        ("dataset", "۱) مدل آموزش‌دیده با دیتاست",
         "SENTANCES1 (انگلیسی، ۸۴۲ نمونه) + ترجمهٔ متن" + dataset_note, dataset, None),
        ("llm", "۲) مدل زبانی (API)", "GapGPT" + calibrated_note, llm, None),
        ("questionnaire", "۳) مدل آموزش‌دیده با پرسش‌نامه",
         "پاسخ‌دهندگان فارسی‌زبان پرسش‌نامه (اکتشافی)", questionnaire,
         questionnaire_warning(model_dir)),
    ]
    with ThreadPoolExecutor(max_workers=len(jobs)) as pool:
        futures = [pool.submit(run, *job) for job in jobs]
        methods = [future.result() for future in futures]
    combined = ensemble(methods)
    if combined:
        combined["reliability"] = ensemble_reliability(methods, combined)
    means = reference_means(model_dir)
    distribution = reference_distribution(model_dir)
    ranges = {method["key"]: method_ranges(method["key"], model_dir) for method in methods}
    for method in methods:
        if method["available"]:
            method["profile"] = relative_profile(
                method["scores"], means, (method["reliability"] or {}).get("trait_notes"),
                distribution, ranges[method["key"]])
    profile = None
    if combined:
        profile = relative_profile(
            combined["scores"], means, (combined.get("reliability") or {}).get("trait_notes"),
            distribution, mean_ranges([ranges[key] for key in combined["methods"]]))
    return {"mode": "big_five_all", "methods": methods, "ensemble": combined,
            "agreement": agreement(methods), "text_warning": text_length_warning(text),
            "sample_note": sample_note(model_dir), "profile": profile,
            "note": "هر سه برآورد پژوهشی و غیرتشخیصی‌اند. مدل پرسش‌نامه اکتشافی است و "
                    "حجم نمونهٔ آموزش آن در هشدار همان روش آمده است."}
