"""Public facade for analysis shared by the CLI and the web UI.

Implementation lives in small single-purpose modules:

* :mod:`personality_llm.text`        - normalization and input limits
* :mod:`personality_llm.schema`      - trait names, labels and on-disk layout
* :mod:`personality_llm.model_paths` - model locations and their warnings
* :mod:`personality_llm.methods`     - the three estimators and their average
* :mod:`personality_llm.trust`       - per-method trust badges
* :mod:`personality_llm.writing_style` - the separate six-label style task

Everything those modules define is re-exported here, so
``from personality_llm.core import TRAITS, predict`` keeps working.
"""

from __future__ import annotations

from pathlib import Path

import joblib

from personality_llm.methods import (LLM_INSUFFICIENT_CONFIDENCE, ensemble, llm_scores,
                                     llm_scores_from, predict_three_methods, scores_payload)
from personality_llm.model_paths import (calibration_path, dataset_model_path, live_model_warning,
                                         questionnaire_metrics_path, questionnaire_warning,
                                         trained_model_path)
from personality_llm.schema import (CALIBRATION_FILE, DATASET_MODEL_DIR, QUESTIONNAIRE_DIRS,
                                    QUESTIONNAIRE_METRICS_FILE, QUESTIONNAIRE_MODEL_FILE, TRAITS)
from personality_llm.text import MAX_TEXT, MIN_TEXT, normalize, persian_number, validate
from personality_llm.trust import (method_reliability, reference_means, relative_profile,
                                   method_ranges, reference_distribution, text_length_warning,
                                   with_llm_confidence)
from personality_llm.writing_style import STYLES, load_styles, predict_writing_style

# Private aliases kept for older call sites and tests that patch them.
_ensemble = ensemble
_scores_payload = scores_payload

__all__ = [
    "CALIBRATION_FILE", "DATASET_MODEL_DIR", "LLM_INSUFFICIENT_CONFIDENCE", "MAX_TEXT",
    "MIN_TEXT", "QUESTIONNAIRE_DIRS", "QUESTIONNAIRE_METRICS_FILE", "QUESTIONNAIRE_MODEL_FILE",
    "STYLES", "TRAITS", "calibration_path", "dataset_model_path", "ensemble", "live_model_warning",
    "llm_scores", "llm_scores_from", "load_styles", "method_reliability", "normalize",
    "persian_number", "predict", "predict_three_methods", "predict_writing_style",
    "questionnaire_metrics_path", "questionnaire_warning", "scores_payload",
    "text_length_warning", "trained_model_path", "validate", "with_llm_confidence",
]


def predict(text: str, model_dir: Path, mode: str = "writing_style"):
    """Analyse one text in the requested mode.

    Modes: ``writing_style`` (six-label baseline), ``big_five_llm``,
    ``big_five_trained`` and ``big_five_all`` (all three methods).
    Input is normalized and length-checked once, here, for every mode.
    """
    text = validate(text)

    if mode == "big_five_all":
        return predict_three_methods(text, model_dir)

    if mode == "big_five_llm":
        from personality_llm.gapgpt import analyze
        from personality_llm.privacy import redact_contacts
        result = analyze(redact_contacts(text))
        calibrated, raw = llm_scores_from(result, model_dir)
        confidence = round(result["confidence"] * 100, 1)
        insufficient = result["confidence"] < LLM_INSUFFICIENT_CONFIDENCE
        scores = [
            {"key": key, "label": label, "score": round(value * 100, 1)}
            for (key, label), value in zip(TRAITS.items(), calibrated)
        ]
        reliability = with_llm_confidence(method_reliability(model_dir)["llm"],
                                          confidence, insufficient)
        return {"mode": "big_five_llm", "scores": scores,
            "raw_scores": scores_payload(raw) if raw is not None else None,
            "confidence": confidence, "insufficient": insufficient,
            "reliability": reliability,
            "profile": relative_profile(scores, reference_means(model_dir),
                                       reliability.get("trait_notes"),
                                       reference_distribution(model_dir),
                                       method_ranges("llm", model_dir)),
            "text_warning": text_length_warning(text),
            "note": "این امتیازها برداشت مدل زبانی از همین متن هستند، نه نتیجهٔ آزمون روان‌سنجی. "
                    "شاخص کفایت شواهد را خود مدل اعلام کرده و کالیبره نشده است."}

    if mode == "big_five_trained":
        bigfive_path = trained_model_path(model_dir)
        if bigfive_path is None:
            raise FileNotFoundError("مدل پرسش‌نامه آموزش ندیده است؛ از حالت API استفاده کنید.")
        scores = joblib.load(bigfive_path).predict([text])[0]
        payload = scores_payload(scores)
        reliability = method_reliability(model_dir)["questionnaire"]
        return {"mode": "big_five", "scores": payload,
                "warning": questionnaire_warning(model_dir),
                "reliability": reliability,
                "profile": relative_profile(payload, reference_means(model_dir),
                                            reliability.get("trait_notes"),
                                            reference_distribution(model_dir)),
                "text_warning": text_length_warning(text),
                "note": "برآورد پژوهشی و اکتشافی از متن است و جایگزین پرسش‌نامه یا ارزیابی متخصص نیست."}

    if mode != "writing_style":
        raise ValueError("نوع تحلیل انتخاب‌شده معتبر نیست.")

    return predict_writing_style(text, model_dir)
