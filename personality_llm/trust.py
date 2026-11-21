"""Per-method trust badges shown next to each result in the web UI.

Distinct from :mod:`personality_llm.evaluation.reliability`, which computes
Cronbach's alpha and McDonald's omega for the questionnaire itself. This module
answers "how much should the user trust this method's output?" using the saved
``models/comparison`` reports.
"""

import json
from pathlib import Path

from personality_llm.config import MIN_PARTICIPANTS
from personality_llm.model_paths import (calibration_path, comparison_report_path,
                                         dataset_calibration_path, dataset_metrics_path,
                                         questionnaire_metrics_path, reference_distribution_path)
from personality_llm.text import persian_number

LEVEL_LABELS = {"low": "پایین", "medium": "متوسط", "high": "بالا"}
LEVEL_ORDER = {"low": 0, "medium": 1, "high": 2}
HIGH_SAMPLE = 100
HIGH_SKILL = 0.1
MEDIUM_SKILL = 0.02
SHORT_TEXT = 100
MEDIUM_TEXT = 300
SPREAD_CONSISTENT = 10
SPREAD_MODERATE = 20
# Deviation from the reference mean, in score points, below which a trait is
# reported as "about the sample average". Roughly half the measured MAE of the
# calibrated methods, so a difference this small is not distinguishable from
# the method's own error.
NEAR_DELTA = 5.0
# Percentile bands within the reference respondents. A band is a rank statement
# ("lower than about 80% of the sample"), not a clinical cut-off.
LOW_PERCENTILE = 20
HIGH_PERCENTILE = 80
PERCENTILE_BANDS = {"low": "پایین‌تر از بیشتر نمونه", "mid": "میانهٔ نمونه",
                    "high": "بالاتر از بیشتر نمونه"}
DIAGNOSIS_TEXT = {
    "no_information": "در ارزیابی، بهتر از حدس میانگین ثابت نبوده است.",
    "artificial_anticorrelation": "همبستگی منفی ارزیابی ناشی از اثر leave-one-out است و معنادار نیست.",
}
FLAT_OUTPUT_TEXT = ("این روش تقریباً یک نمرهٔ ثابت برای همه تولید می‌کند؛ پس همبستگی و رتبه‌بندی افراد "
                    "برای آن تعریف‌شدنی نیست و فقط خطای میانگین قابل گزارش است.")
PARTIAL_SPREAD_TEXT = ("پراکندگی پیش‌بینی فقط در {count} ویژگی به حد لازم می‌رسد؛ همبستگی میانگین "
                       "روی همهٔ پنج عامل گزارش نشده است.")
# A slope of exactly zero comes from the negative-slope guard in
# ``training.llm_calibration.fit``; any text then maps to the same score.
FLAT_SLOPE = 1e-9
# Share of respondents at or above the 0.5 threshold above which a trait cannot
# separate people in this sample: predicting "high" for everyone is correct.
SAMPLE_UNIFORM_SHARE = 0.95
TRAIT_NOTE_TEXT = {
    "flat": "کالیبراسیون این ویژگی را ثابت کرده است؛ همهٔ متون تقریباً همین نمره را می‌گیرند و "
            "فقط میانگین گزارش می‌شود.",
    "narrow": "پراکندگی خروجی این ویژگی به حد لازم نمی‌رسد؛ ترتیب افراد در آن قابل اتکا نیست.",
}
COMPARISON_KEYS = {"dataset": "dataset_model", "llm": "llm", "questionnaire": "trained_model"}
TRAIT_LABELS = {"openness": "گشودگی", "conscientiousness": "وظیفه‌شناسی",
                "extraversion": "برون‌گرایی", "agreeableness": "سازگاری",
                "neuroticism": "روان‌رنجوری"}


def _load(path: Path):
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def _number(value):
    return value if isinstance(value, (int, float)) and not isinstance(value, bool) else None


def _level(skill, sample, diagnosis):
    if skill is None or skill <= 0 or diagnosis in DIAGNOSIS_TEXT:
        return "low"
    if sample is not None and sample >= HIGH_SAMPLE and skill >= HIGH_SKILL:
        return "high"
    if sample is not None and sample >= MIN_PARTICIPANTS and skill >= MEDIUM_SKILL:
        return "medium"
    return "low"


def _calibration_slopes(key, model_dir, uses_calibration):
    """``{trait: slope}`` from the calibration file the method actually applies."""
    if not uses_calibration or key == "questionnaire":
        return {}
    path = calibration_path(model_dir) if key == "llm" else dataset_calibration_path(model_dir)
    traits = _load(path).get("traits")
    if not isinstance(traits, dict):
        return {}
    slopes = {}
    for trait_key, value in traits.items():
        slope = _number(value.get("slope")) if isinstance(value, dict) else None
        if slope is not None:
            slopes[trait_key] = slope
    return slopes


def _trait_notes(key, model_dir, per_trait, uses_calibration):
    """Trait-level caveats for one method: ``{trait: {kind, label, text}}``.

    ``flat`` means the calibration slope collapsed to zero, so every text gets the
    same number. ``narrow`` means the comparison report could not rank people on
    that trait because the spread of the scores was too small.
    """
    per_trait = per_trait if isinstance(per_trait, dict) else {}
    slopes = _calibration_slopes(key, model_dir, uses_calibration)
    notes = {}
    for trait_key, label in TRAIT_LABELS.items():
        slope = slopes.get(trait_key)
        entry = per_trait.get(trait_key)
        if slope is not None and slope <= FLAT_SLOPE:
            kind = "flat"
        elif isinstance(entry, dict) and entry.get("rankable") is False:
            kind = "narrow"
        else:
            continue
        notes[trait_key] = {"key": trait_key, "label": label, "kind": kind,
                            "text": TRAIT_NOTE_TEXT[kind]}
    return notes


def _shared_flat_notes(used):
    """Traits fixed in *every* method of a combination, so the mean is fixed too."""
    shared = None
    for method in used:
        notes = (method.get("reliability") or {}).get("trait_notes") or {}
        flat = {key for key, value in notes.items() if value.get("kind") == "flat"}
        shared = flat if shared is None else shared & flat
    return {key: {"key": key, "label": TRAIT_LABELS[key], "kind": "flat",
                  "text": TRAIT_NOTE_TEXT["flat"]}
            for key in TRAIT_LABELS if key in (shared or set())}


def sample_note(model_dir: Path):
    """Explain traits that are almost always "high" in the reference sample.

    ``true_high_share`` is a property of the answers, not of the model: when
    every respondent scores above the 0.5 threshold, any method that reports
    "high" here is right by construction and says nothing about the text.
    """
    comparison = _load(comparison_report_path(model_dir))
    methods = comparison.get("methods")
    if not isinstance(methods, dict):
        return None
    per_trait = None
    for name in ("dataset_calibrated", "llm_calibrated", "llm", "dataset_model", "trained_model"):
        stats = methods.get(name)
        if isinstance(stats, dict) and isinstance(stats.get("per_trait"), dict):
            per_trait = stats["per_trait"]
            break
    if not per_trait:
        return None
    parts = []
    for trait_key, label in TRAIT_LABELS.items():
        entry = per_trait.get(trait_key)
        share = _number(entry.get("true_high_share")) if isinstance(entry, dict) else None
        if share is not None and share >= SAMPLE_UNIFORM_SHARE:
            parts.append(f"{label} ({persian_number(round(share * 100))}٪)")
    if not parts:
        return None
    return ("در نمونهٔ مرجع، این سهم از پاسخ‌دهندگان نمرهٔ بالای ۵۰ گرفتند: " + "، ".join(parts)
            + "؛ پس «بالا» بودن این ویژگی‌ها تفاوت افراد را نشان نمی‌دهد و بیشتر ویژگی نمونه است تا "
              "یافتهٔ همان متن.")


def reference_means(model_dir: Path):
    """Per-trait mean of the reference respondents, in 0..1, or ``{}``.

    Calibration anchors every method's mean to these numbers, so an absolute
    score mostly says "this is how the sample scores on average". The deviation
    from these means is the part that belongs to the text.
    """
    for path in (calibration_path(model_dir), dataset_calibration_path(model_dir)):
        traits = _load(path).get("traits")
        if not isinstance(traits, dict):
            continue
        means = {}
        for trait_key in TRAIT_LABELS:
            entry = traits.get(trait_key)
            value = _number(entry.get("truth_mean")) if isinstance(entry, dict) else None
            if value is not None:
                means[trait_key] = value
        if len(means) == len(TRAIT_LABELS):
            return means
    return {}


def reference_distribution(model_dir: Path):
    """``{trait: sorted values in 0..1}`` of the reference respondents, or ``{}``."""
    traits = _load(reference_distribution_path(model_dir)).get("traits")
    if not isinstance(traits, dict):
        return {}
    distribution = {}
    for trait_key in TRAIT_LABELS:
        values = traits.get(trait_key)
        if isinstance(values, list) and values and all(_number(value) is not None for value in values):
            distribution[trait_key] = sorted(float(value) for value in values)
    return distribution if len(distribution) == len(TRAIT_LABELS) else {}


def percentile_of(score, values):
    """Mid-rank percentile (0..100) of ``score`` (0..100) among ``values`` (0..1).

    Ties count half, so a score equal to many respondents lands in the middle of
    their block instead of at an edge.
    """
    if not values:
        return None
    point = score / 100
    below = sum(1 for value in values if value < point - 1e-9)
    equal = sum(1 for value in values if abs(value - point) <= 1e-9)
    return round((below + equal / 2) / len(values) * 100)


def percentile_band(percentile):
    if percentile is None:
        return None
    if percentile <= LOW_PERCENTILE:
        return "low"
    return "high" if percentile >= HIGH_PERCENTILE else "mid"


def method_ranges(key, model_dir: Path):
    """``{trait: [lowest, highest]}`` (0..100) a calibrated method can output.

    Calibration is a line ``mean + slope * (raw - raw_mean)`` clipped to 0..1 and
    raw scores are 0..1, so the ends are the outputs for raw 0 and raw 1. A
    trait whose range sits mostly above the sample median cannot express "low"
    however hostile the text is; that is a property of the calibration.
    """
    if key not in ("llm", "dataset"):
        return {}
    path = calibration_path(model_dir) if key == "llm" else dataset_calibration_path(model_dir)
    traits = _load(path).get("traits")
    if not isinstance(traits, dict):
        return {}
    ranges = {}
    for trait_key in TRAIT_LABELS:
        entry = traits.get(trait_key)
        if not isinstance(entry, dict):
            continue
        slope, mean, raw_mean = (_number(entry.get(name)) for name in ("slope", "truth_mean", "raw_mean"))
        if None in (slope, mean, raw_mean):
            continue
        ends = [round(max(0.0, min(1.0, mean + slope * (raw - raw_mean))) * 100, 1) for raw in (0, 1)]
        ranges[trait_key] = ends
    return ranges


def mean_ranges(range_sets):
    """Range of a plain mean of methods: the mean of their lows and of their highs."""
    if not range_sets or any(not ranges for ranges in range_sets):
        return {}
    shared = set.intersection(*(set(ranges) for ranges in range_sets))
    return {trait_key: [round(sum(ranges[trait_key][side] for ranges in range_sets) / len(range_sets), 1)
                        for side in (0, 1)]
            for trait_key in TRAIT_LABELS if trait_key in shared}


def relative_profile(scores, means, flat=None, distribution=None, ranges=None):
    """Compare one score list with the reference means, ignoring unrankable traits.

    Only for display: it changes no reported score. ``distinctive`` is the trait
    with the largest absolute deviation among traits that are not fixed by
    calibration, because the highest raw number is usually just the trait the
    sample scores highest on.

    ``distribution`` adds each trait's percentile among the reference
    respondents for traits the method can rank. ``ranges`` adds
    the span the method can output for that trait and where its lowest and
    highest outputs rank in the sample.
    """
    if not scores or not means:
        return None
    caveats = flat if isinstance(flat, dict) else dict.fromkeys(flat or ())
    rows = []
    for item in scores:
        reference = means.get(item["key"])
        if reference is None:
            continue
        delta = round(item["score"] - reference * 100, 1)
        if item["key"] in caveats:
            direction = (caveats[item["key"]] or {}).get("kind", "flat")
        elif abs(delta) < NEAR_DELTA:
            direction = "near"
        else:
            direction = "above" if delta > 0 else "below"
        row = {"key": item["key"], "label": item["label"], "score": item["score"],
               "reference": round(reference * 100, 1),
               "delta": delta, "direction": direction}
        values = (distribution or {}).get(item["key"])
        if values and item["key"] not in caveats:
            row["percentile"] = percentile_of(item["score"], values)
            row["band"] = percentile_band(row["percentile"])
        span = (ranges or {}).get(item["key"])
        if span:
            row["range"] = span
            if values and item["key"] not in caveats:
                row["range_percentile"] = [percentile_of(end, values) for end in span]
        rows.append(row)
    candidates = [row for row in rows if row["key"] not in caveats]
    distinctive = max(candidates, key=lambda row: abs(row["delta"])) if candidates else None
    return {"rows": rows, "distinctive": distinctive, "near": NEAR_DELTA,
            "sample_size": len(next(iter((distribution or {}).values()), [])) or None,
            # True when even the largest deviation is small enough to be the
            # method's own error: the trait is still shown, but not as a finding.
            "within_noise": distinctive is None or distinctive["direction"] == "near",
            "note": "عدد هر ویژگی با میانگین همان ویژگی در نمونهٔ مرجع مقایسه شده است؛ فاصله از "
                    "میانگین (ستون اختلاف) چیزی است که به همین متن مربوط می‌شود، نه بزرگی عدد خام."}


def _method_info(key, model_dir, comparison, calibrated, dataset_calibrated):
    if key == "llm" and calibrated:
        name = "llm_calibrated"
    elif key == "dataset" and dataset_calibrated:
        name = "dataset_calibrated"
    else:
        name = COMPARISON_KEYS[key]
    # A calibration file can exist before the comparison report is rebuilt; in
    # that case fall back to the uncalibrated row instead of showing "not
    # evaluated" for a method that does have a measurement.
    if name not in comparison.get("methods", {}) and name != COMPARISON_KEYS[key]:
        name = COMPARISON_KEYS[key]
    stats = comparison.get("methods", {}).get(name, {})
    skill_summary = comparison.get("skill_vs_baseline", {}).get(name, {})
    skill = _number(skill_summary.get("mean"))
    skill_ci = comparison.get("skill_uncertainty", {}).get(name, {}).get("mean", {}).get("skill_ci")
    skill_ci = [float(value) for value in skill_ci] if isinstance(skill_ci, list) \
        and len(skill_ci) == 2 else None
    diagnosis = comparison.get("diagnosis", {}).get(name)
    sample = stats.get("n") if isinstance(stats.get("n"), int) else None
    pearson = _number(stats.get("mean", {}).get("pearson"))
    per_trait = stats.get("per_trait")
    trait_skill = skill_summary.get("per_trait") or {}
    trait_evaluation = {
        trait: {"skill": _number(trait_skill.get(trait)), "pearson": _number(metrics.get("pearson"))}
        for trait, metrics in (per_trait or {}).items() if isinstance(metrics, dict)
    }
    rankable = [entry.get("rankable") for entry in per_trait.values()
                if isinstance(entry, dict) and isinstance(entry.get("rankable"), bool)] \
        if isinstance(per_trait, dict) else []
    ranked = sum(rankable) if rankable else None
    uses_calibration = (calibrated if key == "llm"
                        else dataset_calibrated if key == "dataset" else False)
    notes = _trait_notes(key, model_dir, per_trait, uses_calibration)
    level = _level(skill, sample, diagnosis)
    if level != "low" and pearson is not None and pearson <= 0:
        level = "low"
    if ranked is not None and ranked < 3:
        level = "low"
    if level != "low" and skill_ci is not None and skill_ci[0] <= 0:
        level = "low"
    reasons = []
    if skill is None:
        reasons.append("گزارش مقایسهٔ روش‌ها روی پاسخ‌دهندگان فارسی در دسترس نیست؛ اعتبار این روش سنجیده نشده است.")
    elif skill > 0:
        reasons.append(f"مهارت نسبت به حدس میانگین ثابت: {round(skill, 2)} (مثبت، یعنی کمی بهتر از حدس میانگین).")
    else:
        reasons.append(f"مهارت نسبت به حدس میانگین ثابت: {round(skill, 2)} (≤ ۰، یعنی بهتر از حدس میانگین نیست).")
    if skill_ci is not None:
        reasons.append(f"بازهٔ اطمینان ۹۵٪ مهارت: [{round(skill_ci[0], 3)}, {round(skill_ci[1], 3)}]"
                       + ("؛ کل بازه بالای صفر است، پس برتری از خطای نمونه‌گیری نیست."
                          if skill_ci[0] > 0 else
                          "؛ کل بازه زیر صفر است، پس این روش در عمل بدتر از حدس میانگین است."
                          if skill_ci[1] < 0 else
                          "؛ بازه صفر را در بر می‌گیرد، پس برتری اثبات نشده است."))
        if name.endswith("_calibrated"):
            reasons.append("این بازه فقط خطای نمونه‌گیری را در نظر می‌گیرد و عدم‌قطعیت خود برازش "
                           "کالیبراسیون را لحاظ نمی‌کند؛ پس باریکی آن دلیل برتری قطعی نیست.")
    if pearson is not None:
        reasons.append(f"همبستگی با نمرات پرسش‌نامه: {round(pearson, 2)}.")
        if pearson <= 0:
            reasons.append("همبستگی مثبت نیست؛ هرچند خطای میانگین کمی بهتر از حدس میانگین است، "
                           "ترتیب نمرهٔ افراد از این روش قابل اتکا نیست.")
    elif ranked is not None:
        reasons.append(FLAT_OUTPUT_TEXT if ranked == 0 else PARTIAL_SPREAD_TEXT.format(count=persian_number(ranked)))
    if diagnosis in DIAGNOSIS_TEXT:
        reasons.append(DIAGNOSIS_TEXT[diagnosis])
    if isinstance(per_trait, dict) and per_trait:
        negative = [TRAIT_LABELS.get(key, key) for key, value in per_trait.items()
                    if _number(value.get("pearson")) is not None and value["pearson"] < 0]
        if len(negative) == len(per_trait):
            reasons.append("همبستگی با هر پنج ویژگی منفی است.")
        elif negative:
            reasons.append("همبستگی منفی در این ویژگی‌ها: " + "، ".join(negative) + ".")
    if notes:
        flat = [note["label"] for note in notes.values() if note["kind"] == "flat"]
        narrow = [note["label"] for note in notes.values() if note["kind"] == "narrow"]
        if flat:
            reasons.append("کالیبراسیون این ویژگی‌ها را ثابت کرده است و همهٔ متون همان نمره را "
                           "می‌گیرند: " + "، ".join(flat) + ".")
        if narrow and ranked != 0:
            reasons.append("پراکندگی خروجی این ویژگی‌ها به حد لازم نمی‌رسد و ترتیب افراد در آن‌ها "
                           "قابل اتکا نیست: " + "، ".join(narrow) + ".")
    if sample is not None and sample < MIN_PARTICIPANTS:
        reasons.append(f"ارزیابی فقط روی {persian_number(sample)} نفر انجام شده؛ دست‌کم {persian_number(MIN_PARTICIPANTS)} نفر لازم است.")
    if key == "dataset":
        metrics = _load(dataset_metrics_path(model_dir))
        held_out = _number(metrics.get("baseline", {}).get("mae"))
        constant = _number(metrics.get("constant_mean_baseline", {}).get("mae"))
        if held_out is not None and constant is not None:
            reasons.append(f"خطای دادهٔ کنارگذاشتهٔ انگلیسی {held_out} در برابر حدس میانگین {constant}؛ تقریباً هم‌سطح.")
        reasons.append("مدل روی متن انگلیسی آموزش دیده و متن فارسی ابتدا ترجمه می‌شود.")
        reasons.append("نمرات خام این مدل با مقیاس پرسش‌نامه هم‌تراز شده است." if dataset_calibrated
                       else "نمرات خام این مدل با مقیاس پرسش‌نامه هم‌تراز نشده است؛ بخشی از خطای آن "
                            "سوگیری مقیاس است، نه ناتوانی در تشخیص.")
    elif key == "llm":
        reasons.append("برداشت مدل زبانی از متن است" + ("؛ با پرسش‌نامه کالیبره شده است."
                                                      if calibrated else " و کالیبره نشده است."))
    else:
        metrics = _load(questionnaire_metrics_path(model_dir))
        participants = metrics.get("participants")
        if isinstance(participants, int):
            reasons.append(f"مدل فقط با {persian_number(participants)} پاسخ‌دهنده آموزش دیده و اکتشافی است.")
        accuracy = _number(metrics.get("leave_one_out", {}).get("accuracy"))
        always_high = _number(metrics.get("always_high_accuracy"))
        if accuracy is not None and always_high is not None and abs(accuracy - always_high) < 0.01:
            reasons.append(f"دقت طبقه‌بندی ({round(accuracy, 2)}) با نرخ «همیشه بالا» "
                           f"({round(always_high, 2)}) یکی است؛ پس معیار مهارت نیست.")
    if level == "low":
        reasons.append("هنوز اعتبارسنجی نشده؛ فقط برای پژوهش و غیرتشخیصی.")
    return {"level": level, "level_label": LEVEL_LABELS[level], "skill": skill,
            "skill_ci": skill_ci, "n": sample,
            "diagnosis": diagnosis, "ranked_traits": ranked, "trait_notes": notes,
            "trait_evaluation": trait_evaluation,
            "reasons": reasons}


def method_reliability(model_dir: Path):
    comparison = _load(comparison_report_path(model_dir))
    calibrated = calibration_path(model_dir).is_file()
    dataset_calibrated = dataset_calibration_path(model_dir).is_file()
    return {key: _method_info(key, model_dir, comparison, calibrated, dataset_calibrated)
            for key in COMPARISON_KEYS}


def with_llm_confidence(info, confidence, insufficient):
    info = dict(info, reasons=list(info["reasons"]))
    info["reasons"].insert(0, f"کفایت شواهد به اعلام خود مدل: {confidence}٪ (کالیبره نشده).")
    if insufficient:
        info.update(level="low", level_label=LEVEL_LABELS["low"])
        info["reasons"].insert(1, "مدل اعلام کرده شواهد این متن برای برآورد کافی نیست.")
    return info


def text_length_warning(text):
    length = len(text)
    if length < SHORT_TEXT:
        return f"متن بسیار کوتاه است ({persian_number(length)} نویسه)؛ هر سه برآورد بسیار نامطمئن‌اند."
    if length < MEDIUM_TEXT:
        return f"متن نسبتاً کوتاه است ({persian_number(length)} نویسه)؛ برای برآورد بهتر متن بلندتری وارد کنید."
    return None


def ensemble_reliability(methods, combined=None):
    """Trust of the combined estimate: that of its weakest member.

    The combination only uses methods that scored above the constant-mean
    baseline, so it cannot be worse than the weakest of them; it is not better
    than the strongest either, and agreement between methods is not evidence of
    correctness.
    """
    keys = combined.get("methods") if isinstance(combined, dict) else None
    used = [method for method in methods if method.get("available")
            and method.get("reliability") and (keys is None or method["key"] in keys)]
    if not used:
        return None
    level = min((method["reliability"]["level"] for method in used), key=LEVEL_ORDER.get)
    counted = (f"{persian_number(len(used))} روش"
               if len(used) > 1 else "یک روش")
    reasons = [f"این ترکیب از {counted} ساخته شده که در ارزیابی از حدس میانگین بهتر "
               "بودند؛ سطح اطمینان آن از ضعیف‌ترین عضو بالاتر نیست و هم‌سویی روش‌ها "
               "دلیل درستی نیست."]
    notes = _shared_flat_notes(used)
    if notes:
        reasons.append("این ویژگی در همهٔ روش‌های ترکیب‌شده ثابت است، پس میانگین آن هم عددی "
                       "ثابت می‌ماند: " + "، ".join(note["label"] for note in notes.values()) + ".")
    return {"level": level, "level_label": LEVEL_LABELS[level],
            "trait_notes": notes, "reasons": reasons}


def agreement(methods):
    available = [method for method in methods if method.get("available") and method.get("scores")]
    if len(available) < 2:
        return None
    spreads = []
    for index, item in enumerate(available[0]["scores"]):
        values = [method["scores"][index]["score"] for method in available]
        spreads.append({"key": item["key"], "label": item["label"],
                        "spread": round(max(values) - min(values), 1)})
    mean_spread = round(sum(item["spread"] for item in spreads) / len(spreads), 1)
    level = ("consistent" if mean_spread <= SPREAD_CONSISTENT
             else "moderate" if mean_spread <= SPREAD_MODERATE else "divergent")
    labels = {"consistent": "روش‌ها نزدیک به هم‌اند", "moderate": "اختلاف روش‌ها متوسط است",
              "divergent": "روش‌ها اختلاف زیادی دارند"}
    return {"spread": spreads, "mean_spread": mean_spread, "level": level,
            "message": f"{labels[level]} (میانگین فاصلهٔ بیشینه و کمینه: {mean_spread} امتیاز)."}
