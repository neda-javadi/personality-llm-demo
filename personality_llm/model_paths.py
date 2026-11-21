"""Where the three runtime models live, and the warnings shown next to them."""

from __future__ import annotations

import json
from pathlib import Path

from personality_llm.schema import (CALIBRATION_FILE, COMPARISON_DIR, COMPARISON_REPORT_FILE,
                                    DATASET_CALIBRATION_FILE, DATASET_MODEL_DIR, QUESTIONNAIRE_DIRS,
                                    QUESTIONNAIRE_METRICS_FILE, QUESTIONNAIRE_MODEL_FILE,
                                    MODEL_METRICS_FILE, REFERENCE_DISTRIBUTION_FILE)
from personality_llm.text import persian_number

EXPLORATORY_WARNING = ("این مدل با پاسخ‌های فارسی‌زبان گردآوری‌شده آموزش دیده و اکتشافی است؛ "
                       "نتیجه را قطعی تفسیر نکنید.")


def trained_model_path(model_dir: Path):
    """The live questionnaire model, preferring ``models/bigfive.joblib``.

    ``models/bigfive.joblib`` is written by the automatic trainer
    (``training.fit_live_model``); the fixed-sample model lives under
    ``models/questionnaire_30``. A stale folder such as the old
    ``questionnaire_16`` is deliberately not searched.
    """
    for path in (model_dir / QUESTIONNAIRE_MODEL_FILE,
                 *(model_dir / name / QUESTIONNAIRE_MODEL_FILE for name in QUESTIONNAIRE_DIRS)):
        if path.is_file():
            return path
    return None


def questionnaire_metrics_path(model_dir: Path) -> Path:
    """The metrics file of the fixed-sample questionnaire model (may be absent)."""
    return model_dir / QUESTIONNAIRE_DIRS[0] / QUESTIONNAIRE_METRICS_FILE


def dataset_model_path(model_dir: Path):
    path = model_dir / DATASET_MODEL_DIR / QUESTIONNAIRE_MODEL_FILE
    return path if path.is_file() else None


def dataset_metrics_path(model_dir: Path) -> Path:
    return model_dir / DATASET_MODEL_DIR / MODEL_METRICS_FILE


def calibration_path(model_dir: Path) -> Path:
    return model_dir / CALIBRATION_FILE


def dataset_calibration_path(model_dir: Path) -> Path:
    """Calibration of the English dataset model onto the questionnaire scale."""
    return model_dir / DATASET_CALIBRATION_FILE


def comparison_report_path(model_dir: Path) -> Path:
    """The saved three-method comparison that the trust badges read."""
    return model_dir / COMPARISON_DIR / COMPARISON_REPORT_FILE


def reference_distribution_path(model_dir: Path) -> Path:
    """Sorted questionnaire scores of the reference respondents, per trait."""
    return model_dir / REFERENCE_DISTRIBUTION_FILE


def live_model_warning() -> str:
    return ("این مدل با پاسخ‌های واقعی گردآوری‌شده از پرسش‌نامهٔ پژوهش به‌صورت خودکار آموزش دیده "
            "و هنوز اکتشافی است؛ نتیجه را قطعی تفسیر نکنید.")


def questionnaire_warning(model_dir: Path) -> str:
    """Explain how much the saved questionnaire model can be trusted."""
    path = trained_model_path(model_dir)
    if path is not None and path.parent == model_dir:
        return live_model_warning()
    warning = EXPLORATORY_WARNING
    try:
        metrics = json.loads(questionnaire_metrics_path(model_dir).read_text(encoding="utf-8"))
        pearson = metrics["leave_one_out"]["pearson"]
        participants = metrics.get("participants")
    except (OSError, ValueError, KeyError, TypeError):
        return warning
    if isinstance(participants, int):
        warning = (f"این مدل فقط با {persian_number(participants)} شرکت‌کنندهٔ فارسی‌زبان آموزش دیده و اکتشافی است؛ "
                   "نتیجه را قطعی تفسیر نکنید.")
    if isinstance(pearson, (int, float)) and pearson <= 0:
        warning += (f" همبستگی ارزیابی leave-one-out این مدل با نمرات پرسش‌نامه {pearson} (غیرمثبت) بوده است؛ "
                    "یعنی ترتیب نمرات پیش‌بینی‌شده قابل‌اتکا نیست و فقط نزدیکی به میانگین (MAE) قابل گزارش است.")
    elif pearson is None:
        warning += (" این مدل تقریباً یک نمرهٔ ثابت برای همه پیش‌بینی می‌کند؛ همبستگی و ترتیب نمرات افراد "
                    "تعریف‌شدنی نیست و فقط خطای میانگین گزارش می‌شود.")
    return warning
