"""The six-label writing-style model (a separate, non-Big-Five task).

The supplied Persian corpus labels six rhetorical styles, not personality. This
module keeps that distinction explicit: nothing here is a Big Five score.
"""

from __future__ import annotations

import csv
from collections import Counter, defaultdict
from pathlib import Path

import joblib

from personality_llm.config import PROJECT_ROOT
from personality_llm.text import normalize

# Interpretations inferred from the supplied examples, not Big Five labels.
STYLES = {
    "1": "ایده‌پردازی و خلاقیت",
    "2": "نقد و حل مسئله",
    "3": "همکاری و حمایت",
    "4": "مسئولیت اجتماعی",
    "5": "استدلال بر پایهٔ شواهد",
    "6": "یادگیری و جست‌وجو",
}
MODEL_FILE = "styles.joblib"
SIX_STYLE_NOTE = "دادهٔ موجود شش الگوی بیان دارد؛ این نتیجه نمرهٔ Big Five یا تشخیص شخصیت نیست."


def load_styles(path: Path):
    """Remove exact duplicate text and contradictory labels before splitting."""
    labels = defaultdict(set)
    accepted_rows = 0
    with path.open(encoding="utf-8-sig", newline="") as file:
        rows = csv.reader(file)
        next(rows)
        for row in rows:
            if len(row) != 2:
                continue
            text, label = normalize(row[0]), row[1].strip()
            if text and label in STYLES:
                labels[text].add(label)
                accepted_rows += 1
    clean = [(text, next(iter(values))) for text, values in labels.items() if len(values) == 1]
    return clean, {"accepted_rows": accepted_rows,
                   "unique_texts": len(labels),
                   "conflicting_texts_removed": sum(len(v) > 1 for v in labels.values()),
                   "clean_class_counts": dict(Counter(label for _, label in clean))}


def predict_writing_style(text: str, model_dir: Path):
    path = model_dir / MODEL_FILE
    if not path.is_file():
        path = PROJECT_ROOT / "models" / MODEL_FILE
    if not path.is_file():
        raise FileNotFoundError(
            "فایل مدل آفلاین الگوی بیان پیدا نشد. ابتدا python -m personality_llm.training.styles را اجرا کنید.")
    model = joblib.load(path)
    probabilities = model.predict_proba([text])[0]
    classes = model.named_steps["classifier"].classes_
    ranked = sorted(zip(classes, probabilities), key=lambda item: item[1], reverse=True)
    return {"mode": "writing_style", "label": STYLES[ranked[0][0]],
            "scores": [{"key": cls, "label": STYLES[cls],
                        "score": round(float(prob) * 100, 1)} for cls, prob in ranked],
            "note": SIX_STYLE_NOTE}
