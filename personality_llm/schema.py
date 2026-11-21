"""The fixed vocabulary of the project: five Big Five traits and their labels.

``TRAITS`` order is a contract: score lists, CSV columns, and API payloads are
all positional, so this mapping is the single place to keep them aligned.
"""

from __future__ import annotations

TRAITS = {
    "openness": "گشودگی به تجربه",
    "conscientiousness": "وظیفه‌شناسی",
    "extraversion": "برون‌گرایی",
    "agreeableness": "سازگاری",
    "neuroticism": "روان‌رنجوری",
}

# On-disk layout. ``questionnaire_30`` is the sample ceiling recorded in the
# thesis; the folder names are part of the on-disk contract, not tunables.
# Training scripts and evaluation read them from here instead of repeating
# string literals, so renaming a folder is a one-line change.
QUESTIONNAIRE_DIRS = ("questionnaire_30",)
DATASET_MODEL_DIR = "english_reference"
PARSBERT_DIR = "parsbert_30"
PARSBERT_BASE_DIR = "parsbert_base"
QUESTIONNAIRE_MODEL_FILE = "bigfive.joblib"
QUESTIONNAIRE_METRICS_FILE = "metrics.json"
CALIBRATION_FILE = "llm_calibration.json"
DATASET_CALIBRATION_FILE = "dataset_calibration.json"
REFERENCE_DISTRIBUTION_FILE = "reference_distribution.json"
COMPARISON_DIR = "comparison"
COMPARISON_REPORT_FILE = "comparison.json"
MODEL_METRICS_FILE = "bigfive_metrics.json"
