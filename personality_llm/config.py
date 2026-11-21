"""Read the project's API settings; environment variables take priority."""

import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SEED = 42
MIN_PARTICIPANTS = int(os.environ.get("MIN_PARTICIPANTS", "30"))
NAMES = ("GAPGPT_API_KEY", "GAPGPT_MODEL", "GAPGPT_BASE_URL",
         "EVAL_MODEL", "EVAL_BASE_URL", "EVAL_API_KEY")


def settings():
    values = {}
    path = PROJECT_ROOT / ".env"
    if path.is_file():
        for line in path.read_text(encoding="utf-8-sig").splitlines():
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            name, value = line.split("=", 1)
            if name.strip() in NAMES:
                values[name.strip()] = value.strip().strip("\"'")
    return {name: os.environ.get(name, values.get(name, "")) for name in NAMES}
