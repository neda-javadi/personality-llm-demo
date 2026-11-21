"""Refresh the bundled defense report using only the two built-in synthetic texts."""

import json
import os
import re
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone

from personality_llm.config import settings
from personality_llm.web.server import MODEL_DIR, WEB_ROOT, predict


def main():
    os.environ["API_CACHE"] = "0"
    page = (WEB_ROOT / "index.html").read_text(encoding="utf-8")
    sample = json.loads(re.search(
        r'<script type="application/json" id="defenseDemoData">\s*(.*?)</script>', page, re.S
    )[1])
    shared = " ".join(sample["shared"].values())
    texts = [shared + "\n\n" + ending for ending in sample["agreeableness"]]
    with ThreadPoolExecutor(2) as pool:
        results = list(pool.map(lambda text: predict(text, MODEL_DIR, mode="big_five_all"), texts))
    missing = {method["key"] for result in results for method in result["methods"] if not method["available"]}
    if missing:
        raise SystemExit("Kept the previous report. Unavailable methods: " + ", ".join(sorted(missing)))
    snapshot = {
        "version": 1,
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "model": settings()["GAPGPT_MODEL"],
        "sample": sample,
        "results": results,
    }
    data = json.dumps(snapshot, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    path = WEB_ROOT / "defense_snapshot.json"
    path.write_text(data + "\n", encoding="utf-8")
    print("Saved defense report:", path)


if __name__ == "__main__":
    main()
