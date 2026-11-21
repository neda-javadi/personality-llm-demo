"""On-disk cache for text-keyed API results, so one text scores the same twice.

Two things in this project depend on it:

* translations - method 1 translates Persian to English before scoring, and a
  different translation on every run moves the dataset scores;
* LLM analyses - the online provider is not bit-reproducible even at
  ``temperature=0``, so re-submitting one paragraph used to shift the numbers.

Only hashes are used as keys, and only the derived values (the English text or
the five scores) are stored. Set ``API_CACHE=0`` to bypass the cache.
"""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
import threading
from pathlib import Path

from personality_llm.config import PROJECT_ROOT

LOCK = threading.Lock()


def cache_file() -> Path:
    """Read the override at call time so tests and CLI flags can point it elsewhere."""
    return Path(os.environ.get("API_CACHE_FILE", PROJECT_ROOT / "data/processed/api_cache.json"))


def enabled() -> bool:
    return os.environ.get("API_CACHE", "1").strip() not in {"0", "false", "off"}


def key(*parts: str) -> str:
    return hashlib.sha256("\n".join(parts).encode("utf-8")).hexdigest()


def _read(path: Path) -> dict:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def lookup(namespace: str, cache_key: str):
    """Return the cached value, or ``None`` when it is absent."""
    if not enabled():
        return None
    with LOCK:
        return _read(cache_file()).get(namespace, {}).get(cache_key)


def store(namespace: str, cache_key: str, value) -> None:
    """Write one entry atomically; a failed write never breaks a prediction."""
    if not enabled():
        return
    try:
        with LOCK:
            path = cache_file()
            data = _read(path)
            data.setdefault(namespace, {})[cache_key] = value
            path.parent.mkdir(parents=True, exist_ok=True)
            handle, temporary = tempfile.mkstemp(prefix="api_cache_", suffix=".json",
                                                 dir=path.parent)
            try:
                with os.fdopen(handle, "w", encoding="utf-8") as file:
                    json.dump(data, file, ensure_ascii=False, indent=1, sort_keys=True)
                os.replace(temporary, path)
            finally:
                if os.path.exists(temporary):
                    os.unlink(temporary)
    except OSError:
        pass
