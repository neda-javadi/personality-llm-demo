"""Verify or fetch the third-party data and weights against pinned SHA-256 checksums.

    python -m personality_llm.data_manifest verify
    python -m personality_llm.data_manifest fetch [--url PATH=URL ...]
"""

import argparse
import hashlib
import json
import shutil
import tempfile
import urllib.request
from pathlib import Path

from personality_llm.config import PROJECT_ROOT

MANIFEST = PROJECT_ROOT / "data_manifest.json"
CHUNK = 1 << 20


def sha256_of(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as file:
        for block in iter(lambda: file.read(CHUNK), b""):
            digest.update(block)
    return digest.hexdigest()


def load_manifest(path=MANIFEST):
    return json.loads(Path(path).read_text(encoding="utf-8"))["files"]


def verify(files=None, root=PROJECT_ROOT):
    files = load_manifest() if files is None else files
    statuses = {}
    for relative, entry in files.items():
        target = Path(root) / relative
        if not target.is_file():
            statuses[relative] = "missing"
        elif sha256_of(target) == entry["sha256"]:
            statuses[relative] = "ok"
        else:
            statuses[relative] = "mismatch"
    return statuses


def download(url, destination):
    with urllib.request.urlopen(url, timeout=60) as response, destination.open("wb") as file:
        shutil.copyfileobj(response, file, CHUNK)


def fetch(files=None, root=PROJECT_ROOT, overrides=None, opener=download):
    files = load_manifest() if files is None else files
    overrides = overrides or {}
    statuses = {}
    for relative, entry in files.items():
        target = Path(root) / relative
        if target.is_file() and sha256_of(target) == entry["sha256"]:
            statuses[relative] = "ok"
            continue
        url = overrides.get(relative) or entry.get("url")
        if not url:
            statuses[relative] = "no_url"
            continue
        target.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=target.parent) as folder:
            partial = Path(folder) / "download"
            opener(url, partial)
            if sha256_of(partial) != entry["sha256"]:
                statuses[relative] = "checksum_mismatch"
                continue
            partial.replace(target)
        statuses[relative] = "downloaded"
    return statuses


def parse_overrides(values):
    overrides = {}
    for value in values:
        path, separator, url = value.partition("=")
        if not separator or not url:
            raise ValueError(f"--url must look like PATH=URL, got: {value}")
        overrides[path] = url
    return overrides


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=["verify", "fetch"])
    parser.add_argument("--url", action="append", default=[], metavar="PATH=URL",
                        help="Direct download link for a manifest path with no pinned url")
    args = parser.parse_args()
    try:
        statuses = verify() if args.command == "verify" else fetch(overrides=parse_overrides(args.url))
    except ValueError as exc:
        parser.error(str(exc))
    for relative, status in statuses.items():
        print(f"{status:18} {relative}")
    raise SystemExit(0 if all(status in {"ok", "downloaded"} for status in statuses.values()) else 1)


if __name__ == "__main__":
    main()
