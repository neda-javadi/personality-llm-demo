"""Unified label loading that keeps every sample's origin and quality visible.

Three label origins are distinguished so they can never be confused:

* ``reference`` - authentic five-dimension labels published with a dataset;
* ``survey``    - authentic labels scored from this project's questionnaire;
* ``pseudo``    - LLM pseudo labels for unlabeled Persian text.

Only ``reference`` and ``survey`` are reference labels. Pseudo labels are
accepted above a confidence threshold, carry a weight below 1 while training,
and must never reach validation or the reserved final test set.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from collections import Counter, namedtuple
from pathlib import Path

from personality_llm.config import SEED
from personality_llm.schema import TRAITS
from personality_llm.text import MAX_TEXT, MIN_TEXT, normalize


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_MIN_CONFIDENCE = 0.8
ORIGINS = ("reference", "survey", "pseudo")

# Indexed as (scores, confidence, origin, source) so row[0]/row[1] keep their
# historical meaning for existing callers and row[2] exposes the label origin.
ScoreRow = namedtuple("ScoreRow", "scores confidence origin source")
# Indexed as (text, scores, participant_id, origin, source, questionnaire_id);
# the questionnaire version travels with the row so provenance survives export.
ParticipantRow = namedtuple("ParticipantRow",
                            "text scores participant_id origin source questionnaire_id")


class LabelDataError(ValueError):
    """Raised when a label file cannot support a scientific experiment."""


def partition(participant_id, *, train=70, validation=15):
    """Assign one participant to exactly one split, deterministically by hash."""
    bucket = int.from_bytes(hashlib.sha256(participant_id.encode()).digest()[:8], "big") % 100
    if bucket < train:
        return "train"
    return "validation" if bucket < train + validation else "test_reserved"


def _audit(source):
    return {"source": source, "rows_read": 0, "accepted": 0, "identical_duplicates": 0,
            "dropped_short_or_long": 0, "dropped_invalid_score": 0,
            "dropped_low_confidence": 0, "dropped_conflicting_duplicates": 0,
            "origins": {}, "questionnaire_ids": []}


def _scores(row):
    try:
        values = tuple(float(row[key]) for key in TRAITS)
    except (KeyError, TypeError, ValueError):
        return None
    if not all(math.isfinite(value) and 0 <= value <= 1 for value in values):
        return None
    return values


def load_labeled(path, *, kind, source=None, min_confidence=DEFAULT_MIN_CONFIDENCE):
    """Return ``({normalized_text: ScoreRow}, audit)`` for one label file.

    ``kind`` is one of :data:`ORIGINS` and is recorded on every accepted row.
    Conflicting duplicates are dropped; only exact duplicates are merged.
    """
    if kind not in ORIGINS:
        raise LabelDataError(f"منبع برچسب ناشناخته است: {kind}")
    path = Path(path)
    if not path.exists():
        raise LabelDataError(f"فایل برچسب پیدا نشد: {path}")
    audit = _audit(source or path.name)
    rows, conflicts, questionnaire_ids = {}, set(), set()
    with path.open(encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)
        fields = set(reader.fieldnames or [])
        required = {"text", *TRAITS} | ({"confidence"} if kind == "pseudo" else set())
        missing = sorted(required - fields)
        if missing:
            raise LabelDataError(f"{path}: ستون‌های لازم موجود نیست: {', '.join(missing)}")
        for raw in reader:
            audit["rows_read"] += 1
            text = normalize(raw.get("text") or "")
            if len(text) < MIN_TEXT or len(text) > MAX_TEXT:
                audit["dropped_short_or_long"] += 1
                continue
            values = _scores(raw)
            if values is None:
                audit["dropped_invalid_score"] += 1
                continue
            confidence = 1.0
            if kind == "pseudo":
                try:
                    confidence = float(raw["confidence"])
                except (KeyError, TypeError, ValueError):
                    audit["dropped_invalid_score"] += 1
                    continue
                if not math.isfinite(confidence) or not 0 <= confidence <= 1:
                    audit["dropped_invalid_score"] += 1
                    continue
                if confidence < min_confidence:
                    audit["dropped_low_confidence"] += 1
                    continue
            if text in rows:
                if rows[text].scores != values:
                    conflicts.add(text)
                else:
                    audit["identical_duplicates"] += 1
            rows[text] = ScoreRow(values, confidence, kind, audit["source"])
            if raw.get("questionnaire_id"):
                questionnaire_ids.add(raw["questionnaire_id"])
    for text in conflicts:
        del rows[text]
    audit["dropped_conflicting_duplicates"] = len(conflicts)
    audit["accepted"] = len(rows)
    audit["origins"] = dict(Counter(row.origin for row in rows.values()))
    audit["questionnaire_ids"] = sorted(questionnaire_ids)
    return rows, audit


def read_rows(path, *, pseudo=False, min_confidence=DEFAULT_MIN_CONFIDENCE):
    """Backward-compatible wrapper returning ``{text: ScoreRow}`` only."""
    rows, _ = load_labeled(Path(path), kind="pseudo" if pseudo else "survey",
                           min_confidence=min_confidence)
    return rows


def read_participants(path, *, allow_extra_origins=False, with_meta=False,
                      min_confidence=DEFAULT_MIN_CONFIDENCE):
    """Read a participant-level label CSV and split it by participant hash.

    Requires ``participant_id`` so that every text of one participant stays in
    exactly one split. ``allow_extra_origins`` permits mixing label origins
    (for example an auxiliary reference dataset) only when the caller opts in.
    """
    rows, audit = load_labeled(Path(path), kind="survey", min_confidence=min_confidence)
    if not rows and audit["rows_read"] == 0:
        raise LabelDataError(f"{path}: فایل برچسب خالی است")
    groups = {key: [] for key in ("train", "validation", "test_reserved")}
    seen, seen_texts, origins, questionnaire_ids = set(), set(), Counter(), set()
    with Path(path).open(encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)
        if "participant_id" not in (reader.fieldnames or []):
            raise LabelDataError(f"{path}: ستون participant_id لازم است")
        for raw in reader:
            text = normalize(raw.get("text") or "")
            if text not in rows or _scores(raw) is None:
                continue
            participant_id = (raw.get("participant_id") or "").strip()
            if not participant_id:
                raise LabelDataError("شناسهٔ شرکت‌کننده موجود نیست.")
            if participant_id in seen:
                raise LabelDataError(f"شناسهٔ تکراری شرکت‌کننده: {participant_id}")
            if text in seen_texts:
                raise LabelDataError("متن یکسان برای چند شرکت‌کننده وارد شده است.")
            record = rows[text]
            origin = (raw.get("label_origin") or "").strip() or record.origin
            if origin not in ({"survey", "reference"} if allow_extra_origins else {"survey"}):
                raise LabelDataError("جدول ارزیابی فقط برچسب انسانی از منبع مجاز را می‌پذیرد.")
            questionnaire_id = (raw.get("questionnaire_id") or "").strip()
            if not questionnaire_id:
                raise LabelDataError("نسخهٔ پرسش‌نامه برای همهٔ شرکت‌کنندگان لازم است.")
            seen.add(participant_id)
            seen_texts.add(text)
            origins[origin] += 1
            questionnaire_ids.add(questionnaire_id)
            groups[partition(participant_id)].append(
                ParticipantRow(text, record.scores, participant_id, origin,
                               (raw.get("source") or "").strip() or record.source, questionnaire_id))
    if not questionnaire_ids:
        raise LabelDataError(f"{path}: ستون questionnaire_id لازم است")
    if len(questionnaire_ids) != 1 and not allow_extra_origins:
        raise LabelDataError("نسخه‌های مختلف پرسش‌نامه را نمی‌توان در یک مدل ترکیب کرد.")
    metadata = {"questionnaire_ids": sorted(questionnaire_ids), "origins": dict(origins),
                "split_counts": {key: len(value) for key, value in groups.items()},
                "audit": audit}
    if with_meta:
        return groups, metadata
    return groups, sorted(questionnaire_ids)[0] if len(questionnaire_ids) == 1 else "mixed"


def write_training_table(path, groups, *, extra_columns=()):
    """Materialize the versioned training table with full provenance.

    ``questionnaire_id`` keeps the real questionnaire version recorded on the
    source row; ``source`` carries the file/dataset the row came from. Keeping
    these distinct means a training table can be re-read by
    :func:`read_participants` without inventing a fake questionnaire version.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = ["participant_id", "text", *TRAITS, "questionnaire_id", "label_origin", "source",
              "split", *extra_columns]
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        for split, rows in groups.items():
            for row in rows:
                writer.writerow({"participant_id": row.participant_id, "text": row.text,
                                 **dict(zip(TRAITS, row.scores)),
                                 "questionnaire_id": row.questionnaire_id or "",
                                 "label_origin": row.origin, "source": row.source, "split": split})
    return path


def split_summary(groups):
    """Counts per split, plus their label-origin breakdown."""
    summary = {}
    for split, rows in groups.items():
        summary[split] = {"count": len(rows),
                          "origins": dict(Counter(row.origin for row in rows))}
    return summary


def rebalance_pilot(groups, *, validation_fraction=1 / 6, seed=SEED):
    """Guarantee a non-empty validation split for small pilot collections.

    A tiny collection can hash entirely into ``train``/``test_reserved`` and
    leave ``validation`` empty, which blocks the pipeline for reasons that have
    nothing to do with the science. This re-splits only the pooled
    ``train``+``validation`` participants, deterministically by sorted
    participant id, and never touches ``test_reserved``. It is meant for
    pilot runs; the real study keeps the frozen hash split.
    """
    pool = sorted(groups["train"] + groups["validation"],
                  key=lambda row: row.participant_id)
    if len(pool) < 3:
        return groups
    validation_size = max(1, int(round(len(pool) * validation_fraction)))
    validation_size = min(validation_size, len(pool) - 2)
    return {"train": pool[validation_size:], "validation": pool[:validation_size],
            "test_reserved": groups["test_reserved"]}


def build_cli():
    """Materialize the versioned training table and print a provenance report.

    This turns a participant-level survey export into
    ``data/processed/bigfive_labeled.csv`` while keeping ``questionnaire_id``,
    ``label_origin`` and the fixed split next to every row.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--labels", type=Path, required=True,
                        help="Participant-level CSV: participant_id,text,<5 traits>,questionnaire_id")
    parser.add_argument("--output", type=Path,
                        default=PROJECT_ROOT / "data/processed/bigfive_labeled.csv",
                        help="Where to write the provenance-preserving training table")
    parser.add_argument("--allow-extra-origins", action="store_true",
                        help="Permit mixing questionnaire versions or label origins in one table")
    args = parser.parse_args()
    groups, metadata = read_participants(args.labels, with_meta=True,
                                         allow_extra_origins=args.allow_extra_origins)
    write_training_table(args.output, groups)
    report = {"written": str(args.output), "questionnaire_ids": metadata["questionnaire_ids"],
              "splits": split_summary(groups), "audit": metadata["audit"]}
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    build_cli()
