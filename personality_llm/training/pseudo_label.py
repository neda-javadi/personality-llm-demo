"""Generate reviewable Big Five pseudo labels via the configured GapGPT API."""

import argparse
import csv
import json
import uuid
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urlparse

from personality_llm.schema import TRAITS
from personality_llm.text import normalize
from personality_llm.config import settings
from personality_llm.gapgpt import GapGPTError, analyze
from personality_llm.privacy import redact_contacts

PROJECT_ROOT = Path(__file__).resolve().parents[2]

# Pseudo labels below this self-reported evidence level are not trusted in training.
MIN_CONFIDENCE = 0.8


def kamtera_questions(path, limit):
    """Incrementally decode a large outer JSON array without loading it into RAM."""
    decoder = json.JSONDecoder()
    with path.open(encoding="utf-8") as file:
        buffer = ""
        started = False
        emitted = 0
        while emitted < limit:
            chunk = file.read(65536)
            buffer += chunk
            while True:
                buffer = buffer.lstrip()
                if not started:
                    if not buffer:
                        break
                    if buffer[0] != "[":
                        raise ValueError("فایل کامترا باید آرایهٔ JSON باشد.")
                    started, buffer = True, buffer[1:]
                    continue
                buffer = buffer.lstrip(" \r\n\t,")
                if not buffer or buffer[0] == "]":
                    break
                try:
                    record, end = decoder.raw_decode(buffer)
                except json.JSONDecodeError:
                    if not chunk or len(buffer) > 2_000_000:
                        raise ValueError("ساختار JSON ناقص است یا رکورد بیش از حد بزرگ است.")
                    break
                buffer = buffer[end:]
                # Only the question body is attributable to the questioner.
                question = normalize(record[1]) if isinstance(record, list) and len(record) > 1 and isinstance(record[1], str) else ""
                if 80 <= len(question) <= 2000:
                    yield question
                    emitted += 1
                    if emitted >= limit:
                        return
            if not chunk:
                return


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", help="GapGPT model ID; defaults to GAPGPT_MODEL")
    parser.add_argument("--input", type=Path, default=PROJECT_ROOT / "data/raw/kamtera/dadrah_dataset1.json")
    parser.add_argument("--output", type=Path, default=PROJECT_ROOT / "data/processed/pseudo_bigfive.csv")
    parser.add_argument("--limit", type=int, default=20)
    parser.add_argument("--min-confidence", type=float, default=MIN_CONFIDENCE,
                        help="Acceptance threshold for a pseudo label (0..1)")
    args = parser.parse_args()
    if args.limit < 1:
        parser.error("--limit باید مثبت باشد")
    if not 0 <= args.min_confidence <= 1:
        parser.error("--min-confidence باید بین صفر و یک باشد")
    configured = settings()
    model = args.model or configured["GAPGPT_MODEL"]
    base_url = configured["GAPGPT_BASE_URL"]
    if not configured["GAPGPT_API_KEY"] or not model or not base_url:
        parser.error("GAPGPT_API_KEY، GAPGPT_MODEL (یا --model)، و نشانی رسمی GAPGPT_BASE_URL را تنظیم کنید")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    review_path = args.output.with_name(args.output.stem + "_review.csv")
    counts = {"processed": 0, "accepted": 0, "rejected_low_confidence": 0, "rejected_invalid": 0}
    with args.output.open("w", encoding="utf-8", newline="") as file, \
            review_path.open("w", encoding="utf-8", newline="") as review_file:
        writer = csv.DictWriter(file, fieldnames=["text", *TRAITS, "confidence"])
        writer.writeheader()
        review = csv.DictWriter(review_file, fieldnames=["text", "confidence", "reason"])
        review.writeheader()
        for index, original in enumerate(kamtera_questions(args.input, args.limit), 1):
            text = redact_contacts(original)
            counts["processed"] += 1
            try:
                row = analyze(text, model=model)
            except GapGPTError as exc:
                # One unusable response must not discard the labels already collected.
                counts["rejected_invalid"] += 1
                review.writerow({"text": text, "confidence": "",
                                 "reason": f"invalid_response: {exc}"})
            else:
                if row["confidence"] >= args.min_confidence:
                    writer.writerow({"text": text, **row})
                    counts["accepted"] += 1
                else:
                    counts["rejected_low_confidence"] += 1
                    review.writerow({"text": text, "confidence": row["confidence"],
                                     "reason": "below_min_confidence"})
            if index % 10 == 0:
                print(f"processed {index}")
    manifest = {"run_id": uuid.uuid4().hex[:12],
                "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                "task": "llm_pseudo_labeling", "label_origin": "pseudo",
                "llm_model": model, "llm_host": urlparse(base_url).hostname,
                "min_confidence": args.min_confidence, "limit": args.limit,
                "input": str(args.input), "output": str(args.output), "review_file": str(review_path),
                "counts": counts}
    manifest_path = args.output.with_name(args.output.stem + "_run.json")
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(manifest, ensure_ascii=False, indent=2))
    print(f"Pseudo labels saved for manual review: {args.output} "
          f"(rejected/failed rows: {review_path}, run manifest: {manifest_path})")


if __name__ == "__main__":
    main()
