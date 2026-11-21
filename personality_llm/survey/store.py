"""Private storage and questionnaire scoring; stored text stays on this server and is sent to the LLM API only after contact details are redacted."""

import csv
import hashlib
import json
import os
import re
import secrets
import sqlite3
import tempfile
import threading
from datetime import datetime, timezone
from pathlib import Path

from personality_llm.schema import TRAITS
from personality_llm.text import normalize


ROOT = Path(__file__).resolve().parents[2]
INVENTORY_PATH = Path(__file__).with_name("inventory.json")
DATA_DIR = Path(os.environ.get("SURVEY_DATA_DIR", ROOT / "data/processed"))
DATABASE_PATH = DATA_DIR / "survey_responses.sqlite3"
LABELED_PATH = DATA_DIR / "bigfive_labeled.csv"
_store_lock = threading.Lock()
DIRECT_CONTACT = re.compile(
    r"[\w.+-]+@[\w.-]+\.[A-Za-z]{2,}|https?://\S+|"
    r"(?<!\w)[+۰-۹٠-٩0-9][۰-۹٠-٩0-9\s()\-]{9,}[۰-۹٠-٩0-9](?!\w)")


class SurveyError(ValueError):
    pass


def inventory():
    return json.loads(INVENTORY_PATH.read_text(encoding="utf-8"))


def inventory_version(questionnaire):
    canonical = json.dumps({"items": questionnaire["items"], "scale": questionnaire["scale"]},
                           ensure_ascii=False, sort_keys=True).encode("utf-8")
    return questionnaire["id"] + ":" + hashlib.sha256(canonical).hexdigest()[:16]


def intake_open(questionnaire=None):
    questionnaire = questionnaire or inventory()
    return (questionnaire.get("approved") is True
            and bool(questionnaire.get("approved_by"))
            and bool(questionnaire.get("approved_on"))
            and os.environ.get("SURVEY_OPEN") == "1")


def score_answers(answers, questionnaire):
    items = questionnaire["items"]
    if not isinstance(answers, dict) or set(answers) != {str(i["id"]) for i in items}:
        raise SurveyError("پاسخ همهٔ گویه‌های پرسش‌نامه لازم است.")
    groups = {key: [] for key in TRAITS}
    for item in items:
        value = answers[str(item["id"])]
        if isinstance(value, bool) or not isinstance(value, int) or value not in range(1, 6):
            raise SurveyError("گزینهٔ پرسش‌نامه باید عدد ۱ تا ۵ باشد.")
        groups[item["trait"]].append(6 - value if item["reverse"] else value)
    minimum = int(questionnaire.get("min_items_per_trait", 4))
    if any(len(group) < minimum for group in groups.values()):
        raise SurveyError("کلید پرسش‌نامه برای پنج بُعد کامل نیست.")
    return {key: round((sum(group) / len(group) - 1) / 4, 6)
            for key, group in groups.items()}


def validate(payload, questionnaire):
    if not isinstance(payload, dict) or payload.get("consent") is not True or payload.get("adult") is not True or payload.get("first_participation") is not True:
        raise SurveyError("رضایت آگاهانه، تأیید سن ۱۸ سال به بالا و شرکتِ نخست لازم است.")
    if payload.get("website", ""):
        raise SurveyError("درخواست معتبر نیست.")  # hidden bot field
    texts = [payload.get("writing1"), payload.get("writing2")]
    if not all(isinstance(value, str) for value in texts):
        raise SurveyError("هر دو نوشته باید تکمیل شوند.")
    if any(DIRECT_CONTACT.search(value) for value in texts):
        raise SurveyError("لطفاً ایمیل، نشانی اینترنتی و شمارهٔ تماس را از نوشته حذف کنید.")
    texts = [normalize(value) for value in texts]
    if any(not 80 <= len(value) <= 2500 for value in texts):
        raise SurveyError("طول هر نوشته باید بین ۸۰ تا ۲۵۰۰ نویسه باشد.")
    text = "\n\n".join(texts)
    if sum("\u0600" <= char <= "\u06ff" for char in text) < 50:
        raise SurveyError("برای این پژوهش، متن فارسی لازم است.")
    return text, score_answers(payload.get("answers"), questionnaire)


def connect(path=DATABASE_PATH):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(path, timeout=30)
    db.execute("""CREATE TABLE IF NOT EXISTS responses (
        participant_id TEXT PRIMARY KEY,
        submitted_at TEXT NOT NULL,
        questionnaire_id TEXT NOT NULL,
        text TEXT NOT NULL,
        text_hash TEXT NOT NULL UNIQUE,
        answers_json TEXT NOT NULL,
        scores_json TEXT NOT NULL
    )""")
    return db


def export_csv(db, path=LABELED_PATH):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    handle, temporary = tempfile.mkstemp(prefix="survey_", suffix=".csv", dir=path.parent)
    try:
        with os.fdopen(handle, "w", encoding="utf-8", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=["participant_id", "text", *TRAITS,
                                                       "questionnaire_id"])
            writer.writeheader()
            for participant_id, text, scores_json, questionnaire_id in db.execute(
                    "SELECT participant_id,text,scores_json,questionnaire_id "
                    "FROM responses ORDER BY submitted_at,participant_id"):
                writer.writerow({"participant_id": participant_id, "text": text,
                                 **json.loads(scores_json), "questionnaire_id": questionnaire_id})
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def submit(payload, *, db_path=DATABASE_PATH, csv_path=LABELED_PATH,
           questionnaire=None):
    questionnaire = questionnaire or inventory()
    if not intake_open(questionnaire):
        raise SurveyError("فرم هنوز برای جمع‌آوری پژوهشی تأیید و باز نشده است.")
    if not isinstance(payload, dict) or payload.get("questionnaire_id") != inventory_version(questionnaire):
        raise SurveyError("نسخهٔ پرسش‌نامه تغییر کرده است؛ صفحه را دوباره بارگذاری کنید.")
    text, scores = validate(payload, questionnaire)
    participant_id = secrets.token_urlsafe(24)  # private withdrawal receipt
    text_hash = hashlib.sha256(text.encode("utf-8")).hexdigest()
    with _store_lock:
        db = connect(db_path)
        try:
            try:
                db.execute("INSERT INTO responses VALUES (?,?,?,?,?,?,?)", (
                    participant_id, datetime.now(timezone.utc).isoformat(),
                    inventory_version(questionnaire), text, text_hash,
                    json.dumps(payload["answers"], ensure_ascii=False),
                    json.dumps(scores, ensure_ascii=False)))
                db.commit()
            except sqlite3.IntegrityError as exc:
                raise SurveyError("این نوشته قبلاً ثبت شده است.") from exc
            export_csv(db, csv_path)
        finally:
            db.close()
    return participant_id


def withdraw(participant_id, *, db_path=DATABASE_PATH, csv_path=LABELED_PATH):
    if not isinstance(participant_id, str) or len(participant_id) < 24:
        raise SurveyError("کد انصراف معتبر نیست.")
    with _store_lock:
        db = connect(db_path)
        try:
            changed = db.execute("DELETE FROM responses WHERE participant_id=?",
                                 (participant_id,)).rowcount
            if not changed:
                raise SurveyError("کد انصراف پیدا نشد.")
            db.commit()
            export_csv(db, csv_path)
        finally:
            db.close()


