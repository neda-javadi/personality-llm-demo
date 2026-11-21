"""Private, local history of analyses with CSV, printable HTML and PDF reports."""

import csv
import hashlib
import html
import io
import json
import os
import secrets
import shutil
import sqlite3
import subprocess
import tempfile
import threading
from datetime import datetime, timezone
from pathlib import Path

from personality_llm.text import persian_number

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = Path(os.environ.get("HISTORY_DATA_DIR", ROOT / "data/processed"))
DATABASE_PATH = DATA_DIR / "analysis_history.sqlite3"
MAX_ITEMS = 500
PREVIEW_LENGTH = 80
PDF_TIMEOUT_SECONDS = 45
MODE_LABELS = {
    "big_five_all": "پنج عامل با هر سه روش",
    "big_five_llm": "پنج عامل با مدل زبانی",
    "big_five": "پنج عامل با مدل پرسش‌نامه",
    "writing_style": "الگوی بیان",
}
BROWSER_CANDIDATES = (
    r"C:\Program Files\Google\Chrome\Application\chrome.exe",
    r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe",
    r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
    r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
    "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
)
BROWSER_NAMES = ("google-chrome", "chromium", "chromium-browser", "chrome", "msedge")
_lock = threading.Lock()


class HistoryError(ValueError):
    pass


def _connect():
    DATABASE_PATH.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(DATABASE_PATH)
    connection.execute("""CREATE TABLE IF NOT EXISTS analyses (
        id TEXT PRIMARY KEY, created_at TEXT NOT NULL, mode TEXT NOT NULL,
        text TEXT NOT NULL, text_sha256 TEXT NOT NULL, result TEXT NOT NULL)""")
    return connection


def save(text, result):
    record_id = secrets.token_hex(8)
    created_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
    digest = hashlib.sha256(text.encode("utf-8")).hexdigest()
    with _lock, _connect() as connection:
        connection.execute("INSERT INTO analyses VALUES (?, ?, ?, ?, ?, ?)",
                           (record_id, created_at, str(result.get("mode", "")), text, digest,
                            json.dumps(result, ensure_ascii=False)))
        connection.execute("""DELETE FROM analyses WHERE id IN (
            SELECT id FROM analyses ORDER BY created_at DESC, rowid DESC LIMIT -1 OFFSET ?)""", (MAX_ITEMS,))
    return record_id


def list_items(limit=100):
    with _lock, _connect() as connection:
        rows = connection.execute("""SELECT id, created_at, mode, text, text_sha256 FROM analyses
            ORDER BY created_at DESC, rowid DESC LIMIT ?""", (limit,)).fetchall()
    return [{"id": row[0], "created_at": row[1], "mode": row[2],
             "mode_label": MODE_LABELS.get(row[2], row[2]), "length": len(row[3]),
             "preview": row[3][:PREVIEW_LENGTH] + ("…" if len(row[3]) > PREVIEW_LENGTH else ""),
             "text_sha256": row[4]} for row in rows]


def get(record_id):
    with _lock, _connect() as connection:
        row = connection.execute("""SELECT id, created_at, mode, text, text_sha256, result
            FROM analyses WHERE id = ?""", (str(record_id),)).fetchone()
    if row is None:
        raise HistoryError("این تحلیل در تاریخچه پیدا نشد.")
    return {"id": row[0], "created_at": row[1], "mode": row[2], "text": row[3],
            "text_sha256": row[4], "result": json.loads(row[5])}


def delete(record_id):
    with _lock, _connect() as connection:
        removed = connection.execute("DELETE FROM analyses WHERE id = ?", (str(record_id),)).rowcount
    if not removed:
        raise HistoryError("این تحلیل در تاریخچه پیدا نشد.")


def clear():
    with _lock, _connect() as connection:
        return connection.execute("DELETE FROM analyses").rowcount


def sections(result):
    """Flatten any result shape into titled score lists with their reliability notes."""
    if result.get("mode") == "big_five_all":
        found = [{"title": method["title"], "scores": method.get("scores", []),
                  "reliability": method.get("reliability"), "warning": method.get("warning"),
                  "error": method.get("error"), "profile": method.get("profile")}
                 for method in result.get("methods", [])]
        ensemble = result.get("ensemble")
        if ensemble:
            found.append({"title": ensemble["title"], "scores": ensemble["scores"],
                          "reliability": ensemble.get("reliability"), "warning": None, "error": None,
                          "profile": result.get("profile")})
        return found
    return [{"title": MODE_LABELS.get(result.get("mode"), "نتیجه"), "scores": result.get("scores", []),
             "reliability": result.get("reliability"), "warning": result.get("warning"), "error": None,
             "profile": result.get("profile")}]


def _profile_rows(profile):
    """``{trait_key: row}`` from a saved relative profile, or ``{}``.

    Older records were saved before the profile existed, so every lookup has to
    tolerate its absence; the report then simply omits the two extra columns.
    """
    rows = (profile or {}).get("rows")
    if not isinstance(rows, list):
        return {}
    return {row["key"]: row for row in rows if isinstance(row, dict) and row.get("key")}


DIRECTION_LABELS = {"above": "بالاتر از میانگین نمونه", "below": "پایین‌تر از میانگین نمونه",
                    "near": "نزدیک میانگین نمونه", "flat": "ثابت (قابل تفسیر نیست)",
                    "narrow": "بدون تفکیک"}
PERCENTILE_LABELS = {"low": "پایین‌تر از بیشتر نمونه", "mid": "میانهٔ نمونه",
                     "high": "بالاتر از بیشتر نمونه"}


def _percentile_cell(entry, escape):
    percentile = entry.get("percentile")
    if not isinstance(percentile, (int, float)) or isinstance(percentile, bool):
        return ""
    label = PERCENTILE_LABELS.get(entry.get("band"), "")
    return escape(persian_number(round(percentile))) + (f" ({escape(label)})" if label else "")


def _csv_safe(value):
    value = str(value)
    return "'" + value if value[:1] in {"=", "+", "-", "@", "\t", "\r"} else value


def to_csv(record):
    buffer = io.StringIO()
    writer = csv.writer(buffer)
    writer.writerow(["analysis_id", "created_at_utc", "mode", "text_length", "text_sha256", "method",
                     "trait_key", "trait", "score_percent", "reference_mean_percent",
                     "delta_from_reference", "percentile_in_sample", "direction", "reliability_level",
                     "trait_caveat"])
    for section in sections(record["result"]):
        level = (section["reliability"] or {}).get("level_label", "")
        notes = (section["reliability"] or {}).get("trait_notes") or {}
        rows = _profile_rows(section.get("profile"))
        for item in section["scores"]:
            caveat = (notes.get(item["key"]) or {}).get("kind", "")
            row = rows.get(item["key"]) or {}
            writer.writerow([record["id"], record["created_at"], record["mode"], len(record["text"]),
                             record["text_sha256"], _csv_safe(section["title"]), item["key"],
                             _csv_safe(item["label"]), item["score"], row.get("reference", ""),
                             row.get("delta", ""), row.get("percentile", ""), row.get("direction", ""),
                             level, caveat])
    return ("\ufeff" + buffer.getvalue()).encode("utf-8")


def to_html(record):
    result = record["result"]
    escape = html.escape
    parts = []
    for section in sections(result):
        block = [f"<section><h2>{escape(section['title'])}</h2>"]
        reliability = section["reliability"]
        if reliability:
            ranked = reliability.get("ranked_traits")
            ranked_note = (f"ویژگی‌های قابل‌رتبه‌بندی: {persian_number(ranked)} از ۵"
                           if isinstance(ranked, int) and ranked < 5 else "")
            block.append(f"<p class='badge {escape(reliability['level'])}'>سطح اطمینان: "
                         f"{escape(reliability['level_label'])}</p>"
                         + (f"<p class='meta'>{escape(ranked_note)}</p>" if ranked_note else "") + "<ul>"
                         + "".join(f"<li>{escape(reason)}</li>" for reason in reliability["reasons"]) + "</ul>")
        if section["warning"]:
            block.append(f"<p class='warn'>{escape(section['warning'])}</p>")
        if section["error"]:
            block.append(f"<p class='warn'>{escape(section['error'])}</p>")
        if section["scores"]:
            notes = (reliability or {}).get("trait_notes") or {}
            profile_rows = _profile_rows(section.get("profile"))
            rows = []
            for item in section["scores"]:
                note = notes.get(item["key"])
                entry = profile_rows.get(item["key"])
                if entry:
                    delta = entry.get("delta") or 0
                    relative = (f"<td>{escape(persian_number(round(entry['reference'], 1)))}٪</td>"
                                f"<td class='delta {escape(str(entry.get('direction', '')))}'>"
                                f"{'+' if delta > 0 else '−' if delta < 0 else '±'}"
                                f"{escape(persian_number(round(abs(delta), 1)))}</td>"
                                f"<td>{_percentile_cell(entry, escape)}</td>"
                                f"<td class='rel'>{escape(DIRECTION_LABELS.get(entry.get('direction'), ''))}</td>")
                else:
                    relative = "<td></td><td></td><td></td><td></td>"
                caveat = (f"<td><span class='tag' title=\"{escape(note['text'])}\">"
                          f"{'ثابت' if note['kind'] == 'flat' else 'بدون تفکیک'}</span></td>"
                          if note else "<td></td>")
                rows.append(f"<tr><td>{escape(item['label'])}</td><td>{escape(str(item['score']))}٪</td>"
                            f"<td><div class='bar'><i style='width:{max(0, min(100, float(item['score'])))}%'></i></div></td>"
                            f"{relative}{caveat}</tr>")
            block.append("<table><tr><th>ویژگی</th><th>امتیاز</th><th></th><th>میانگین نمونه</th>"
                         "<th>اختلاف</th><th>صدک در نمونه</th><th>جایگاه نسبت به نمونه</th><th>یادداشت</th></tr>"
                         + "".join(rows) + "</table>")
            if profile_rows:
                block.append("<p class='meta'>اختلاف، فاصلهٔ نمرهٔ همین متن از میانگین نمونهٔ مرجع است؛ "
                             "عدد خام بیشتر ویژگی نمونه است تا یافتهٔ متن.</p>")
            if any("percentile" in entry for entry in profile_rows.values()):
                block.append("<p class='meta'>صدک جایگاه نمره را در نمونهٔ مرجع نشان می‌دهد. "
                             "برای ویژگی‌هایی که روش قدرت تفکیک کافی ندارد، صدک گزارش نمی‌شود.</p>")
        block.append("</section>")
        parts.append("".join(block))
    extras = []
    if result.get("text_warning"):
        extras.append(f"<p class='warn'>{escape(result['text_warning'])}</p>")
    if result.get("sample_note"):
        extras.append(f"<p class='warn'>{escape(result['sample_note'])}</p>")
    agreement = result.get("agreement")
    if agreement:
        extras.append(f"<p>{escape(agreement['message'])}</p>")
    if result.get("note"):
        extras.append(f"<p class='note'>{escape(result['note'])}</p>")
    return f"""<!doctype html>
<html lang="fa" dir="rtl"><head><meta charset="utf-8">
<title>گزارش تحلیل شخصیت</title>
<style>
body{{font:15px/1.9 Vazirmatn,Tahoma,'Segoe UI',Arial,sans-serif;color:#222;max-width:820px;margin:24px auto;padding:0 18px}}
h1{{font-size:1.4rem}}h2{{font-size:1.1rem;margin:0 0 6px}}section{{border-top:1px solid #ddd;padding:14px 0;break-inside:avoid}}
table{{width:100%;border-collapse:collapse}}td,th{{padding:4px 6px;text-align:right}}.bar{{height:10px;background:#eee;border-radius:5px;overflow:hidden}}
.bar i{{display:block;height:100%;background:#c73a72}}.badge{{display:inline-block;padding:2px 12px;border-radius:12px;font-weight:600;background:#eee}}
.badge.low{{background:#fdeeec;color:#a3342c}}.badge.medium{{background:#fff4d6;color:#7a5600}}.badge.high{{background:#e2f5e6;color:#1e6b34}}
.warn{{background:#fdeeec;border:1px solid #f2c9c5;padding:8px 12px;border-radius:8px}}.note,.meta{{color:#666;font-size:.88rem}}
.tag{{display:inline-block;font-size:.75rem;padding:0 8px;border-radius:9px;background:#f0eef6;color:#5b4b8a;border:1px solid #d8d2ea}}
.delta{{font-variant-numeric:tabular-nums;font-weight:600}}.delta.above{{color:#1e6b34}}.delta.below{{color:#a3342c}}
.delta.near,.delta.flat{{color:#666}}.rel{{font-size:.85rem;color:#555}}
pre{{white-space:pre-wrap;font:inherit;background:#f7f7f7;padding:10px;border-radius:8px}}
</style></head><body>
<h1>گزارش تحلیل شخصیت بر پایهٔ متن</h1>
<p class="meta">شناسه: {escape(record['id'])} · زمان (UTC): {escape(record['created_at'])} · روش: {escape(MODE_LABELS.get(record['mode'], record['mode']))} · تعداد نویسه: {persian_number(len(record['text']))}</p>
<h2>متن تحلیل‌شده</h2><pre>{escape(record['text'])}</pre>
{''.join(parts)}
{''.join(extras)}
<p class="note">این گزارش پژوهشی و غیرتشخیصی است و جایگزین ارزیابی روان‌سنجی یا متخصص نیست.</p>
</body></html>""".encode("utf-8")


def find_browser():
    configured = os.environ.get("PDF_BROWSER")
    if configured and Path(configured).is_file():
        return configured
    for candidate in BROWSER_CANDIDATES:
        if Path(candidate).is_file():
            return candidate
    for name in BROWSER_NAMES:
        found = shutil.which(name)
        if found:
            return found
    return None


def to_pdf(record):
    browser = find_browser()
    if browser is None:
        raise HistoryError("برای ساخت PDF مرورگر Chrome یا Edge لازم است؛ گزارش HTML را باز و چاپ (Save as PDF) کنید.")
    with tempfile.TemporaryDirectory() as folder:
        source = Path(folder) / "report.html"
        target = Path(folder) / "report.pdf"
        source.write_bytes(to_html(record))
        command = [browser, "--headless", "--disable-gpu", "--no-pdf-header-footer",
                   f"--user-data-dir={Path(folder) / 'profile'}", f"--print-to-pdf={target}", source.as_uri()]
        try:
            subprocess.run(command, check=False, timeout=PDF_TIMEOUT_SECONDS,
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        except (OSError, subprocess.TimeoutExpired):
            raise HistoryError("ساخت PDF انجام نشد؛ گزارش HTML را چاپ کنید.")
        if not target.is_file() or target.stat().st_size == 0:
            raise HistoryError("ساخت PDF انجام نشد؛ گزارش HTML را چاپ کنید.")
        return target.read_bytes()
