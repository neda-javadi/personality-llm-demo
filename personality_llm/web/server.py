"""Local, dependency-free HTTP UI. Run: python -m personality_llm.web.server"""

import argparse
import json
import os
import re
import threading
import time
from collections import deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from personality_llm.config import settings
from personality_llm.core import predict
from personality_llm.evidence import select_evidence
from personality_llm.model_paths import dataset_model_path, trained_model_path
from personality_llm.gapgpt import GapGPTError
from personality_llm import history, speech
from personality_llm.evaluation import model_trial
from personality_llm.survey import store

WEB_ROOT = Path(__file__).resolve().parent
PROJECT_ROOT = WEB_ROOT.parents[1]
MODEL_DIR = Path(os.environ.get("SURVEY_MODEL_DIR", PROJECT_ROOT / "models"))
_train_event = threading.Event()
_train_lock = threading.Lock()
_model_lock = threading.Lock()
_train_started = False
RATE_WINDOW_SECONDS = 60
MAX_DISCARD_BYTES = 2_000_000
RATE_LIMITS = {"/api/predict": int(os.environ.get("RATE_LIMIT_PREDICT", "20")),
               "speech": 12, "model_trial": 3,
               "survey": int(os.environ.get("RATE_LIMIT_SURVEY", "10")),
               "report": int(os.environ.get("RATE_LIMIT_REPORT", "10"))}
_rate_lock = threading.Lock()
_rate_hits = {}
_bound_to_loopback = True
HISTORY_ROUTE = re.compile(r"^/api/history/([0-9a-f]{16})$")
REPORT_ROUTE = re.compile(r"^/api/report/([0-9a-f]{16})\.(csv|html|pdf)$")
REPORT_TYPES = {"csv": "text/csv; charset=utf-8", "html": "text/html; charset=utf-8",
                "pdf": "application/pdf"}
SPEECH_ROUTES = {"/api/speech/transcribe", "/api/speech/read"}
TRIAL_ROUTE = "/api/model-trial"


def rate_group(path):
    if path in SPEECH_ROUTES:
        return "speech"
    if path == TRIAL_ROUTE:
        return "model_trial"
    if path in {"/api/predict", "/api/evidence"}:
        return "/api/predict"
    return "report" if path.startswith("/api/report/") else "survey"


def rate_limited(client, group, now=None):
    """Record a request; return True when the client exceeded the per-minute limit."""
    limit = RATE_LIMITS[group]
    if limit <= 0:
        return False
    now = time.monotonic() if now is None else now
    with _rate_lock:
        hits = _rate_hits.setdefault((client, group), deque())
        while hits and now - hits[0] >= RATE_WINDOW_SECONDS:
            hits.popleft()
        if len(hits) >= limit:
            return True
        hits.append(now)
        if len(_rate_hits) > 10000:
            for key in [key for key, value in _rate_hits.items() if not value]:
                del _rate_hits[key]
        return False


def reset_rate_limits():
    with _rate_lock:
        _rate_hits.clear()


def predict_enabled():
    return os.environ.get("PREDICT_ENABLED", "1") != "0"


def history_enabled():
    configured = os.environ.get("HISTORY_ENABLED")
    if configured is not None:
        return configured != "0"
    return _bound_to_loopback


def _train_worker():
    from personality_llm.training.fit_live_model import train
    while True:
        _train_event.wait()
        _train_event.clear()
        time.sleep(1)  # absorb submissions that arrive together
        try:
            with _model_lock:
                report = train(store.LABELED_PATH, MODEL_DIR)
            print("Survey model:", report["status"], report.get("counts"))
            if report["status"] == "collecting":
                print("Survey model blockers:", report.get("blockers"), "-", report.get("hint"))
        except Exception as exc:
            print("Survey training failed:", type(exc).__name__, str(exc))


def schedule_training():
    global _train_started
    with _train_lock:
        if not _train_started:
            threading.Thread(target=_train_worker, daemon=True).start()
            _train_started = True
    _train_event.set()


class Handler(BaseHTTPRequestHandler):
    timeout = int(os.environ.get("SERVER_TIMEOUT_SECONDS", "30"))

    def do_GET(self):
        route = self.path.split("?", 1)[0]
        if route == "/api/status":
            configured = settings()
            api_configured = bool(model_trial.configured(configured))
            dataset_available = dataset_model_path(MODEL_DIR) is not None
            trained_available = trained_model_path(MODEL_DIR) is not None
            return self.reply(200, {
                "api_configured": api_configured,
                "trained_available": trained_available,
                "dataset_available": dataset_available,
                "predict_enabled": predict_enabled(),
                "history_enabled": history_enabled(),
                "speech_configured": _bound_to_loopback and speech.configured(configured),
                "model_trial_configured": _bound_to_loopback and predict_enabled() and api_configured,
                "methods": {"dataset": dataset_available and api_configured,
                            "llm": api_configured,
                            "questionnaire": trained_available},
            })
        if route == "/api/history" or route.startswith("/api/history/") or route.startswith("/api/report/"):
            return self.history_get(route)
        if route == "/api/survey/questions":
            questionnaire = store.inventory()
            return self.reply(200, {"id": store.inventory_version(questionnaire),
                                    "open": store.intake_open(questionnaire),
                                    "scale": questionnaire["scale"],
                                    "questions": [{"id": item["id"], "text": item["text"]}
                                                  for item in questionnaire["items"]]})
        if route == "/survey":
            return self.html(WEB_ROOT / "survey.html")
        if route != "/":
            return self.reply(404, {"error": "پیدا نشد"})
        return self.html(WEB_ROOT / "index.html")

    def html(self, path):
        page = path.read_bytes()
        if path == WEB_ROOT / "index.html":
            try:
                snapshot = json.loads((WEB_ROOT / "defense_snapshot.json").read_text(encoding="utf-8"))
                # The bundled result must stay inside its non-executable JSON element.
                content = json.dumps(snapshot, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
                page = page.replace(b'id="defenseSnapshot">null</script>',
                                    b'id="defenseSnapshot">' + content.replace("<", r"\u003c").encode("utf-8") + b"</script>", 1)
            except (OSError, ValueError):
                pass
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Content-Length", str(len(page)))
        self.end_headers()
        self.wfile.write(page)

    def same_origin(self):
        origin = self.headers.get("Origin")
        expected = os.environ.get("SURVEY_PUBLIC_ORIGIN", "http://" + self.headers.get("Host", ""))
        return not ((origin and origin != expected) or self.headers.get("Sec-Fetch-Site") == "cross-site")

    def send_download(self, content_type, data, filename=None):
        self.send_response(200)
        self.send_header("Content-Type", content_type)
        if filename:
            self.send_header("Content-Disposition", f'attachment; filename="{filename}"')
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def history_get(self, route):
        if not history_enabled():
            return self.reply(403, {"error": "تاریخچه در این سرور غیرفعال است."})
        if not self.same_origin():
            return self.reply(403, {"error": "مبدأ درخواست معتبر نیست."})
        try:
            if route == "/api/history":
                return self.reply(200, {"items": history.list_items()})
            match = HISTORY_ROUTE.match(route)
            if match:
                return self.reply(200, history.get(match.group(1)))
            match = REPORT_ROUTE.match(route)
            if not match:
                return self.reply(404, {"error": "پیدا نشد"})
            if rate_limited(self.client_key(), "report"):
                return self.reply(429, {"error": "تعداد درخواست‌ها زیاد است. کمی بعد دوباره تلاش کنید."})
            record = history.get(match.group(1))
            kind = match.group(2)
            data = {"csv": history.to_csv, "html": history.to_html, "pdf": history.to_pdf}[kind](record)
            return self.send_download(REPORT_TYPES[kind], data, f"report-{record['id']}.{kind}")
        except history.HistoryError as exc:
            return self.reply(404, {"error": str(exc)})

    def do_DELETE(self):
        route = self.path.split("?", 1)[0]
        if not history_enabled():
            return self.reply(403, {"error": "تاریخچه در این سرور غیرفعال است."})
        if not self.same_origin():
            return self.reply(403, {"error": "مبدأ درخواست معتبر نیست."})
        try:
            if route == "/api/history":
                return self.reply(200, {"deleted": history.clear()})
            match = HISTORY_ROUTE.match(route)
            if not match:
                return self.reply(404, {"error": "پیدا نشد"})
            history.delete(match.group(1))
            return self.reply(200, {"message": "تحلیل از تاریخچه حذف شد."})
        except history.HistoryError as exc:
            return self.reply(404, {"error": str(exc)})

    def do_POST(self):
        self.body_consumed = False
        if self.path not in {"/api/predict", "/api/evidence", "/api/survey", "/api/survey/withdraw",
                             *SPEECH_ROUTES, TRIAL_ROUTE}:
            return self.reply(404, {"error": "پیدا نشد"})
        if self.path in {"/api/predict", "/api/evidence", TRIAL_ROUTE} and not predict_enabled():
            self.discard_body()
            return self.reply(403, {"error": "تحلیل متن در این سرور غیرفعال است."})
        if (self.path in SPEECH_ROUTES or self.path == TRIAL_ROUTE) and not _bound_to_loopback:
            return self.reply(403, {"error": "این امکان در نسخهٔ محلی پروژه در دسترس است."})
        if rate_limited(self.client_key(), rate_group(self.path)):
            self.discard_body()
            return self.reply(429, {"error": "تعداد درخواست‌ها زیاد است. کمی بعد دوباره تلاش کنید."})
        try:
            if not self.same_origin():
                return self.reply(403, {"error": "مبدأ درخواست معتبر نیست."})
            mime = self.headers.get("Content-Type", "").split(";", 1)[0].strip().lower()
            size = int(self.headers.get("Content-Length", "0"))
            if self.path == "/api/speech/transcribe":
                if mime not in speech.FORMATS:
                    return self.reply(415, {"error": "قالب فایل صوتی قابل استفاده نیست."})
                if not 0 < size <= speech.MAX_AUDIO_BYTES:
                    return self.reply(413, {"error": "اندازهٔ فایل صوتی مجاز نیست."})
                configured = settings()
                if not speech.configured(configured):
                    return self.reply(503, {"error": "سرویس صوتی تنظیم نشده است."})
                raw_audio = self.rfile.read(size)
                self.body_consumed = True
                if len(raw_audio) != size:
                    return self.reply(400, {"error": "فایل صوتی کامل دریافت نشد."})
                return self.reply(200, {"text": speech.transcribe(raw_audio, mime, configured)})
            if mime != "application/json":
                return self.reply(415, {"error": "درخواست باید JSON باشد."})
            if not 0 < size < 50000:
                return self.reply(413, {"error": "اندازهٔ متن مجاز نیست."})
            raw_body = self.rfile.read(size)
            self.body_consumed = True
            body = json.loads(raw_body)
            if self.path == TRIAL_ROUTE:
                if body != {}:
                    raise ValueError("فقط دو متن ساختگی پروژه در این آزمون استفاده می‌شوند.")
                configured = settings()
                if not model_trial.configured(configured):
                    return self.reply(503, {"error": "API مدل زبانی تنظیم نشده است."})
                return self.reply(200, model_trial.evaluate(configured))
            if self.path == "/api/speech/read":
                configured = settings()
                if not speech.configured(configured):
                    return self.reply(503, {"error": "سرویس صوتی تنظیم نشده است."})
                audio = speech.synthesize(body.get("text") if isinstance(body, dict) else None, configured)
                return self.send_download("audio/wav", audio)
            if self.path == "/api/survey":
                receipt = store.submit(body)
                schedule_training()
                return self.reply(201, {"receipt": receipt,
                                        "message": "پاسخ ثبت شد. این کد را برای انصراف احتمالی نگه دارید."})
            if self.path == "/api/survey/withdraw":
                if not isinstance(body, dict):
                    raise store.SurveyError("کد انصراف معتبر نیست.")
                with _model_lock:
                    store.withdraw(body.get("receipt"))
                    # A withdrawn response must not remain in a deployed model.
                    for name in ("bigfive.joblib", "bigfive_metrics.json"):
                        (MODEL_DIR / name).unlink(missing_ok=True)
                schedule_training()
                return self.reply(200, {"message": "پاسخ حذف شد."})
            if not isinstance(body, dict) or not isinstance(body.get("text"), str):
                raise ValueError("متن ورودی معتبر نیست.")
            if self.path == "/api/evidence":
                return self.reply(200, {"evidence": select_evidence(body["text"], body.get("traits"))})
            result = predict(body["text"], MODEL_DIR,
                             mode=body.get("mode", "writing_style"))
            if body.get("save") is True:
                if not history_enabled():
                    return self.reply(403, {"error": "تاریخچه در این سرور غیرفعال است."})
                result["history_id"] = history.save(body["text"], result)
            return self.reply(200, result)
        except (ValueError, json.JSONDecodeError) as exc:
            return self.reply(400, {"error": str(exc)})
        except (GapGPTError, speech.SpeechError) as exc:
            return self.reply(503, {"error": str(exc)})
        except FileNotFoundError as exc:
            return self.reply(503, {"error": str(exc)})
        except Exception as exc:
            print("Unhandled request error:", type(exc).__name__, str(exc))
            return self.reply(500, {"error": "خطای داخلی سرور. دوباره تلاش کنید."})

    def discard_body(self):
        if getattr(self, "body_consumed", True):
            return
        self.body_consumed = True
        try:
            size = int(self.headers.get("Content-Length", "0"))
        except ValueError:
            return
        remaining = min(size, MAX_DISCARD_BYTES)
        while remaining > 0:
            chunk = self.rfile.read(min(remaining, 65536))
            if not chunk:
                break
            remaining -= len(chunk)

    def client_key(self):
        if os.environ.get("SURVEY_TRUST_PROXY") == "1":
            forwarded = self.headers.get("X-Forwarded-For", "").split(",")[-1].strip()
            if forwarded:
                return forwarded
        return self.client_address[0]

    def reply(self, status, data):
        if status >= 400 and self.command == "POST":
            self.discard_body()
        payload = json.dumps(data, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)


def main():
    global _bound_to_loopback
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()
    _bound_to_loopback = args.host in {"127.0.0.1", "localhost", "::1"}
    print(f"Open http://{args.host}:{args.port}/")
    ThreadingHTTPServer((args.host, args.port), Handler).serve_forever()


if __name__ == "__main__":
    main()

