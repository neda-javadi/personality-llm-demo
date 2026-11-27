"""Persian dictation and summary playback through the GapGPT audio API."""

import json
import re
import unicodedata
from urllib.parse import urlsplit
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen
from uuid import uuid4

MAX_AUDIO_BYTES = 2_000_000
MAX_SUMMARY_CHARS = 2400
FORMATS = {"audio/webm": "webm", "audio/ogg": "ogg", "audio/mp4": "mp4", "audio/wav": "wav"}
STT_MODEL = "whisper-1"
TTS_MODEL = "gemini-3.8-flash-tts"
TTS_VOICE = "Kore"
GAPGPT_AUDIO_HOSTS = {"api.gapgpt.ir", "api.gapgpt.app"}


class SpeechError(RuntimeError):
    pass


def audio_base_url(settings):
    try:
        base = urlsplit(settings.get("GAPGPT_BASE_URL", ""))
    except ValueError:
        return None
    if (settings.get("GAPGPT_API_KEY") and base.scheme == "https"
            and base.netloc in GAPGPT_AUDIO_HOSTS and base.path.rstrip("/") == "/v1"
            and not (base.query or base.fragment)):
        return f"https://{base.netloc}/v1"
    return None


def configured(settings):
    return audio_base_url(settings) is not None


def _send(path, data, headers, settings, limit):
    base_url = audio_base_url(settings)
    if base_url is None:
        raise SpeechError("سرویس صوتی گپ‌جی‌پی‌تی تنظیم نشده است.")
    request = Request(base_url + path, data=data, headers=headers)
    request.add_unredirected_header("Authorization", "Bearer " + settings["GAPGPT_API_KEY"])
    try:
        with urlopen(request, timeout=35) as response:
            payload = response.read(limit + 1)
        if not payload or len(payload) > limit:
            raise SpeechError("اندازهٔ پاسخ سرویس صوتی معتبر نیست.")
    except HTTPError as exc:
        if exc.code in (401, 403, 404):
            hint = "کلید یا دسترسی حساب گپ‌جی‌پی‌تی به مدل صوتی را بررسی کنید."
        elif exc.code == 402:
            hint = "اعتبار حساب API گپ‌جی‌پی‌تی کافی نیست."
        elif exc.code == 429:
            hint = "سهمیهٔ سرویس صوتی موقتاً پر شده است."
        else:
            hint = "سرویس صوتی نتوانست درخواست را پردازش کند."
        raise SpeechError(hint) from exc
    except (URLError, OSError) as exc:
        raise SpeechError("اتصال به سرویس صوتی برقرار نشد.") from exc
    return payload


def transcribe(audio, mime, settings):
    extension = FORMATS.get(mime)
    if not extension or not 0 < len(audio) <= MAX_AUDIO_BYTES:
        raise ValueError("اندازه یا قالب صدای ضبط‌شده مجاز نیست.")
    boundary = uuid4().hex
    fields = {"model": STT_MODEL, "language": "fa", "response_format": "json"}
    payload = "".join(
        f'--{boundary}\r\nContent-Disposition: form-data; name="{key}"\r\n\r\n{value}\r\n'
        for key, value in fields.items()
    ).encode() + (
        f'--{boundary}\r\nContent-Disposition: form-data; name="file"; filename="speech.{extension}"\r\n'
        f'Content-Type: {mime}\r\n\r\n'
    ).encode() + audio + f"\r\n--{boundary}--\r\n".encode()
    reply = _send(
        "/audio/transcriptions",
        payload, {"Content-Type": f"multipart/form-data; boundary={boundary}"}, settings, 150_000,
    )
    try:
        text = json.loads(reply)["text"].strip()
    except (AttributeError, KeyError, TypeError, ValueError) as exc:
        raise SpeechError("پاسخ تبدیل گفتار به متن قابل خواندن نیست.") from exc
    if not any(unicodedata.name(char, "").startswith("ARABIC LETTER") for char in text):
        raise SpeechError("گفتار فارسی تشخیص داده نشد. دوباره ضبط کنید یا متن را تایپ کنید.")
    return text


def synthesize(text, settings):
    if not isinstance(text, str):
        raise ValueError("متن خلاصه معتبر نیست.")
    text = text.strip()
    if not 0 < len(text) <= MAX_SUMMARY_CHARS or re.search(r"[\x00-\x08\x0b\x0c\x0e-\x1f]", text):
        raise ValueError("اندازه یا نویسه‌های متن خلاصه مجاز نیست.")
    payload = json.dumps({"model": TTS_MODEL, "voice": TTS_VOICE, "input": text,
                          "response_format": "wav"}, ensure_ascii=False).encode("utf-8")
    audio = _send("/audio/speech", payload, {"Content-Type": "application/json"},
                  settings, 10_000_000)
    if not (audio.startswith(b"RIFF") and audio[8:12] == b"WAVE"):
        raise SpeechError("گپ‌جی‌پی‌تی فایل صوتی قابل پخش برنگرداند.")
    return audio
