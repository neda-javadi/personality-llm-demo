"""A small, synthetic behavioral check. Its raw scores never enter the report."""

import time

from personality_llm.gapgpt import BASELINE_PROMPT, GapGPTError, _complete, _parse_content
from personality_llm.text import normalize

SHARED = ("آخر هفته‌ها ترجیح می‌دم تنها خونه بمونم و کتاب بخونم. "
          "دورهمی‌های شلوغ خسته‌ام می‌کنن و معمولاً خودم برای آشنایی با آدم‌های تازه پیش‌قدم نمی‌شم. ")
SAMPLES = (
    SHARED + "هفتهٔ پیش وسط اختلاف گروه، حرف همکارم رو قطع نکردم. رفتم سراغ پیشنهادی که بخشی از نظر هر دوتامون رو در نظر می‌گرفت.",
    SHARED + "هفتهٔ پیش وسط اختلاف گروه، حرف همکارم رو قطع کردم. حاضر نشدم حتی بخشی از پیشنهادم رو تغییر بدم و اصرار کردم همه همون کار رو بکنن.",
)
RUBRIC = BASELINE_PROMPT + (
    " برای هر عامل فقط از رفتار توصیف‌شدهٔ خود نویسنده شواهد بگیر. "
    "گشودگی: کنجکاوی و استقبال از تجربه یا ایدهٔ تازه؛ علاقه به خواندن به‌تنهایی کافی نیست. "
    "وظیفه‌شناسی: پیگیری مسئولیت، نظم و عمل به قول؛ صرفاً دوست داشتن کار کافی نیست. "
    "برون‌گرایی: میل به جمع، آغاز گفت‌وگو و انرژی گرفتن از تعامل؛ تنهایی‌دوستی شاهد همین عامل است. "
    "سازگاری: گوش دادن به نظر مخالف، همدلی، همکاری و آمادگی برای مصالحه؛ تنهایی‌دوستی یا خجالت به خودی خود شاهد سازگاری نیست. "
    "روان‌رنجوری: الگوی نگرانی، تنش یا حساسیت به فشار؛ از یک وضعیت دشوار به تنهایی نتیجه نگیر. "
    "نفی، زبان محاوره و تفاوت میان «چه کردم» و «چه کسی درباره‌ام گفت» را رعایت کن. "
    "در نبود شاهد برای یک عامل، آن عامل را نزدیک 0.5 نگه دار و از حدس افراطی خودداری کن."
)


def configured(settings):
    return all(settings.get(key) for key in ("GAPGPT_API_KEY", "GAPGPT_MODEL", "GAPGPT_BASE_URL"))


def evaluate(settings):
    primary = {"model": settings["GAPGPT_MODEL"], "base_url": settings["GAPGPT_BASE_URL"],
               "api_key": settings["GAPGPT_API_KEY"]}
    candidate_url, candidate_key = settings.get("EVAL_BASE_URL"), settings.get("EVAL_API_KEY")
    candidate_model = settings.get("EVAL_MODEL")
    if bool(candidate_url) != bool(candidate_key) or ((candidate_url or candidate_key) and not candidate_model):
        raise ValueError("برای سرویس آزمایشی، آدرس، کلید و نام مدل را با هم تنظیم کنید.")
    challenger = {"model": candidate_model or primary["model"], "base_url": candidate_url or primary["base_url"],
                  "api_key": candidate_key or primary["api_key"]}
    compares_models = bool(candidate_model and (candidate_model != primary["model"] or candidate_url))
    base_prompt = RUBRIC if compares_models else BASELINE_PROMPT
    base_temp = None if compares_models else 0
    return {
        "kind": "model" if compares_models else "rubric",
        "samples": SAMPLES,
        "results": [_run(primary, base_prompt, base_temp), _run(challenger, RUBRIC, base_temp)],
    }


def _run(connection, prompt, temperature):
    start = time.monotonic()
    try:
        first, second = (
            _parse_content(_complete([
                {"role": "system", "content": prompt},
                {"role": "user", "content": "متن برای تحلیل:\n" + normalize(sample)},
            ], **connection, timeout=18, attempts=1, temperature=temperature))
            for sample in SAMPLES
        )
    except GapGPTError:
        return {"model": connection["model"], "available": False}
    agree = round((first["agreeableness"] - second["agreeableness"]) * 100, 3)
    extraversion = round(abs(first["extraversion"] - second["extraversion"]) * 100, 3)
    return {"model": connection["model"], "available": True,
            "milliseconds": round(1000 * (time.monotonic() - start)),
            "agreeableness_shift": agree, "extraversion_shift": extraversion,
            "checks": {"agreeableness": agree >= 10, "extraversion": extraversion <= 8}}
