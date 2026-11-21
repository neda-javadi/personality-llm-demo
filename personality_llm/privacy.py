"""Remove contact details from text before it leaves the machine."""

import re


def redact_contacts(text):
    text = re.sub(r"\b[\w.+-]+@[\w.-]+\.[A-Za-z]{2,}\b", "[ایمیل حذف شد]", text)
    text = re.sub(r"https?://\S+", "[نشانی حذف شد]", text)
    text = re.sub(r"(?<!\w)[+۰-۹٠-٩0-9][۰-۹٠-٩0-9\s()\-]{9,}[۰-۹٠-٩0-9](?!\w)",
                  "[شماره حذف شد]", text)
    return text
