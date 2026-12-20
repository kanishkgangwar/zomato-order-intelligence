import re
from urllib.parse import urlsplit

ALLOWED = {"help.example.org"}


def clean_output(text):
    def filter_link(match):
        url = match.group(0)
        try:
            parts = urlsplit(url if "://" in url else "https://" + url)
            if (parts.scheme == "https" and parts.hostname in ALLOWED
                    and not parts.username and parts.port in (None, 443)):
                return url
        except ValueError:
            pass
        return "[link removed]"

    text = re.sub(r"[\w.+-]+@[\w.-]+\.[a-zA-Z]{2,}", "[email]", text)
    text = re.sub(r"(?i)\b(?:[a-z][\w+.-]*://|www\.)[^\s<>]+|"
                  r"\b(?:[a-z0-9-]+\.)+[a-z]{2,}(?:/[^\s<>]*)?", filter_link, text)
    text = re.sub(r"(?<!\d)(?:\d[ -]?){15}\d(?!\d)", "[card]", text)
    return re.sub(r"(?<!\d)(?:\+?91[ -]?)?(?:\d[ -]?){9}\d(?!\d)", "[phone]", text)
