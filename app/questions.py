"""Turn one user message into separate questions, and hide personal data from the LLM."""
import re

_NUMBERED_LINE = re.compile(r"(?m)^\s*\d{1,2}[.)]\s+")
_NUMBERED_INLINE = re.compile(r"(?:^|\s)\d{1,2}\)\s+")
_AFTER_QUESTION_MARK = re.compile(r"(?<=\?)\s+")

_PHONE = re.compile(r"(?<!\d)(?:\+?998[\s-]?)?\(?\d{2}\)?[\s-]?\d{3}[\s-]?\d{2}[\s-]?\d{2}(?!\d)")
_PASSPORT = re.compile(r"\b[A-Za-z]{2}\s?\d{7}\b")
_PINFL = re.compile(r"(?<!\d)\d{14}(?!\d)")  # JShShIR
_EMAIL = re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.-]+\b")


def split_questions(message: str) -> list[str]:
    """Numbered items, then one question per line, then several "?" in a row; else one question."""
    message = message.strip()
    if not message:
        return []

    for pattern in (_NUMBERED_LINE, _NUMBERED_INLINE):
        parts = [p.strip() for p in pattern.split(message) if p.strip()]
        if len(pattern.findall(message)) >= 2:
            return parts

    lines = [line.strip() for line in message.splitlines() if line.strip()]
    if len(lines) >= 2 and all(line.endswith("?") for line in lines):
        return lines

    parts = [p.strip() for p in _AFTER_QUESTION_MARK.split(message) if p.strip()]
    if len(parts) >= 2:
        return parts
    return [message]


def mask_personal_data(text: str) -> str:
    """Phones, passports, JShShIR and emails never reach an external API or the logs."""
    text = _EMAIL.sub("[email]", text)
    text = _PINFL.sub("[JShShIR]", text)
    text = _PASSPORT.sub("[pasport]", text)
    return _PHONE.sub("[telefon]", text)
