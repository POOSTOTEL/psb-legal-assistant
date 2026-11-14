"""Сопоставление даты из вопроса с датами, от которых зависит действие документов.

Модель уверенно читает норму, но ошибается в сравнении дат: берет дату подписания
допсоглашения вместо даты, с которой оно применяется, или действующую редакцию для
события прошлого года. Поэтому даты сравнивает код, а модель получает готовую справку.
"""

from __future__ import annotations

import calendar
import re
from datetime import date

MONTHS = ["январ", "феврал", "март", "апрел", "ма", "июн",
          "июл", "август", "сентябр", "октябр", "ноябр", "декабр"]
NUMERIC = r"(\d{2})\.(\d{2})\.(\d{4})"
WORDY = r"(\d{1,2})\s+([а-яё]+)\s+(\d{4})"
DAY = NUMERIC + "|" + WORDY

# слова, после которых в документе стоит дата начала или прекращения действия
BOUNDARY_RE = re.compile(
    r"(утратил\w*\s+силу\s+с|действу\w+\s+с|вступа\w+\s+в\s+силу\s+с|применя\w+\s+с|"
    r"начиная\s+с|после|^с)\s+(?:" + DAY + ")",
    re.IGNORECASE,
)
CONTRACT_TAIL_RE = re.compile(r"[-/]\d{4}\b")
DOCUMENT_DATE_RE = re.compile(r"\bот\s+(?:" + DAY + ")", re.IGNORECASE)
DAY_RE = re.compile(DAY, re.IGNORECASE)
MONTH_RE = re.compile(r"\b([а-яё]+)\s+(20\d{2})\b", re.IGNORECASE)
YEAR_RE = re.compile(r"(?<![\d.])(20\d{2})\s*(?:г\b|год)", re.IGNORECASE)
MAX_PERIODS = 2
MAX_LINE = 220


def month_number(word: str):
    word = word.lower()
    for number, prefix in enumerate(MONTHS, 1):
        if word.startswith(prefix) and len(word) <= len(prefix) + 2:
            return number
    return None


def make_day(groups):
    """Дата из групп DAY: либо 01.03.2025, либо "1 марта 2025"."""
    try:
        if groups[0]:
            return date(int(groups[2]), int(groups[1]), int(groups[0]))
        month = month_number(groups[4])
        return date(int(groups[5]), month, int(groups[3])) if month else None
    except ValueError:
        return None


def document_boundaries(text: str) -> list[tuple[date, str]]:
    """Даты из строк вида "Действует с 01.03.2025" вместе с самой строкой."""
    found = []
    for line in text.split("\n"):
        for sentence in re.split(r"(?<=[.!?])\s+", line):
            match = BOUNDARY_RE.search(sentence)
            day = make_day(match.groups()[1:]) if match else None
            if day and all(day != other for other, _ in found):
                found.append((day, line.strip()[:MAX_LINE]))
    return found


def question_periods(text: str) -> list[tuple[str, date, date]]:
    """Даты события из вопроса: день, месяц или год, каждый как отрезок времени."""
    text = CONTRACT_TAIL_RE.sub(" ", text)      # год в номере договора не дата события
    text = DOCUMENT_DATE_RE.sub(" ", text)      # "письмо от 15.04.2025" тоже
    periods = []

    def cut(match):
        nonlocal text
        text = text[:match.start()] + " " * (match.end() - match.start()) + text[match.end():]

    for match in list(DAY_RE.finditer(text)):
        day = make_day(match.groups())
        if day:
            periods.append((match.group(0), day, day))
            cut(match)
    for match in list(MONTH_RE.finditer(text)):
        month = month_number(match.group(1))
        if month:
            year = int(match.group(2))
            last = calendar.monthrange(year, month)[1]
            periods.append((match.group(0), date(year, month, 1), date(year, month, last)))
            cut(match)
    for match in YEAR_RE.finditer(text):
        year = int(match.group(1))
        periods.append((match.group(1) + " год", date(year, 1, 1), date(year, 12, 31)))
    return periods[:MAX_PERIODS]


def relation(start: date, end: date, boundary: date) -> str:
    stamp = boundary.strftime("%d.%m.%Y")
    if end < boundary:
        return f"раньше {stamp}"
    if start > boundary:
        return f"позже {stamp}"
    if start == end:
        return f"совпадает с {stamp}"
    return f"период включает {stamp}: часть его раньше этой даты, часть позже"


def date_hints(question: str, documents) -> str:
    """Справка для модели или пустая строка, если в вопросе нет даты события."""
    periods = question_periods(question)
    if not periods:
        return ""
    lines = []
    for label, start, end in periods:
        for doc in documents:
            if doc.is_law:
                continue   # законы даны в одной редакции, выбирать не из чего
            for boundary, line in document_boundaries(doc.safe_text()):
                lines.append(f'- дата "{label}" {relation(start, end, boundary)}; '
                             f'документ "{doc.title}": "{line}"')
    return "\n".join(lines)
