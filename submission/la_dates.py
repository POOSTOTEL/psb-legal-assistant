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
QUARTERS = {"1": 1, "2": 2, "3": 3, "4": 4, "i": 1, "ii": 2, "iii": 3, "iv": 4,
            "перв": 1, "втор": 2, "трет": 3, "четв": 4}
NUMERIC = r"(?<![\d.])(\d{1,2})\.(\d{2})\.(\d{4})"
WORDY = r"(?<!\d)(\d{1,2})\s+([а-яё]+)\s+(\d{4})"
DAY = NUMERIC + "|" + WORDY
# то же, но число дня любое: так находятся "122 ноября 2024" и "31.02.2025"
ANY_DAY_RE = re.compile(r"(?<![\d.])(\d{1,3})\.(\d{1,2})\.(\d{4})(?!\d)|"
                        r"(?<!\d)(\d{1,3})\s+([а-яё]+)\s+(\d{4})", re.IGNORECASE)
# шапка договора: "г. Москва - 12 февраля 2024 г."
SIGNED_RE = re.compile(r"^г\.\s*\S+\s+\S\s+(?:" + DAY + ")", re.IGNORECASE)

# слова, после которых в документе стоит дата начала или прекращения действия
BOUNDARY_RE = re.compile(
    r"(утратил\w*\s+силу\s+с|действу\w+\s+с|вступа\w+\s+в\s+силу\s+с|применя\w+\s+с|"
    r"начиная\s+с|после|^с)\s+(?:" + DAY + ")",
    re.IGNORECASE,
)
CONTRACT_NO_RE = re.compile(r"\b[А-ЯA-Zа-яa-z]{1,3}-\d{1,4}[-/]\d{2,4}\b")
# "письмо от 15.04.2025", "ред. от 01.03.2025" - это дата документа, а не события
DOCUMENT_DATE_RE = re.compile(
    r"(?:письм\w*|приказ\w*|записк\w*|ред\w*\.?|соглашени\w*|регламент\w*|№\s*\S+|[А-ЯA-Z]{1,3}-\d+)"
    r"[^.?!\n]{0,30}?\bот\s+(?:" + DAY + ")",
    re.IGNORECASE,
)
# срок действия ("действует до 31 декабря 2026 г.") тоже не дата события
LIMIT_DATE_RE = re.compile(r"\b(?:до|действу\w+\s+с)\s+(?:" + DAY + ")", re.IGNORECASE)
DAY_RANGE_RE = re.compile(r"\bс\s+(?:" + DAY + r")\s+по\s+(?:" + DAY + ")", re.IGNORECASE)
MONTH_RANGE_RE = re.compile(r"\bс\s+([а-яё]+)\s+по\s+([а-яё]+)\s+(20\d{2})", re.IGNORECASE)
QUARTER_RE = re.compile(r"\b(\d|[ivx]{1,3}|[а-яё]+)\s*(?:-?(?:м|й|го|ом)\s+)?квартал\w*\s+(20\d{2})",
                        re.IGNORECASE)
DAY_RE = re.compile(DAY, re.IGNORECASE)
MONTH_RE = re.compile(r"\b([а-яё]+)\s+(20\d{2})\b", re.IGNORECASE)
YEAR_RE = re.compile(r"(?<![\d./-])(20\d{2})(?![\d./]|\s*-\s*\d)", re.IGNORECASE)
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
    except (ValueError, TypeError):
        return None


def month_span(year: int, first: int, last: int) -> tuple[date, date]:
    return date(year, first, 1), date(year, last, calendar.monthrange(year, last)[1])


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


def impossible_dates(text: str) -> list[str]:
    """Даты, которых нет в календаре: "122 ноября 2024 года", "29 февраля 2025"."""
    found = []
    for match in ANY_DAY_RE.finditer(text):
        day, month, year, wordy_day, word, wordy_year = match.groups()
        if word:
            day, month, year = wordy_day, month_number(word), wordy_year
            if month is None:
                continue   # "100 рублей 2024" - не дата
        day, month, year = int(day), int(month), int(year)
        if not 1 <= month <= 12 or not 1 <= day <= calendar.monthrange(year, month)[1]:
            found.append(match.group(0))
    return found


def signed_date(text: str):
    """Дата заключения договора из его шапки."""
    for line in text.split("\n")[:5]:
        match = SIGNED_RE.match(line.strip())
        if match:
            return make_day(match.groups())
    return None


def question_periods(text: str) -> list[tuple[str, date, date]]:
    """Даты события из вопроса: день, месяц, квартал или год, каждый как отрезок времени."""
    text = CONTRACT_NO_RE.sub(" ", text)      # год в номере договора не дата события
    for wrong in impossible_dates(text):
        text = text.replace(wrong, " ")       # из "29 февраля 2025" нельзя брать "февраль 2025"
    periods = []

    def cut(match):
        nonlocal text
        text = text[:match.start()] + " " * (match.end() - match.start()) + text[match.end():]

    for pattern in (DOCUMENT_DATE_RE, LIMIT_DATE_RE):
        for match in list(pattern.finditer(text)):
            cut(match)

    for match in list(DAY_RANGE_RE.finditer(text)):
        groups = match.groups()
        first, last = make_day(groups[:6]), make_day(groups[6:])
        if first and last and first <= last:
            periods.append((match.group(0), first, last))
            cut(match)
    for match in list(MONTH_RANGE_RE.finditer(text)):
        first, last = month_number(match.group(1)), month_number(match.group(2))
        if first and last and first <= last:
            periods.append((match.group(0), *month_span(int(match.group(3)), first, last)))
            cut(match)
    for match in list(QUARTER_RE.finditer(text)):
        quarter = QUARTERS.get(match.group(1).lower()[:4]) or QUARTERS.get(match.group(1).lower())
        if quarter:
            periods.append((match.group(0), *month_span(int(match.group(2)), quarter * 3 - 2, quarter * 3)))
            cut(match)
    for match in list(DAY_RE.finditer(text)):
        day = make_day(match.groups())
        if day:
            periods.append((match.group(0), day, day))
            cut(match)
    for match in list(MONTH_RE.finditer(text)):
        month = month_number(match.group(1))
        if month:
            periods.append((match.group(0), *month_span(int(match.group(2)), month, month)))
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
    if start == boundary:
        return f"период начинается {stamp}, раньше этой даты его части нет"
    return f"период включает {stamp}: часть его раньше этой даты, часть позже"


def date_hints(question: str, documents, found=()) -> str:
    """Справка для модели или пустая строка, если в вопросе нет даты события."""
    periods = question_periods(question)
    lines = [f'- в вопросе названа дата "{wrong}", которой нет в календаре'
             for wrong in impossible_dates(CONTRACT_NO_RE.sub(" ", question))]
    for label, start, end in periods:
        for doc in documents:
            if doc.is_law:
                continue   # законы даны в одной редакции, выбирать не из чего
            signed = signed_date(doc.text) if doc.title.lower().startswith("договор") else None
            if signed and end < signed and doc in found:
                lines.append(f'- дата "{label}" раньше даты заключения документа "{doc.title}" '
                             f'({signed.strftime("%d.%m.%Y")}): в это время его еще не было')
            for boundary, line in document_boundaries(doc.safe_text()):
                lines.append(f'- дата "{label}" {relation(start, end, boundary)}; '
                             f'документ "{doc.title}": "{line}"')
    return "\n".join(lines)
