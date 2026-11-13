"""Сверка ответа с контекстом без LLM: числа, даты, номера пунктов и договоров.

Все, что модель назвала цифрами, должно встречаться во фрагментах или в самом диалоге.
Короткие числа (1-2 цифры) не проверяем: слишком много ложных срабатываний.
"""

import re

from la_kb import CONTRACT_NO_RE

NUMBER_RE = re.compile(r"\d+(?:\.\d+)*")
SCALED_RE = re.compile(r"(\d+(?:\.\d+)?)\s*(тыс|млн|млрд)")
TEXT_DATE_RE = re.compile(r"(\d{1,2})\s+([а-я]+)\s+(\d{4})")
UNITS = {"тыс": 10 ** 3, "млн": 10 ** 6, "млрд": 10 ** 9}
MONTHS = ["январ", "феврал", "март", "апрел", "ма", "июн",
          "июл", "август", "сентябр", "октябр", "ноябр", "декабр"]


def normalize(text: str) -> str:
    text = text.replace("\xa0", " ").lower()
    # "450 000" -> "450000", но "ст. 9 152-ФЗ" не склеиваем
    text = re.sub(r"(?<=\d) (?=\d{3}(?![\d-]))", "", text)
    return re.sub(r"(?<=\d),(?=\d)", ".", text)


def scaled(value: str, unit: str) -> str:
    return str(round(float(value) * UNITS[unit]))


def month_number(word: str):
    for number, prefix in enumerate(MONTHS, 1):
        if word.startswith(prefix) and len(word) <= len(prefix) + 2:
            return number
    return None


def other_spellings(text: str) -> str:
    """Те же значения в другой записи: "2 млн" и 2000000, "12 февраля 2024" и 12.02.2024."""
    extra = [scaled(value, unit) for value, unit in SCALED_RE.findall(text)]
    for day, word, year in TEXT_DATE_RE.findall(text):
        month = month_number(word)
        if month:
            extra.append(f"{int(day):02d}.{month:02d}.{year}")
    return " ".join(extra)


def unsupported_values(answer: str, reference: str) -> list[str]:
    """Значения из ответа, которых нет в reference (контекст плюс диалог)."""
    answer = normalize(answer)
    reference = normalize(reference)
    reference += " " + other_spellings(reference)
    missing = []

    for match in NUMBER_RE.finditer(answer):
        value = match.group(0)
        if len(value) < 3 or value in reference:
            continue
        unit = SCALED_RE.match(answer, match.start())
        if unit and scaled(*unit.groups()) in reference:
            continue
        if value not in missing:
            missing.append(value)

    known = {m.groups() for m in CONTRACT_NO_RE.finditer(reference.upper())}
    for match in CONTRACT_NO_RE.finditer(answer.upper()):
        if match.groups() not in known and match.group(0) not in missing:
            missing.append(match.group(0))
    return missing
