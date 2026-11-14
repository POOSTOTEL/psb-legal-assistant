"""Сверка ссылок в ответе с контекстом без LLM.

Проверяются только ссылки: номера пунктов, статей, договоров и даты. Суммы и сроки
не проверяются: в законах они часто записаны словами ("от трехсот тысяч рублей"),
а на вопрос "сколько это в рублях" модель обязана посчитать число, которого нет в тексте.
"""

import re

from la_kb import CONTRACT_NO_RE

NUMBER = r"\d+(?:\.\d+)?"
CLAUSE_NO = r"\d{1,2}(?:\.\d{1,2}){1,3}"
# "п. 3.1", "пп. 3.1, 3.2 и 3.4", "пунктом 6.2"
CLAUSE_REF_RE = re.compile(
    r"(?:п\.|пп\.|пункт\w*|подпункт\w*)\s*((?:" + CLAUSE_NO + r"(?:\s*(?:,|и|\u2013|-)\s*)?)+)",
    re.IGNORECASE,
)
# "ст. 164", "статьям 164, 224 и 284"
ARTICLE_REF_RE = re.compile(
    r"(?:ст\.|стать\w*)\s*((?:" + NUMBER + r"(?:\s*(?:,|и)\s*)?)+)", re.IGNORECASE)
DATE_RE = re.compile(r"\b\d{2}\.\d{2}\.\d{4}\b")
TEXT_DATE_RE = re.compile(r"(\d{1,2})\s+([а-я]+)\s+(\d{4})")
MONTHS = ["январ", "феврал", "март", "апрел", "ма", "июн",
          "июл", "август", "сентябр", "октябр", "ноябр", "декабр"]


def month_number(word: str):
    for number, prefix in enumerate(MONTHS, 1):
        if word.startswith(prefix) and len(word) <= len(prefix) + 2:
            return number
    return None


def numeric_dates(text: str) -> set[str]:
    """Даты из текста в виде 12.02.2024, в том числе записанные как "12 февраля 2024"."""
    dates = set(DATE_RE.findall(text))
    for day, word, year in TEXT_DATE_RE.findall(text):
        month = month_number(word)
        if month:
            dates.add(f"{int(day):02d}.{month:02d}.{year}")
    return dates


def unsupported_refs(answer: str, reference: str) -> list[str]:
    """Ссылки из ответа, которых нет в reference (контекст плюс диалог)."""
    reference = reference.replace("\xa0", " ").lower()
    missing = []

    for match in CLAUSE_REF_RE.finditer(answer):
        for found in re.finditer(CLAUSE_NO, match.group(1)):
            number = found.group(0)
            # "по п. 6.2 - 0.1% за день": второе число не пункт, а ставка
            tail = answer[match.start(1) + found.end():][:12].lstrip()
            if tail.startswith(("%", "процент")):
                continue
            # 3.1 не должен находиться внутри 13.11 или 3.15
            if not re.search(r"(?<![\d.])" + re.escape(number) + r"(?!\.?\d)", reference):
                missing.append(f"п. {number}")

    for group in ARTICLE_REF_RE.findall(answer):
        for number in re.findall(NUMBER, group):
            # в контексте статья встречается как "Статья 164", "ст. 164" или "ст164" в названии файла
            if not re.search(r"ст\w*\.?\s*" + re.escape(number) + r"(?!\d)", reference):
                missing.append(f"ст. {number}")

    known = {m.groups() for m in CONTRACT_NO_RE.finditer(reference.upper())}
    for match in CONTRACT_NO_RE.finditer(answer.upper()):
        if match.groups() not in known:
            missing.append(match.group(0))

    known_dates = numeric_dates(reference)
    for date in DATE_RE.findall(answer):
        if date not in known_dates:
            missing.append(date)

    return list(dict.fromkeys(missing))
