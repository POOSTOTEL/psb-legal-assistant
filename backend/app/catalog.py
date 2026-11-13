"""Раскладка документов по группам для дерева в интерфейсе."""

import re

HEADING_RE = re.compile(r"^\s*Статья\s+\d+(?:\.\d+)*\.\s+(.+)")

LAW_CODES = {
    "нк": "Налоговый кодекс",
    "тк": "Трудовой кодекс",
    "гк": "Гражданский кодекс",
    "коап": "КоАП",
    "ук": "Уголовный кодекс",
    "апк": "Арбитражный процессуальный кодекс",
    "гпк": "Гражданский процессуальный кодекс",
    "жк": "Жилищный кодекс",
    "зк": "Земельный кодекс",
    "бк": "Бюджетный кодекс",
    "мрот": "Закон о МРОТ",
}

# порядок важен: "доп соглашение к договору" должно попасть в договоры раньше, чем сработает что-то еще
COMPANY_KINDS = [
    ("доп", "Договоры и допсоглашения"),
    ("договор", "Договоры и допсоглашения"),
    ("регламент", "Регламенты и положения"),
    ("положение", "Регламенты и положения"),
    ("политика", "Регламенты и положения"),
    ("приказ", "Приказы"),
    ("письмо", "Письма и записки"),
    ("служебная", "Письма и записки"),
    ("записка", "Письма и записки"),
]
OTHER = "Прочее"
SUBTITLE_CHARS = 70


def law_group(title: str) -> str:
    code = title.split()[0].lower() if title.split() else ""
    if code in LAW_CODES:
        return LAW_CODES[code]
    match = re.match(r"(\d+)-?фз", code)
    if match:
        return f"{match.group(1)}-ФЗ"
    return title.split()[0] if title.split() else OTHER


def company_group(title: str) -> str:
    lowered = title.lower()
    for prefix, group in COMPANY_KINDS:
        if lowered.startswith(prefix):
            return group
    return OTHER


def article_heading(doc) -> str:
    """Название статьи из текста закона: "Статья 164. Налоговые ставки" -> "Налоговые ставки"."""
    for line in doc.text.split("\n"):
        # строки вида "Статья 70 изменена с ..." - это пометки справочной системы, не заголовок
        match = HEADING_RE.match(line)
        if not match:
            continue
        heading = match.group(1).strip().rstrip(".")
        if len(heading) > SUBTITLE_CHARS:
            heading = heading[:SUBTITLE_CHARS].rsplit(" ", 1)[0] + "..."
        return heading
    return ""


def describe(doc) -> dict:
    """Поля документа для списка: группа, короткое имя и подпись."""
    if doc.is_law:
        name = f"ст. {doc.article}" if doc.article else doc.title
        return {"group": law_group(doc.title), "name": name, "subtitle": article_heading(doc)}
    return {"group": company_group(doc.title), "name": doc.title, "subtitle": ""}


def sort_key(doc):
    if doc.is_law and doc.article:
        return (0, [int(part) for part in doc.article.split(".")], doc.title)
    return (1, [], doc.title)
