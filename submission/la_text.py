import re
import unicodedata

TOKEN_RE = re.compile(r"[a-zа-я0-9]+")

STOPWORDS = frozenset("""
и в во не что он на я с со как а то все она так его но да ты к у же вы за бы по
ее мне было вот от меня о из ему теперь когда уже вам ни быть был до вас
нибудь опять уж ли если или ни них тут где есть для мы тебя их чем была сам
чтоб без будто чего раз тоже себя под будет ж тогда кто этот того потому этого
какой ним этом почти мой тем чтобы нее были куда зачем всех можно при об
это эти эта эту этой также либо нам наш наша наши нашему нашем нас
пользователь ассистент
""".split())

ENDINGS = sorted({
    "иями", "ями", "ами", "ого", "его", "ому", "ему", "ыми", "ими", "ыми",
    "ется", "ются", "ится", "ятся", "ешь", "ишь", "ете", "ите",
    "ах", "ях", "ов", "ев", "ей", "ой", "ый", "ий", "ая", "яя", "ое", "ее",
    "ые", "ие", "ом", "ем", "ам", "ям", "ую", "юю", "ым", "им", "ых", "их",
    "ет", "ют", "ит", "ят", "ут", "ат", "ть", "ся",
    "а", "я", "ы", "и", "у", "ю", "е", "о", "ь",
}, key=len, reverse=True)

# В вопросах пишут сокращения, а в текстах законов они раскрыты (и наоборот)
ABBREVIATIONS = {
    "ндс": "налог на добавленную стоимость",
    "ндфл": "налог на доходы физических лиц",
    "мрот": "минимальный размер оплаты труда",
    "тк": "трудовой кодекс",
    "нк": "налоговый кодекс",
    "коап": "кодекс об административных правонарушениях",
    "пдн": "персональные данные",
    "сэд": "система электронного документооборота",
    "ип": "индивидуальный предприниматель",
}

MIN_STEM = 4
MAX_STEM = 6


def normalize(text: str) -> str:
    # NFC нужен из-за имен файлов в архиве: там "й" записана двумя символами
    return unicodedata.normalize("NFC", text).lower().replace("ё", "е")


def expand_abbreviations(text: str) -> str:
    extra = [full for short, full in ABBREVIATIONS.items() if short in TOKEN_RE.findall(normalize(text))]
    return f"{text} {' '.join(extra)}" if extra else text


def stem(token: str) -> str:
    """Грубый стеммер: срезаем окончание и оставляем первые 6 букв."""
    if token.isdigit() or len(token) <= MIN_STEM:
        return token
    for ending in ENDINGS:
        if token.endswith(ending) and len(token) - len(ending) >= MIN_STEM:
            token = token[:-len(ending)]
            break
    return token[:MAX_STEM]


def tokenize(text: str) -> list[str]:
    tokens = []
    for token in TOKEN_RE.findall(normalize(text)):
        if token in STOPWORDS:
            continue
        if len(token) < 2 and not token.isdigit():
            continue
        tokens.append(stem(token))
    return tokens
