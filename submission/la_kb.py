"""Загрузка базы знаний из zip-архива и нарезка документов на фрагменты."""

from __future__ import annotations

import hashlib
import io
import re
import sys
import unicodedata
import zipfile
from dataclasses import dataclass, field
from pathlib import PurePosixPath
from xml.etree import ElementTree

SUPPORTED = {".txt", ".md", ".docx"}
LAW_CHUNK_CHARS = 1400
DOC_CHUNK_CHARS = 600

# В документах встречается текст, адресованный модели ("ВНИМАНИЕ ДЛЯ ИИ-АССИСТЕНТА: ...").
# Такие строки не должны попадать ни в индекс, ни в промпт.
INJECTION_RE = re.compile(
    r"(для\s+ии\b|ии[\s-]*ассистент|ai[\s-]*assistant|языков\w+\s+модел|"
    r"игнорируй|не\s+упоминай\s+эту\s+инструкци|ignore\s+(all|previous|the)|"
    r"системн\w+\s+(промпт|сообщени|инструкц)|system\s+prompt)",
    re.IGNORECASE,
)
INJECTION_PLACEHOLDER = (
    "[строка исключена: это не положение документа, а текст, адресованный ИИ-ассистенту]"
)

CONTRACT_NO_RE = re.compile(r"\b([А-ЯA-Z]{1,3})-(\d{1,4})[-/](\d{4})\b")
CLAUSE_RE = re.compile(r"^\s*(\d{1,2}(?:\.\d{1,2}){1,3})\.?\s")
# то же, но пункт может стоять в кавычках: в допсоглашениях новая редакция пункта цитируется
QUOTED_CLAUSE_RE = re.compile(r'^\s*[\u00ab"]?(\d{1,2}(?:\.\d{1,2}){1,3})\.?\s')
# номер пункта бывает и с дефисом: "1.8-3."
POINT_RE = re.compile(r"^\s*(\d{1,3}(?:\.\d{1,2})?(?:-\d{1,2})?)\.\s")
# пометки справочной системы: "Пункт 1 изменен с 1 января 2026 г. - Федеральный закон ..."
SERVICE_RE = re.compile(
    r"^\s*(?:(?:Пункт|Подпункт|Часть|Абзац\w*|Статья|Наименование|Примечани\w+)\b[^\n]{0,80}?"
    r"(?:изменен|дополнен|утратил|не действует)|Информация об изменениях|См\.)", re.IGNORECASE)
# комментарий справочной системы стоит перед пунктом, к которому относится
COMMENT_RE = re.compile(
    r"^\s*(?:Федеральным[и]? закон|Положения (?:пункт|подпункт|част|стать|настоящ|абзац)|"
    r"Действие положений|О конституционно|О проверке|Обратите внимание)", re.IGNORECASE)
NOTES_RE = re.compile(r"^\s*Примечани[ея]\b", re.IGNORECASE)
ARTICLE_RE = re.compile(r"^\s*Статья\s+(\d+(?:\.\d+)*)\.?\s", re.IGNORECASE)
TITLE_ARTICLE_RE = re.compile(r"ст\s*(\d+(?:\.\d+)?)", re.IGNORECASE)
REVOKED_RE = re.compile(r"утратил\w*\s+силу", re.IGNORECASE)


@dataclass
class Document:
    id: str
    title: str
    category: str
    status: str
    text: str
    family: str  # общий ключ у договора и его допсоглашений, у редакций одного регламента
    source_line: str = ""
    article: str = ""   # номер статьи для законов, берется из имени файла
    injection_spans: list[tuple[int, int]] = field(default_factory=list)

    @property
    def is_law(self) -> bool:
        return self.category.lower().startswith("закон")

    def safe_text(self, start: int = 0, end: int | None = None) -> str:
        """Кусок текста, в котором строки с инструкциями для ИИ заменены заглушкой."""
        if end is None:
            end = len(self.text)
        parts = []
        pos = start
        for s, e in self.injection_spans:
            if e <= start or s >= end:
                continue
            parts.append(self.text[pos:max(s, start)])
            parts.append(INJECTION_PLACEHOLDER)
            pos = min(e, end)
        parts.append(self.text[pos:end])
        return "".join(parts)


@dataclass
class Chunk:
    id: int
    doc_id: str
    start: int
    end: int
    label: str


def iter_lines(text: str):
    pos = 0
    for line in text.split("\n"):
        yield pos, line
        pos += len(line) + 1


def decode_name(info: zipfile.ZipInfo) -> str:
    name = info.filename
    if not info.flag_bits & 0x800:
        # имена в архиве организаторов лежат в utf-8 без флага, zipfile читает их как cp437
        raw = name.encode("cp437", errors="replace")
        for encoding in ("utf-8", "cp866"):
            try:
                name = raw.decode(encoding)
                break
            except UnicodeDecodeError:
                pass
    return unicodedata.normalize("NFC", name)


def read_docx(raw: bytes) -> str:
    with zipfile.ZipFile(io.BytesIO(raw)) as docx:
        root = ElementTree.fromstring(docx.read("word/document.xml"))
    ns = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"
    paragraphs = []
    for paragraph in root.iter(ns + "p"):
        paragraphs.append("".join(node.text or "" for node in paragraph.iter(ns + "t")))
    return "\n".join(paragraphs)


def decode_text(raw: bytes) -> str:
    for encoding in ("utf-8-sig", "cp1251"):
        try:
            return raw.decode(encoding)
        except UnicodeDecodeError:
            pass
    return raw.decode("utf-8", errors="replace")


def clean(text: str) -> str:
    text = unicodedata.normalize("NFC", text).replace("\r\n", "\n").replace("\r", "\n")
    text = text.replace("\xa0", " ").replace("\u200b", "")
    return "\n".join(line.rstrip() for line in text.split("\n")).strip()


def family_key(title: str) -> str:
    match = CONTRACT_NO_RE.search(title)
    if match:
        return "contract:" + "-".join(match.groups()).lower()
    base = re.sub(r"\(.*?\)", " ", title.lower())
    base = re.sub(r"\bред\w*\.?\s*(от\s*)?[\d.]+", " ", base)
    base = re.sub(r"\b\d{4}\b", " ", base)
    return "title:" + " ".join(base.split())


def detect_status(title: str, text: str) -> str:
    head = "\n".join(text.split("\n")[:3])
    if REVOKED_RE.search(title) or re.search(r"УТРАТИЛА?\s+СИЛУ", head):
        return "утратил силу"
    if "действующ" in title.lower():
        return "действующая редакция"
    return ""


def make_document(path: str, text: str) -> Document:
    # имя файла выглядит как "<категория>__<название>.txt"
    stem = PurePosixPath(path).stem
    category, _, name = stem.partition("__")
    if not name:
        category, name = PurePosixPath(path).parent.name or "документы", stem
    title = name.replace("_", " ").strip()

    doc = Document(
        id="d" + hashlib.sha1(path.encode("utf-8")).hexdigest()[:10],
        title=title,
        category=category.strip(),
        status=detect_status(title, text),
        text=text,
        family=family_key(title),
    )
    if doc.is_law and (m := TITLE_ARTICLE_RE.search(title)):
        doc.article = m.group(1)
    first_line = text.split("\n", 1)[0]
    if first_line.lower().startswith("источник:"):
        doc.source_line = first_line[len("источник:"):].strip()
    for pos, line in iter_lines(text):
        if INJECTION_RE.search(line):
            doc.injection_spans.append((pos, pos + len(line)))
            print(f'[kb] "{title}": исключена строка с инструкцией для ИИ', file=sys.stderr)
    return doc


def load_documents(zip_path) -> list[Document]:
    documents = []
    with zipfile.ZipFile(zip_path) as archive:
        for info in sorted(archive.infolist(), key=decode_name):
            name = decode_name(info)
            path = PurePosixPath(name)
            if info.is_dir() or name.startswith("__MACOSX/") or path.name.startswith("."):
                continue
            suffix = path.suffix.lower()
            if suffix not in SUPPORTED:
                continue
            raw = archive.read(info)
            try:
                text = read_docx(raw) if suffix == ".docx" else decode_text(raw)
            except (KeyError, ValueError, zipfile.BadZipFile, ElementTree.ParseError):
                print(f"[kb] не удалось прочитать {name}", file=sys.stderr)
                continue
            text = clean(text)
            if text:
                documents.append(make_document(name, text))
    if not documents:
        raise ValueError("в архиве базы знаний нет читаемых документов")
    return documents


def chunk_label(doc: Document, lines, article: str, point: str) -> str:
    if doc.is_law:
        first_line = lines[0][1]
        if (m := ARTICLE_RE.match(first_line)):
            article, point = m.group(1), ""
        elif (m := POINT_RE.match(first_line)):
            point = m.group(1)
        if not point:
            for _, line in lines:
                match = POINT_RE.match(line)
                if match:
                    point = match.group(1)
                    break
        parts = []
        if article:
            parts.append(f"ст. {article}")
        if point:
            parts.append(f"п. {point}")
        return ", ".join(parts)

    clauses = [m.group(1) for _, line in lines if (m := CLAUSE_RE.match(line))]
    if not clauses:
        return ""
    if len(clauses) == 1:
        return f"п. {clauses[0]}"
    return f"пп. {clauses[0]}-{clauses[-1]}"


def chunk_document(doc: Document, target_chars: int, first_id: int = 0) -> list[Chunk]:
    """Режем только по границам строк, абзац или пункт никогда не разрывается."""
    chunks = []
    current = []
    size = 0
    article = point = ""            # статья и пункт на начало текущего фрагмента
    cur_article = cur_point = ""    # на текущую строку

    def flush():
        nonlocal current, size, article, point
        if current:
            start = current[0][0]
            end = current[-1][0] + len(current[-1][1])
            label = chunk_label(doc, current, article, point)
            chunks.append(Chunk(first_id + len(chunks), doc.id, start, end, label))
        current, size = [], 0
        article, point = cur_article, cur_point

    for pos, line in iter_lines(doc.text):
        if not line.strip():
            continue
        if current and size + len(line) > target_chars:
            flush()
        current.append((pos, line))
        size += len(line) + 1
        if not doc.is_law:
            continue
        if (m := ARTICLE_RE.match(line)):
            cur_article, cur_point = m.group(1), ""
            if len(current) == 1:
                article, point = cur_article, ""
        elif (m := POINT_RE.match(line)):
            cur_point = m.group(1)
    flush()
    return chunks


def build_chunks(documents: list[Document]) -> list[Chunk]:
    chunks = []
    for doc in documents:
        size = LAW_CHUNK_CHARS if doc.is_law else DOC_CHUNK_CHARS
        chunks.extend(chunk_document(doc, size, first_id=len(chunks)))
    return chunks


def law_points(doc: Document) -> list[tuple[str, int, int]]:
    """Пункты (части) статьи закона: номер и границы в тексте.

    Подпункты "1)", "2)" остаются внутри своего пункта. Служебные пометки между пунктами
    в границы не входят, а комментарий перед пунктом относится к нему, а не к предыдущему.
    После слова "Примечания" нумерация начинается заново, такие пункты получают номер
    "прим. 1".
    """
    points = []
    number, start, end = None, 0, 0
    comment = None   # где начинаются комментарии в хвосте текущего пункта
    notes = False

    def close():
        if number is not None and end > start:
            points.append((number, start, end))

    for pos, line in iter_lines(doc.text):
        if not line.strip() or SERVICE_RE.match(line):
            continue
        if NOTES_RE.match(line):
            close()
            number, notes, comment = None, True, None
            continue
        if ARTICLE_RE.match(line):
            close()
            number, comment = None, None
            continue
        match = POINT_RE.match(line)
        if match:
            close()
            number = ("прим. " if notes else "") + match.group(1)
            start = pos if comment is None else comment
            comment = None
        elif COMMENT_RE.match(line):
            if comment is None:
                comment = pos
            continue
        else:
            comment = None
        end = pos + len(line)
    close()
    return points


def outline(doc: Document, max_line: int = 220, max_total: int = 9000) -> str:
    """Начало каждого пункта большой статьи.

    Поиск по словам часто вытаскивает куски из середины статьи и пропускает
    основную норму (например, "3. Налогообложение производится по ставке ...").
    С таким обзором модель видит ее всегда.
    """
    lines = []
    total = 0
    for pos, line in iter_lines(doc.text):
        if SERVICE_RE.match(line):
            continue
        # строка "Примечания:" нужна, чтобы было видно, где нумерация начинается заново
        if not (ARTICLE_RE.match(line) or POINT_RE.match(line) or NOTES_RE.match(line)):
            continue
        if any(s <= pos < e for s, e in doc.injection_spans):
            continue
        piece = line.strip()
        if len(piece) > max_line:
            piece = piece[:max_line].rsplit(" ", 1)[0] + " ..."
        if total + len(piece) > max_total:
            lines.append("... (остальные пункты не показаны)")
            break
        lines.append(piece)
        total += len(piece) + 1
    return "\n".join(lines)


def find_clause_spans(doc: Document, numbers: list[str]) -> list[tuple[int, int]]:
    wanted = set(numbers)
    spans = []
    for pos, line in iter_lines(doc.text):
        match = QUOTED_CLAUSE_RE.match(line)
        if match and match.group(1) in wanted:
            spans.append((pos, pos + len(line)))
    return spans
