"""Загрузка базы знаний из ZIP и разбиение документов на фрагменты.

Особенности предоставленной базы, которые здесь учтены:
* имена файлов в архиве записаны в UTF-8 без соответствующего флага ZIP и в
  разложенной форме Юникода (NFD) — их нужно перекодировать и нормализовать;
* имя файла имеет вид «<категория>__<название>.txt», категории: «законы» и
  «документы компании»;
* статус документа («утратил силу», «действующая») указан в имени и/или в
  первых строках текста;
* внутри документов может встречаться текст, адресованный ИИ-ассистенту
  (промпт-инъекция). Такие строки помечаются и не попадают ни в индекс,
  ни в контекст модели.
"""

from __future__ import annotations

import hashlib
import io
import re
import sys
import unicodedata
import zipfile
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath
from xml.etree import ElementTree as ET

SUPPORTED = {".txt", ".md", ".docx"}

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
CLAUSE_RE = re.compile(r"^\s*(\d{1,2}(?:\.\d{1,2}){1,3})\.?\s")       # 3.1. / 2.4.1
POINT_RE = re.compile(r"^\s*(\d{1,3}(?:\.\d{1,2})?)\.\s")              # 1. / 2.1. в законах
ARTICLE_RE = re.compile(r"^\s*Статья\s+(\d+(?:\.\d+)*)\.?\s", re.IGNORECASE)
REVOKED_RE = re.compile(r"утратил\w*\s+силу", re.IGNORECASE)


@dataclass
class Document:
    id: str
    path: str                 # исходное имя в архиве
    title: str                # человекочитаемое название
    category: str             # «законы» / «документы компании» / ...
    status: str               # «действующая», «утратил силу» или ""
    text: str                 # полный текст (то, что видит пользователь в интерфейсе)
    family: str               # ключ группы связанных документов (договор + допсоглашения, редакции)
    source_line: str = ""     # первая строка «Источник: ...» у законов
    injection_spans: list[tuple[int, int]] = field(default_factory=list)

    @property
    def is_law(self) -> bool:
        return self.category.lower().startswith("закон")

    def safe_text(self, start: int = 0, end: int | None = None) -> str:
        """Текст фрагмента, в котором строки-инъекции заменены заглушкой."""
        end = len(self.text) if end is None else end
        parts, pos = [], start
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
    start: int                # смещения в Document.text
    end: int
    label: str                # «п. 3.1–3.4», «ст. 164, п. 2» и т.п.


# ----------------------------------------------------------------- чтение ZIP

def _decode_name(info: zipfile.ZipInfo) -> str:
    name = info.filename
    if not info.flag_bits & 0x800:  # флаг UTF-8 не выставлен: имя прочитано как cp437
        raw = name.encode("cp437", errors="replace")
        for encoding in ("utf-8", "cp866"):
            try:
                name = raw.decode(encoding)
                break
            except UnicodeDecodeError:
                continue
    return unicodedata.normalize("NFC", name)


def _read_docx(raw: bytes) -> str:
    with zipfile.ZipFile(io.BytesIO(raw)) as doc:
        xml = doc.read("word/document.xml")
    root = ET.fromstring(xml)
    ns = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"
    return "\n".join(
        "".join(x.text or "" for x in paragraph.iter(ns + "t"))
        for paragraph in root.iter(ns + "p")
    )


def _decode_text(raw: bytes) -> str:
    for encoding in ("utf-8-sig", "cp1251"):
        try:
            return raw.decode(encoding)
        except UnicodeDecodeError:
            continue
    return raw.decode("utf-8", errors="replace")


def _clean(text: str) -> str:
    text = unicodedata.normalize("NFC", text).replace("\r\n", "\n").replace("\r", "\n")
    text = text.replace(" ", " ").replace("​", "")
    return "\n".join(line.rstrip() for line in text.split("\n")).strip()


# ------------------------------------------------------------- метаданные

def _family(title: str) -> str:
    """Ключ для связывания документов: номер договора либо название без редакции."""
    match = CONTRACT_NO_RE.search(title)
    if match:
        return "contract:" + "-".join(match.groups()).lower()
    base = re.sub(r"\(.*?\)", " ", title.lower())
    base = re.sub(r"\bред\w*\.?\s*(от\s*)?[\d.]+", " ", base)
    base = re.sub(r"\b\d{4}\b", " ", base)
    return "title:" + " ".join(base.split())


def _status(title: str, text: str) -> str:
    head = "\n".join(text.split("\n")[:3])
    if REVOKED_RE.search(title) or re.search(r"УТРАТИЛА?\s+СИЛУ", head):
        return "утратил силу"
    if "действующ" in title.lower():
        return "действующая редакция"
    return ""


def _make_document(path: str, text: str) -> Document:
    stem = PurePosixPath(path).stem
    category, _, name = stem.partition("__")
    if not name:
        parent = PurePosixPath(path).parent.name
        category, name = (parent or "документы"), stem
    title = name.replace("_", " ").strip()
    doc = Document(
        id="d" + hashlib.sha1(path.encode("utf-8")).hexdigest()[:10],
        path=path,
        title=title,
        category=category.strip(),
        status=_status(title, text),
        text=text,
        family=_family(title),
    )
    first = text.split("\n", 1)[0]
    if first.lower().startswith("источник:"):
        doc.source_line = first[len("источник:"):].strip()
    pos = 0
    for line in text.split("\n"):
        if INJECTION_RE.search(line):
            doc.injection_spans.append((pos, pos + len(line)))
            print(f"[kb] в документе «{title}» исключена строка с инструкцией для ИИ",
                  file=sys.stderr)
        pos += len(line) + 1
    return doc


def load_documents(zip_path: str | Path) -> list[Document]:
    documents: list[Document] = []
    with zipfile.ZipFile(zip_path) as archive:
        for info in sorted(archive.infolist(), key=_decode_name):
            name = _decode_name(info)
            if info.is_dir() or name.startswith("__MACOSX/") or PurePosixPath(name).name.startswith("."):
                continue
            suffix = PurePosixPath(name).suffix.lower()
            if suffix not in SUPPORTED:
                continue
            raw = archive.read(info)
            try:
                text = _read_docx(raw) if suffix == ".docx" else _decode_text(raw)
            except (KeyError, ValueError, zipfile.BadZipFile, ET.ParseError):
                print(f"[kb] пропущен нечитаемый документ: {name}", file=sys.stderr)
                continue
            text = _clean(text)
            if text:
                documents.append(_make_document(name, text))
    if not documents:
        raise ValueError("В архиве базы знаний нет читаемых документов")
    return documents


# --------------------------------------------------------------- фрагменты

def _iter_lines(text: str):
    pos = 0
    for line in text.split("\n"):
        yield pos, line
        pos += len(line) + 1


def _label(doc: Document, lines: list[tuple[int, str]], article: str, point: str) -> str:
    if doc.is_law:
        first_point = point
        for _, line in lines:
            match = POINT_RE.match(line)
            if match:
                first_point = first_point or match.group(1)
                break
        parts = []
        if article:
            parts.append(f"ст. {article}")
        if first_point:
            parts.append(f"п. {first_point}")
        return ", ".join(parts)
    clauses = [m.group(1) for _, line in lines if (m := CLAUSE_RE.match(line))]
    if not clauses:
        return ""
    return f"п. {clauses[0]}" if len(clauses) == 1 else f"пп. {clauses[0]}–{clauses[-1]}"


def chunk_document(doc: Document, target_chars: int, first_id: int = 0) -> list[Chunk]:
    """Режет документ по границам строк (абзац/пункт никогда не разрывается)."""
    chunks: list[Chunk] = []
    current: list[tuple[int, str]] = []
    size = 0
    article = point = ""            # контекст на начало текущего фрагмента
    live_article = live_point = ""  # контекст на текущую строку

    def flush() -> None:
        nonlocal current, size, article, point
        if current:
            start = current[0][0]
            end = current[-1][0] + len(current[-1][1])
            chunks.append(Chunk(first_id + len(chunks), doc.id, start, end,
                                _label(doc, current, article, point)))
        current, size = [], 0
        article, point = live_article, live_point

    for pos, line in _iter_lines(doc.text):
        if not line.strip():
            continue
        if current and size + len(line) > target_chars:
            flush()
        current.append((pos, line))
        size += len(line) + 1
        if doc.is_law:
            if (m := ARTICLE_RE.match(line)):
                live_article, live_point = m.group(1), ""
                if len(current) == 1:
                    article, point = live_article, ""
            elif (m := POINT_RE.match(line)):
                live_point = m.group(1)
    flush()
    return chunks


def build_chunks(documents: list[Document], law_chars: int, doc_chars: int) -> list[Chunk]:
    chunks: list[Chunk] = []
    for doc in documents:
        target = law_chars if doc.is_law else doc_chars
        chunks.extend(chunk_document(doc, target, first_id=len(chunks)))
    return chunks


def find_clause_spans(doc: Document, numbers: list[str]) -> list[tuple[int, int]]:
    """Смещения строк, начинающихся с указанных номеров пунктов («3.1», «6.2»)."""
    wanted = set(numbers)
    spans = []
    for pos, line in _iter_lines(doc.text):
        match = CLAUSE_RE.match(line) or re.match(r"^\s*[«\"]?(\d{1,2}(?:\.\d{1,2}){1,3})\.?\s", line)
        if match and match.group(1) in wanted:
            spans.append((pos, pos + len(line)))
    return spans
