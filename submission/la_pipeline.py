"""Ассистент: поиск по базе, сборка контекста, ответ модели и источники для интерфейса.

Используется и в solution.py, и в веб-сервисе.
"""

from __future__ import annotations

import re
import sys
import time
from dataclasses import dataclass, field

from la_config import Settings, load_settings
from la_check import unsupported_values
from la_kb import Document, build_chunks, find_clause_spans, iter_lines, load_documents, outline
from la_llm import ApiClient
from la_prompts import (CHECK_SYSTEM_PROMPT, CHECK_USER_TEMPLATE, DIALOG_TEMPLATE,
                        FALLBACK_ANSWER, FIX_TEMPLATE, NO_LLM_ANSWER, SYSTEM_PROMPT,
                        UNVERIFIED_ANSWER, USER_TEMPLATE)
from la_search import HybridIndex
from la_text import tokenize

MAX_ANSWER_CHARS = 10_000   # ограничение платформы
CANDIDATES = 24
RERANK_TOP = 10
FULL_DOC_CHARS = 7000       # документы короче отдаем модели целиком
MAX_OUTLINES = 3
SNIPPET_CHARS = 400

TURN_RE = re.compile(r"^\s*(Пользователь|Ассистент|User|Assistant)\s*:\s*",
                     re.IGNORECASE | re.MULTILINE)
FRAGMENTS_RE = re.compile(r"\**ФРАГМЕНТЫ\**\s*:", re.IGNORECASE)
REWRITE_RE = re.compile(r"\s*ВЕРДИКТ\s*:\s*ИСПРАВИТЬ\s*\n(.+)", re.IGNORECASE | re.DOTALL)
CLAUSE_NO = r"\d{1,2}(?:\.\d{1,2}){1,3}"
# "п. 3.1", "пп. 3.1, 3.2 и 3.4", "пунктом 6.2"
CLAUSE_REF_RE = re.compile(
    r"(?:п\.|пп\.|пункт\w*|подпункт\w*)\s*((?:" + CLAUSE_NO + r"(?:\s*(?:,|и|\u2013|-)\s*)?)+)",
    re.IGNORECASE,
)


@dataclass
class ContextUnit:
    ref: int
    doc: Document
    start: int
    end: int
    label: str
    whole: bool
    text: str | None = None   # для обзора статьи, который не является срезом документа

    def body(self) -> str:
        if self.text is not None:
            return self.text
        return self.doc.safe_text(self.start, self.end)

    def render(self) -> str:
        head = f'[{self.ref}] Документ: "{self.doc.title}" ({self.doc.category}'
        if self.doc.status:
            head += f"; статус: {self.doc.status}"
        head += ")"
        if self.doc.source_line:
            head += f"\nИсточник: {self.doc.source_line}"
        if not self.whole and self.label:
            head += f"\nФрагмент: {self.label}"
        return head + "\n" + self.body()


@dataclass
class Result:
    answer: str
    status: str   # ok, no_llm, unverified или error
    sources: list[dict] = field(default_factory=list)
    timings: dict = field(default_factory=dict)


def parse_dialog(text: str) -> list[dict]:
    """Разбирает строку из questions.csv.

    Диалог приходит одним текстом с репликами "Пользователь: ..." и "Ассистент: ...",
    одиночный вопрос - просто текстом.
    """
    text = text.strip()
    marks = list(TURN_RE.finditer(text))
    if not marks or marks[0].start() != 0:
        return [{"role": "user", "content": text}]

    messages = []
    for i, mark in enumerate(marks):
        end = marks[i + 1].start() if i + 1 < len(marks) else len(text)
        content = text[mark.end():end].strip()
        if not content:
            continue
        is_user = mark.group(1).lower() in ("пользователь", "user")
        messages.append({"role": "user" if is_user else "assistant", "content": content})

    if not messages or messages[-1]["role"] != "user":
        return [{"role": "user", "content": text}]
    return messages


def one_line(text: str) -> str:
    return " ".join(text.split())[:MAX_ANSWER_CHARS]


def split_answer(raw: str, units_count: int) -> tuple[str, list[int]]:
    """Отделяет служебную строку "ФРАГМЕНТЫ: 1, 3" от текста ответа."""
    marks = list(FRAGMENTS_RE.finditer(raw))
    if not marks:
        return raw.strip(), []
    last = marks[-1]
    refs = []
    for number in re.findall(r"\d+", raw[last.end():]):
        ref = int(number)
        if 1 <= ref <= units_count and ref not in refs:
            refs.append(ref)
    return raw[:last.start()].strip(), refs


def similar_lines(doc: Document, answer_tokens: set, limit: int = 2) -> list[tuple[int, int]]:
    """Абзацы документа, которые почти целиком пересказаны в ответе."""
    scored = []
    for pos, line in iter_lines(doc.text):
        tokens = set(tokenize(line))
        if len(tokens) < 5 or line.lower().startswith(("источник:", "url:", "дата выгрузки")):
            continue
        share = len(tokens & answer_tokens) / len(tokens)
        if share >= 0.5:
            scored.append((share, pos, pos + len(line)))
    scored.sort(reverse=True)
    return sorted((start, end) for _, start, end in scored[:limit])


class Assistant:
    def __init__(self, kb_path, settings: Settings | None = None, client=None):
        self.s = settings or load_settings()
        self.client = client or ApiClient(self.s)
        self.documents = load_documents(kb_path)
        self.docs = {doc.id: doc for doc in self.documents}
        self.chunks = build_chunks(self.documents)
        self.index = HybridIndex(self.documents, self.chunks)
        if self.client.available and self.s.use_embeddings:
            self.index.build_embeddings(self.client, self.s.emb_model, self.s.api_base)
        print(f"[assistant] документов: {len(self.documents)}, фрагментов: {len(self.chunks)}, "
              f"LLM: {'да' if self.client.available else 'нет'}, "
              f"эмбеддинги: {'да' if self.embeddings_ready else 'нет'}", file=sys.stderr)

    @property
    def embeddings_ready(self) -> bool:
        return self.index.vectors is not None

    def retrieve(self, messages: list[dict]) -> list[ContextUnit]:
        question = messages[-1]["content"]
        history = " ".join(m["content"] for m in messages[:-1])
        # последняя реплика важнее истории, поэтому она в запросе дважды
        query = f"{question} {question} {history}".strip()
        client = self.client if self.embeddings_ready else None
        hits = self.index.search(query, CANDIDATES, client)
        # вопрос впереди: при обрезке длинной истории он не должен потеряться
        hits = self.rerank(f"{question} {history}".strip(), hits)
        return self.build_context(hits)

    def rerank(self, query: str, hits: list[int]) -> list[int]:
        if not self.s.use_reranker or not self.client.available or len(hits) < 2:
            return hits
        try:
            texts = [self.index.embedding_text(i) for i in hits]
            order = self.client.rerank(query[:2000], texts, RERANK_TOP)
        except Exception as exc:
            print(f"[search] реранкер недоступен ({exc})", file=sys.stderr)
            return hits
        picked = [hits[i] for i in order]
        return picked + [i for i in hits if i not in picked]

    def build_context(self, hits: list[int]) -> list[ContextUnit]:
        units = []
        whole_docs = set()
        outlined = set()
        seen_chunks = set()
        groups = 0   # договор со своими допсоглашениями считается за один блок
        used = 0

        def add(doc, start, end, label, whole, text=None):
            nonlocal used
            size = len(text) if text is not None else end - start
            if units and used + size > self.s.context_chars:
                return False
            units.append(ContextUnit(len(units) + 1, doc, start, end, label, whole, text))
            used += size
            return True

        for index in hits:
            if groups >= self.s.max_units:
                break
            chunk = self.chunks[index]
            doc = self.docs[chunk.doc_id]

            if len(doc.text) <= FULL_DOC_CHARS:
                if doc.id in whole_docs:
                    continue
                # вместе с документом берем связанные: допсоглашения, другие редакции
                family = [d for d in self.documents
                          if d.family == doc.family and len(d.text) <= FULL_DOC_CHARS]
                family.sort(key=lambda d: d.id != doc.id)
                added = False
                for member in family:
                    if member.id in whole_docs:
                        continue
                    if add(member, 0, len(member.text), "", True):
                        whole_docs.add(member.id)
                        added = True
                if added:
                    groups += 1
                continue

            if index in seen_chunks:
                continue
            if doc.id not in outlined and len(outlined) < MAX_OUTLINES:
                overview = outline(doc)
                if overview and add(doc, 0, 0, "обзор пунктов статьи", False, overview):
                    outlined.add(doc.id)
            if add(doc, chunk.start, chunk.end, chunk.label, False):
                seen_chunks.add(index)
                groups += 1
        return units

    def answer(self, messages: list[dict]) -> Result:
        started = time.time()
        messages = [m for m in messages if m.get("content", "").strip()]
        if not messages:
            return Result("Задайте вопрос по документам базы знаний.", "ok")

        units = self.retrieve(messages)
        timings = {"retrieve": round(time.time() - started, 2)}
        if not self.client.available:
            return Result(NO_LLM_ANSWER, "no_llm", self.sources(units, [], ""), timings)

        context = "\n\n".join(unit.render() for unit in units)
        if not context:
            context = "(по запросу ничего не найдено)"
        history = "\n".join(
            ("Пользователь: " if m["role"] == "user" else "Ассистент: ") + m["content"]
            for m in messages[:-1]
        )
        dialog = DIALOG_TEMPLATE.format(history=history) if history else ""
        question = messages[-1]["content"]

        prompt = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": USER_TEMPLATE.format(
                context=context, dialog=dialog, question=question)},
        ]
        try:
            raw = self.client.chat(prompt)
            if self.s.self_check:
                raw = self.self_check(context, dialog, question, raw)
        except Exception as exc:
            print(f"[assistant] ошибка генерации: {exc}", file=sys.stderr)
            return Result(FALLBACK_ANSWER, "error", self.sources(units, [], ""), timings)
        text, refs = split_answer(raw, len(units))

        # числа, даты и номера пунктов из ответа должны быть в контексте или в диалоге
        reference = "\n".join([context, history, question])
        missing = unsupported_values(text, reference)
        if missing:
            print(f"[assistant] нет в контексте: {missing}, прошу переписать", file=sys.stderr)
            text, refs = self.rewrite(prompt, raw, missing, len(units))
            if not text or unsupported_values(text, reference):
                return Result(UNVERIFIED_ANSWER, "unverified", self.sources(units, [], ""), timings)

        timings["total"] = round(time.time() - started, 2)
        return Result(one_line(text) or FALLBACK_ANSWER, "ok",
                      self.sources(units, refs, text), timings)

    def rewrite(self, prompt: list[dict], draft: str, missing: list[str], units_count: int):
        try:
            raw = self.client.chat(prompt + [
                {"role": "assistant", "content": draft},
                {"role": "user", "content": FIX_TEMPLATE.format(values=", ".join(missing))},
            ])
        except Exception as exc:
            print(f"[assistant] не удалось переписать ответ: {exc}", file=sys.stderr)
            return "", []
        return split_answer(raw, units_count)

    def self_check(self, context: str, dialog: str, question: str, draft: str) -> str:
        """Второй вызов модели: она либо подтверждает черновик, либо переписывает его."""
        try:
            verdict = self.client.chat([
                {"role": "system", "content": CHECK_SYSTEM_PROMPT},
                {"role": "user", "content": CHECK_USER_TEMPLATE.format(
                    context=context, dialog=dialog, question=question, draft=draft)},
            ])
        except Exception as exc:
            print(f"[assistant] самопроверка не выполнена: {exc}", file=sys.stderr)
            return draft
        match = REWRITE_RE.match(verdict)
        if match and match.group(1).strip():
            return match.group(1).strip()
        return draft

    def clause_spans(self, cited_units, answer: str, answer_tokens: set) -> dict:
        """Строки с пунктами, названными в ответе, по каждому процитированному документу."""
        numbers = []
        for group in CLAUSE_REF_RE.findall(answer):
            numbers.extend(re.findall(CLAUSE_NO, group))

        result = {}
        for number in dict.fromkeys(numbers):
            found = []
            for unit in cited_units:
                for start, end in find_clause_spans(unit.doc, [number]):
                    overlap = len(set(tokenize(unit.doc.text[start:end])) & answer_tokens)
                    found.append((overlap, unit.ref, (start, end)))
            if not found:
                continue
            # п. 3.1 есть почти в каждом договоре, берем тот документ, чей пункт ближе к ответу
            best_ref = max(found, key=lambda item: item[0])[1]
            for _, ref, span in found:
                if ref == best_ref:
                    result.setdefault(ref, []).append(span)
        return result

    def sources(self, units: list[ContextUnit], refs: list[int], answer: str) -> list[dict]:
        """Документы и места в них для подсветки в интерфейсе."""
        answer_tokens = set(tokenize(answer))
        cited_whole = [unit for unit in units if unit.ref in refs and unit.whole]
        clause_spans = self.clause_spans(cited_whole, answer, answer_tokens)

        result = []
        for unit in units:
            cited = unit.ref in refs
            spans = clause_spans.get(unit.ref, [])
            if cited and unit.whole and not spans:
                # в ответе нет номера пункта (например, "ТК РФ, ст. 70"): ищем похожие абзацы
                spans = similar_lines(unit.doc, answer_tokens)
            if not spans and not unit.whole and unit.end > unit.start:
                spans = [(unit.start, unit.end)]
            snippet = unit.doc.safe_text(*spans[0]) if spans else unit.body()
            result.append({
                "ref": unit.ref,
                "doc_id": unit.doc.id,
                "title": unit.doc.title,
                "doc_status": unit.doc.status,
                "label": unit.label,
                "cited": cited,
                "spans": [{"start": s, "end": e} for s, e in spans],
                "snippet": snippet[:SNIPPET_CHARS],
            })
        result.sort(key=lambda s: (not s["cited"], s["ref"]))
        return result
