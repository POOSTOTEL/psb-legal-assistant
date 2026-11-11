"""Пайплайн ассистента: диалог → поиск → контекст → ответ → (самопроверка) → источники.

Один и тот же класс Assistant используется и в solution.py (автопроверка),
и в веб-сервисе (backend/app/main.py).
"""

from __future__ import annotations

import re
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

from la_config import Settings, load_settings
from la_kb import Document, build_chunks, find_clause_spans, load_documents
from la_llm import ApiClient
from la_prompts import (CHECK_SYSTEM_PROMPT, CHECK_USER_TEMPLATE, DIALOG_TEMPLATE,
                        FALLBACK_ANSWER, NO_LLM_ANSWER, SYSTEM_PROMPT, USER_TEMPLATE)
from la_search import HybridIndex

MAX_ANSWER_CHARS = 10_000     # лимит регламента на длину ответа
TURN_RE = re.compile(r"^\s*(Пользователь|Ассистент|User|Assistant)\s*:\s*", re.IGNORECASE | re.MULTILINE)
CLAUSE_REF_RE = re.compile(r"(?:п\.|пп\.|пункт\w*|подпункт\w*)\s*((?:\d{1,2}(?:\.\d{1,2}){1,3}(?:\s*(?:,|и|–|-)\s*)?)+)",
                           re.IGNORECASE)
CLAUSE_NO_RE = re.compile(r"\d{1,2}(?:\.\d{1,2}){1,3}")


@dataclass
class ContextUnit:
    ref: int                  # номер блока в промпте: [1], [2], ...
    doc: Document
    start: int
    end: int
    label: str
    whole: bool               # True — документ передан целиком

    def render(self) -> str:
        head = f"[{self.ref}] Документ: «{self.doc.title}» ({self.doc.category}"
        if self.doc.status:
            head += f"; статус: {self.doc.status}"
        head += ")"
        if self.doc.source_line:
            head += f"\nИсточник: {self.doc.source_line}"
        if not self.whole and self.label:
            head += f"\nФрагмент: {self.label}"
        return head + "\n" + self.doc.safe_text(self.start, self.end)


@dataclass
class Result:
    answer: str
    status: str                               # ok | no_llm | error
    sources: list[dict] = field(default_factory=list)
    timings: dict = field(default_factory=dict)


def parse_dialog(text: str) -> list[dict]:
    """Строка из questions.csv → список сообщений.

    Диалоговый тест выглядит так:
        Пользователь: ...
        Ассистент: ...
        Пользователь: ...
    Одиночный вопрос — это просто текст без префиксов.
    """
    text = text.strip()
    marks = list(TURN_RE.finditer(text))
    if not marks or marks[0].start() != 0:
        return [{"role": "user", "content": text}]
    messages = []
    for i, mark in enumerate(marks):
        end = marks[i + 1].start() if i + 1 < len(marks) else len(text)
        role = "user" if mark.group(1).lower() in {"пользователь", "user"} else "assistant"
        content = text[mark.end():end].strip()
        if content:
            messages.append({"role": role, "content": content})
    if not messages or messages[-1]["role"] != "user":
        return [{"role": "user", "content": text}]
    return messages


def one_line(text: str) -> str:
    return " ".join(text.split())[:MAX_ANSWER_CHARS]


class Assistant:
    def __init__(self, kb_path: str | Path, settings: Settings | None = None,
                 client: ApiClient | None = None) -> None:
        self.s = settings or load_settings()
        self.client = client if client is not None else ApiClient(self.s)
        self.documents = load_documents(kb_path)
        self.docs = {doc.id: doc for doc in self.documents}
        self.chunks = build_chunks(self.documents, self.s.law_chunk_chars, self.s.doc_chunk_chars)
        self.index = HybridIndex(self.documents, self.chunks)
        self.embeddings_ready = False
        if self.client.available and self.s.use_embeddings:
            self.embeddings_ready = self.index.build_embeddings(self.client, self.s.emb_model)
        print(f"[assistant] документов: {len(self.documents)}, фрагментов: {len(self.chunks)}, "
              f"LLM: {'да' if self.client.available else 'нет'}, "
              f"эмбеддинги: {'да' if self.embeddings_ready else 'нет'}", file=sys.stderr)

    # ------------------------------------------------------------------ поиск

    def retrieve(self, messages: list[dict]) -> list[ContextUnit]:
        question = messages[-1]["content"]
        history = " ".join(m["content"] for m in messages[:-1])
        # Последняя реплика важнее истории, поэтому в запросе она идёт дважды.
        query = f"{question} {question} {history}".strip()
        client = self.client if self.embeddings_ready else None
        hits = self.index.search(query, self.s.candidates, client)
        hits = self._rerank(f"{history} {question}".strip(), hits)
        return self._build_context(hits)

    def _rerank(self, query: str, hits: list[int]) -> list[int]:
        if not (self.s.use_reranker and self.client.available and len(hits) > 1):
            return hits
        try:
            texts = [self.index.embedding_text(i) for i in hits]
            order = self.client.rerank(query[:2000], texts, self.s.rerank_top)
            if order:
                picked = [hits[i] for i in order]
                return picked + [i for i in hits if i not in picked]
        except Exception as exc:  # noqa: BLE001 — реранкер необязателен
            print(f"[search] реранкер недоступен ({exc})", file=sys.stderr)
        return hits

    def _build_context(self, hits: list[int]) -> list[ContextUnit]:
        units: list[ContextUnit] = []
        whole_docs: set[str] = set()
        seen_chunks: set[int] = set()
        used = 0

        def add(doc: Document, start: int, end: int, label: str, whole: bool) -> bool:
            nonlocal used
            size = end - start
            if units and (used + size > self.s.context_chars or len(units) >= self.s.max_units):
                return False
            units.append(ContextUnit(len(units) + 1, doc, start, end, label, whole))
            used += size
            return True

        for index in hits:
            chunk = self.chunks[index]
            doc = self.docs[chunk.doc_id]
            if len(doc.text) <= self.s.full_doc_chars:
                # Короткий документ (договор, регламент, письмо) отдаём целиком и
                # вместе с ним — связанные: допсоглашения, другие редакции.
                family = [d for d in self.documents
                          if d.family == doc.family and len(d.text) <= self.s.full_doc_chars]
                for member in sorted(family, key=lambda d: d.id != doc.id):
                    if member.id in whole_docs:
                        continue
                    if add(member, 0, len(member.text), "", True):
                        whole_docs.add(member.id)
            elif index not in seen_chunks:
                if add(doc, chunk.start, chunk.end, chunk.label, False):
                    seen_chunks.add(index)
            if len(units) >= self.s.max_units:
                break
        return units

    # ------------------------------------------------------------------ ответ

    def answer(self, messages: list[dict]) -> Result:
        """messages — история диалога, последняя реплика принадлежит пользователю."""
        started = time.time()
        messages = [m for m in messages if m.get("content", "").strip()]
        if not messages:
            return Result("Задайте вопрос по документам базы знаний.", "ok")
        units = self.retrieve(messages)
        timings = {"retrieve": round(time.time() - started, 2)}

        if not self.client.available:
            return Result(NO_LLM_ANSWER, "no_llm", self._sources(units, [], ""), timings)

        context = "\n\n".join(unit.render() for unit in units) or "(по запросу ничего не найдено)"
        history = "\n".join(
            ("Пользователь: " if m["role"] == "user" else "Ассистент: ") + m["content"]
            for m in messages[:-1]
        )
        dialog = DIALOG_TEMPLATE.format(history=history) if history else ""
        question = messages[-1]["content"]
        try:
            t = time.time()
            raw = self.client.chat([
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": USER_TEMPLATE.format(
                    context=context, dialog=dialog, question=question)},
            ])
            timings["generate"] = round(time.time() - t, 2)
            if self.s.self_check:
                t = time.time()
                raw = self._self_check(context, dialog, question, raw)
                timings["check"] = round(time.time() - t, 2)
        except Exception as exc:  # noqa: BLE001
            print(f"[assistant] ошибка генерации: {exc}", file=sys.stderr)
            return Result(FALLBACK_ANSWER, "error", self._sources(units, [], ""), timings)

        text, refs = self._split_answer(raw, len(units))
        timings["total"] = round(time.time() - started, 2)
        return Result(one_line(text) or FALLBACK_ANSWER, "ok",
                      self._sources(units, refs, text), timings)

    def _self_check(self, context: str, dialog: str, question: str, draft: str) -> str:
        """Второй проход: модель-проверяющий либо подтверждает ответ, либо переписывает."""
        try:
            verdict = self.client.chat([
                {"role": "system", "content": CHECK_SYSTEM_PROMPT},
                {"role": "user", "content": CHECK_USER_TEMPLATE.format(
                    context=context, dialog=dialog, question=question, draft=draft)},
            ])
        except Exception as exc:  # noqa: BLE001 — самопроверка не должна ронять ответ
            print(f"[assistant] самопроверка не выполнена: {exc}", file=sys.stderr)
            return draft
        match = re.match(r"\s*ВЕРДИКТ\s*:\s*ИСПРАВИТЬ\s*\n(.+)", verdict, re.IGNORECASE | re.DOTALL)
        if match and match.group(1).strip():
            return match.group(1).strip()
        return draft

    @staticmethod
    def _split_answer(raw: str, n_units: int) -> tuple[str, list[int]]:
        """Отделяет служебную строку «ФРАГМЕНТЫ: 1, 3» от текста ответа."""
        match = None
        for match in re.finditer(r"\**ФРАГМЕНТЫ\**\s*:", raw, re.IGNORECASE):
            pass                                   # берём последнее вхождение
        if match is None:
            return raw.strip(), []
        tail = raw[match.end():]
        refs = [int(x) for x in re.findall(r"\d+", tail)]
        refs = [r for r in dict.fromkeys(refs) if 1 <= r <= n_units]
        return raw[:match.start()].strip(), refs

    # -------------------------------------------------------------- источники

    def _sources(self, units: list[ContextUnit], refs: list[int], answer: str) -> list[dict]:
        """Данные для интерфейса: какие документы и какие места в них подтверждают ответ."""
        clause_numbers = []
        for group in CLAUSE_REF_RE.findall(answer):
            clause_numbers.extend(CLAUSE_NO_RE.findall(group))
        sources = []
        for unit in units:
            cited = unit.ref in refs
            spans: list[tuple[int, int]] = []
            if cited and unit.whole and clause_numbers:
                spans = find_clause_spans(unit.doc, clause_numbers)
            if not spans and not unit.whole:
                spans = [(unit.start, unit.end)]
            snippet_from = spans[0] if spans else (unit.start, min(unit.end, unit.start + 400))
            sources.append({
                "ref": unit.ref,
                "doc_id": unit.doc.id,
                "title": unit.doc.title,
                "category": unit.doc.category,
                "doc_status": unit.doc.status,
                "label": unit.label,
                "cited": cited,
                "spans": [{"start": s, "end": e} for s, e in spans],
                "snippet": unit.doc.safe_text(*snippet_from)[:400],
            })
        # Сначала процитированные моделью, затем остальные найденные.
        return sorted(sources, key=lambda s: (not s["cited"], s["ref"]))
