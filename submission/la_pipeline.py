"""Ассистент: поиск по базе, сборка контекста, ответ модели и источники для интерфейса.

Используется и в solution.py, и в веб-сервисе.
"""

from __future__ import annotations

import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field

from la_config import Settings, load_settings
from la_check import ARTICLE_REF_RE, CLAUSE_NO, CLAUSE_REF_RE, NUMBER, unsupported_refs
from la_dates import date_hints
from la_kb import (CLAUSE_RE, CONTRACT_NO_RE, POINT_RE, Document, build_chunks, find_clause_spans,
                   iter_lines, load_documents, outline)
from la_llm import ApiClient
from la_prompts import (CHECK_SYSTEM_PROMPT, CHECK_USER_TEMPLATE, DATES_TEMPLATE, DIALOG_TEMPLATE,
                        LINKS_TEMPLATE,
                        FALLBACK_ANSWER, FIX_TEMPLATE, NO_LLM_ANSWER, SYSTEM_PROMPT,
                        USER_TEMPLATE)
from la_search import HybridIndex
from la_terms import expand_query
from la_text import tokenize

MAX_ANSWER_CHARS = 10_000   # ограничение платформы
CANDIDATES = 24
RERANK_TOP = 10
FULL_DOC_CHARS = 7000       # документы короче отдаем модели целиком
MAX_OUTLINES = 3
WHOLE_LAW_CHARS = 22000     # статью такого размера отдаем целиком, если вопрос про нее
MAX_CHUNKS_PER_DOC = 4      # иначе одна большая статья занимает весь контекст
MAX_PINNED = 4
FAMILY_OVERFLOW = 1.25      # допсоглашение или вторую редакцию не отрезаем из-за пары сотен символов
INDEX_BUDGET_SEC = 180      # если эмбеддинги не посчитались за это время, работаем на BM25
SNIPPET_CHARS = 400
VOTE_TEMPERATURES = (0.5, 0.8)   # дополнительные ответы для сравнения с основным
VOTE_MIN_SEC = 120               # когда времени прогона осталось меньше, отвечаем один раз
VOTE_WAIT_SEC = 20               # сколько ждем дополнительные ответы после основного

TURN_RE = re.compile(r"^\s*(Пользователь|Ассистент|User|Assistant)\s*:\s*",
                     re.IGNORECASE | re.MULTILINE)
FRAGMENTS_RE = re.compile(r"\**ФРАГМЕНТЫ\**\s*:", re.IGNORECASE)
REWRITE_RE = re.compile(r"\s*ВЕРДИКТ\s*:\s*ИСПРАВИТЬ\s*\n(.+)", re.IGNORECASE | re.DOTALL)
TAG_RE = re.compile(r"</?\s*(?:база_знаний|диалог|вопрос|черновик_ответа|справка_о_датах|"
                    r"связи_документов)\s*>",
                    re.IGNORECASE)
POINT_REF_RE = re.compile(r"(?:п\.|пункт\w*)\s*(" + NUMBER + ")", re.IGNORECASE)
MARKUP_RE = re.compile(r"\*\*|__|^\s*(?:#+|[-*])\s+", re.MULTILINE)

REFUSAL_RE = re.compile(r"в базе знаний нет|нет в базе|ответить по документам нельзя|"
                        r"не могу ответить|не отвечаю на", re.IGNORECASE)
POLARITY_RE = re.compile(r"\s*(да|нет)[.,!:]", re.IGNORECASE)
# строка с номерами фрагментов: "ФРАГМЕНТЫ: 1, 3", "Фрагменты 1, 3", "(ФРАГМЕНТ: нет)"
FRAGMENT_LINE_RE = re.compile(
    r"\(?\**(?:использованн\w+\s+)?фрагмент\w*\**\s*:\s*\**((?:\d+[\s,и]*)+|нет)\.?\)?"
    r"|^\W*фрагмент\w*\s+((?:\d+[\s,и]*)+)\.?\s*$",
    re.IGNORECASE | re.MULTILINE)
THINK_RE = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)
FACT_RE = re.compile(r"\d+(?:[.,]\d+)*")


@dataclass
class ContextUnit:
    ref: int
    doc: Document
    start: int
    end: int
    label: str
    whole: bool
    text: str | None = None   # для обзора статьи, который не является срезом документа
    found: bool = True        # False у документов компании, которые поиск не нашел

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


def tidy(text: str) -> str:
    """Убирает разметку: судье и интерфейсу нужен обычный текст."""
    return " ".join(MARKUP_RE.sub("", text).split())


def answer_facts(text: str) -> set:
    """Числа, даты и номера пунктов из ответа: по ним сравниваются варианты."""
    text = re.sub(r"(?<=\d)\s(?=\d{3}\b)", "", text)   # 450 000 -> 450000
    return set(FACT_RE.findall(text))


def polarity(text: str) -> str:
    match = POLARITY_RE.match(text)
    return match.group(1).lower() if match else ""


def is_refusal(text: str) -> bool:
    """Отказ отвечать. Частичный ответ с оговоркой "прежней редакции в базе нет" не отказ."""
    first = re.split(r"(?<=[.!?])\s+(?=[А-ЯЁA-Z])", text, maxsplit=1)[0]
    return bool(REFUSAL_RE.search(first))


def pick_answer(texts: list[str], flaws: list[int] | None = None) -> int:
    """Номер ответа, который лучше всего согласуется с остальными.

    Модель иногда ошибается случайно: отказывает, хотя ответ есть, отвечает "да" вместо
    "нет" или называет другое число. Такой вариант проигрывает согласованным.
    flaws - сколько ссылок и чисел каждого ответа не подтверждено контекстом.
    При равенстве остается первый ответ, новый текст здесь не появляется.
    """
    if len(texts) < 2:
        return 0
    refusals = [is_refusal(text) for text in texts]
    majority = sum(refusals) * 2 > len(texts)
    pool = [i for i in range(len(texts)) if refusals[i] == majority]

    signs = [polarity(texts[i]) for i in pool]
    if "да" in signs and "нет" in signs:
        first = next(sign for sign in signs if sign)
        keep = max(("да", "нет"), key=lambda sign: (signs.count(sign), sign == first))
        pool = [i for i, sign in zip(pool, signs) if sign in (keep, "")]

    # среди оставшихся берем ответ, у которого меньше всего неподтвержденных чисел и ссылок
    flaws = flaws or [0] * len(texts)
    return min(pool, key=lambda i: (flaws[i], i))


def ungrounded(text: str, reference: str, known: set) -> int:
    """Сколько ссылок и чисел ответа не найдено в контексте и вопросе.

    Число может быть законным результатом расчета, поэтому ответ за это не бракуется:
    счет нужен только чтобы выбрать из нескольких вариантов более подтвержденный.
    """
    numbers = {fact for fact in answer_facts(text) if len(fact) > 1}
    return 10 * len(unsupported_refs(text, reference)) + len(numbers - known)


def document_links(documents) -> str:
    """Строки писем, записок и допсоглашений, которые ссылаются на пункт другого документа.

    Модель часто отвечает по пункту регламента или договора и не замечает, что письмо его
    дополняет, а допсоглашение меняет. Такие связи показываем ей отдельным блоком.
    """
    links = []
    for doc in documents:
        lines = [line for _, line in iter_lines(doc.safe_text())]
        if doc.is_law or any(CLAUSE_RE.match(line) for line in lines):
            continue   # у договора и регламента ссылки ведут на собственные пункты
        for line in lines:
            if CLAUSE_REF_RE.search(line):
                links.append(f'- "{doc.title}": "{line.strip()[:300]}"')
    return "\n".join(links)


def one_line(text: str) -> str:
    return " ".join(text.split())[:MAX_ANSWER_CHARS]


def split_answer(raw: str, units_count: int) -> tuple[str, list[int]]:
    """Отделяет служебную строку "ФРАГМЕНТЫ: 1, 3" от текста ответа."""
    raw = THINK_RE.sub("", raw)
    refs = []
    for match in FRAGMENT_LINE_RE.finditer(raw):
        for number in re.findall(r"\d+", match.group(0)):
            ref = int(number)
            if 1 <= ref <= units_count and ref not in refs:
                refs.append(ref)
    return tidy(FRAGMENT_LINE_RE.sub(" ", raw)), refs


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


def outline_spans(doc: Document, answer: str, answer_tokens: set) -> list[tuple[int, int]]:
    """Пункты большой статьи, на которые ссылается ответ по обзору."""
    wanted = set(POINT_REF_RE.findall(answer))
    named = []
    best = (0.5, None)
    for pos, line in iter_lines(doc.text):
        match = POINT_RE.match(line)
        if not match:
            continue
        span = (pos, pos + len(line))
        if match.group(1) in wanted:
            named.append(span)
            continue
        tokens = set(tokenize(line[:220]))
        if len(tokens) >= 5:
            share = len(tokens & answer_tokens) / len(tokens)
            if share >= best[0]:
                best = (share, span)
    if named:
        return named
    return [best[1]] if best[1] else []


class Assistant:
    def __init__(self, kb_path, settings: Settings | None = None, client=None):
        self.s = settings or load_settings()
        self.client = client or ApiClient(self.s)
        self.documents = load_documents(kb_path)
        self.docs = {doc.id: doc for doc in self.documents}
        self.chunks = build_chunks(self.documents)
        self.index = HybridIndex(self.documents, self.chunks)
        self.hurry = False   # solution.py включает, когда прогон не укладывается в срок
        if self.client.available and self.s.use_embeddings:
            self.build_embeddings()
        print(f"[assistant] документов: {len(self.documents)}, фрагментов: {len(self.chunks)}, "
              f"LLM: {'да' if self.client.available else 'нет'}, "
              f"эмбеддинги: {'да' if self.embeddings_ready else 'нет'}", file=sys.stderr)

    @property
    def embeddings_ready(self) -> bool:
        return self.index.vectors is not None

    def build_embeddings(self):
        # индексация не должна съесть время, отведенное на ответы
        total_deadline = getattr(self.client, "deadline", None)
        budget_end = time.time() + INDEX_BUDGET_SEC
        if hasattr(self.client, "deadline"):
            self.client.deadline = min(budget_end, total_deadline or budget_end)
        try:
            self.index.build_embeddings(self.client, self.s.emb_model, self.s.api_base)
        finally:
            if hasattr(self.client, "deadline"):
                self.client.deadline = total_deadline

    def mentioned_docs(self, text: str) -> list[Document]:
        """Документы, прямо названные в вопросе: статья закона или номер договора."""
        articles = set()
        for group in ARTICLE_REF_RE.findall(text):
            articles.update(re.findall(NUMBER, group))
        contracts = {"contract:" + "-".join(m.groups()).lower()
                     for m in CONTRACT_NO_RE.finditer(text.upper())}
        found = []
        for doc in self.documents:
            if (doc.is_law and doc.article in articles) or doc.family in contracts:
                found.append(doc)
        return found[:MAX_PINNED]

    def retrieve(self, messages: list[dict]) -> list[ContextUnit]:
        question = messages[-1]["content"]
        history = " ".join(m["content"] for m in messages[:-1])
        # последняя реплика важнее истории, поэтому она в запросе дважды
        query = expand_query(f"{question} {question} {history}".strip())
        client = self.client if self.embeddings_ready else None
        hits = self.index.search(query, CANDIDATES, client)
        # вопрос впереди: при обрезке длинной истории он не должен потеряться
        hits = self.rerank(f"{question} {history}".strip(), hits)
        return self.build_context(hits, self.mentioned_docs(f"{question} {history}"))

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

    def build_context(self, hits: list[int], pinned=()) -> list[ContextUnit]:
        units = []
        whole_docs = set()
        outlined = set()
        seen_chunks = set()
        chunks_per_doc = {}
        used = 0

        def add(doc, start, end, label, whole, text=None, limit=self.s.context_chars):
            nonlocal used
            size = len(text) if text is not None else end - start
            if units and used + size > limit:
                return False
            units.append(ContextUnit(len(units) + 1, doc, start, end, label, whole, text))
            used += size
            return True

        def add_small(doc):
            """Короткий документ целиком и вместе с ним допсоглашения и другие редакции."""
            if doc.id in whole_docs or not add(doc, 0, len(doc.text), "", True):
                return False
            whole_docs.add(doc.id)
            for member in self.documents:
                if member.family != doc.family or member.id in whole_docs:
                    continue
                if len(member.text) > FULL_DOC_CHARS:
                    continue
                if add(member, 0, len(member.text), "", True,
                       limit=self.s.context_chars * FAMILY_OVERFLOW):
                    whole_docs.add(member.id)
            return True

        # если в вопросе названо несколько статей, каждой достается меньше места
        per_doc = MAX_CHUNKS_PER_DOC if len(pinned) < 2 else 2

        def add_chunk(index, whole_allowed=False):
            chunk = self.chunks[index]
            doc = self.docs[chunk.doc_id]
            if doc.id in whole_docs:
                return False
            # Фрагменты средней по размеру статьи часто рвут норму посередине (шкала ставок,
            # часть со штрафом), поэтому для главного документа берем текст целиком
            if whole_allowed and not chunks_per_doc.get(doc.id) and len(doc.text) <= WHOLE_LAW_CHARS:
                if add(doc, 0, len(doc.text), "", True):
                    whole_docs.add(doc.id)
                    return True
            if index in seen_chunks or chunks_per_doc.get(doc.id, 0) >= per_doc:
                return False
            if doc.id not in outlined and len(outlined) < MAX_OUTLINES:
                overview = outline(doc)
                if overview and add(doc, 0, 0, "обзор пунктов статьи", False, overview):
                    outlined.add(doc.id)
            if not add(doc, chunk.start, chunk.end, chunk.label, False):
                return False
            seen_chunks.add(index)
            chunks_per_doc[doc.id] = chunks_per_doc.get(doc.id, 0) + 1
            return True

        groups = 0   # договор со своими допсоглашениями считается за один блок
        # сначала документы, названные в вопросе, потом остальное по рангу
        for doc in pinned:
            if len(doc.text) <= FULL_DOC_CHARS:
                groups += add_small(doc)
                continue
            own = [i for i in hits if self.chunks[i].doc_id == doc.id]
            if not own:
                own = [chunk.id for chunk in self.chunks if chunk.doc_id == doc.id]
            groups += add_chunk(own[0], whole_allowed=len(pinned) == 1)

        for index in hits:
            if groups >= max(self.s.max_units, len(pinned) + 2):
                break
            doc = self.docs[self.chunks[index].doc_id]
            if len(doc.text) <= FULL_DOC_CHARS:
                groups += add_small(doc)
            else:
                # целиком только документ с самого верха выдачи
                groups += add_chunk(index, whole_allowed=not pinned and groups == 0)

        # Документов компании мало, и они короткие, поэтому остальные тоже отдаем модели:
        # письмо может дополнять регламент, а допсоглашение менять договор, даже если
        # поиск по вопросу их не нашел
        found = len(units)
        for doc in self.documents:
            if not doc.is_law and len(doc.text) <= FULL_DOC_CHARS and doc.id not in whole_docs:
                add(doc, 0, len(doc.text), "", True, limit=float("inf"))
                whole_docs.add(doc.id)
        for unit in units[found:]:
            unit.found = False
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
        # пользователь не должен закрывать наши теги и подсовывать свой блок базы знаний
        history = TAG_RE.sub("", history)
        question = TAG_RE.sub("", messages[-1]["content"])
        dialog = DIALOG_TEMPLATE.format(history=history) if history else ""
        # дата события обычно в последней реплике, реже в предыдущих; реплики ассистента
        # не смотрим: в них даты из документов, а не события
        asked = " ".join(m["content"] for m in reversed(messages) if m["role"] == "user")
        hints = date_hints(TAG_RE.sub("", asked), [unit.doc for unit in units if unit.whole],
                           found=[unit.doc for unit in units if unit.found])
        dates = DATES_TEMPLATE.format(hints=hints) if hints else ""
        links = document_links([unit.doc for unit in units if unit.whole])
        if links:
            dates += LINKS_TEMPLATE.format(links=links)

        prompt = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": USER_TEMPLATE.format(
                context=context, dialog=dialog, dates=dates, question=question)},
        ]
        reference = "\n".join([context, history, question])
        try:
            raw = self.generate(prompt, len(units), reference)
            if self.s.self_check:
                raw = self.self_check(context, dialog, question, raw)
        except Exception as exc:
            print(f"[assistant] ошибка генерации: {exc}", file=sys.stderr)
            return Result(FALLBACK_ANSWER, "error", self.sources(units, [], ""), timings)
        text, refs = split_answer(raw, len(units))

        # пункты, статьи, договоры и даты из ответа должны быть в контексте или в диалоге
        status = "ok"
        missing = unsupported_refs(text, reference)
        if missing:
            print(f"[assistant] нет в контексте: {missing}, прошу переписать", file=sys.stderr)
            fixed, fixed_refs = self.rewrite(prompt, raw, missing, len(units))
            left = unsupported_refs(fixed, reference) if fixed else missing
            if fixed and len(left) < len(missing):
                text, refs = fixed, fixed_refs
            if left:
                # ответ отдаем как есть, но в интерфейсе помечаем, что ссылки не подтвердились
                status = "unverified"

        timings["total"] = round(time.time() - started, 2)
        return Result(one_line(text) or FALLBACK_ANSWER, status,
                      self.sources(units, refs, text), timings)

    def generate(self, prompt: list[dict], units_count: int, reference: str) -> str:
        """Ответ модели. Если хватает времени, берется лучший из нескольких вариантов."""
        time_left = getattr(self.client, "time_left", None)
        if self.s.votes < 2 or self.hurry or (time_left and time_left() < VOTE_MIN_SEC):
            return self.client.chat(prompt)

        temperatures = VOTE_TEMPERATURES[:self.s.votes - 1]
        pool = ThreadPoolExecutor(max_workers=len(temperatures))
        extra = [pool.submit(self.client.chat, prompt, None, t) for t in temperatures]
        pool.shutdown(wait=False)
        started = time.time()
        variants = []
        try:
            variants.append(self.client.chat(prompt))
        except Exception as exc:
            # основной ответ не получен, но дополнительные могут дойти
            print(f"[assistant] основной ответ не получен: {exc}", file=sys.stderr)
        # дополнительные ответы ждем недолго: зависший запрос не должен держать вопрос
        wait_until = time.time() + max(VOTE_WAIT_SEC, 1.5 * (time.time() - started))
        for future in extra:
            try:
                variants.append(future.result(timeout=max(1, wait_until - time.time())))
            except Exception as exc:
                print(f"[assistant] дополнительный ответ не получен: {type(exc).__name__} {exc}",
                      file=sys.stderr)
        if not variants:
            raise RuntimeError("модель не ответила ни разу")

        texts = [split_answer(raw, units_count)[0] for raw in variants]
        known = answer_facts(reference)
        best = pick_answer(texts, [ungrounded(text, reference, known) for text in texts])
        if best:
            print(f"[assistant] основной ответ расходится с остальными, взят вариант {best + 1}",
                  file=sys.stderr)
        return variants[best]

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
            # п. 3.1 есть почти в каждом договоре: берем документы, чей пункт близок к ответу.
            # При сравнении редакций подходят обе, поэтому не только лучший.
            best = max(overlap for overlap, _, _ in found)
            for overlap, ref, span in found:
                if overlap >= max(1, 0.6 * best) or len(found) == 1:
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
            if not cited and not unit.found:
                continue
            spans = clause_spans.get(unit.ref, [])
            if cited and unit.whole and not spans:
                # в ответе нет номера пункта (например, "ТК РФ, ст. 70"): ищем похожие абзацы
                spans = similar_lines(unit.doc, answer_tokens)
            if cited and unit.text is not None:
                spans = outline_spans(unit.doc, answer, answer_tokens)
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
