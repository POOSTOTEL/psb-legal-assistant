"""Клиент OpenAI-совместимого API: генерация, эмбеддинги, реранкер."""

from __future__ import annotations

import random
import re
import sys
import time

import httpx

from la_config import Settings

TIMEOUT = 60.0
SEARCH_TIMEOUT = 15.0    # эмбеддинг запроса и реранкер: поиск работает и без них, ждать долго нельзя
RETRIES = 3
CHAT_RETRIES = 5         # без ответа модели вопрос теряется, поэтому генерацию повторяем дольше
CHAT_ATTEMPTS = 3        # сколько раз переспрашиваем при пустом или оборванном ответе
MAX_PAUSE = 20
MAX_LIMIT = 16000
RETRY_STATUSES = {429, 500, 502, 503, 504}
MAX_FAILS = 3            # после стольких отказов подряд реранкер ненадолго оставляем в покое
RERANK_PAUSE_SEC = 20    # и пробуем снова: отключать его до конца прогона слишком дорого

THINK_RE = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)
# точка после "п", "ст", "ч", "г", "руб" не конец предложения
SENTENCE_END_RE = re.compile(r"(?<!\bп)(?<!\bпп)(?<!\bст)(?<!\bч)(?<!\bг)(?<!руб)[.!?](?=\s)")


class LLMError(RuntimeError):
    pass


def drop_unfinished_sentence(text: str) -> str:
    """Срезает незаконченное предложение в конце оборванного ответа."""
    ends = [match.end() for match in SENTENCE_END_RE.finditer(text + " ")]
    if not ends or ends[-1] >= len(text):
        return text
    return text[:ends[-1]]


def read_choice(result) -> tuple[str, bool]:
    """Текст ответа и признак, что он оборван по лимиту токенов."""
    try:
        choice = result["choices"][0]
        content = choice["message"].get("content") or ""
        truncated = choice.get("finish_reason") == "length"
    except (KeyError, IndexError, TypeError, AttributeError):
        return "", False
    if isinstance(content, list):
        content = " ".join(part.get("text", "") for part in content if isinstance(part, dict))
    return THINK_RE.sub("", str(content)).strip(), truncated


class ApiClient:
    def __init__(self, settings: Settings):
        self.s = settings
        self.http = httpx.Client(timeout=TIMEOUT)
        self.deadline = None   # time.time(), после которого запросы не отправляются
        self.rerank_fails = 0
        self.rerank_paused_until = 0.0
        self.failures = {"rerank": 0, "query_embedding": 0}   # для итоговой строки в логе

    @property
    def available(self) -> bool:
        return self.s.llm_available

    def time_left(self) -> float:
        if self.deadline is None:
            return float("inf")
        return self.deadline - time.time()

    def _post(self, path: str, key: str, payload: dict,
              retries: int = RETRIES, timeout: float = TIMEOUT) -> dict:
        if not self.s.api_base or not key:
            raise LLMError("не заданы LLM_BASE_URL / LLM_API_KEY")
        error = ""
        for attempt in range(retries):
            left = self.time_left()
            if left < 1:
                raise LLMError(f"{path}: время прогона вышло")
            wait = None
            try:
                response = self.http.post(
                    self.s.api_base + path,
                    headers={"Authorization": "Bearer " + key},
                    json=payload,
                    timeout=min(timeout, left),
                )
                if response.status_code not in RETRY_STATUSES:
                    response.raise_for_status()
                    return response.json()
                error = f"HTTP {response.status_code}"
                wait = response.headers.get("retry-after")
            except httpx.HTTPStatusError as exc:
                # остальные 4xx повторять бессмысленно
                raise LLMError(f"{path}: HTTP {exc.response.status_code}") from None
            except (httpx.TransportError, ValueError) as exc:
                error = type(exc).__name__
            if attempt + 1 < retries:
                # случайная добавка нужна, чтобы потоки не повторяли запрос одновременно
                pause = 2 * (attempt + 1) ** 2 + random.uniform(0, 2)
                if wait and wait.isdigit():
                    pause = max(pause, int(wait))
                pause = min(pause, MAX_PAUSE)
                if pause >= self.time_left():
                    break
                print(f"[llm] {path}: {error}, повтор через {pause:.0f} с", file=sys.stderr)
                time.sleep(pause)
        raise LLMError(f"{path}: {error} после {retries} попыток")

    def chat(self, messages: list[dict], max_tokens: int | None = None,
             temperature: float | None = None) -> str:
        if temperature is None:
            temperature = self.s.temperature
        limit = max_tokens or self.s.max_tokens
        partial = ""
        for _ in range(CHAT_ATTEMPTS):
            result = self._post("/chat/completions", self.s.llm_key, {
                "model": self.s.llm_model,
                "messages": messages,
                "temperature": temperature,
                "max_tokens": limit,
            }, retries=CHAT_RETRIES)
            content, truncated = read_choice(result)
            if content and not truncated:
                return content
            # Модель тратит часть лимита на рассуждение, поэтому ответ может оборваться
            # на полуслове или не начаться вовсе. Переспрашиваем с большим лимитом.
            if len(content) > len(partial):
                partial = content
            print(f"[llm] ответ {'оборван' if truncated else 'пуст'} ({len(content)} символов), "
                  "повтор", file=sys.stderr)
            if truncated:
                limit = min(limit * 2, MAX_LIMIT)
        if partial:
            return drop_unfinished_sentence(partial)
        raise LLMError("модель вернула пустой ответ")

    def embed(self, texts: list[str], batch: int = 32, quick: bool = False) -> list[list[float]]:
        retries, timeout = (2, SEARCH_TIMEOUT) if quick else (RETRIES, TIMEOUT)
        vectors = []
        for i in range(0, len(texts), batch):
            part = texts[i:i + batch]
            result = self._post("/embeddings", self.s.embed_key, {
                "model": self.s.emb_model,
                "input": part,
                "encoding_format": "float",
            }, retries, timeout)
            try:
                items = sorted(result["data"], key=lambda item: item.get("index", 0))
                got = [item["embedding"] for item in items]
            except (KeyError, TypeError, AttributeError):
                raise LLMError("неожиданный формат ответа /embeddings") from None
            if len(got) != len(part):
                raise LLMError("получены не все эмбеддинги")
            vectors.extend(got)
        return vectors

    def embed_query(self, text: str) -> list[list[float]]:
        """Эмбеддинг одного запроса: короткое ожидание и один повтор."""
        try:
            return self.embed([text], quick=True)
        except Exception:
            self.failures["query_embedding"] += 1
            raise

    def rerank(self, query: str, documents: list[str], top_n: int) -> list[int]:
        if time.time() < self.rerank_paused_until:
            raise LLMError("реранкер на паузе после нескольких отказов подряд")
        try:
            result = self._post("/rerank", self.s.rerank_key, {
                "model": self.s.reranker_model,
                "query": query,
                "documents": documents,
                "top_n": min(top_n, len(documents)),
            }, retries=2, timeout=SEARCH_TIMEOUT)
            items = result.get("results") or result.get("data") or []
            indices = [int(item["index"]) for item in items]
        except (KeyError, TypeError, ValueError, AttributeError):
            self.rerank_failed()
            raise LLMError("неожиданный формат ответа /rerank") from None
        except LLMError:
            self.rerank_failed()
            raise
        self.rerank_fails = 0
        return [i for i in indices if 0 <= i < len(documents)]

    def rerank_failed(self):
        self.failures["rerank"] += 1
        self.rerank_fails += 1
        if self.rerank_fails >= MAX_FAILS:
            self.rerank_fails = 0
            self.rerank_paused_until = time.time() + RERANK_PAUSE_SEC
