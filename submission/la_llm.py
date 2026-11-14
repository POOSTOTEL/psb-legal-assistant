"""Клиент OpenAI-совместимого API: генерация, эмбеддинги, реранкер."""

from __future__ import annotations

import sys
import time

import httpx

from la_config import Settings

TIMEOUT = 90.0
RETRIES = 3
RETRY_STATUSES = {429, 500, 502, 503, 504}


class LLMError(RuntimeError):
    pass


def drop_unfinished_sentence(text: str) -> str:
    if text.endswith((".", "!", "?", ")")):
        return text
    end = max(text.rfind(". "), text.rfind(".\n"))
    return text[:end + 1] if end > 0 else text


class ApiClient:
    def __init__(self, settings: Settings):
        self.s = settings
        self.http = httpx.Client(timeout=TIMEOUT)
        self.deadline = None   # time.time(), после которого запросы не отправляются

    @property
    def available(self) -> bool:
        return self.s.llm_available

    def time_left(self) -> float:
        if self.deadline is None:
            return TIMEOUT
        return self.deadline - time.time()

    def _post(self, path: str, key: str, payload: dict) -> dict:
        if not self.s.api_base or not key:
            raise LLMError("не заданы LLM_BASE_URL / LLM_API_KEY")
        error = ""
        for attempt in range(RETRIES):
            left = self.time_left()
            if left < 1:
                raise LLMError(f"{path}: время прогона вышло")
            try:
                response = self.http.post(
                    self.s.api_base + path,
                    headers={"Authorization": "Bearer " + key},
                    json=payload,
                    timeout=min(TIMEOUT, left),
                )
                if response.status_code not in RETRY_STATUSES:
                    response.raise_for_status()
                    return response.json()
                error = f"HTTP {response.status_code}"
            except httpx.HTTPStatusError as exc:
                # остальные 4xx повторять бессмысленно
                raise LLMError(f"{path}: HTTP {exc.response.status_code}") from None
            except (httpx.TransportError, ValueError) as exc:
                error = type(exc).__name__
            if attempt + 1 < RETRIES:
                pause = 2 * (attempt + 1) ** 2
                if pause >= self.time_left():
                    break
                print(f"[llm] {path}: {error}, повтор через {pause} с", file=sys.stderr)
                time.sleep(pause)
        raise LLMError(f"{path}: {error} после {RETRIES} попыток")

    def chat(self, messages: list[dict], max_tokens: int | None = None,
             temperature: float | None = None) -> str:
        if temperature is None:
            temperature = self.s.temperature
        limit = max_tokens or self.s.max_tokens
        for attempt in range(2):
            result = self._post("/chat/completions", self.s.llm_key, {
                "model": self.s.llm_model,
                "messages": messages,
                "temperature": temperature,
                "max_tokens": limit,
            })
            try:
                choice = result["choices"][0]
                content = (choice["message"].get("content") or "").strip()
            except (KeyError, IndexError, TypeError):
                raise LLMError("неожиданный формат ответа /chat/completions") from None
            truncated = choice.get("finish_reason") == "length"
            if content and not truncated:
                return content
            # Модель тратит часть лимита на рассуждение, поэтому ответ может оборваться
            # на полуслове или не начаться вовсе. Один раз повторяем с удвоенным лимитом.
            if truncated and attempt == 0:
                print(f"[llm] ответ оборван на {len(content)} символах, повтор с большим лимитом",
                      file=sys.stderr)
                limit *= 2
                continue
            if content:
                return drop_unfinished_sentence(content)
            break
        raise LLMError("модель вернула пустой ответ")

    def embed(self, texts: list[str], batch: int = 32) -> list[list[float]]:
        vectors = []
        for i in range(0, len(texts), batch):
            part = texts[i:i + batch]
            result = self._post("/embeddings", self.s.embed_key, {
                "model": self.s.emb_model,
                "input": part,
                "encoding_format": "float",
            })
            try:
                items = sorted(result["data"], key=lambda item: item.get("index", 0))
                got = [item["embedding"] for item in items]
            except (KeyError, TypeError):
                raise LLMError("неожиданный формат ответа /embeddings") from None
            if len(got) != len(part):
                raise LLMError("получены не все эмбеддинги")
            vectors.extend(got)
        return vectors

    def rerank(self, query: str, documents: list[str], top_n: int) -> list[int]:
        result = self._post("/rerank", self.s.rerank_key, {
            "model": self.s.reranker_model,
            "query": query,
            "documents": documents,
            "top_n": min(top_n, len(documents)),
        })
        try:
            items = result.get("results") or result.get("data") or []
            indices = [int(item["index"]) for item in items]
        except (KeyError, TypeError, ValueError):
            raise LLMError("неожиданный формат ответа /rerank") from None
        return [i for i in indices if 0 <= i < len(documents)]
