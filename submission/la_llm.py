"""Клиент OpenAI-совместимого прокси платформы: генерация, эмбеддинги, реранкер.

Требования регламента: ключи только из окружения, не логировать их значения,
ограниченное число повторов с паузой при 429 / 5xx / сетевых тайм-аутах.
"""

from __future__ import annotations

import sys
import time

import httpx

from la_config import Settings

RETRY_STATUSES = {408, 409, 425, 429, 500, 502, 503, 504, 520, 522, 524, 529}


class LLMError(RuntimeError):
    pass


class ApiClient:
    def __init__(self, settings: Settings) -> None:
        self.s = settings
        # httpx.Client потокобезопасен, один экземпляр на весь прогон.
        self._http = httpx.Client(timeout=settings.request_timeout)

    @property
    def available(self) -> bool:
        return self.s.llm_available

    def close(self) -> None:
        self._http.close()

    # ------------------------------------------------------------ транспорт

    def _post(self, path: str, key: str, payload: dict) -> dict:
        if not self.s.api_base or not key:
            raise LLMError("не заданы LLM_BASE_URL / LLM_API_KEY")
        last = "неизвестная ошибка"
        for attempt in range(self.s.retries):
            try:
                response = self._http.post(
                    self.s.api_base + path,
                    headers={"Authorization": "Bearer " + key},
                    json=payload,
                )
                if response.status_code in RETRY_STATUSES:
                    last = f"HTTP {response.status_code}"
                else:
                    response.raise_for_status()
                    return response.json()
            except httpx.HTTPStatusError as exc:   # 4xx без смысла повторять
                raise LLMError(f"{path}: HTTP {exc.response.status_code}") from None
            except (httpx.TransportError, ValueError) as exc:
                last = type(exc).__name__
            if attempt + 1 < self.s.retries:
                pause = 2.0 * (attempt + 1) ** 2      # 2, 8, 18 секунд
                print(f"[llm] {path}: {last}, повтор через {pause:.0f} с", file=sys.stderr)
                time.sleep(pause)
        raise LLMError(f"{path}: {last} после {self.s.retries} попыток")

    # ------------------------------------------------------------- методы

    def chat(self, messages: list[dict], max_tokens: int | None = None,
             temperature: float | None = None) -> str:
        result = self._post("/chat/completions", self.s.llm_key, {
            "model": self.s.llm_model,
            "messages": messages,
            "temperature": self.s.temperature if temperature is None else temperature,
            "max_tokens": max_tokens or self.s.max_tokens,
        })
        try:
            content = result["choices"][0]["message"].get("content") or ""
        except (KeyError, IndexError, TypeError, AttributeError):
            raise LLMError("неожиданный формат ответа /chat/completions") from None
        if not isinstance(content, str) or not content.strip():
            raise LLMError("модель вернула пустой ответ")
        return content.strip()

    def embed(self, texts: list[str], batch: int = 32) -> list[list[float]]:
        vectors: list[list[float]] = []
        for i in range(0, len(texts), batch):
            part = texts[i:i + batch]
            result = self._post("/embeddings", self.s.embed_key, {
                "model": self.s.emb_model,
                "input": part,
                "encoding_format": "float",
            })
            try:
                items = sorted(result["data"], key=lambda item: int(item.get("index", 0)))
                got = [[float(x) for x in item["embedding"]] for item in items]
            except (KeyError, TypeError, ValueError):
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
            items = result.get("results", result.get("data", []))
            indices = [int(item["index"]) for item in items]
        except (KeyError, TypeError, ValueError, AttributeError):
            raise LLMError("неожиданный формат ответа /rerank") from None
        return [i for i in indices if 0 <= i < len(documents)]
