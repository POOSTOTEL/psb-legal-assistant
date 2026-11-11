"""Настройки ассистента. Всё читается из переменных окружения.

Имена переменных платформы (LLM_BASE_URL, LLM_API_KEY, LLM_MODEL, ...) заданы
Техническим регламентом. Собственные настройки решения имеют префикс LA_.
"""

from __future__ import annotations

import os
from dataclasses import dataclass


def env(name: str, default: str = "") -> str:
    value = os.getenv(name, "").strip()
    # Платформа может подставить вместо пустого значения имя самой переменной.
    return default if not value or value == name else value


def env_first(*names: str, default: str = "") -> str:
    for name in names:
        value = env(name)
        if value:
            return value
    return default


def env_int(name: str, default: int, low: int, high: int) -> int:
    try:
        return max(low, min(high, int(env(name))))
    except ValueError:
        return default


def env_float(name: str, default: float, low: float = 0.0, high: float = 2.0) -> float:
    try:
        return max(low, min(high, float(env(name))))
    except ValueError:
        return default


def env_bool(name: str, default: bool) -> bool:
    value = env(name).lower()
    if not value:
        return default
    return value in {"1", "true", "yes", "on", "да"}


@dataclass(frozen=True)
class Settings:
    # --- доступ к моделям (значения подставляет платформа) ---
    api_base: str
    llm_key: str
    embed_key: str
    rerank_key: str
    llm_model: str
    emb_model: str
    reranker_model: str
    temperature: float
    max_tokens: int
    max_workers: int

    # --- поиск ---
    use_embeddings: bool      # векторный поиск через /embeddings
    use_reranker: bool        # реранжирование через /rerank
    candidates: int           # сколько фрагментов отдаёт гибридный поиск
    rerank_top: int           # сколько фрагментов остаётся после реранкера
    max_units: int            # максимум блоков контекста в промпте
    context_chars: int        # бюджет контекста в символах
    full_doc_chars: int       # документ короче этого порога передаётся целиком
    law_chunk_chars: int      # целевой размер фрагмента закона
    doc_chunk_chars: int      # целевой размер фрагмента документа компании

    # --- контроль достоверности ---
    self_check: bool          # второй проход LLM: проверка ответа по контексту

    # --- устойчивость ---
    request_timeout: float
    retries: int
    time_budget_sec: int      # общий бюджет solution.py (лимит платформы 20 минут)

    @property
    def llm_available(self) -> bool:
        return bool(self.api_base and self.llm_key)


def load_settings() -> Settings:
    llm_key = env_first("LLM_API_KEY", "OPENAI_API_KEY")
    return Settings(
        api_base=env_first("LLM_BASE_URL", "OPENAI_BASE_URL", "BASE_URL").rstrip("/"),
        llm_key=llm_key,
        embed_key=env("EMBEDDER_API_KEY") or llm_key,
        rerank_key=env("RERANKER_API_KEY") or llm_key,
        llm_model=env_first("LLM_MODEL", "OPENAI_MODEL", "GEN_MODEL",
                            default="deepseek/deepseek-v4.1-flash"),
        emb_model=env("EMB_MODEL", "baai/bge-m3"),
        reranker_model=env("RERANKER_MODEL", "cohere/rerank-5-fast"),
        temperature=env_float("TEMPERATURE", 0.0),
        max_tokens=env_int("MAX_TOKENS", 1024, 256, 8192),
        max_workers=env_int("MAX_WORKERS", 4, 1, 16),
        use_embeddings=env_bool("LA_USE_EMBEDDINGS", True),
        use_reranker=env_bool("LA_USE_RERANKER", True),
        candidates=env_int("LA_CANDIDATES", 24, 4, 100),
        rerank_top=env_int("LA_RERANK_TOP", 10, 1, 50),
        max_units=env_int("LA_MAX_UNITS", 5, 1, 30),
        context_chars=env_int("LA_CONTEXT_CHARS", 16000, 2000, 200000),
        full_doc_chars=env_int("LA_FULL_DOC_CHARS", 7000, 0, 100000),
        law_chunk_chars=env_int("LA_LAW_CHUNK_CHARS", 1400, 200, 10000),
        doc_chunk_chars=env_int("LA_DOC_CHUNK_CHARS", 600, 100, 10000),
        self_check=env_bool("LA_SELF_CHECK", False),
        request_timeout=env_float("LA_REQUEST_TIMEOUT", 90.0, 5.0, 600.0),
        retries=env_int("LA_RETRIES", 3, 1, 6),
        time_budget_sec=env_int("LA_TIME_BUDGET_SEC", 17 * 60, 30, 20 * 60),
    )
