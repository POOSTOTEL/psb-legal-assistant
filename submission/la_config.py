from __future__ import annotations

import os
from dataclasses import dataclass


def env(name: str, default: str = "") -> str:
    value = os.getenv(name, "").strip()
    # платформа может подставить вместо пустого значения имя самой переменной
    if not value or value == name:
        return default
    return value


def env_first(*names: str, default: str = "") -> str:
    for name in names:
        value = env(name)
        if value:
            return value
    return default


def env_int(name: str, default: int) -> int:
    try:
        return int(env(name))
    except ValueError:
        return default


def env_float(name: str, default: float) -> float:
    try:
        return float(env(name))
    except ValueError:
        return default


def env_flag(name: str, default: bool) -> bool:
    value = env(name).lower()
    if not value:
        return default
    return value in ("1", "true", "yes", "on")


@dataclass(frozen=True)
class Settings:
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

    use_embeddings: bool
    use_reranker: bool
    self_check: bool
    votes: int   # сколько ответов модели сравнивается по каждому вопросу
    max_units: int
    context_chars: int
    time_budget_sec: int

    @property
    def llm_available(self) -> bool:
        return bool(self.api_base and self.llm_key)


def load_settings() -> Settings:
    llm_key = env_first("LLM_API_KEY", "OPENAI_API_KEY")
    temperature = env_float("TEMPERATURE", 0.0)
    return Settings(
        api_base=env_first("LLM_BASE_URL", "OPENAI_BASE_URL", "BASE_URL").rstrip("/"),
        llm_key=llm_key,
        embed_key=env("EMBEDDER_API_KEY") or llm_key,
        rerank_key=env("RERANKER_API_KEY") or llm_key,
        llm_model=env_first("LLM_MODEL", "OPENAI_MODEL", "GEN_MODEL",
                            default="deepseek/deepseek-v4.1-flash"),
        emb_model=env("EMB_MODEL", "baai/bge-m3"),
        reranker_model=env("RERANKER_MODEL", "cohere/rerank-5-fast"),
        temperature=temperature if 0 <= temperature <= 2 else 0.0,
        # часть лимита уходит на рассуждение модели, при меньшем значении ответы обрываются
        max_tokens=min(8192, max(2048, env_int("MAX_TOKENS", 2048))),
        max_workers=min(16, max(1, env_int("MAX_WORKERS", 8))),
        use_embeddings=env_flag("LA_USE_EMBEDDINGS", True),
        use_reranker=env_flag("LA_USE_RERANKER", True),
        self_check=env_flag("LA_SELF_CHECK", False),
        votes=max(1, env_int("LA_VOTES", 3)),
        max_units=max(1, env_int("LA_MAX_UNITS", 5)),
        context_chars=env_int("LA_CONTEXT_CHARS", 30000),
        # лимит платформы 20 минут, оставляем запас на запись файла
        time_budget_sec=env_int("LA_TIME_BUDGET_SEC", 17 * 60),
    )
