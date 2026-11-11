import sys
from dataclasses import replace
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "submission"))

from la_config import load_settings  # noqa: E402
from la_pipeline import Assistant  # noqa: E402

KB_PATH = ROOT / "data" / "knowledge-base.zip"


class FakeClient:
    """Заменяет API моделей: тесты не ходят в сеть."""

    available = True

    def __init__(self, reply: str = "Тестовый ответ (п. 3.1).\nФРАГМЕНТЫ: 1") -> None:
        self.reply = reply
        self.calls: list[list[dict]] = []

    def chat(self, messages, max_tokens=None, temperature=None):
        self.calls.append(messages)
        return self.reply

    def embed(self, texts, batch=32):
        raise RuntimeError("эмбеддинги в тестах отключены")

    def rerank(self, query, documents, top_n):
        raise RuntimeError("реранкер в тестах отключён")


@pytest.fixture(scope="session")
def settings():
    return replace(load_settings(), api_base="", llm_key="", use_embeddings=False,
                   use_reranker=False, self_check=False)


@pytest.fixture(scope="session")
def assistant(settings):
    """Ассистент без LLM: только загрузка базы и поиск BM25."""
    return Assistant(KB_PATH, settings)


@pytest.fixture()
def fake_assistant(settings):
    return Assistant(KB_PATH, settings, client=FakeClient())
