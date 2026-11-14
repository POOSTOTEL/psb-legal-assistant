import sys
from dataclasses import replace
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "submission"))

from la_config import load_settings
from la_pipeline import Assistant

KB_PATH = ROOT / "data" / "knowledge-base.zip"


class FakeClient:
    available = True

    def __init__(self, reply="Тестовый ответ (п. 3.1).\nФРАГМЕНТЫ: 1"):
        self.reply = reply
        self.calls = []

    def chat(self, messages, max_tokens=None, temperature=None):
        self.calls.append(messages)
        return self.reply

    def embed(self, texts, batch=32):
        raise RuntimeError("no embeddings in tests")

    def rerank(self, query, documents, top_n):
        raise RuntimeError("no reranker in tests")


@pytest.fixture(scope="session")
def settings():
    return replace(load_settings(), api_base="", llm_key="",
                   use_embeddings=False, use_reranker=False, self_check=False, votes=1)


@pytest.fixture(scope="session")
def assistant(settings):
    return Assistant(KB_PATH, settings)


@pytest.fixture()
def fake_assistant(settings):
    return Assistant(KB_PATH, settings, client=FakeClient())
