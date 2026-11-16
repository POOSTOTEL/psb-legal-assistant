"""Гибридный поиск: BM25 плюс эмбеддинги, результаты склеиваются через RRF.

Если эмбеддер недоступен, остается один BM25.
"""

from __future__ import annotations

import glob
import hashlib
import math
import os
import sys
import tempfile
from collections import Counter, defaultdict

import numpy as np

from la_kb import Chunk, Document
from la_text import tokenize

RRF_K = 60
EMBED_TEXT_CHARS = 2500
SAME_MODEL_COSINE = 0.9   # ниже этого готовый индекс считаем построенным другой моделью


class BM25:
    def __init__(self, corpus: list[list[str]], k1: float = 1.4, b: float = 0.6):
        self.k1 = k1
        self.b = b
        self.n = len(corpus)
        self.lengths = np.array([len(doc) for doc in corpus], dtype=np.float32)
        self.avg_len = float(self.lengths.mean()) if self.n else 1.0
        self.postings = defaultdict(list)
        for index, doc in enumerate(corpus):
            for term, freq in Counter(doc).items():
                self.postings[term].append((index, freq))
        self.idf = {}
        for term, posting in self.postings.items():
            df = len(posting)
            self.idf[term] = math.log(1 + (self.n - df + 0.5) / (df + 0.5))

    def scores(self, query: list[str]) -> np.ndarray:
        result = np.zeros(self.n, dtype=np.float32)
        for term in set(query):
            if term not in self.postings:
                continue
            idf = self.idf[term]
            for index, freq in self.postings[term]:
                norm = self.k1 * (1 - self.b + self.b * self.lengths[index] / self.avg_len)
                result[index] += idf * freq * (self.k1 + 1) / (freq + norm)
        return result


def as_matrix(vectors, rows: int) -> np.ndarray:
    matrix = np.asarray(vectors, dtype=np.float32)
    if matrix.ndim != 2 or matrix.shape[0] != rows or not np.isfinite(matrix).all():
        raise ValueError(f"неожиданная форма эмбеддингов: {matrix.shape}")
    return matrix


def normalize_rows(matrix: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return matrix / norms


class HybridIndex:
    def __init__(self, documents: list[Document], chunks: list[Chunk]):
        self.docs = {doc.id: doc for doc in documents}
        self.chunks = chunks
        self.texts = [self.docs[c.doc_id].safe_text(c.start, c.end) for c in chunks]
        self.bm25 = BM25([tokenize(self.index_text(i)) for i in range(len(chunks))])
        self.vectors = None

    def index_text(self, i: int) -> str:
        doc = self.docs[self.chunks[i].doc_id]
        # название дважды, чтобы по номеру договора или контрагенту находились все его фрагменты
        return f"{doc.title} {doc.title} {doc.category} {doc.source_line} {self.texts[i]}"

    def embedding_text(self, i: int) -> str:
        doc = self.docs[self.chunks[i].doc_id]
        return f"{doc.title}\n{self.texts[i]}"[:EMBED_TEXT_CHARS]

    def build_embeddings(self, client, model: str, api_base: str = "") -> bool:
        inputs = [self.embedding_text(i) for i in range(len(self.chunks))]
        # База знаний не меняется, поэтому индекс можно посчитать заранее и положить рядом
        # с модулями: тогда прогон не зависит от того, ответит ли эмбеддер на старте.
        # В ключе тексты и имя модели без поставщика ("baai/bge-m3" и "bge-m3" - одно и то же).
        key = "\n\x00".join(inputs) + model.lower().rsplit("/", 1)[-1]
        digest = hashlib.sha1(key.encode("utf-8")).hexdigest()[:16]
        name = f"la_index_{digest}.npy"
        here = os.path.dirname(os.path.abspath(__file__))
        tmp_path = os.path.join(tempfile.gettempdir(), name)
        candidates = [os.path.join(here, name), tmp_path]
        # платформа может назвать ту же модель иначе: тогда пробуем приложенный индекс,
        # но только если сверка с эмбеддером прошла
        candidates += sorted(set(glob.glob(os.path.join(here, "la_index_*.npy"))) - set(candidates))
        for position, path in enumerate(candidates):
            if not os.path.isfile(path):
                continue
            try:
                vectors = as_matrix(np.load(path), len(inputs))
            except (OSError, ValueError):
                continue
            if not self.same_model(client, inputs[0], vectors[0], strict=position > 1):
                print(f"[search] индекс {path} построен другой моделью, считаю заново",
                      file=sys.stderr)
                continue
            self.vectors = vectors
            print(f"[search] эмбеддинги взяты из {path}", file=sys.stderr)
            return True

        try:
            self.vectors = normalize_rows(as_matrix(client.embed(inputs), len(inputs)))
        except Exception as exc:
            print(f"[search] эмбеддинги недоступны ({exc}), остается BM25", file=sys.stderr)
            return False
        try:
            np.save(tmp_path, self.vectors)
        except OSError:
            pass
        return True

    @staticmethod
    def same_model(client, text: str, stored: np.ndarray, strict: bool = False) -> bool:
        """Сверяет готовый вектор первого куска с тем, что эмбеддер отдает сейчас.

        Если эмбеддер не ответил, индекс с совпавшим именем оставляем: проверить нечем,
        а без него поиск хуже. Индекс с чужим именем (strict) без сверки не берем.
        """
        try:
            fresh = normalize_rows(as_matrix(client.embed([text]), 1))[0]
        except Exception as exc:
            print(f"[search] не удалось сверить готовый индекс ({exc})", file=sys.stderr)
            return not strict
        if fresh.shape != stored.shape:
            return False
        return float(fresh @ stored) >= SAME_MODEL_COSINE

    def search(self, query: str, top: int, client=None) -> list[int]:
        scores = self.bm25.scores(tokenize(query))
        rankings = [[int(i) for i in np.argsort(-scores)[:top * 2] if scores[i] > 0]]

        vectors = self.vectors   # другой поток может отключить векторы, пока идет запрос
        if vectors is not None and client is not None:
            embed = getattr(client, "embed_query", None) or (lambda text: client.embed([text]))
            try:
                q = as_matrix(embed(query[:EMBED_TEXT_CHARS]), 1)
            except Exception as exc:
                print(f"[search] не получили эмбеддинг запроса ({exc})", file=sys.stderr)
                q = None
            if q is not None and q.shape[1] != vectors.shape[1]:
                print("[search] размерность индекса не совпадает с эмбеддером, отключаю векторы",
                      file=sys.stderr)
                self.vectors = None
            elif q is not None:
                sims = vectors @ normalize_rows(q)[0]
                rankings.append([int(i) for i in np.argsort(-sims)[:top * 2]])

        fused = defaultdict(float)
        for ranking in rankings:
            for position, index in enumerate(ranking):
                fused[index] += 1 / (RRF_K + position + 1)
        return sorted(fused, key=lambda i: (-fused[i], i))[:top]
