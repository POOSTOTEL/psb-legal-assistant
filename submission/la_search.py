"""Гибридный поиск: BM25 (всегда) + эмбеддинги bge-m3 (если доступен API).

Результаты двух поисков объединяются через Reciprocal Rank Fusion. Если
эмбеддер недоступен или вернул ошибку, поиск продолжает работать на BM25 —
это же позволяет разрабатывать и тестировать решение без доступа к моделям.
"""

from __future__ import annotations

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


class BM25:
    def __init__(self, corpus: list[list[str]], k1: float = 1.4, b: float = 0.6) -> None:
        self.k1, self.b = k1, b
        self.n = len(corpus)
        self.lengths = np.array([len(doc) for doc in corpus], dtype=np.float32)
        self.avg = float(self.lengths.mean()) if self.n else 1.0
        self.postings: dict[str, list[tuple[int, int]]] = defaultdict(list)
        for index, doc in enumerate(corpus):
            for term, freq in Counter(doc).items():
                self.postings[term].append((index, freq))
        self.idf = {
            term: math.log(1.0 + (self.n - len(posting) + 0.5) / (len(posting) + 0.5))
            for term, posting in self.postings.items()
        }

    def scores(self, query: list[str]) -> np.ndarray:
        result = np.zeros(self.n, dtype=np.float32)
        for term in set(query):
            posting = self.postings.get(term)
            if not posting:
                continue
            idf = self.idf[term]
            for index, freq in posting:
                norm = self.k1 * (1.0 - self.b + self.b * self.lengths[index] / self.avg)
                result[index] += idf * freq * (self.k1 + 1.0) / (freq + norm)
        return result


class HybridIndex:
    def __init__(self, documents: list[Document], chunks: list[Chunk]) -> None:
        self.docs = {doc.id: doc for doc in documents}
        self.chunks = chunks
        self.texts = [self.chunk_text(chunk) for chunk in chunks]
        self.bm25 = BM25([tokenize(self._index_text(c, t)) for c, t in zip(chunks, self.texts)])
        self.vectors: np.ndarray | None = None

    # ----------------------------------------------------------------- тексты

    def chunk_text(self, chunk: Chunk) -> str:
        return self.docs[chunk.doc_id].safe_text(chunk.start, chunk.end)

    def _index_text(self, chunk: Chunk, text: str) -> str:
        doc = self.docs[chunk.doc_id]
        # Название документа повторяется: «Альфа-Трейд», «А-08/2024» должны
        # находить все фрагменты нужного договора.
        return f"{doc.title} {doc.title} {doc.category} {doc.source_line} {text}"

    def embedding_text(self, index: int) -> str:
        doc = self.docs[self.chunks[index].doc_id]
        return f"{doc.title}\n{self.texts[index]}"[:2500]

    # ------------------------------------------------------------- эмбеддинги

    def build_embeddings(self, client, model: str) -> bool:
        """Считает эмбеддинги фрагментов; при повторном запуске берёт из кеша."""
        inputs = [self.embedding_text(i) for i in range(len(self.chunks))]
        digest = hashlib.sha1(("\n\x00".join(inputs) + model).encode("utf-8")).hexdigest()[:16]
        cache_paths = [
            os.path.join(os.path.dirname(os.path.abspath(__file__)), f"la_index_{digest}.npy"),
            os.path.join(tempfile.gettempdir(), f"la_index_{digest}.npy"),
        ]
        for path in cache_paths:
            if os.path.isfile(path):
                try:
                    vectors = np.load(path)
                    if vectors.shape[0] == len(inputs):
                        self.vectors = vectors
                        print(f"[search] эмбеддинги загружены из кеша ({path})", file=sys.stderr)
                        return True
                except (OSError, ValueError):
                    pass
        try:
            vectors = np.asarray(client.embed(inputs), dtype=np.float32)
        except Exception as exc:  # noqa: BLE001 — поиск обязан пережить любую ошибку API
            print(f"[search] эмбеддинги недоступны ({exc}); работаем на BM25", file=sys.stderr)
            return False
        self.vectors = _normalize(vectors)
        try:
            np.save(cache_paths[-1], self.vectors)
        except OSError:
            pass
        return True

    # ------------------------------------------------------------------ поиск

    def search(self, query: str, top: int, client=None) -> list[int]:
        """Возвращает индексы фрагментов, упорядоченные по убыванию релевантности."""
        bm25_scores = self.bm25.scores(tokenize(query))
        bm25_rank = [int(i) for i in np.argsort(-bm25_scores)[: top * 2] if bm25_scores[i] > 0]
        rankings = [bm25_rank]

        if self.vectors is not None and client is not None:
            try:
                q = _normalize(np.asarray(client.embed([query[:2500]]), dtype=np.float32))[0]
                sims = self.vectors @ q
                rankings.append([int(i) for i in np.argsort(-sims)[: top * 2]])
            except Exception as exc:  # noqa: BLE001
                print(f"[search] эмбеддинг запроса не получен ({exc})", file=sys.stderr)

        fused: dict[int, float] = defaultdict(float)
        for ranking in rankings:
            for position, index in enumerate(ranking):
                fused[index] += 1.0 / (RRF_K + position + 1)
        return sorted(fused, key=lambda i: (-fused[i], i))[:top]


def _normalize(matrix: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return matrix / norms
