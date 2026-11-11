"""Локальная заглушка API платформы — чтобы проверять solution.py без доступа к моделям.

Отдаёт /chat/completions, /embeddings и /rerank в формате OpenAI-совместимого
прокси. Ответы бессмысленные: заглушка проверяет только «сантехнику» — формат
запросов, повторы, сборку submission.csv, укладывание в лимит времени.

Запуск (из корня проекта):
    .venv\\Scripts\\python -m uvicorn mock_llm:app --app-dir scripts --port 8001
Затем в другом терминале:
    $env:LLM_BASE_URL="http://127.0.0.1:8001"; $env:LLM_API_KEY="test"
    .venv\\Scripts\\python submission\\solution.py
"""

from __future__ import annotations

import hashlib
import random

from fastapi import FastAPI, Request

app = FastAPI(title="Mock LLM proxy")


@app.post("/chat/completions")
async def chat(request: Request) -> dict:
    body = await request.json()
    prompt = body["messages"][-1]["content"]
    question = prompt.split("<вопрос>")[-1].split("</вопрос>")[0].strip()
    answer = (f"[заглушка] Вопрос получен: «{question[:80]}». "
              "Настоящий ответ появится после подключения модели.\nФРАГМЕНТЫ: 1")
    return {"choices": [{"message": {"role": "assistant", "content": answer}}]}


@app.post("/embeddings")
async def embeddings(request: Request) -> dict:
    body = await request.json()
    data = []
    for index, text in enumerate(body["input"]):
        seed = int(hashlib.sha1(text.encode("utf-8")).hexdigest()[:8], 16)
        rng = random.Random(seed)
        data.append({"index": index, "embedding": [rng.uniform(-1, 1) for _ in range(64)]})
    return {"data": data}


@app.post("/rerank")
async def rerank(request: Request) -> dict:
    body = await request.json()
    top_n = min(body.get("top_n", 5), len(body["documents"]))
    return {"results": [{"index": i, "relevance_score": 1.0 - i * 0.01} for i in range(top_n)]}
