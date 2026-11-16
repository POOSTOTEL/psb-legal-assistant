"""Заглушка API моделей: чат, эмбеддинги и реранкер без ключей.

Ответы бессмысленные, проверяется только формат запросов и сборка submission.csv.

    python -m uvicorn mock_llm:app --app-dir scripts --port 8001

и в другом терминале LLM_BASE_URL=http://127.0.0.1:8001, LLM_API_KEY=test.
"""

import hashlib
import random

from fastapi import FastAPI, Request

app = FastAPI()


@app.post("/chat/completions")
async def chat(request: Request):
    body = await request.json()
    prompt = body["messages"][-1]["content"]
    question = prompt.split("<вопрос>")[-1].split("</вопрос>")[0].strip()
    answer = f"[заглушка] {question[:80]}\nФРАГМЕНТЫ: 1"
    return {"choices": [{"message": {"role": "assistant", "content": answer}}]}


@app.post("/embeddings")
async def embeddings(request: Request):
    body = await request.json()
    data = []
    for index, text in enumerate(body["input"]):
        seed = int(hashlib.sha1(text.encode("utf-8")).hexdigest()[:8], 16)
        rng = random.Random(seed)
        data.append({"index": index, "embedding": [rng.uniform(-1, 1) for _ in range(64)]})
    return {"data": data}


@app.post("/rerank")
async def rerank(request: Request):
    body = await request.json()
    top_n = min(body.get("top_n", 5), len(body["documents"]))
    return {"results": [{"index": i, "relevance_score": 1 - i * 0.01} for i in range(top_n)]}
