"""Веб-сервис юридического ассистента: API чата и просмотра документов.

Запуск для разработки (из корня проекта):
    .venv\\Scripts\\python -m uvicorn app.main:app --app-dir backend --reload --port 8000

Ядро (поиск, промпты, контроль достоверности) не дублируется — импортируется
из каталога submission/, того же кода, что уходит на автопроверку.
"""

from __future__ import annotations

import os
import sys
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

ROOT = Path(__file__).resolve().parents[2]
load_dotenv(ROOT / ".env")
sys.path.insert(0, os.getenv("CORE_DIR") or str(ROOT / "submission"))

from la_pipeline import Assistant  # noqa: E402

KB_PATH = Path(os.getenv("KB_PATH") or ROOT / "data" / "knowledge-base.zip")
STATIC_DIR = Path(os.getenv("STATIC_DIR") or ROOT / "frontend" / "dist")

state: dict[str, Assistant] = {}


@asynccontextmanager
async def lifespan(_: FastAPI):
    state["assistant"] = Assistant(KB_PATH)     # индекс строится один раз при старте
    yield
    state.clear()


app = FastAPI(title="Юридический ассистент", lifespan=lifespan)


def assistant() -> Assistant:
    return state["assistant"]


# ------------------------------------------------------------------- схемы

class Message(BaseModel):
    role: Literal["user", "assistant"]
    content: str = Field(max_length=20_000)


class ChatRequest(BaseModel):
    messages: list[Message] = Field(min_length=1, max_length=40)


class Span(BaseModel):
    start: int
    end: int


class Source(BaseModel):
    ref: int
    doc_id: str
    title: str
    category: str
    doc_status: str
    label: str
    cited: bool
    spans: list[Span]
    snippet: str


class ChatResponse(BaseModel):
    answer: str
    status: Literal["ok", "no_llm", "error"]
    sources: list[Source]
    timings: dict[str, float]


class DocumentInfo(BaseModel):
    id: str
    title: str
    category: str
    status: str
    chars: int
    has_injection: bool


class DocumentFull(DocumentInfo):
    text: str
    source_line: str
    injection_spans: list[Span]


def _info(doc) -> dict:
    return {"id": doc.id, "title": doc.title, "category": doc.category, "status": doc.status,
            "chars": len(doc.text), "has_injection": bool(doc.injection_spans)}


# --------------------------------------------------------------------- API

@app.get("/api/health")
def health() -> dict:
    a = assistant()
    return {
        "status": "ok",
        "documents": len(a.documents),
        "chunks": len(a.chunks),
        "llm": a.client.available,
        "embeddings": a.embeddings_ready,
        "model": a.s.llm_model if a.client.available else None,
    }


@app.get("/api/documents", response_model=list[DocumentInfo])
def list_documents() -> list[dict]:
    return [_info(doc) for doc in assistant().documents]


@app.get("/api/documents/{doc_id}", response_model=DocumentFull)
def get_document(doc_id: str) -> dict:
    doc = assistant().docs.get(doc_id)
    if doc is None:
        raise HTTPException(404, "Документ не найден")
    return {**_info(doc), "text": doc.text, "source_line": doc.source_line,
            "injection_spans": [{"start": s, "end": e} for s, e in doc.injection_spans]}


@app.post("/api/chat", response_model=ChatResponse)
async def chat(request: ChatRequest) -> dict:
    messages = [m.model_dump() for m in request.messages]
    if messages[-1]["role"] != "user":
        raise HTTPException(422, "Последнее сообщение должно быть от пользователя")
    result = await run_in_threadpool(assistant().answer, messages)
    return {"answer": result.answer, "status": result.status,
            "sources": result.sources, "timings": result.timings}


# ------------------------------------------------- раздача собранного фронтенда

if STATIC_DIR.is_dir():
    app.mount("/assets", StaticFiles(directory=STATIC_DIR / "assets"), name="assets")

    @app.get("/{path:path}", include_in_schema=False)
    def spa(path: str) -> FileResponse:
        target = (STATIC_DIR / path).resolve()
        if path and target.is_file() and STATIC_DIR.resolve() in target.parents:
            return FileResponse(target)
        return FileResponse(STATIC_DIR / "index.html")
