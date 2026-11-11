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
# ядро общее с сабмитом и лежит плоскими модулями в submission/
sys.path.insert(0, str(ROOT / "submission"))

from la_pipeline import Assistant

KB_PATH = Path(os.getenv("KB_PATH") or ROOT / "data" / "knowledge-base.zip")
STATIC_DIR = Path(os.getenv("STATIC_DIR") or ROOT / "frontend" / "dist")
HISTORY_LIMIT = 20

state = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    state["assistant"] = Assistant(KB_PATH)
    yield
    state.clear()


app = FastAPI(title="Юридический ассистент", lifespan=lifespan)


class Message(BaseModel):
    role: Literal["user", "assistant"]
    content: str = Field(max_length=20_000)


class ChatRequest(BaseModel):
    messages: list[Message] = Field(min_length=1)


def doc_info(doc):
    return {
        "id": doc.id,
        "title": doc.title,
        "category": doc.category,
        "status": doc.status,
        "has_injection": bool(doc.injection_spans),
    }


@app.get("/api/health")
def health():
    assistant = state["assistant"]
    llm = assistant.client.available
    return {
        "documents": len(assistant.documents),
        "llm": llm,
        "embeddings": assistant.embeddings_ready,
        "model": assistant.s.llm_model if llm else None,
    }


@app.get("/api/documents")
def list_documents():
    return [doc_info(doc) for doc in state["assistant"].documents]


@app.get("/api/documents/{doc_id}")
def get_document(doc_id: str):
    doc = state["assistant"].docs.get(doc_id)
    if doc is None:
        raise HTTPException(404, "Документ не найден")
    info = doc_info(doc)
    info["text"] = doc.text
    info["injection_spans"] = [{"start": s, "end": e} for s, e in doc.injection_spans]
    return info


@app.post("/api/chat")
async def chat(request: ChatRequest):
    messages = [m.model_dump() for m in request.messages[-HISTORY_LIMIT:]]
    if messages[-1]["role"] != "user":
        raise HTTPException(422, "Последнее сообщение должно быть от пользователя")
    result = await run_in_threadpool(state["assistant"].answer, messages)
    return {"answer": result.answer, "status": result.status, "sources": result.sources}


if STATIC_DIR.is_dir():
    app.mount("/assets", StaticFiles(directory=STATIC_DIR / "assets"), name="assets")

    @app.get("/{path:path}", include_in_schema=False)
    def spa(path: str):
        target = (STATIC_DIR / path).resolve()
        if path and target.is_file() and STATIC_DIR.resolve() in target.parents:
            return FileResponse(target)
        return FileResponse(STATIC_DIR / "index.html")
