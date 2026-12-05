"""
FastAPI backend for SkyCity.

Serves the static web UI from ./static and exposes POST /api/chat.
Unlike CLI mode in Agents.py, web mode disables the terminal `input()` tool
approval middleware so API requests never block waiting on stdin.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Literal

from fastapi import FastAPI, File, Request, UploadFile
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
import uvicorn

from Agents import build_agent, extract_text, extract_turn_rag_data
from ingest import SUPPORTED_EXTENSIONS, ingest_documents
from rag import DATA_DIR

logging.basicConfig(
    level=logging.INFO,
    format="%(levelname)s [%(name)s] %(message)s",
)
logger = logging.getLogger("skycity.server")

BASE_DIR = Path(__file__).resolve().parent
STATIC_DIR = BASE_DIR / "static"

app = FastAPI(title="SkyCity AI Assistant")

# Lazily initialized on first chat request so missing API keys surface cleanly as JSON errors.
_web_agent = None


def get_web_agent():
    """Return a cached auto-approved LangChain agent for web requests."""
    global _web_agent
    if _web_agent is None:
        _web_agent = build_agent(require_approval=False)
    return _web_agent


class ChatMessage(BaseModel):
    role: Literal["user", "assistant"]
    content: str


class ChatRequest(BaseModel):
    messages: list[ChatMessage] = []


@app.exception_handler(RequestValidationError)
async def validation_error_handler(_request: Request, exc: RequestValidationError):
    return JSONResponse(
        status_code=400,
        content={"error": "Invalid request payload.", "detail": exc.errors()},
    )


@app.get("/api/health")
def health():
    return {"status": "ok"}


@app.post("/api/chat")
def chat(payload: ChatRequest):
    """Process chat history and return {reply, sources, chunks}."""
    if not payload.messages:
        return JSONResponse(status_code=400, content={"error": "No message received."})

    try:
        agent_instance = get_web_agent()
        result = agent_instance.invoke(
            {"messages": [msg.model_dump() for msg in payload.messages]}
        )
        reply = extract_text(result["messages"][-1].content)
        sources, chunks = extract_turn_rag_data(result["messages"], reply_text=reply)
        return {"reply": reply, "sources": sources, "chunks": chunks}
    except ValueError as exc:
        logger.warning("Configuration error in /api/chat: %s", exc)
        return JSONResponse(status_code=500, content={"error": str(exc)})
    except Exception as exc:
        logger.exception("Unhandled error in /api/chat")
        return JSONResponse(status_code=500, content={"error": str(exc)})


MAX_UPLOAD_BYTES = 10 * 1024 * 1024  # 10 MB limit for uploaded knowledge files


@app.post("/api/upload")
async def upload_document(file: UploadFile = File(...)):
    """Save an uploaded .pdf, .txt, or .md file into data/ and re-run ingestion."""
    safe_name = Path(file.filename or "").name
    if not safe_name or safe_name.startswith("."):
        return JSONResponse(status_code=400, content={"error": "Please choose a valid file."})

    if Path(safe_name).suffix.lower() not in SUPPORTED_EXTENSIONS:
        return JSONResponse(
            status_code=400,
            content={"error": "Unsupported file type. Upload a .pdf, .txt, or .md file."},
        )

    content = await file.read()
    if not content:
        return JSONResponse(status_code=400, content={"error": "Uploaded file is empty."})
    if len(content) > MAX_UPLOAD_BYTES:
        return JSONResponse(status_code=400, content={"error": "File exceeds 10 MB limit."})

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    target_path = DATA_DIR / safe_name
    target_path.write_bytes(content)

    try:
        stats = ingest_documents(DATA_DIR)
    except Exception as exc:
        logger.exception("Ingestion failed after uploading %s", safe_name)
        return JSONResponse(status_code=500, content={"error": f"Saved file, but ingestion failed: {exc}"})

    if stats["chunks"] == 0:
        return JSONResponse(
            status_code=400,
            content={"error": f"Saved '{safe_name}', but no readable text was extracted."},
        )

    return {
        "filename": safe_name,
        "files": stats["files"],
        "documents": stats["documents"],
        "chunks": stats["chunks"],
        "message": (
            f"Added '{safe_name}' to data/ and indexed {stats['chunks']} chunks "
            f"across {stats['files']} files."
        ),
    }


# Mount static files after API routes so /api/* endpoints always take precedence.
app.mount("/", StaticFiles(directory=str(STATIC_DIR), html=True), name="static")


if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=5000)
