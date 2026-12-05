"""
Retrieval helpers for SkyCity's local RAG knowledge base.

Why this module is separate from ingest.py:
- `ingest.py` runs occasionally when you add or update documents in `data/`.
- `rag.py` runs on every user question and only opens the persisted Chroma DB
  to fetch the most relevant chunks.
"""

from __future__ import annotations

import logging
import os
from pathlib import Path

from dotenv import load_dotenv
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_google_genai import GoogleGenerativeAIEmbeddings

load_dotenv()

logger = logging.getLogger("skycity.rag")

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
CHROMA_DIR = BASE_DIR / "chroma_db"
COLLECTION_NAME = "skycity_knowledge"

# Current stable text embedding model in the Gemini API (`text-embedding-004`
# and `embedding-001` are deprecated).
EMBEDDING_MODEL = "gemini-embedding-001"

# Minimum cosine similarity (1 - cosine_distance) required to keep a chunk.
# Chunks below this score are dropped so irrelevant queries don't pollute answers.
DEFAULT_SCORE_THRESHOLD = 0.60


def get_embeddings(task_type: str = "RETRIEVAL_QUERY") -> GoogleGenerativeAIEmbeddings:
    """Create a Google embedding client using GOOGLE_API_KEY from .env.

    Using separate task_type values ('RETRIEVAL_DOCUMENT' when indexing vs.
    'RETRIEVAL_QUERY' when searching) tunes Google's embeddings for asymmetric RAG.
    """
    api_key = os.getenv("GOOGLE_API_KEY")
    if not api_key:
        raise ValueError(
            "GOOGLE_API_KEY is missing. Copy .env.example to .env and set your Gemini API key."
        )
    return GoogleGenerativeAIEmbeddings(model=EMBEDDING_MODEL, task_type=task_type)


def get_vectorstore(
    task_type: str = "RETRIEVAL_QUERY",
    create_if_missing: bool = False,
) -> Chroma:
    """Open the persistent Chroma vector store at ./chroma_db."""
    if not create_if_missing and not CHROMA_DIR.exists():
        raise FileNotFoundError(
            "Knowledge base not found at ./chroma_db. Run 'python ingest.py' first."
        )

    return Chroma(
        collection_name=COLLECTION_NAME,
        embedding_function=get_embeddings(task_type=task_type),
        persist_directory=str(CHROMA_DIR),
        # Use cosine distance so similarity scores map cleanly to (1 - distance).
        collection_configuration={"hnsw": {"space": "cosine"}},
        create_collection_if_not_exists=create_if_missing,
    )


def format_source_tag(metadata: dict) -> str:
    """Format a chunk's metadata as a citation tag for the LLM prompt."""
    source = metadata.get("source", "unknown")
    page = metadata.get("page")
    if page is not None:
        return f"[source: {source}, p.{page}]"
    return f"[source: {source}]"


def format_source_chip(metadata: dict) -> str:
    """Format a short, readable source label for UI chips."""
    source = metadata.get("source", "unknown")
    page = metadata.get("page")
    if page is not None:
        return f"{source} (p.{page})"
    return str(source)


def retrieve(
    query: str,
    k: int = 4,
    score_threshold: float = DEFAULT_SCORE_THRESHOLD,
) -> list[Document]:
    """Retrieve up to `k` relevant chunks for `query` from Chroma.

    Drops chunks whose cosine similarity falls below `score_threshold` so
    off-topic or weakly matching passages are excluded.
    """
    cleaned_query = (query or "").strip()
    if not cleaned_query:
        return []

    try:
        vectorstore = get_vectorstore(task_type="RETRIEVAL_QUERY", create_if_missing=False)
    except Exception as exc:
        if "does not exist" in str(exc).lower() or isinstance(exc, FileNotFoundError):
            raise RuntimeError(
                "Knowledge base is not initialized yet. Run 'python ingest.py' first."
            ) from exc
        raise

    total_chunks = vectorstore._collection.count()
    if total_chunks == 0:
        raise RuntimeError(
            "Knowledge base is empty (0 chunks). Add files to data/ and run 'python ingest.py'."
        )

    # Fetch slightly more candidates before thresholding so we still get up to k good hits.
    fetch_k = min(max(k * 2, 8), total_chunks)
    docs_with_distances = vectorstore.similarity_search_with_score(cleaned_query, k=fetch_k)

    kept: list[Document] = []
    for doc, distance in docs_with_distances:
        similarity = round(1.0 - float(distance), 4)
        if similarity < score_threshold:
            logger.debug(
                "Dropped chunk from %s (similarity=%.4f < %.2f)",
                doc.metadata.get("source"),
                similarity,
                score_threshold,
            )
            continue

        enriched_meta = dict(doc.metadata)
        enriched_meta["score"] = similarity
        kept.append(Document(page_content=doc.page_content, metadata=enriched_meta))
        if len(kept) >= k:
            break

    logger.info(
        "Retrieved %d/%d chunks for query %r (threshold=%.2f)",
        len(kept),
        len(docs_with_distances),
        cleaned_query,
        score_threshold,
    )
    return kept
