"""
Ingest local documents (.pdf, .txt, .md) from data/ into ChromaDB (./chroma_db).

Pipeline steps:
1. Load documents from data/ with source, page (for PDFs), and city/state metadata.
2. Split them into overlapping chunks (800 chars, 150 overlap) so each chunk fits
   cleanly in context without losing sentence boundaries.
3. Embed chunks with Google's Gemini embedding model and upsert into ChromaDB
   using deterministic IDs so re-running never creates duplicate chunks.
"""

from __future__ import annotations

import logging
from collections import defaultdict
from pathlib import Path

from dotenv import load_dotenv
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pypdf import PdfReader

from rag import DATA_DIR, get_vectorstore

load_dotenv()

logger = logging.getLogger("skycity.ingest")

SUPPORTED_EXTENSIONS = {".pdf", ".txt", ".md"}
CHUNK_SIZE = 800
CHUNK_OVERLAP = 150
UPSERT_BATCH_SIZE = 50


def derive_location(file_path: Path) -> str:
    """Infer a readable city/state name from the filename (e.g., 'vadodara.md' -> 'Vadodara')."""
    stem = file_path.stem.replace("_", " ").replace("-", " ").strip()
    return " ".join(part.capitalize() for part in stem.split()) or "Unknown"


def load_single_file(file_path: Path, base_dir: Path = DATA_DIR) -> list[Document]:
    """Load one .pdf, .txt, or .md file into LangChain Document objects."""
    rel_source = file_path.relative_to(base_dir).as_posix()
    location = derive_location(file_path)
    ext = file_path.suffix.lower()
    docs: list[Document] = []

    if ext == ".pdf":
        reader = PdfReader(str(file_path))
        for page_num, page in enumerate(reader.pages, start=1):
            text = (page.extract_text() or "").strip()
            if not text:
                continue
            docs.append(
                Document(
                    page_content=text,
                    metadata={
                        "source": rel_source,
                        "page": page_num,
                        "location": location,
                    },
                )
            )
    elif ext in {".txt", ".md"}:
        text = file_path.read_text(encoding="utf-8", errors="replace").strip()
        if text:
            # Omit `page` for non-PDFs because Chroma rejects None metadata values.
            docs.append(
                Document(
                    page_content=text,
                    metadata={
                        "source": rel_source,
                        "location": location,
                    },
                )
            )

    return docs


def load_documents(data_dir: Path = DATA_DIR) -> tuple[list[Document], int]:
    """Load all supported files in `data_dir` and return (documents, file_count)."""
    if not data_dir.exists():
        data_dir.mkdir(parents=True, exist_ok=True)
        return [], 0

    all_docs: list[Document] = []
    file_count = 0

    for path in sorted(data_dir.rglob("*")):
        if not path.is_file() or path.name.startswith("."):
            continue
        if path.suffix.lower() not in SUPPORTED_EXTENSIONS:
            logger.debug("Skipping unsupported file: %s", path.name)
            continue

        try:
            file_docs = load_single_file(path, base_dir=data_dir)
        except Exception as exc:
            logger.warning("Failed to read %s: %s", path.name, exc)
            continue

        if not file_docs:
            logger.warning("No readable text found in %s; skipping.", path.name)
            continue

        file_count += 1
        all_docs.extend(file_docs)

    return all_docs, file_count


def split_documents(
    docs: list[Document],
    chunk_size: int = CHUNK_SIZE,
    chunk_overlap: int = CHUNK_OVERLAP,
) -> list[Document]:
    """Split documents into overlapping chunks while preserving metadata."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )
    return splitter.split_documents(docs)


def build_chunk_ids(chunks: list[Document]) -> list[str]:
    """Create deterministic IDs per source & page so re-ingestion updates instead of duplicating."""
    counters: dict[tuple[str, int], int] = defaultdict(int)
    ids: list[str] = []
    for chunk in chunks:
        source = str(chunk.metadata.get("source", "unknown"))
        page = int(chunk.metadata.get("page") or 0)
        idx = counters[(source, page)]
        counters[(source, page)] += 1
        ids.append(f"{source}::p{page}::c{idx}")
    return ids


def ingest_documents(data_dir: Path = DATA_DIR) -> dict[str, int]:
    """Run the full load -> split -> embed -> store pipeline and return summary counts."""
    docs, file_count = load_documents(data_dir=data_dir)
    if not docs:
        logger.warning("No documents found in %s.", data_dir)
        return {"files": 0, "documents": 0, "chunks": 0}

    chunks = split_documents(docs)
    chunk_ids = build_chunk_ids(chunks)

    # Verify API key & open Chroma before making changes.
    vectorstore = get_vectorstore(task_type="RETRIEVAL_DOCUMENT", create_if_missing=True)

    # Remove chunks from files that were deleted or shrank since the last run.
    existing = vectorstore.get(include=[])
    existing_ids = set(existing.get("ids", []))
    stale_ids = sorted(existing_ids - set(chunk_ids))
    if stale_ids:
        vectorstore.delete(ids=stale_ids)
        logger.info("Removed %d stale chunks from ChromaDB.", len(stale_ids))

    for start in range(0, len(chunks), UPSERT_BATCH_SIZE):
        batch_chunks = chunks[start : start + UPSERT_BATCH_SIZE]
        batch_ids = chunk_ids[start : start + UPSERT_BATCH_SIZE]
        vectorstore.add_documents(batch_chunks, ids=batch_ids)

    logger.info(
        "Indexed %d files (%d document entries) into %d chunks.",
        file_count,
        len(docs),
        len(chunks),
    )
    return {"files": file_count, "documents": len(docs), "chunks": len(chunks)}


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(levelname)s [%(name)s] %(message)s",
    )
    try:
        stats = ingest_documents()
    except Exception as exc:
        print(f"Ingestion failed: {exc}")
        raise SystemExit(1) from exc

    if stats["documents"] == 0:
        print(
            f"No .pdf, .txt, or .md documents found in {DATA_DIR}. "
            "Add files there and run ingest.py again."
        )
        return

    print(
        f"Ingestion complete: {stats['documents']} documents "
        f"(from {stats['files']} files) indexed into {stats['chunks']} chunks in ./chroma_db."
    )


if __name__ == "__main__":
    main()
