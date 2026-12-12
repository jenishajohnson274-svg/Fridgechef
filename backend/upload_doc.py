"""CLI helper to upload an internship PDF or DOCX document into the FridgeChef RAG knowledge base."""

import argparse
from pathlib import Path
import sys

import httpx

from rag.chunker import chunk_segments
from rag.config import RagConfig
from rag.embeddings import EmbeddingGenerator
from rag.extractor import extract_document
from rag.upload import save_uploaded_document
from rag.vector_store import VectorStore


def upload_via_api(file_path: Path, api_url: str) -> None:
    endpoint = f"{api_url.rstrip('/')}/rag/upload"
    with file_path.open("rb") as fh:
        files = {"file": (file_path.name, fh, "application/octet-stream")}
        resp = httpx.post(endpoint, files=files, timeout=120.0)
    if resp.status_code >= 400:
        raise RuntimeError(f"Upload failed ({resp.status_code}): {resp.text}")
    print(resp.json())


def upload_directly_to_store(file_path: Path) -> None:
    config = RagConfig.from_env()
    saved_path = save_uploaded_document(file_path.name, file_path.read_bytes(), config.upload_dir)
    segments = extract_document(saved_path)
    chunks = chunk_segments(segments)
    embedder = EmbeddingGenerator(
        provider=config.embedding_provider,
        gemini_api_key=config.gemini_api_key,
        gemini_model=config.gemini_embedding_model,
    )
    embeddings = embedder.embed_texts([c.text for c in chunks])
    pages = [s.page for s in segments if s.page is not None]
    page_count = max(pages) if pages else None
    store = VectorStore(storage_dir=config.storage_dir)
    status = store.replace_document(
        chunks=chunks,
        embeddings=embeddings,
        filename=saved_path.name,
        page_count=page_count,
    )
    print(status.to_dict())


def main() -> int:
    parser = argparse.ArgumentParser(description="Upload an internship PDF or DOCX to FridgeChef RAG.")
    parser.add_argument("file", type=Path, help="Path to the internship .pdf or .docx file")
    parser.add_argument(
        "--url",
        default="http://127.0.0.1:8000",
        help="Running FastAPI backend URL (default: http://127.0.0.1:8000)",
    )
    parser.add_argument(
        "--local",
        action="store_true",
        help="Index directly into backend/rag_store without calling a running server",
    )
    args = parser.parse_args()

    if not args.file.exists():
        print(f"File not found: {args.file}", file=sys.stderr)
        return 1

    if args.local:
        upload_directly_to_store(args.file)
    else:
        upload_via_api(args.file, args.url)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
