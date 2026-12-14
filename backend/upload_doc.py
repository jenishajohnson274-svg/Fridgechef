"""CLI helper to ingest the FridgeChef DOCX knowledge base into the RAG vector store."""

import argparse
from pathlib import Path
import sys

import httpx

from rag.config import DEFAULT_KB_PATH
from rag.router import RagServiceContainer


def ingest_via_api(file_path: Path | None, api_url: str) -> None:
    endpoint = f"{api_url.rstrip('/')}/ingest"
    if file_path is not None:
        with file_path.open("rb") as fh:
            files = {"file": (file_path.name, fh, "application/octet-stream")}
            resp = httpx.post(endpoint, files=files, timeout=120.0)
    else:
        resp = httpx.post(endpoint, timeout=120.0)

    if resp.status_code >= 400:
        raise RuntimeError(f"Ingest failed ({resp.status_code}): {resp.text}")
    print(resp.json())


def ingest_locally(file_path: Path) -> None:
    container = RagServiceContainer()
    status = container.ingest_file(file_path)
    print(status.to_dict())


def main() -> int:
    parser = argparse.ArgumentParser(description="Ingest FridgeChef knowledge document into ChromaDB.")
    parser.add_argument(
        "file",
        nargs="?",
        type=Path,
        default=None,
        help=f"Optional path to .docx/.pdf (defaults to {DEFAULT_KB_PATH.name})",
    )
    parser.add_argument(
        "--url",
        default="http://127.0.0.1:8000",
        help="Running FastAPI backend URL (default: http://127.0.0.1:8000)",
    )
    parser.add_argument(
        "--local",
        action="store_true",
        help="Ingest directly into backend/rag_store without calling a running server",
    )
    args = parser.parse_args()

    target = args.file or DEFAULT_KB_PATH
    if not target.exists():
        print(f"File not found: {target}", file=sys.stderr)
        return 1

    if args.local:
        ingest_locally(target)
    else:
        ingest_via_api(args.file, args.url)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
