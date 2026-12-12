"""Vector Database / Vector Store Module — ChromaDB persistence and cosine similarity search."""

from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Optional
import chromadb

from rag.chunker import DocumentChunk

COLLECTION_NAME = "internship_kb"


@dataclass(frozen=True)
class RetrievedChunk:
    """A document chunk retrieved from the vector database with similarity score."""

    chunk_id: str
    text: str
    score: float
    source_file: str
    page: Optional[int]
    section: str
    chunk_index: int


@dataclass(frozen=True)
class VectorStoreStatus:
    """Current state of the internship knowledge base vector store."""

    document_loaded: bool
    chunk_count: int
    filename: Optional[str] = None
    uploaded_at: Optional[str] = None
    page_count: Optional[int] = None
    sections: tuple[str, ...] = ()

    def to_dict(self) -> dict:
        data = asdict(self)
        data["sections"] = list(self.sections)
        return data


class VectorStore:
    """ChromaDB-backed vector store dedicated exclusively to the uploaded internship document."""

    def __init__(self, storage_dir: Optional[Path] = None) -> None:
        self.storage_dir = storage_dir
        if storage_dir is not None:
            storage_dir.mkdir(parents=True, exist_ok=True)
            self._client = chromadb.PersistentClient(path=str(storage_dir))
            self._manifest_path: Optional[Path] = storage_dir / "manifest.json"
        else:
            self._client = chromadb.EphemeralClient()
            self._manifest_path = None
        self._memory_manifest: Optional[dict] = None

    def _get_or_create_collection(self):
        return self._client.get_or_create_collection(
            name=COLLECTION_NAME,
            metadata={"hnsw:space": "cosine"},
        )

    def _read_manifest(self) -> Optional[dict]:
        if self._manifest_path is not None:
            if not self._manifest_path.exists():
                return None
            try:
                return json.loads(self._manifest_path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                return None
        return self._memory_manifest

    def _write_manifest(self, manifest: Optional[dict]) -> None:
        if self._manifest_path is not None:
            if manifest is None:
                if self._manifest_path.exists():
                    self._manifest_path.unlink()
            else:
                self._manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        else:
            self._memory_manifest = manifest

    def clear(self) -> None:
        """Remove all indexed chunks and metadata from the vector store."""
        try:
            self._client.delete_collection(name=COLLECTION_NAME)
        except Exception:
            pass
        self._get_or_create_collection()
        self._write_manifest(None)

    def replace_document(
        self,
        chunks: list[DocumentChunk],
        embeddings: list[list[float]],
        filename: str,
        page_count: Optional[int],
    ) -> VectorStoreStatus:
        """Replace the vector store contents with chunks from a single uploaded document."""
        if not chunks or len(chunks) != len(embeddings):
            raise ValueError("Chunks and embeddings must be non-empty and have matching lengths.")

        self.clear()
        collection = self._get_or_create_collection()

        ids = [c.chunk_id for c in chunks]
        documents = [c.text for c in chunks]
        metadatas = [
            {
                "source_file": c.source_file,
                "page": int(c.page) if c.page is not None else -1,
                "section": c.section or "General",
                "chunk_index": int(c.chunk_index),
            }
            for c in chunks
        ]

        collection.add(
            ids=ids,
            documents=documents,
            embeddings=embeddings,
            metadatas=metadatas,
        )

        unique_sections: list[str] = []
        for c in chunks:
            if c.section and c.section not in unique_sections:
                unique_sections.append(c.section)

        manifest = {
            "filename": filename,
            "uploaded_at": datetime.now(timezone.utc).isoformat(),
            "page_count": page_count,
            "chunk_count": len(chunks),
            "sections": unique_sections,
        }
        self._write_manifest(manifest)
        return self.get_status()

    def get_status(self) -> VectorStoreStatus:
        """Return whether a document is currently indexed along with summary metadata."""
        collection = self._get_or_create_collection()
        count = collection.count()
        manifest = self._read_manifest() or {}
        if count <= 0:
            return VectorStoreStatus(document_loaded=False, chunk_count=0)

        return VectorStoreStatus(
            document_loaded=True,
            chunk_count=count,
            filename=manifest.get("filename"),
            uploaded_at=manifest.get("uploaded_at"),
            page_count=manifest.get("page_count"),
            sections=tuple(manifest.get("sections") or ()),
        )

    def similarity_search(self, query_embedding: list[float], top_k: int = 5) -> list[RetrievedChunk]:
        """Search the vector database using cosine similarity and return ranked chunks."""
        collection = self._get_or_create_collection()
        total = collection.count()
        if total <= 0:
            return []

        n_results = max(1, min(top_k, total))
        raw = collection.query(
            query_embeddings=[query_embedding],
            n_results=n_results,
            include=["documents", "metadatas", "distances"],
        )

        ids = (raw.get("ids") or [[]])[0]
        docs = (raw.get("documents") or [[]])[0]
        metas = (raw.get("metadatas") or [[]])[0]
        dists = (raw.get("distances") or [[]])[0]

        results: list[RetrievedChunk] = []
        for cid, doc_text, meta, dist in zip(ids, docs, metas, dists):
            meta = meta or {}
            page_val = meta.get("page", -1)
            page = int(page_val) if isinstance(page_val, int) and page_val > 0 else None
            similarity = max(0.0, min(1.0, 1.0 - float(dist)))
            results.append(
                RetrievedChunk(
                    chunk_id=str(cid),
                    text=str(doc_text),
                    score=round(similarity, 4),
                    source_file=str(meta.get("source_file", "internship_document")),
                    page=page,
                    section=str(meta.get("section", "General")),
                    chunk_index=int(meta.get("chunk_index", 0)),
                )
            )

        results.sort(key=lambda item: item.score, reverse=True)
        return results
