"""Retriever Module — embeds incoming queries and performs semantic retrieval from the Vector Store."""

from dataclasses import dataclass
from typing import Optional

from rag.embeddings import EmbeddingGenerator
from rag.vector_store import RetrievedChunk, VectorStore


@dataclass(frozen=True)
class RetrievalResult:
    """Outcome of semantic retrieval over the uploaded internship document."""

    document_loaded: bool
    active_filename: Optional[str]
    chunks: list[RetrievedChunk]
    top_score: float


class Retriever:
    """Coordinates query embedding and top-k semantic similarity search."""

    def __init__(self, embedder: EmbeddingGenerator, vector_store: VectorStore) -> None:
        self.embedder = embedder
        self.vector_store = vector_store

    def retrieve(self, question: str, top_k: int = 5) -> RetrievalResult:
        """Retrieve the top-k semantically similar chunks for a question."""
        status = self.vector_store.get_status()
        if not status.document_loaded:
            return RetrievalResult(
                document_loaded=False,
                active_filename=None,
                chunks=[],
                top_score=0.0,
            )

        query_vec = self.embedder.embed_query(question)
        chunks = self.vector_store.similarity_search(query_vec, top_k=top_k)
        top_score = chunks[0].score if chunks else 0.0
        return RetrievalResult(
            document_loaded=True,
            active_filename=status.filename,
            chunks=chunks,
            top_score=top_score,
        )
