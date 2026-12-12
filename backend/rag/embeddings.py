"""Embedding Generation Module — produces dense semantic vector embeddings for chunks and queries."""

from typing import Callable, Optional
from chromadb.utils.embedding_functions import DefaultEmbeddingFunction


class EmbeddingError(RuntimeError):
    """Raised when embedding generation fails."""


class EmbeddingGenerator:
    """Generates semantic embeddings using local ONNX MiniLM or Gemini Embeddings."""

    def __init__(
        self,
        provider: str = "local",
        gemini_api_key: str = "",
        gemini_model: str = "gemini-embedding-001",
        custom_embedder: Optional[Callable[[list[str]], list[list[float]]]] = None,
    ) -> None:
        self.provider = (provider or "local").strip().lower()
        self.gemini_api_key = gemini_api_key.strip()
        self.gemini_model = gemini_model.strip() or "gemini-embedding-001"
        self._custom_embedder = custom_embedder
        self._local_fn: Optional[DefaultEmbeddingFunction] = None

    def _get_local_fn(self) -> DefaultEmbeddingFunction:
        if self._local_fn is None:
            self._local_fn = DefaultEmbeddingFunction()
        return self._local_fn

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        """Generate one dense embedding vector per input string."""
        cleaned = [t.strip() for t in texts if t and t.strip()]
        if not cleaned:
            return []

        if self._custom_embedder is not None:
            return [[float(x) for x in vec] for vec in self._custom_embedder(cleaned)]

        if self.provider == "gemini":
            if not self.gemini_api_key:
                raise EmbeddingError(
                    "GEMINI_API_KEY is required when RAG_EMBEDDING_PROVIDER=gemini."
                )
            try:
                from google import genai

                client = genai.Client(api_key=self.gemini_api_key)
                response = client.models.embed_content(
                    model=self.gemini_model,
                    contents=cleaned,
                )
                return [[float(v) for v in emb.values] for emb in response.embeddings]
            except Exception as exc:
                raise EmbeddingError(f"Gemini embedding generation failed: {exc}") from exc

        try:
            raw_vectors = self._get_local_fn()(cleaned)
            return [[float(x) for x in vec] for vec in raw_vectors]
        except Exception as exc:
            raise EmbeddingError(f"Local embedding generation failed: {exc}") from exc

    def embed_query(self, query: str) -> list[float]:
        """Generate a single embedding vector for a user question."""
        vectors = self.embed_texts([query])
        if not vectors:
            raise EmbeddingError("Cannot generate embedding for an empty query.")
        return vectors[0]
