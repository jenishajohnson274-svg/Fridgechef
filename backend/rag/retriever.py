"""Retriever Module — embeds queries (including Tamil/Tanglish kitchen hints) and searches ChromaDB."""

from dataclasses import dataclass
import re
from typing import Optional

from rag.embeddings import EmbeddingGenerator
from rag.vector_store import RetrievedChunk, VectorStore

# Lightweight kitchen-term mapping so simple Tamil & Tanglish queries retrieve English KB chunks accurately
_TAMIL_TANGLISH_GLOSSARY: dict[str, str] = {
    "thakkali": "tomato",
    "thakali": "tomato",
    "தக்காளி": "tomato",
    "venkayam": "onion",
    "vengayam": "onion",
    "வெங்காயம்": "onion",
    "urulaikizhangu": "potato",
    "urulai": "potato",
    "உருளைக்கிழங்கு": "potato",
    "keerai": "spinach",
    "palak": "spinach",
    "கீரை": "spinach",
    "saadham": "cooked rice",
    "sadam": "cooked rice",
    "soru": "cooked rice",
    "arisi": "rice",
    "சாதம்": "cooked rice",
    "அரிசி": "rice",
    "muttai": "egg",
    "முட்டை": "egg",
    "thayir": "curd yogurt",
    "தயிர்": "curd yogurt",
    "milagai": "chilli",
    "மிளகாய்": "chilli",
    "kariveppilai": "curry leaves",
    "paruppu": "dal",
    "பருப்பு": "dal",
    "vellarikkai": "cucumber",
    "samayal": "recipe cook",
    "சமையல்": "recipe cook",
    "seivathu": "how to make recipe",
    "eppadi": "how to",
    "epdi": "how to",
    "எப்படி": "how to",
    "micham": "leftover",
    "meedhi": "leftover",
    "மீதி": "leftover",
    "store": "store storage refrigerator",
    "vaikurathu": "store storage",
    "ketta": "spoiled spoilage",
    "bad": "spoiled spoilage",
    "substitute": "substitution alternative",
    "badhil": "substitution alternative",
}


def expand_kitchen_query(question: str) -> str:
    """Append English equivalents for recognized Tamil/Tanglish kitchen words to boost vector search."""
    lowered = question.lower()
    hints: list[str] = []
    for term, eng in _TAMIL_TANGLISH_GLOSSARY.items():
        if re.search(rf"(?<!\w){re.escape(term)}(?!\w)", lowered) or (
            any(ord(ch) > 127 for ch in term) and term in question
        ):
            if eng not in hints:
                hints.append(eng)
    if not hints:
        return question
    return f"{question} ({', '.join(hints)})"


@dataclass(frozen=True)
class RetrievalResult:
    """Outcome of semantic retrieval over the FridgeChef knowledge base."""

    document_loaded: bool
    active_filename: Optional[str]
    chunks: list[RetrievedChunk]
    top_score: float


class Retriever:
    """Coordinates query embedding and top-k semantic similarity search."""

    def __init__(self, embedder: EmbeddingGenerator, vector_store: VectorStore) -> None:
        self.embedder = embedder
        self.vector_store = vector_store

    def retrieve(self, question: str, top_k: int = 6) -> RetrievalResult:
        """Retrieve the top-k semantically similar chunks for a question."""
        status = self.vector_store.get_status()
        if not status.document_loaded:
            return RetrievalResult(
                document_loaded=False,
                active_filename=None,
                chunks=[],
                top_score=0.0,
            )

        search_query = expand_kitchen_query(question)
        query_vec = self.embedder.embed_query(search_query)
        chunks = self.vector_store.similarity_search(query_vec, top_k=top_k)
        top_score = chunks[0].score if chunks else 0.0
        return RetrievalResult(
            document_loaded=True,
            active_filename=status.filename,
            chunks=chunks,
            top_score=top_score,
        )
