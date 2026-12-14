"""Configuration and constants for the FridgeChef Kitchen & Recipe RAG system."""

from dataclasses import dataclass
import os
from pathlib import Path
from dotenv import load_dotenv

BACKEND_DIR = Path(__file__).resolve().parent.parent
load_dotenv(BACKEND_DIR / ".env")

DEFAULT_KB_PATH = BACKEND_DIR / "knowledge_base" / "FridgeChef_RAG_Knowledge_Base.docx"

OUT_OF_SCOPE_RESPONSE = (
    "I'm your FridgeChef AI Assistant. I can help you with recipes, ingredients, "
    "food storage and kitchen tips. Please ask me something related to cooking!"
)

NOT_FOUND_IN_KB_RESPONSE = (
    "I can help with FridgeChef recipes, ingredients, pantry tips and food storage. "
    "I couldn't find that information in my FridgeChef knowledge base."
)

KB_NOT_READY_RESPONSE = (
    "The FridgeChef knowledge base has not been ingested yet. "
    "Please run POST /ingest on the backend to index the FridgeChef knowledge document."
)


@dataclass(frozen=True)
class RagConfig:
    """Runtime settings loaded from environment variables."""

    gemini_api_key: str
    gemini_model: str
    gemini_embedding_model: str
    embedding_provider: str
    storage_dir: Path
    upload_dir: Path
    default_kb_path: Path
    top_k: int
    similarity_threshold: float

    @classmethod
    def from_env(cls) -> "RagConfig":
        load_dotenv(BACKEND_DIR / ".env", override=False)
        return cls(
            gemini_api_key=os.getenv("GEMINI_API_KEY", "").strip(),
            gemini_model=os.getenv("GEMINI_MODEL", "gemini-2.5-flash").strip() or "gemini-2.5-flash",
            gemini_embedding_model=(
                os.getenv("GEMINI_EMBEDDING_MODEL", "gemini-embedding-001").strip()
                or "gemini-embedding-001"
            ),
            embedding_provider=os.getenv("RAG_EMBEDDING_PROVIDER", "local").strip().lower() or "local",
            storage_dir=Path(os.getenv("RAG_STORAGE_DIR", str(BACKEND_DIR / "rag_store"))),
            upload_dir=Path(os.getenv("RAG_UPLOAD_DIR", str(BACKEND_DIR / "rag_uploads"))),
            default_kb_path=Path(os.getenv("RAG_DEFAULT_KB_PATH", str(DEFAULT_KB_PATH))),
            top_k=max(1, int(os.getenv("RAG_TOP_K", "6"))),
            similarity_threshold=float(os.getenv("RAG_SIMILARITY_THRESHOLD", "0.20")),
        )
