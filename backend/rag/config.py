"""Configuration and constants for the FridgeChef Internship RAG system."""

from dataclasses import dataclass
import os
from pathlib import Path
from dotenv import load_dotenv

BACKEND_DIR = Path(__file__).resolve().parent.parent
load_dotenv(BACKEND_DIR / ".env")

UNAVAILABLE_RESPONSE = (
    "Sorry, this information is not available in my internship knowledge base. "
    "Please ask a question related to the available internship topics."
)

NO_DOCUMENT_RESPONSE = (
    "No internship document has been uploaded yet. "
    "Please upload your internship PDF or DOCX document first before asking questions."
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
            top_k=max(1, int(os.getenv("RAG_TOP_K", "5"))),
            similarity_threshold=float(os.getenv("RAG_SIMILARITY_THRESHOLD", "0.30")),
        )
