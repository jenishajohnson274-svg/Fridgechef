"""FastAPI RAG Endpoints — POST /chat, POST /ingest, and knowledge base ingestion helper."""

from functools import lru_cache
from pathlib import Path
from typing import Any, Optional
from fastapi import APIRouter, File, HTTPException, UploadFile, status
from pydantic import BaseModel, Field

from rag.agent_controller import AgentController
from rag.answer_generator import GeminiRagLLM, LLMConfigurationError, LLMGenerationError
from rag.chunker import chunk_segments
from rag.config import RagConfig
from rag.embeddings import EmbeddingError, EmbeddingGenerator
from rag.extractor import DocumentExtractionError, extract_document
from rag.retriever import Retriever
from rag.upload import DocumentUploadError, save_uploaded_document
from rag.vector_store import VectorStore, VectorStoreStatus

router = APIRouter(tags=["FridgeChef RAG Chatbot"])


class ChatRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=1000)
    history: list[dict[str, Any]] = Field(default_factory=list)


class ChatResponse(BaseModel):
    reply: str
    status: str
    document_loaded: bool
    active_document: Optional[str] = None
    top_score: float = 0.0
    sources: list[dict[str, Any]] = Field(default_factory=list)


class IngestResponse(BaseModel):
    message: str
    filename: str
    page_count: Optional[int] = None
    chunk_count: int
    sections: list[str] = Field(default_factory=list)


class RagStatusResponse(BaseModel):
    document_loaded: bool
    chunk_count: int
    filename: Optional[str] = None
    uploaded_at: Optional[str] = None
    page_count: Optional[int] = None
    sections: list[str] = Field(default_factory=list)
    gemini_configured: bool = False


class RagServiceContainer:
    """Holds initialized FridgeChef RAG modules and supports dependency injection for tests."""

    def __init__(
        self,
        config: Optional[RagConfig] = None,
        vector_store: Optional[VectorStore] = None,
        embedder: Optional[EmbeddingGenerator] = None,
        llm: Optional[GeminiRagLLM] = None,
    ) -> None:
        self.config = config or RagConfig.from_env()
        self.vector_store = vector_store or VectorStore(storage_dir=self.config.storage_dir)
        self.embedder = embedder or EmbeddingGenerator(
            provider=self.config.embedding_provider,
            gemini_api_key=self.config.gemini_api_key,
            gemini_model=self.config.gemini_embedding_model,
        )
        self.llm = llm or GeminiRagLLM(
            api_key=self.config.gemini_api_key,
            model=self.config.gemini_model,
        )
        self.retriever = Retriever(embedder=self.embedder, vector_store=self.vector_store)
        self.controller = AgentController(
            retriever=self.retriever,
            llm=self.llm,
            config=self.config,
        )

    def ingest_file(self, doc_path: Path) -> VectorStoreStatus:
        """Extract, chunk, embed, and store a DOCX or PDF document into ChromaDB."""
        if not doc_path.exists():
            raise DocumentExtractionError(f"Knowledge document not found: {doc_path.name}")
        segments = extract_document(doc_path)
        chunks = chunk_segments(segments)
        if not chunks:
            raise DocumentExtractionError(
                "No meaningful text chunks could be created from the FridgeChef knowledge document."
            )
        embeddings = self.embedder.embed_texts([c.text for c in chunks])
        pages = [s.page for s in segments if s.page is not None]
        page_count = max(pages) if pages else None
        return self.vector_store.replace_document(
            chunks=chunks,
            embeddings=embeddings,
            filename=doc_path.name,
            page_count=page_count,
        )

    def ensure_default_kb_ingested(self) -> Optional[VectorStoreStatus]:
        """Auto-ingest FridgeChef_RAG_Knowledge_Base.docx on startup if the vector store is empty."""
        current = self.vector_store.get_status()
        if current.document_loaded:
            return current
        if self.config.default_kb_path.exists():
            return self.ingest_file(self.config.default_kb_path)
        return None


@lru_cache(maxsize=1)
def get_rag_container() -> RagServiceContainer:
    return RagServiceContainer()


@router.get("/rag/status", response_model=RagStatusResponse, summary="Get FridgeChef RAG knowledge base status")
def rag_status():
    container = get_rag_container()
    vs_status = container.vector_store.get_status()
    return RagStatusResponse(
        **vs_status.to_dict(),
        gemini_configured=container.llm.is_configured(),
    )


@router.post(
    "/ingest",
    response_model=IngestResponse,
    status_code=status.HTTP_200_OK,
    summary="Ingest the FridgeChef knowledge base DOCX (or uploaded DOCX/PDF) into ChromaDB",
)
async def ingest_knowledge_base(file: Optional[UploadFile] = File(default=None)):
    container = get_rag_container()
    try:
        if file is not None and file.filename:
            content = await file.read()
            target_path = save_uploaded_document(
                filename=file.filename,
                content=content,
                upload_dir=container.config.upload_dir,
            )
        else:
            target_path = container.config.default_kb_path
            if not target_path.exists():
                raise DocumentExtractionError(
                    f"Default FridgeChef knowledge document missing at {target_path}."
                )

        vs_status = container.ingest_file(target_path)
    except (DocumentUploadError, DocumentExtractionError) as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
    except EmbeddingError as exc:
        raise HTTPException(status_code=status.HTTP_502_BAD_GATEWAY, detail=str(exc)) from exc

    return IngestResponse(
        message=f"Successfully ingested '{vs_status.filename}' ({vs_status.chunk_count} chunks).",
        filename=vs_status.filename or target_path.name,
        page_count=vs_status.page_count,
        chunk_count=vs_status.chunk_count,
        sections=list(vs_status.sections),
    )


@router.post("/chat", response_model=ChatResponse, summary="Ask the FridgeChef RAG AI Assistant")
def chat(payload: ChatRequest):
    container = get_rag_container()
    try:
        result = container.controller.handle_question(payload.question, history=payload.history)
    except LLMConfigurationError as exc:
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(exc)) from exc
    except (EmbeddingError, LLMGenerationError) as exc:
        raise HTTPException(status_code=status.HTTP_502_BAD_GATEWAY, detail=str(exc)) from exc

    return ChatResponse(
        reply=result.reply,
        status=result.status,
        document_loaded=result.document_loaded,
        active_document=result.active_document,
        top_score=result.top_score,
        sources=result.sources,
    )
