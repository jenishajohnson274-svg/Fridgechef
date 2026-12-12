"""FastAPI Chatbot & Knowledge Base API Integration Router."""

from functools import lru_cache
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
from rag.vector_store import VectorStore

router = APIRouter(prefix="/rag", tags=["Internship RAG Chatbot"])


class RagChatRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=1000)
    history: list[dict[str, Any]] = Field(default_factory=list)


class RagChatResponse(BaseModel):
    reply: str
    status: str
    document_loaded: bool
    active_document: Optional[str] = None
    top_score: float = 0.0
    sources: list[dict[str, Any]] = Field(default_factory=list)


class RagUploadResponse(BaseModel):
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
    """Holds initialized RAG modules and supports clean dependency injection for tests."""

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


@lru_cache(maxsize=1)
def get_rag_container() -> RagServiceContainer:
    return RagServiceContainer()


@router.get("/status", response_model=RagStatusResponse, summary="Get RAG knowledge base status")
def rag_status():
    container = get_rag_container()
    vs_status = container.vector_store.get_status()
    return RagStatusResponse(
        **vs_status.to_dict(),
        gemini_configured=container.llm.is_configured(),
    )


@router.post(
    "/upload",
    response_model=RagUploadResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Upload internship PDF or DOCX document for the RAG knowledge base",
)
async def upload_internship_document(file: UploadFile = File(...)):
    container = get_rag_container()
    content = await file.read()
    try:
        saved_path = save_uploaded_document(
            filename=file.filename or "",
            content=content,
            upload_dir=container.config.upload_dir,
        )
        segments = extract_document(saved_path)
        chunks = chunk_segments(segments)
        if not chunks:
            raise DocumentExtractionError(
                "No meaningful text chunks could be created from the uploaded document."
            )
        embeddings = container.embedder.embed_texts([c.text for c in chunks])
        pages = [s.page for s in segments if s.page is not None]
        page_count = max(pages) if pages else None
        vs_status = container.vector_store.replace_document(
            chunks=chunks,
            embeddings=embeddings,
            filename=saved_path.name,
            page_count=page_count,
        )
    except (DocumentUploadError, DocumentExtractionError) as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
    except EmbeddingError as exc:
        raise HTTPException(status_code=status.HTTP_502_BAD_GATEWAY, detail=str(exc)) from exc

    return RagUploadResponse(
        message=f"Successfully indexed '{vs_status.filename}' ({vs_status.chunk_count} chunks).",
        filename=vs_status.filename or saved_path.name,
        page_count=vs_status.page_count,
        chunk_count=vs_status.chunk_count,
        sections=list(vs_status.sections),
    )


@router.delete("/document", summary="Clear the currently uploaded internship document")
def clear_internship_document():
    container = get_rag_container()
    container.vector_store.clear()
    return {"message": "Internship knowledge base cleared.", "document_loaded": False}


@router.post("/chat", response_model=RagChatResponse, summary="Ask the RAG Agent Controller a question")
def rag_chat(payload: RagChatRequest):
    container = get_rag_container()
    try:
        result = container.controller.handle_question(payload.question)
    except LLMConfigurationError as exc:
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(exc)) from exc
    except (EmbeddingError, LLMGenerationError) as exc:
        raise HTTPException(status_code=status.HTTP_502_BAD_GATEWAY, detail=str(exc)) from exc

    return RagChatResponse(
        reply=result.reply,
        status=result.status,
        document_loaded=result.document_loaded,
        active_document=result.active_document,
        top_score=result.top_score,
        sources=result.sources,
    )
