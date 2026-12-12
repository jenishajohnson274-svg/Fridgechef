"""Agent Controller Module — strict gatekeeper orchestrating every incoming chatbot question."""

from dataclasses import dataclass
import re
from typing import Literal, Optional

from rag.answer_generator import GeminiRagLLM, format_chunk_citation
from rag.config import NO_DOCUMENT_RESPONSE, UNAVAILABLE_RESPONSE, RagConfig
from rag.retriever import Retriever
from rag.vector_store import RetrievedChunk

ControllerStatus = Literal[
    "answered",
    "partial",
    "unavailable",
    "no_document",
    "invalid_question",
]


@dataclass(frozen=True)
class AgentResponse:
    """Structured output returned by the Agent Controller for a user question."""

    reply: str
    status: ControllerStatus
    document_loaded: bool
    active_document: Optional[str]
    top_score: float
    sources: list[dict]
    gatekeeper_reason: str


_OFF_TOPIC_PATTERNS = [
    re.compile(r"\b(?:tell|give|crack)\s+(?:me\s+)?a\s+joke\b", re.IGNORECASE),
    re.compile(r"\b(?:write|compose|sing)\s+(?:me\s+)?a\s+(?:poem|song|story|rap|haiku)\b", re.IGNORECASE),
    re.compile(r"\b(?:weather|forecast|stock\s+price|cricket\s+score|horoscope)\b", re.IGNORECASE),
    re.compile(r"^\s*(?:hi|hello|hey|good\s+(?:morning|afternoon|evening)|how\s+are\s+you)\s*[!?.]*\s*$", re.IGNORECASE),
]


class AgentController:
    """Strict gatekeeper managing intent validation, retrieval, sufficiency verification, and generation."""

    def __init__(
        self,
        retriever: Retriever,
        llm: GeminiRagLLM,
        config: RagConfig,
    ) -> None:
        self.retriever = retriever
        self.llm = llm
        self.config = config

    def _validate_question(self, raw_question: str) -> tuple[bool, str]:
        """Validate question formatting and filter obvious non-informational/off-topic prompts."""
        cleaned = re.sub(r"\s+", " ", (raw_question or "")).strip()
        if len(cleaned) < 2:
            return False, "empty"

        for pattern in _OFF_TOPIC_PATTERNS:
            if pattern.search(cleaned):
                return False, "off_topic"

        return True, cleaned

    def handle_question(self, raw_question: str) -> AgentResponse:
        """Process a single question independently through the full strict RAG gatekeeper pipeline."""
        # 1. Knowledge base readiness check (never answer before a document is uploaded)
        store_status = self.retriever.vector_store.get_status()
        if not store_status.document_loaded:
            return AgentResponse(
                reply=NO_DOCUMENT_RESPONSE,
                status="no_document",
                document_loaded=False,
                active_document=None,
                top_score=0.0,
                sources=[],
                gatekeeper_reason="No internship document uploaded.",
            )

        # 2. Question validation & intent screening
        is_valid, cleaned_or_reason = self._validate_question(raw_question)
        if not is_valid:
            if cleaned_or_reason == "empty":
                return AgentResponse(
                    reply="Please enter a question related to your uploaded internship document.",
                    status="invalid_question",
                    document_loaded=True,
                    active_document=store_status.filename,
                    top_score=0.0,
                    sources=[],
                    gatekeeper_reason="Empty or too-short question.",
                )
            return AgentResponse(
                reply=UNAVAILABLE_RESPONSE,
                status="unavailable",
                document_loaded=True,
                active_document=store_status.filename,
                top_score=0.0,
                sources=[],
                gatekeeper_reason="Question intent is off-topic or conversational noise.",
            )

        question = cleaned_or_reason

        # 3. Embedding generation + semantic similarity retrieval
        retrieval = self.retriever.retrieve(question, top_k=self.config.top_k)

        # 4. Gate 1: Minimum semantic similarity score check
        if not retrieval.chunks or retrieval.top_score < self.config.similarity_threshold:
            return AgentResponse(
                reply=UNAVAILABLE_RESPONSE,
                status="unavailable",
                document_loaded=True,
                active_document=retrieval.active_filename,
                top_score=retrieval.top_score,
                sources=[],
                gatekeeper_reason=(
                    f"Top semantic similarity ({retrieval.top_score:.3f}) below threshold "
                    f"({self.config.similarity_threshold:.3f})."
                ),
            )

        # Keep only candidate chunks within a reasonable margin of the threshold
        min_candidate_score = max(0.20, self.config.similarity_threshold - 0.08)
        candidate_chunks: list[RetrievedChunk] = [
            c for c in retrieval.chunks if c.score >= min_candidate_score
        ]
        if not candidate_chunks:
            candidate_chunks = [retrieval.chunks[0]]

        # 5. Gate 2: Strict LLM context sufficiency verification
        verdict = self.llm.verify_sufficiency(question, candidate_chunks)
        if not verdict.sufficient or verdict.coverage == "none" or not verdict.relevant_indices:
            return AgentResponse(
                reply=UNAVAILABLE_RESPONSE,
                status="unavailable",
                document_loaded=True,
                active_document=retrieval.active_filename,
                top_score=retrieval.top_score,
                sources=[],
                gatekeeper_reason=verdict.reason or "Retrieved context does not answer the question.",
            )

        # 6. Select ONLY the verified relevant chunks and pass them to the Answer Generator
        verified_chunks = [candidate_chunks[i] for i in verdict.relevant_indices]
        coverage_mode: Literal["full", "partial"] = (
            "partial" if verdict.coverage == "partial" else "full"
        )
        answer = self.llm.generate_answer(
            question=question,
            relevant_chunks=verified_chunks,
            coverage=coverage_mode,
        )

        if answer.strip() == UNAVAILABLE_RESPONSE:
            return AgentResponse(
                reply=UNAVAILABLE_RESPONSE,
                status="unavailable",
                document_loaded=True,
                active_document=retrieval.active_filename,
                top_score=retrieval.top_score,
                sources=[],
                gatekeeper_reason="Answer generator confirmed insufficient context.",
            )

        sources_payload = [
            {
                "chunk_id": ch.chunk_id,
                "source_file": ch.source_file,
                "page": ch.page,
                "section": ch.section,
                "score": ch.score,
                "citation": format_chunk_citation(ch),
            }
            for ch in verified_chunks
        ]

        return AgentResponse(
            reply=answer,
            status="partial" if coverage_mode == "partial" else "answered",
            document_loaded=True,
            active_document=retrieval.active_filename,
            top_score=retrieval.top_score,
            sources=sources_payload,
            gatekeeper_reason=verdict.reason or "Verified against retrieved context.",
        )
