"""Agent Controller Module — strict FridgeChef gatekeeper orchestrating every chat request."""

from dataclasses import dataclass
import re
from typing import Any, Literal, Optional

from rag.answer_generator import GeminiRagLLM, format_chunk_citation
from rag.config import (
    KB_NOT_READY_RESPONSE,
    NOT_FOUND_IN_KB_RESPONSE,
    OUT_OF_SCOPE_RESPONSE,
    RagConfig,
)
from rag.retriever import Retriever
from rag.vector_store import RetrievedChunk

ControllerStatus = Literal[
    "answered",
    "partial",
    "not_found",
    "out_of_scope",
    "kb_not_ready",
    "invalid_question",
]


@dataclass(frozen=True)
class AgentResponse:
    """Structured output returned by the FridgeChef RAG Agent Controller."""

    reply: str
    status: ControllerStatus
    document_loaded: bool
    active_document: Optional[str]
    top_score: float
    sources: list[dict]
    gatekeeper_reason: str


# Clear non-cooking / off-topic patterns blocked immediately before retrieval or LLM generation
_OUT_OF_SCOPE_PATTERNS = [
    re.compile(
        r"\b(?:chief\s+minister|prime\s+minister|president|governor|politician|election|parliament|government)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:python|javascript|java|c\+\+|html|css|sql|programming|coding|algorithm|compiler|debugging)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:internship|resume|cv|college\s+assignment|exam\s+syllabus|homework)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:tell|give|crack)\s+(?:me\s+)?a\s+joke\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:write|compose|sing)\s+(?:me\s+)?a\s+(?:poem|song|story|rap|haiku)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:cricket\s+score|stock\s+price|cryptocurrency|bitcoin|horoscope|weather\s+forecast)\b",
        re.IGNORECASE,
    ),
]

_FOLLOWUP_RE = re.compile(
    r"\b(?:it|this|that|them|those|same|more|steps|ingredients|store\s+it|how\s+long)\b",
    re.IGNORECASE,
)


class AgentController:
    """Strict gatekeeper managing scope checks, retrieval, sufficiency verification, and generation."""

    def __init__(
        self,
        retriever: Retriever,
        llm: GeminiRagLLM,
        config: RagConfig,
    ) -> None:
        self.retriever = retriever
        self.llm = llm
        self.config = config

    def _is_obviously_out_of_scope(self, question: str) -> bool:
        return any(pattern.search(question) for pattern in _OUT_OF_SCOPE_PATTERNS)

    def _build_retrieval_query(
        self,
        question: str,
        history: Optional[list[dict[str, Any]]] = None,
    ) -> str:
        """Include the previous user turn when the current query is a short follow-up."""
        if not history or (len(question.split()) > 8 and not _FOLLOWUP_RE.search(question)):
            return question
        for turn in reversed(history):
            if str(turn.get("role", "")).lower() == "user":
                prev_text = str(turn.get("text", "")).strip()
                if prev_text and not self._is_obviously_out_of_scope(prev_text):
                    return f"{prev_text} — {question}"
                break
        return question

    def handle_question(
        self,
        raw_question: str,
        history: Optional[list[dict[str, Any]]] = None,
    ) -> AgentResponse:
        """Process a question through FridgeChef scope check, vector retrieval, and grounded generation."""
        cleaned = re.sub(r"\s+", " ", (raw_question or "")).strip()
        if len(cleaned) < 2:
            return AgentResponse(
                reply="Please ask a question about FridgeChef recipes, ingredients, or food storage.",
                status="invalid_question",
                document_loaded=self.retriever.vector_store.get_status().document_loaded,
                active_document=self.retriever.vector_store.get_status().filename,
                top_score=0.0,
                sources=[],
                gatekeeper_reason="Empty or too-short question.",
            )

        # 1. Strict domain gate: block clearly unrelated topics (politics, coding, internships, jokes)
        if self._is_obviously_out_of_scope(cleaned):
            store_status = self.retriever.vector_store.get_status()
            return AgentResponse(
                reply=OUT_OF_SCOPE_RESPONSE,
                status="out_of_scope",
                document_loaded=store_status.document_loaded,
                active_document=store_status.filename,
                top_score=0.0,
                sources=[],
                gatekeeper_reason="Blocked by FridgeChef scope filter as unrelated to cooking/kitchen.",
            )

        # 2. Check vector store readiness
        store_status = self.retriever.vector_store.get_status()
        if not store_status.document_loaded:
            return AgentResponse(
                reply=KB_NOT_READY_RESPONSE,
                status="kb_not_ready",
                document_loaded=False,
                active_document=None,
                top_score=0.0,
                sources=[],
                gatekeeper_reason="FridgeChef knowledge base has not been ingested yet.",
            )

        # 3. Semantic retrieval (with follow-up context + Tamil/Tanglish kitchen term expansion)
        retrieval_query = self._build_retrieval_query(cleaned, history)
        retrieval = self.retriever.retrieve(retrieval_query, top_k=self.config.top_k)

        # Filter out meta-implementation/example sections when content chunks exist, or keep high-scoring ones
        candidate_chunks: list[RetrievedChunk] = [
            c
            for c in retrieval.chunks
            if c.score >= max(0.15, self.config.similarity_threshold - 0.05)
            and not c.section.startswith("11.")
        ]
        if not candidate_chunks and retrieval.chunks:
            candidate_chunks = [c for c in retrieval.chunks[:3] if not c.section.startswith("11.")]

        if not candidate_chunks or retrieval.top_score < self.config.similarity_threshold:
            # Verify via LLM scope check if unsure whether query is out-of-scope vs missing recipe
            verdict = self.llm.verify_scope_and_sufficiency(
                cleaned,
                retrieval.chunks[:3],
                history=history,
            )
            if not verdict.in_scope:
                return AgentResponse(
                    reply=OUT_OF_SCOPE_RESPONSE,
                    status="out_of_scope",
                    document_loaded=True,
                    active_document=retrieval.active_filename,
                    top_score=retrieval.top_score,
                    sources=[],
                    gatekeeper_reason=verdict.reason,
                )
            return AgentResponse(
                reply=NOT_FOUND_IN_KB_RESPONSE,
                status="not_found",
                document_loaded=True,
                active_document=retrieval.active_filename,
                top_score=retrieval.top_score,
                sources=[],
                gatekeeper_reason="Top similarity below threshold; topic not found in FridgeChef KB.",
            )

        # 4. Strict LLM scope & sufficiency verification on retrieved chunks
        verdict = self.llm.verify_scope_and_sufficiency(
            cleaned,
            candidate_chunks,
            history=history,
        )
        if not verdict.in_scope:
            return AgentResponse(
                reply=OUT_OF_SCOPE_RESPONSE,
                status="out_of_scope",
                document_loaded=True,
                active_document=retrieval.active_filename,
                top_score=retrieval.top_score,
                sources=[],
                gatekeeper_reason=verdict.reason or "Unrelated to FridgeChef.",
            )

        if not verdict.sufficient or verdict.coverage == "none" or not verdict.relevant_indices:
            return AgentResponse(
                reply=NOT_FOUND_IN_KB_RESPONSE,
                status="not_found",
                document_loaded=True,
                active_document=retrieval.active_filename,
                top_score=retrieval.top_score,
                sources=[],
                gatekeeper_reason=verdict.reason or "No sufficient match in FridgeChef KB.",
            )

        # 5. Context-based answer generation using ONLY verified chunks
        verified_chunks = [candidate_chunks[i] for i in verdict.relevant_indices]
        coverage_mode: Literal["full", "partial"] = (
            "partial" if verdict.coverage == "partial" else "full"
        )
        answer = self.llm.generate_answer(
            question=cleaned,
            relevant_chunks=verified_chunks,
            coverage=coverage_mode,
            history=history,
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
            gatekeeper_reason=verdict.reason or "Verified against FridgeChef knowledge base.",
        )
