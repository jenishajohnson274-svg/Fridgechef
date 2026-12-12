"""Context-Based Answer Generation Module — generates strict, document-grounded answers via Gemini."""

from dataclasses import dataclass
import json
import re
from typing import Literal, Optional

from google import genai
from google.genai import types

from rag.config import UNAVAILABLE_RESPONSE
from rag.vector_store import RetrievedChunk


class LLMConfigurationError(RuntimeError):
    """Raised when the Gemini API key is missing or invalid."""


class LLMGenerationError(RuntimeError):
    """Raised when the Gemini API call fails unexpectedly."""


@dataclass(frozen=True)
class RelevanceVerdict:
    """Structured decision from the Agent Controller's evidence sufficiency check."""

    sufficient: bool
    coverage: Literal["full", "partial", "none"]
    relevant_indices: tuple[int, ...]
    reason: str


def format_chunk_citation(chunk: RetrievedChunk) -> str:
    """Format a concise human-readable section/page citation for a chunk."""
    parts = [chunk.source_file]
    if chunk.page is not None:
        parts.append(f"Page {chunk.page}")
    if chunk.section and chunk.section.lower() != "general":
        parts.append(f"Section: {chunk.section}")
    return ", ".join(parts)


def format_context_block(chunks: list[RetrievedChunk]) -> str:
    """Serialize retrieved chunks with index and source metadata for the LLM."""
    lines: list[str] = []
    for idx, chunk in enumerate(chunks):
        citation = format_chunk_citation(chunk)
        lines.append(f"[Excerpt {idx}] ({citation})\n{chunk.text}")
    return "\n\n---\n\n".join(lines)


class GeminiRagLLM:
    """Handles strict context-only verification and answer generation using Gemini."""

    def __init__(self, api_key: str, model: str = "gemini-2.5-flash") -> None:
        self.api_key = api_key.strip()
        self.model = model.strip() or "gemini-2.5-flash"
        self._client: Optional[genai.Client] = None

    def is_configured(self) -> bool:
        return bool(self.api_key)

    def _get_client(self) -> genai.Client:
        if not self.api_key:
            raise LLMConfigurationError(
                "GEMINI_API_KEY is not configured in backend/.env. "
                "Add your Gemini API key in backend/.env to enable RAG answer generation."
            )
        if self._client is None:
            self._client = genai.Client(api_key=self.api_key)
        return self._client

    def verify_sufficiency(self, question: str, chunks: list[RetrievedChunk]) -> RelevanceVerdict:
        """Strictly verify whether retrieved chunks contain enough facts to answer the question."""
        if not chunks:
            return RelevanceVerdict(
                sufficient=False,
                coverage="none",
                relevant_indices=(),
                reason="No chunks retrieved.",
            )

        client = self._get_client()
        context_block = format_context_block(chunks)

        prompt = (
            "You are a strict RAG Gatekeeper for an internship Q&A knowledge base.\n"
            "Your job is ONLY to decide whether the Retrieved Excerpts contain actual factual information "
            "that answers the User Question.\n\n"
            "STRICT RULES:\n"
            "1. Rely ONLY on the Retrieved Excerpts below. Ignore all general/pretrained knowledge.\n"
            "2. If the User Question asks about a topic, entity, person, technology, or detail NOT present "
            "in the Retrieved Excerpts, return sufficient=false and coverage='none'.\n"
            "3. If the excerpts answer ONLY part of the question (e.g. question asks for A and B, but excerpts "
            "only state A), return sufficient=true, coverage='partial', and list ONLY the matching excerpt indices.\n"
            "4. If the excerpts clearly answer the question (even if phrased with different words), "
            "return sufficient=true, coverage='full', and list ONLY the matching excerpt indices.\n"
            "5. Respond strictly as JSON with keys: sufficient (boolean), coverage ('full'|'partial'|'none'), "
            "relevant_indices (array of integer excerpt indices), reason (short string).\n\n"
            f"User Question: {question}\n\n"
            f"Retrieved Excerpts:\n{context_block}"
        )

        try:
            response = client.models.generate_content(
                model=self.model,
                contents=prompt,
                config=types.GenerateContentConfig(
                    temperature=0.0,
                    response_mime_type="application/json",
                ),
            )
            raw_text = (response.text or "").strip()
            parsed = json.loads(raw_text)
        except LLMConfigurationError:
            raise
        except Exception as exc:
            raise LLMGenerationError(f"Agent Controller verification failed: {exc}") from exc

        coverage = str(parsed.get("coverage", "none")).lower().strip()
        if coverage not in {"full", "partial", "none"}:
            coverage = "none"

        sufficient = bool(parsed.get("sufficient", False)) and coverage != "none"
        raw_indices = parsed.get("relevant_indices") or []
        valid_indices = tuple(
            idx for idx in raw_indices if isinstance(idx, int) and 0 <= idx < len(chunks)
        )
        if not valid_indices:
            sufficient = False
            coverage = "none"

        return RelevanceVerdict(
            sufficient=sufficient,
            coverage=coverage,  # type: ignore[arg-type]
            relevant_indices=valid_indices,
            reason=str(parsed.get("reason", "")).strip(),
        )

    def generate_answer(
        self,
        question: str,
        relevant_chunks: list[RetrievedChunk],
        coverage: Literal["full", "partial"] = "full",
    ) -> str:
        """Generate a grounded, clear answer using ONLY the verified retrieved chunks."""
        if not relevant_chunks:
            return UNAVAILABLE_RESPONSE

        client = self._get_client()
        context_block = format_context_block(relevant_chunks)

        partial_instruction = ""
        if coverage == "partial":
            partial_instruction = (
                "- Because only PARTIAL information is available in the excerpts, answer ONLY the part "
                "that is explicitly stated in the excerpts, and clearly state which requested detail is "
                "not covered in the uploaded internship document.\n"
            )

        system_instruction = (
            "You are a strict document-grounded assistant for an internship knowledge base.\n"
            "Rules:\n"
            "1. Answer ONLY using facts explicitly stated in the Provided Context Excerpts.\n"
            "2. NEVER use pretrained general knowledge, assumptions, or external facts.\n"
            "3. Keep the explanation simple, accurate, and easy to understand.\n"
            "4. Preserve important technical terms exactly as used in the document.\n"
            f"{partial_instruction}"
            "5. Always include the relevant document section or page reference at the end "
            "(for example: Source: <filename>, Page <page>, Section: <section>).\n"
            f"6. If the excerpts do not contain enough information to answer, reply with ONLY this exact text:\n"
            f"{UNAVAILABLE_RESPONSE}"
        )

        user_prompt = (
            f"User Question: {question}\n\n"
            f"Provided Context Excerpts:\n{context_block}\n\n"
            "Write the final grounded answer:"
        )

        try:
            response = client.models.generate_content(
                model=self.model,
                contents=user_prompt,
                config=types.GenerateContentConfig(
                    system_instruction=system_instruction,
                    temperature=0.0,
                ),
            )
            answer = (response.text or "").strip()
        except LLMConfigurationError:
            raise
        except Exception as exc:
            raise LLMGenerationError(f"Answer generation failed: {exc}") from exc

        if not answer:
            return UNAVAILABLE_RESPONSE

        # Normalize if LLM indicates information is unavailable
        lowered = re.sub(r"\s+", " ", answer.lower())
        if "not available in my internship knowledge base" in lowered:
            return UNAVAILABLE_RESPONSE

        return answer
