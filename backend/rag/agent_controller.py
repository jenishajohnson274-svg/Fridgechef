"""Agent Controller Module — strict FridgeChef gatekeeper orchestrating every chat request."""

from dataclasses import dataclass
import re
from typing import Any, Literal, Optional

from rag.answer_generator import GeminiRagLLM, LLMGenerationError, format_chunk_citation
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

_COOKING_INTENT_RE = re.compile(
    r"\b(?:recipes?|receipes?|reciepes?|cook(?:ing)?|dish(?:es)?|meals?|foods?|ingredients?|"
    r"pantry|fridge|leftovers?|stor(?:e|age)|spoil(?:ed|age)?|substitut(?:e|ion)|"
    r"tomato(?:es)?|onion|potato(?:es)?|rice|chutney|stir[- ]?fry|spinach|egg|curry|"
    r"breakfast|lunch|dinner|snack|thakkali|venkayam|samayal|micham)\b",
    re.IGNORECASE,
)

_GREETING_ATOM = (
    r"(?:"
    r"h+i+|hey+(?:\s+there)?|hello+(?:\s+there)?|"
    r"good\s+morning|gm|good\s+afternoon|good\s+evening|good\s+night|greetings|"
    r"how\s+are\s+(?:you|u)(?:\s+doing)?|how\s+r\s+u|how(?:'?s|\s+is)\s+(?:it\s+going|everything)|"
    r"what(?:'?s|\s+is)\s+up|wassup|sup|how\s+do\s+you\s+do|"
    r"thanks?(?:\s+you|\s+a\s+lot|\s+so\s+much)?|thank\s+you(?:\s+so\s+much|\s+very\s+much)?|thx|tysm|"
    r"bye+|good\s*bye|see\s+y(?:ou|a)(?:\s+soon|\s+later)?|take\s+care|"
    r"vanakkam|kaalai\s+vanakkam|maalai\s+vanakkam|"
    r"ep+adi\s+iruk+(?:a|inga|eenga|keenga)|epdi\s+iruk+(?:a|inga|eenga|keenga)|"
    r"nalla\s+iruk+(?:iya|inga|eenga)|nandri|"
    r"வணக்கம்|காலை\s+வணக்கம்|மாலை\s+வணக்கம்|எப்படி\s+இருக்கீங்க|எப்படி\s+இருக்க|நலமா|நன்றி"
    r")"
)

_PURE_CONVERSATIONAL_RE = re.compile(
    rf"^\s*{_GREETING_ATOM}(?:(?:\s*[,!&]+\s*|\s+and\s+|\s+){_GREETING_ATOM})?\s*[!?.]*\s*$",
    re.IGNORECASE | re.UNICODE,
)
_EXACT_GOOD_MORNING_RE = re.compile(r"^(?:good\s+morning|gm)$", re.IGNORECASE)
_EXACT_HI_RE = re.compile(r"^(?:h+i+|hey+)(?:\s+there)?$", re.IGNORECASE)

_EXACT_GOOD_MORNING_REPLY = "Good morning! 🌞 Hope you have a wonderful day!"
_EXACT_HI_REPLY = "Hey! 👋 How can I help you today?"


def _strip_greeting_punctuation(text: str) -> str:
    return re.sub(r"[!?.,;:\"']+", " ", text).strip()


def _is_pure_conversational(text: str) -> bool:
    cleaned = re.sub(r"\s+", " ", (text or "")).strip()
    if not cleaned:
        return False
    return bool(_PURE_CONVERSATIONAL_RE.fullmatch(_strip_greeting_punctuation(cleaned)))


def _fallback_conversational_reply(
    text: str,
    history: Optional[list[dict[str, Any]]] = None,
) -> str:
    """Return a warm, natural, language-matched reply for greetings and small talk."""
    norm = re.sub(r"\s+", " ", _strip_greeting_punctuation(text)).strip().lower()

    if "காலை வணக்கம்" in text:
        return "காலை வணக்கம்! 🌞 இந்த நாள் இனிய நாளாக அமைய வாழ்த்துக்கள்!"
    if "மாலை வணக்கம்" in text:
        return "மாலை வணக்கம்! 🌆 இனிய மாலைப் பொழுதாக அமையட்டும்!"
    if "வணக்கம்" in text:
        return "வணக்கம்! 😊 எப்படி இருக்கீங்க? இன்று என்ன பேசலாம்?"
    if "எப்படி இருக்க" in text or "நலமா" in text:
        return "நான் நலமாக இருக்கிறேன், நன்றி! 😊 நீங்க எப்படி இருக்கீங்க?"
    if "நன்றி" in text:
        return "பரவாயில்லை! 😊 எப்போது வேண்டுமானாலும் பேசலாம்."

    if "kaalai vanakkam" in norm:
        return "Kaalai vanakkam! 🌞 Nalla naalaga amaiyattum!"
    if "maalai vanakkam" in norm:
        return "Maalai vanakkam! 🌆 Iniya maalai vanakkam!"
    if "vanakkam" in norm:
        return "Vanakkam! 😊 Epdi irukinga? Iniku enna vishayam?"
    if any(k in norm for k in ("eppadi iruk", "epadi iruk", "epdi iruk", "nalla iruk")):
        return "Naan romba nalla iruken, nandri! 😊 Neenga epdi irukinga?"
    if "nandri" in norm:
        return "Paravailla! 😊 Eppo venalum kelunga."

    has_how_are_you = bool(
        re.search(
            r"\b(?:how\s+are\s+(?:you|u)|how\s+r\s+u|how(?:'?s|\s+is)\s+(?:it\s+going|everything)|how\s+do\s+you\s+do)\b",
            norm,
        )
    )
    has_morning = "good morning" in norm or re.fullmatch(r"gm", norm) is not None
    has_afternoon = "good afternoon" in norm
    has_evening = "good evening" in norm
    has_night = "good night" in norm
    has_hello = bool(re.search(r"\bhello+\b", norm))
    has_hi = bool(re.search(r"\b(?:h+i+|hey+)\b", norm))

    if has_how_are_you:
        if has_morning:
            return "Good morning! 🌞 I'm doing great, thanks for asking! How are you doing today?"
        if has_afternoon:
            return "Good afternoon! ☀️ I'm doing well, thanks for asking! How is your day going?"
        if has_evening:
            return "Good evening! 🌆 I'm doing great, thanks for asking! How has your day been?"
        if has_hello:
            return "Hello! 😊 I'm doing great, thanks for asking! How are you doing today?"
        if has_hi:
            return "Hey! 👋 I'm doing great, thanks for asking! How are you today?"
        return "I'm doing great, thanks for asking! 😊 How are you doing today?"

    if has_morning:
        return _EXACT_GOOD_MORNING_REPLY
    if has_afternoon:
        return "Good afternoon! ☀️ Hope your day is going well!"
    if has_evening:
        return "Good evening! 🌆 Hope you're having a relaxing evening!"
    if has_night:
        return "Good night! 🌙 Sleep well and take care!"
    if has_hello:
        if history:
            return "Hello again! 😊 What's on your mind?"
        return "Hello! 😊 Lovely to hear from you! How's your day going?"
    if has_hi:
        return _EXACT_HI_REPLY
    if re.search(r"\b(?:what'?s\s+up|whats\s+up|wassup|sup)\b", norm):
        return "Not much, just here and ready to chat! 😊 What's on your mind?"
    if re.search(r"\b(?:thanks?|thank\s+you|thx|tysm)\b", norm):
        return "You're welcome! 😊 Happy to help anytime."
    if re.search(r"\b(?:bye+|good\s*bye|see\s+y(?:ou|a)|take\s+care)\b", norm):
        return "Bye! 👋 Take care and have a great day!"
    return _EXACT_HI_REPLY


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

    def _build_kb_fallback_response(
        self,
        candidate_chunks: list[RetrievedChunk],
        active_filename: Optional[str],
        top_score: float,
    ) -> AgentResponse:
        """Serve the top matched FridgeChef KB chunk cleanly when the Gemini API is temporarily unavailable."""
        top_chunk = candidate_chunks[0]
        reply = f"Here's a suggestion from FridgeChef ({top_chunk.section}):\n\n{top_chunk.text.strip()}"
        sources_payload = [
            {
                "chunk_id": top_chunk.chunk_id,
                "source_file": top_chunk.source_file,
                "page": top_chunk.page,
                "section": top_chunk.section,
                "score": top_chunk.score,
                "citation": format_chunk_citation(top_chunk),
            }
        ]
        return AgentResponse(
            reply=reply,
            status="answered",
            document_loaded=True,
            active_document=active_filename,
            top_score=top_score,
            sources=sources_payload,
            gatekeeper_reason="Served grounded FridgeChef KB fallback during temporary LLM unavailability.",
        )

    def _is_obviously_out_of_scope(self, question: str) -> bool:
        return any(pattern.search(question) for pattern in _OUT_OF_SCOPE_PATTERNS)

    def _generate_conversational_reply(
        self,
        question: str,
        history: Optional[list[dict[str, Any]]] = None,
    ) -> str:
        norm = re.sub(r"\s+", " ", _strip_greeting_punctuation(question)).strip()
        if _EXACT_GOOD_MORNING_RE.fullmatch(norm):
            return _EXACT_GOOD_MORNING_REPLY
        if _EXACT_HI_RE.fullmatch(norm):
            return _EXACT_HI_REPLY

        if self.llm.is_configured() and hasattr(self.llm, "generate_conversational_reply"):
            try:
                reply = self.llm.generate_conversational_reply(question, history=history)
                if reply and reply.strip():
                    return reply.strip()
            except Exception:
                pass
        return _fallback_conversational_reply(question, history=history)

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
                if (
                    prev_text
                    and not _is_pure_conversational(prev_text)
                    and not self._is_obviously_out_of_scope(prev_text)
                ):
                    return f"{prev_text} — {question}"
                if _is_pure_conversational(prev_text):
                    continue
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

        # 0. Natural greeting & small-talk handling (no forced cooking or repeated intro)
        if _is_pure_conversational(cleaned):
            store_status = self.retriever.vector_store.get_status()
            reply = self._generate_conversational_reply(cleaned, history=history)
            return AgentResponse(
                reply=reply,
                status="answered",
                document_loaded=store_status.document_loaded,
                active_document=store_status.filename,
                top_score=1.0,
                sources=[],
                gatekeeper_reason="Natural greeting or conversational message.",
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
            and not c.section.startswith(("9.", "10.", "11."))
        ]
        if not candidate_chunks and retrieval.chunks:
            candidate_chunks = [
                c for c in retrieval.chunks[:3] if not c.section.startswith(("9.", "10.", "11."))
            ]

        if not candidate_chunks or retrieval.top_score < self.config.similarity_threshold:
            # Verify via LLM scope check if unsure whether query is conversational, out-of-scope, or missing recipe
            try:
                verdict = self.llm.verify_scope_and_sufficiency(
                    cleaned,
                    retrieval.chunks[:3],
                    history=history,
                )
            except LLMGenerationError:
                fallback_chunks = candidate_chunks or [
                    c for c in retrieval.chunks if not c.section.startswith(("9.", "10.", "11."))
                ]
                if fallback_chunks and _COOKING_INTENT_RE.search(cleaned):
                    return self._build_kb_fallback_response(
                        candidate_chunks=fallback_chunks,
                        active_filename=retrieval.active_filename,
                        top_score=retrieval.top_score,
                    )
                raise
            if getattr(verdict, "is_conversational", False):
                reply = self._generate_conversational_reply(cleaned, history=history)
                return AgentResponse(
                    reply=reply,
                    status="answered",
                    document_loaded=True,
                    active_document=retrieval.active_filename,
                    top_score=retrieval.top_score,
                    sources=[],
                    gatekeeper_reason=verdict.reason or "Conversational follow-up message.",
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
        try:
            verdict = self.llm.verify_scope_and_sufficiency(
                cleaned,
                candidate_chunks,
                history=history,
            )
        except LLMGenerationError:
            if _COOKING_INTENT_RE.search(cleaned):
                return self._build_kb_fallback_response(
                    candidate_chunks=candidate_chunks,
                    active_filename=retrieval.active_filename,
                    top_score=retrieval.top_score,
                )
            raise
        if getattr(verdict, "is_conversational", False):
            reply = self._generate_conversational_reply(cleaned, history=history)
            return AgentResponse(
                reply=reply,
                status="answered",
                document_loaded=True,
                active_document=retrieval.active_filename,
                top_score=retrieval.top_score,
                sources=[],
                gatekeeper_reason=verdict.reason or "Conversational follow-up message.",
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
        try:
            answer = self.llm.generate_answer(
                question=cleaned,
                relevant_chunks=verified_chunks,
                coverage=coverage_mode,
                history=history,
            )
        except LLMGenerationError:
            if _COOKING_INTENT_RE.search(cleaned):
                return self._build_kb_fallback_response(
                    candidate_chunks=verified_chunks,
                    active_filename=retrieval.active_filename,
                    top_score=retrieval.top_score,
                )
            raise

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
