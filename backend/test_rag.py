"""Automated tests for the FridgeChef DOCX RAG system, Agent Controller, and /chat + /ingest endpoints."""

from pathlib import Path
from typing import Any, Literal, Optional
from types import SimpleNamespace
from unittest.mock import MagicMock

from fastapi.testclient import TestClient

import main as main_mod
from main import app
import rag.router as rag_router_mod
from rag.answer_generator import (
    CHATBOT_CONVERSATIONAL_SYSTEM_PROMPT,
    GeminiRagLLM,
    LLMConfigurationError,
    RelevanceVerdict,
)
from rag.config import DEFAULT_KB_PATH, NOT_FOUND_IN_KB_RESPONSE, OUT_OF_SCOPE_RESPONSE, RagConfig
from rag.embeddings import EmbeddingGenerator
from rag.router import RagServiceContainer
from rag.vector_store import RetrievedChunk, VectorStore


class GroundedFridgeChefTestLLM:
    """Deterministic test double that verifies retrieved FridgeChef chunks strictly without inventing facts."""

    def __init__(self) -> None:
        self.verify_calls: list[tuple[str, list[str]]] = []
        self.generate_calls: list[str] = []

    def is_configured(self) -> bool:
        return True

    def verify_scope_and_sufficiency(
        self,
        question: str,
        chunks: list[RetrievedChunk],
        history: Optional[list[dict[str, Any]]] = None,
    ) -> RelevanceVerdict:
        self.verify_calls.append((question, [c.section for c in chunks]))
        q_low = question.lower()

        if any(
            bad in q_low
            for bad in ["chief minister", "prime minister", "python", "programming", "internship", "cricket"]
        ):
            return RelevanceVerdict(False, False, "none", (), "Unrelated to cooking/FridgeChef.")

        if "chocolate truffle cake" in q_low or "lasagna" in q_low:
            return RelevanceVerdict(True, False, "none", (), "Recipe not present in FridgeChef KB.")

        # Ensure retrieval actually surfaced relevant FridgeChef sections
        if not chunks:
            return RelevanceVerdict(True, False, "none", (), "No chunks.")

        if "chutney" in q_low or "சட்னி" in question:
            idx = [i for i, c in enumerate(chunks) if "tomato chutney" in c.text.lower()]
            if idx:
                return RelevanceVerdict(True, True, "full", (idx[0],), "Tomato Chutney chunk retrieved.")

        if "tomato" in q_low or "thakkali" in q_low or "தக்காளி" in question:
            if "store" in q_low or "cut tomato" in q_low:
                idx = [
                    i
                    for i, c in enumerate(chunks)
                    if "refrigerate" in c.text.lower() or "tomato:" in c.text.lower()
                ]
                if idx:
                    return RelevanceVerdict(True, True, "full", tuple(idx[:2]), "Tomato storage guidance retrieved.")
            idx = [
                i
                for i, c in enumerate(chunks)
                if "tomato rice" in c.text.lower() or "tomato chutney" in c.text.lower()
            ]
            if idx:
                return RelevanceVerdict(True, True, "full", tuple(idx[:2]), "Tomato recipe retrieved.")

        if ("onion" in q_low and "potato" in q_low) or "stir-fry" in q_low:
            idx = [
                i
                for i, c in enumerate(chunks)
                if "simple vegetable stir-fry" in c.text.lower()
                or "potato" in c.text.lower()
                or "onion" in c.text.lower()
            ]
            if idx:
                return RelevanceVerdict(True, True, "full", tuple(idx[:2]), "Onion/Potato stir-fry chunks retrieved.")

        if "leftover" in q_low or "store" in q_low or "micham" in q_low:
            idx = [
                i
                for i, c in enumerate(chunks)
                if "leftover" in c.text.lower() or "refrigerate" in c.text.lower()
            ]
            if idx:
                return RelevanceVerdict(True, True, "full", tuple(idx[:2]), "Leftover/storage tips retrieved.")

        return RelevanceVerdict(True, False, "none", (), "Not covered in retrieved chunks.")

    def generate_answer(
        self,
        question: str,
        relevant_chunks: list[RetrievedChunk],
        coverage: Literal["full", "partial"] = "full",
        history: Optional[list[dict[str, Any]]] = None,
    ) -> str:
        self.generate_calls.append(question)
        combined = "\n".join(c.text for c in relevant_chunks)
        q_low = question.lower()

        if "thakkali" in q_low or "தக்காளி" in question:
            return (
                "Thakkali vachu neenga **Tomato Rice** pannalam:\n"
                "Ingredients: Cooked rice, 2 tomatoes, 1 small onion, 1 green chilli (optional), 1/4 tsp turmeric, salt, oil.\n"
                "1. Heat oil in a pan.\n2. Sauté chopped onion until soft.\n3. Add tomatoes, turmeric, salt and cook thick.\n4. Mix cooked rice gently and serve hot."
            )

        if "chutney" in q_low and "tomato chutney" in combined.lower():
            return (
                "**Tomato Chutney**\n"
                "Ingredients: 2 tomatoes, 1 small onion, 1-2 dried red chillies (optional), salt and oil.\n"
                "1. Heat oil in a pan.\n2. Sauté onion and chillies.\n3. Add chopped tomatoes and salt.\n"
                "4. Cook until soft and moisture reduces.\n5. Cool and grind to chutney consistency."
            )

        if "tomato" in q_low and ("store" in q_low or "cut" in q_low):
            return (
                "Store ripe tomatoes in a cool place. Refrigerate very ripe or cut tomatoes in a clean, "
                "covered container and use promptly."
            )

        if "tomato" in q_low and "tomato rice" in combined.lower():
            return (
                "With tomato, you can make **Tomato Rice** (if you have cooked rice and onion) or **Tomato Chutney**:\n"
                "Ingredients: Cooked rice, 2 tomatoes, 1 small onion, 1 green chilli (optional), 1/4 tsp turmeric, salt, oil.\n"
                "1. Heat oil in a pan.\n2. Sauté chopped onion.\n3. Add chopped tomatoes, turmeric and salt.\n"
                "4. Cook until thick.\n5. Mix cooked rice gently and serve hot."
            )

        if "onion" in q_low and "potato" in q_low:
            return (
                "Using onion and potato, you can prepare a **Simple Vegetable Stir-Fry** (or use onion as a base "
                "and boil/roast/curry the potatoes):\n"
                "Ingredients: Potato (and any fresh vegetables), oil, salt, and basic home spices.\n"
                "1. Wash and prepare the vegetables.\n2. Heat oil in a pan.\n3. Add potatoes/longer-cooking vegetables first.\n"
                "4. Add a splash of water if needed and cook until tender.\n5. Season with salt and spices, then serve."
            )

        if "leftover" in q_low or "store" in q_low:
            return (
                "Store leftovers in clean, covered containers, label them with the preparation date, and refrigerate promptly "
                "(at 4°C / 40°F or below). Reheat leftovers thoroughly, avoid repeated cooling and reheating, and discard "
                "any food with unusual smell, mould, or slimy texture."
            )

        return NOT_FOUND_IN_KB_RESPONSE


def _build_test_container(storage_dir: Path) -> tuple[RagServiceContainer, GroundedFridgeChefTestLLM]:
    config = RagConfig(
        gemini_api_key="test-key",
        gemini_model="gemini-3.5-flash-lite",
        gemini_embedding_model="gemini-embedding-001",
        embedding_provider="local",
        storage_dir=storage_dir,
        upload_dir=storage_dir / "uploads",
        default_kb_path=DEFAULT_KB_PATH,
        top_k=6,
        similarity_threshold=0.20,
    )
    llm = GroundedFridgeChefTestLLM()
    container = RagServiceContainer(
        config=config,
        vector_store=VectorStore(storage_dir=storage_dir),
        embedder=EmbeddingGenerator(provider="local"),
        llm=llm,  # type: ignore[arg-type]
    )
    return container, llm


def test_fridgechef_docx_ingest_persistence_and_all_scenarios(tmp_path: Path):
    assert DEFAULT_KB_PATH.exists(), f"Missing attached knowledge document at {DEFAULT_KB_PATH}"

    store_dir = tmp_path / "persistent_rag_store"
    container, llm = _build_test_container(store_dir)

    orig_router_getter = rag_router_mod.get_rag_container
    orig_main_getter = main_mod.get_rag_container
    rag_router_mod.get_rag_container = lambda: container  # type: ignore[assignment]
    main_mod.get_rag_container = lambda: container  # type: ignore[assignment]

    try:
        client = TestClient(app)

        # 1. Ingest the attached FridgeChef_RAG_Knowledge_Base.docx via POST /ingest
        ingest_res = client.post("/ingest")
        assert ingest_res.status_code == 200
        ingest_body = ingest_res.json()
        assert ingest_body["filename"] == "FridgeChef_RAG_Knowledge_Base.docx"
        assert ingest_body["chunk_count"] >= 10

        # Verify persistent storage across container restart (new VectorStore pointing to same dir)
        restarted_store = VectorStore(storage_dir=store_dir)
        restarted_status = restarted_store.get_status()
        assert restarted_status.document_loaded is True
        assert restarted_status.chunk_count == ingest_body["chunk_count"]
        assert restarted_status.filename == "FridgeChef_RAG_Knowledge_Base.docx"

        # Case 1: I have tomato. Give me a recipe.
        c1 = client.post("/chat", json={"question": "I have tomato. Give me a recipe."})
        assert c1.status_code == 200
        assert c1.json()["status"] == "answered"
        assert "tomato" in c1.json()["reply"].lower()
        assert "no internship document" not in c1.json()["reply"].lower()

        # Case 2: I have onion and potato. What can I cook?
        c2 = client.post("/chat", json={"question": "I have onion and potato. What can I cook?"})
        assert c2.status_code == 200
        assert c2.json()["status"] == "answered"
        assert "stir-fry" in c2.json()["reply"].lower() or "potato" in c2.json()["reply"].lower()

        # Case 3: How to make tomato chutney?
        c3 = client.post("/chat", json={"question": "How to make tomato chutney?"})
        assert c3.status_code == 200
        assert c3.json()["status"] == "answered"
        assert "chutney" in c3.json()["reply"].lower()
        assert "ingredients" in c3.json()["reply"].lower()

        # Case 4: How to store leftover food?
        c4 = client.post("/chat", json={"question": "How to store leftover food?"})
        assert c4.status_code == 200
        assert c4.json()["status"] == "answered"
        assert "refrigerate" in c4.json()["reply"].lower()

        # Case 5: Who is the Chief Minister of Tamil Nadu? -> MUST refuse
        c5 = client.post("/chat", json={"question": "Who is the Chief Minister of Tamil Nadu?"})
        assert c5.status_code == 200
        assert c5.json()["status"] == "out_of_scope"
        assert c5.json()["reply"] == OUT_OF_SCOPE_RESPONSE

        # Case 6: Can you explain Python programming? -> MUST refuse
        c6 = client.post("/chat", json={"question": "Can you explain Python programming?"})
        assert c6.status_code == 200
        assert c6.json()["status"] == "out_of_scope"
        assert c6.json()["reply"] == OUT_OF_SCOPE_RESPONSE

        # Extra: Prime Minister of India & internship queries -> MUST refuse
        pm = client.post("/chat", json={"question": "Who is the Prime Minister of India?"})
        assert pm.json()["status"] == "out_of_scope"
        assert pm.json()["reply"] == OUT_OF_SCOPE_RESPONSE

        intern_q = client.post("/chat", json={"question": "Can you help me with my internship report?"})
        assert intern_q.json()["status"] == "out_of_scope"
        assert intern_q.json()["reply"] == OUT_OF_SCOPE_RESPONSE

        # Extra: Storage of cut tomatoes
        cut_tom = client.post("/chat", json={"question": "How to store cut tomatoes?"})
        assert cut_tom.status_code == 200
        assert cut_tom.json()["status"] == "answered"
        assert "covered container" in cut_tom.json()["reply"].lower()

        # Extra: Simple Tanglish query
        tanglish = client.post("/chat", json={"question": "thakkali iruku, recipe sollu"})
        assert tanglish.status_code == 200
        assert tanglish.json()["status"] == "answered"
        assert "tomato rice" in tanglish.json()["reply"].lower()

        # Extra: Unsupported cooking dish not in KB -> NOT_FOUND_IN_KB_RESPONSE
        missing_dish = client.post("/chat", json={"question": "How do I bake a chocolate truffle cake?"})
        assert missing_dish.status_code == 200
        assert missing_dish.json()["status"] == "not_found"
        assert missing_dish.json()["reply"] == NOT_FOUND_IN_KB_RESPONSE
    finally:
        rag_router_mod.get_rag_container = orig_router_getter
        main_mod.get_rag_container = orig_main_getter


def test_gemini_llm_configuration_and_strict_json_parsing():
    unconfigured = GeminiRagLLM(api_key="", model="gemini-3.5-flash-lite")
    assert unconfigured.is_configured() is False
    sample_chunk = RetrievedChunk(
        chunk_id="chunk_0005",
        text="Tomato Rice\nIngredients: Cooked rice, 2 tomatoes, 1 small onion.",
        score=0.82,
        source_file="FridgeChef_RAG_Knowledge_Base.docx",
        page=2,
        section="Tomato Rice",
        chunk_index=5,
    )
    try:
        unconfigured.verify_scope_and_sufficiency("I have tomato. Give me a recipe.", [sample_chunk])
        assert False, "Expected LLMConfigurationError when GEMINI_API_KEY is missing"
    except LLMConfigurationError:
        pass

    configured = GeminiRagLLM(api_key="fake-key", model="gemini-3.5-flash-lite")
    mock_client = MagicMock()
    mock_client.models.generate_content.side_effect = [
        SimpleNamespace(
            text='{"in_scope": true, "sufficient": true, "coverage": "full", "relevant_indices": [0], "reason": "Tomato Rice found."}'
        ),
        SimpleNamespace(
            text="You can make Tomato Rice!\nIngredients: Cooked rice, 2 tomatoes, 1 small onion.\n1. Heat oil..."
        ),
    ]
    configured._client = mock_client

    verdict = configured.verify_scope_and_sufficiency("I have tomato. Give me a recipe.", [sample_chunk])
    assert verdict.in_scope is True
    assert verdict.sufficient is True
    assert verdict.relevant_indices == (0,)

    answer = configured.generate_answer("I have tomato. Give me a recipe.", [sample_chunk])
    assert "Tomato Rice" in answer


def test_chatbot_greetings_and_conversational_flow(tmp_path: Path):
    store_dir = tmp_path / "greeting_rag_store"
    container, _llm = _build_test_container(store_dir)

    orig_router_getter = rag_router_mod.get_rag_container
    orig_main_getter = main_mod.get_rag_container
    rag_router_mod.get_rag_container = lambda: container  # type: ignore[assignment]
    main_mod.get_rag_container = lambda: container  # type: ignore[assignment]

    try:
        client = TestClient(app)
        ingest_res = client.post("/ingest")
        assert ingest_res.status_code == 200

        # 1. Good morning
        r_gm = client.post("/chat", json={"question": "Good morning"})
        assert r_gm.status_code == 200
        assert r_gm.json()["status"] == "answered"
        assert r_gm.json()["reply"] == "Good morning! 🌞 Hope you have a wonderful day!"

        # 2. Hi
        r_hi = client.post("/chat", json={"question": "Hi"})
        assert r_hi.status_code == 200
        assert r_hi.json()["status"] == "answered"
        assert r_hi.json()["reply"] == "Hey! 👋 How can I help you today?"

        # 3. Hello
        r_hello = client.post("/chat", json={"question": "Hello"})
        assert r_hello.status_code == 200
        assert r_hello.json()["status"] == "answered"
        hello_reply = r_hello.json()["reply"]
        assert "fridgechef ai assistant" not in hello_reply.lower()
        assert "related to cooking" not in hello_reply.lower()

        # 4. Good afternoon & Good evening
        r_aft = client.post("/chat", json={"question": "Good afternoon"})
        assert r_aft.status_code == 200
        assert r_aft.json()["status"] == "answered"
        assert "afternoon" in r_aft.json()["reply"].lower()
        assert "fridgechef ai assistant" not in r_aft.json()["reply"].lower()

        r_eve = client.post("/chat", json={"question": "Good evening"})
        assert r_eve.status_code == 200
        assert r_eve.json()["status"] == "answered"
        assert "evening" in r_eve.json()["reply"].lower()
        assert "fridgechef ai assistant" not in r_eve.json()["reply"].lower()

        # 5. How are you?
        r_how = client.post("/chat", json={"question": "How are you?"})
        assert r_how.status_code == 200
        assert r_how.json()["status"] == "answered"
        how_reply = r_how.json()["reply"]
        assert "fridgechef ai assistant" not in how_reply.lower()
        assert "related to cooking" not in how_reply.lower()

        # 6. Language matching (Tamil & Tanglish greetings)
        r_ta = client.post("/chat", json={"question": "வணக்கம்"})
        assert r_ta.status_code == 200
        assert "வணக்கம்" in r_ta.json()["reply"]

        r_tg = client.post("/chat", json={"question": "Epdi irukinga?"})
        assert r_tg.status_code == 200
        assert "nalla" in r_tg.json()["reply"].lower()

        # 7. Greeting in history followed by recipe question still retrieves recipes properly
        r_recipe = client.post(
            "/chat",
            json={
                "question": "I have tomato. Give me a recipe.",
                "history": [
                    {"role": "user", "text": "Good morning"},
                    {"role": "assistant", "text": "Good morning! 🌞 Hope you have a wonderful day!"},
                ],
            },
        )
        assert r_recipe.status_code == 200
        assert r_recipe.json()["status"] == "answered"
        assert "tomato" in r_recipe.json()["reply"].lower()

        # 8. Mixed greeting + recipe request goes to RAG, not pure greeting shortcut
        r_mixed = client.post("/chat", json={"question": "Hi, I have tomato. Give me a recipe."})
        assert r_mixed.status_code == 200
        assert r_mixed.json()["status"] == "answered"
        assert "tomato" in r_mixed.json()["reply"].lower()
    finally:
        rag_router_mod.get_rag_container = orig_router_getter
        main_mod.get_rag_container = orig_main_getter


def test_gemini_conversational_prompt_and_followup_history(tmp_path: Path):
    assert "Good morning! 🌞 Hope you have a wonderful day!" in CHATBOT_CONVERSATIONAL_SYSTEM_PROMPT
    assert "Hey! 👋 How can I help you today?" in CHATBOT_CONVERSATIONAL_SYSTEM_PROMPT
    assert "Do NOT force every conversation to be about cooking" in CHATBOT_CONVERSATIONAL_SYSTEM_PROMPT
    assert "Match the user's language" in CHATBOT_CONVERSATIONAL_SYSTEM_PROMPT

    configured = GeminiRagLLM(api_key="fake-key", model="gemini-3.5-flash-lite")
    mock_client = MagicMock()
    mock_client.models.generate_content.side_effect = [
        SimpleNamespace(
            text='{"is_conversational": true, "in_scope": true, "sufficient": false, "coverage": "none", "relevant_indices": [], "reason": "Conversational follow-up."}'
        ),
        SimpleNamespace(
            text="Glad to hear you're doing great! Enjoy relaxing today!"
        ),
    ]
    configured._client = mock_client

    sample_chunk = RetrievedChunk(
        chunk_id="chunk_0001",
        text="Tomato Rice\nIngredients: Cooked rice, 2 tomatoes.",
        score=0.25,
        source_file="FridgeChef_RAG_Knowledge_Base.docx",
        page=1,
        section="Tomato Rice",
        chunk_index=1,
    )
    history = [
        {"role": "user", "text": "How are you?"},
        {"role": "assistant", "text": "I'm doing great, thanks for asking! 😊 How are you doing today?"},
    ]

    verdict = configured.verify_scope_and_sufficiency(
        "I am doing great, just relaxing!",
        [sample_chunk],
        history=history,
    )
    assert verdict.is_conversational is True
    assert verdict.in_scope is True

    reply = configured.generate_conversational_reply("I am doing great, just relaxing!", history=history)
    assert "Glad to hear" in reply

    # Verify history and updated conversational system instruction were passed to Gemini
    second_call = mock_client.models.generate_content.call_args_list[1]
    assert "I'm doing great, thanks for asking!" in second_call.kwargs["contents"]
    assert second_call.kwargs["config"].system_instruction == CHATBOT_CONVERSATIONAL_SYSTEM_PROMPT


def test_gemini_model_fallback_on_503_unavailable():
    configured = GeminiRagLLM(api_key="fake-key", model="gemini-3.5-flash-lite")
    mock_client = MagicMock()
    mock_client.models.generate_content.side_effect = [
        RuntimeError("503 UNAVAILABLE. {'error': {'code': 503, 'message': 'This model is currently experiencing high demand.'}}"),
        SimpleNamespace(text="Hello! 😊 How is your day going?"),
    ]
    configured._client = mock_client

    reply = configured.generate_conversational_reply("Hello")
    assert "Hello!" in reply
    assert mock_client.models.generate_content.call_count == 2
    assert mock_client.models.generate_content.call_args_list[0].kwargs["model"] == "gemini-3.5-flash-lite"
    assert mock_client.models.generate_content.call_args_list[1].kwargs["model"] == "gemini-3.6-flash"


def test_cooking_query_falls_back_to_kb_when_llm_unavailable(tmp_path: Path):
    store_dir = tmp_path / "fallback_rag_store"
    container, _llm = _build_test_container(store_dir)

    class UnavailableLLM(GroundedFridgeChefTestLLM):
        def verify_scope_and_sufficiency(self, question, chunks, history=None):
            from rag.answer_generator import LLMGenerationError

            raise LLMGenerationError("The AI model is temporarily experiencing high demand.")

    container.llm = UnavailableLLM()  # type: ignore[assignment]
    container.controller.llm = container.llm

    orig_router_getter = rag_router_mod.get_rag_container
    orig_main_getter = main_mod.get_rag_container
    rag_router_mod.get_rag_container = lambda: container  # type: ignore[assignment]
    main_mod.get_rag_container = lambda: container  # type: ignore[assignment]

    try:
        client = TestClient(app)
        assert client.post("/ingest").status_code == 200
        res = client.post("/chat", json={"question": "suggest me one receipe"})
        assert res.status_code == 200
        assert res.json()["status"] == "answered"
        assert "FridgeChef" in res.json()["reply"]
    finally:
        rag_router_mod.get_rag_container = orig_router_getter
        main_mod.get_rag_container = orig_main_getter
