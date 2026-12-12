"""Automated RAG + Agent Controller tests covering all 7 required validation scenarios."""

from io import BytesIO
from pathlib import Path
from typing import Literal
import zlib

from docx import Document as DocxDocument
from fastapi.testclient import TestClient

from main import app
from rag.answer_generator import RelevanceVerdict
from rag.config import NO_DOCUMENT_RESPONSE, UNAVAILABLE_RESPONSE, RagConfig
from rag.embeddings import EmbeddingGenerator
from rag.router import RagServiceContainer, get_rag_container
from rag.vector_store import RetrievedChunk, VectorStore


def _build_minimal_pdf(pages: list[str]) -> bytes:
    """Create a valid multi-page uncompressed-stream PDF containing selectable text."""
    objects: list[bytes] = []
    # Object 1: Catalog, Object 2: Pages
    objects.append(b"<< /Type /Catalog /Pages 2 0 R >>")
    page_obj_nums = [3 + i * 2 for i in range(len(pages))]
    kids = " ".join(f"{n} 0 R" for n in page_obj_nums)
    objects.append(f"<< /Type /Pages /Kids [{kids}] /Count {len(pages)} >>".encode("ascii"))

    font_obj_num = 3 + len(pages) * 2

    for i, page_text in enumerate(pages):
        page_num = 3 + i * 2
        content_num = page_num + 1
        page_dict = (
            f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
            f"/Resources << /Font << /F1 {font_obj_num} 0 R >> >> "
            f"/Contents {content_num} 0 R >>"
        ).encode("ascii")
        objects.append(page_dict)

        # Escape PDF string literal characters and draw each line
        y = 740
        stream_lines = ["BT", "/F1 12 Tf"]
        for line in page_text.splitlines():
            escaped = line.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
            stream_lines.append(f"1 0 0 1 50 {y} Tm ({escaped}) Tj")
            y -= 18
        stream_lines.append("ET")
        stream_bytes = "\n".join(stream_lines).encode("latin-1", errors="replace")
        compressed = zlib.compress(stream_bytes)
        content_obj = (
            f"<< /Length {len(compressed)} /Filter /FlateDecode >>\nstream\n".encode("ascii")
            + compressed
            + b"\nendstream"
        )
        objects.append(content_obj)

    objects.append(b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>")

    buf = BytesIO()
    buf.write(b"%PDF-1.4\n")
    offsets = [0]
    for idx, obj in enumerate(objects, start=1):
        offsets.append(buf.tell())
        buf.write(f"{idx} 0 obj\n".encode("ascii"))
        buf.write(obj)
        buf.write(b"\nendobj\n")

    xref_pos = buf.tell()
    buf.write(f"xref\n0 {len(objects) + 1}\n".encode("ascii"))
    buf.write(b"0000000000 65535 f \n")
    for off in offsets[1:]:
        buf.write(f"{off:010d} 00000 n \n".encode("ascii"))
    buf.write(
        f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\nstartxref\n{xref_pos}\n%%EOF\n".encode(
            "ascii"
        )
    )
    return buf.getvalue()


def _build_docx_bytes(sections: list[tuple[str, list[str]]]) -> bytes:
    """Create a valid DOCX file with headings and Q&A paragraphs."""
    doc = DocxDocument()
    for heading, paragraphs in sections:
        doc.add_heading(heading, level=1)
        for p in paragraphs:
            doc.add_paragraph(p)
    buf = BytesIO()
    doc.save(buf)
    return buf.getvalue()


class StrictContextGroundedTestLLM:
    """Deterministic test double simulating Gemini strict context-only verification & generation."""

    def __init__(self) -> None:
        self.verify_calls: list[str] = []
        self.generate_calls: list[str] = []

    def is_configured(self) -> bool:
        return True

    def verify_sufficiency(self, question: str, chunks: list[RetrievedChunk]) -> RelevanceVerdict:
        self.verify_calls.append(question)
        q_low = question.lower()

        if "tamil nadu" in q_low or "chief minister" in q_low or "joke" in q_low:
            return RelevanceVerdict(False, "none", (), "Unrelated general knowledge.")

        if "python" in q_low:
            matching = [i for i, c in enumerate(chunks) if "python" in c.text.lower()]
            if not matching:
                return RelevanceVerdict(False, "none", (), "Python is not covered in the document.")
            return RelevanceVerdict(True, "full", tuple(matching[:2]), "Python is covered in retrieved chunk.")

        if "dress code" in q_low and ("stipend" in q_low or "allowance" in q_low):
            matching = [i for i, c in enumerate(chunks) if "stipend" in c.text.lower()]
            if matching:
                return RelevanceVerdict(
                    True,
                    "partial",
                    (matching[0],),
                    "Only stipend is covered; dress code is missing.",
                )

        if "stipend" in q_low or "paid" in q_low or "compensation" in q_low or "allowance" in q_low:
            matching = [i for i, c in enumerate(chunks) if "stipend" in c.text.lower()]
            if matching:
                return RelevanceVerdict(True, "full", (matching[0],), "Stipend info found.")

        if "duration" in q_low or "how long" in q_low or "weeks" in q_low or "months" in q_low:
            matching = [
                i for i, c in enumerate(chunks) if "duration" in c.text.lower() or "12 weeks" in c.text.lower()
            ]
            if matching:
                return RelevanceVerdict(True, "full", (matching[0],), "Duration info found.")

        if "mentor" in q_low or "supervisor" in q_low:
            matching = [i for i, c in enumerate(chunks) if "mentor" in c.text.lower()]
            if matching:
                return RelevanceVerdict(True, "full", (matching[0],), "Mentor info found.")

        return RelevanceVerdict(False, "none", (), "Not answered by retrieved internship excerpts.")

    def generate_answer(
        self,
        question: str,
        relevant_chunks: list[RetrievedChunk],
        coverage: Literal["full", "partial"] = "full",
    ) -> str:
        self.generate_calls.append(question)
        if not relevant_chunks:
            return UNAVAILABLE_RESPONSE

        chunk = relevant_chunks[0]
        q_low = question.lower()
        cite = f"(Source: {chunk.source_file}"
        if chunk.page is not None:
            cite += f", Page {chunk.page}"
        if chunk.section:
            cite += f", Section: {chunk.section}"
        cite += ")"

        if coverage == "partial":
            return (
                f"The uploaded document states that the monthly internship stipend is INR 15,000. "
                f"However, information about the dress code is not available in the document. {cite}"
            )

        if "stipend" in q_low or "paid" in q_low or "compensation" in q_low or "allowance" in q_low:
            return f"The internship offers a monthly stipend of INR 15,000. {cite}"
        if "duration" in q_low or "how long" in q_low:
            return f"The internship duration is 12 weeks (full-time). {cite}"
        if "python" in q_low and "python" in chunk.text.lower():
            return f"Yes, the internship backend stack uses Python 3.12 with FastAPI. {cite}"
        if "mentor" in q_low or "supervisor" in q_low:
            return f"Each intern is assigned a dedicated Senior Software Engineer mentor. {cite}"

        return UNAVAILABLE_RESPONSE


def _create_isolated_container(tmp_path: Path) -> tuple[RagServiceContainer, StrictContextGroundedTestLLM]:
    config = RagConfig(
        gemini_api_key="test-key",
        gemini_model="gemini-2.5-flash",
        gemini_embedding_model="gemini-embedding-001",
        embedding_provider="local",
        storage_dir=tmp_path / "rag_store",
        upload_dir=tmp_path / "rag_uploads",
        top_k=5,
        similarity_threshold=0.25,
    )
    llm = StrictContextGroundedTestLLM()
    container = RagServiceContainer(
        config=config,
        vector_store=VectorStore(storage_dir=None),
        embedder=EmbeddingGenerator(provider="local"),
        llm=llm,  # type: ignore[arg-type]
    )
    return container, llm


def test_rag_end_to_end_all_seven_scenarios(tmp_path: Path):
    container, llm = _create_isolated_container(tmp_path)
    app.dependency_overrides = {}
    import rag.router as rag_router_mod

    orig_getter = rag_router_mod.get_rag_container
    rag_router_mod.get_rag_container = lambda: container  # type: ignore[assignment]
    # Also update imported reference in main if any
    import main as main_mod

    orig_main_getter = main_mod.get_rag_container
    main_mod.get_rag_container = lambda: container  # type: ignore[assignment]

    try:
        client = TestClient(app)

        # TEST 6: Ask questions BEFORE uploading a document -> must request document upload
        pre_status = client.get("/rag/status")
        assert pre_status.status_code == 200
        assert pre_status.json()["document_loaded"] is False

        res_no_doc = client.post("/rag/chat", json={"question": "What is the internship stipend?"})
        assert res_no_doc.status_code == 200
        body_no_doc = res_no_doc.json()
        assert body_no_doc["status"] == "no_document"
        assert body_no_doc["document_loaded"] is False
        assert body_no_doc["reply"] == NO_DOCUMENT_RESPONSE
        assert len(llm.generate_calls) == 0

        # Invalid file upload check (.txt must fail)
        bad_upload = client.post(
            "/rag/upload",
            files={"file": ("notes.txt", b"hello world", "text/plain")},
        )
        assert bad_upload.status_code == 400

        # Upload a PDF internship Q&A document (note: NO Python mentioned in this PDF)
        pdf_bytes = _build_minimal_pdf(
            [
                (
                    "Section 1: Internship Overview\n"
                    "Q1: What is the internship duration?\n"
                    "A1: The internship duration is 12 weeks full-time starting in June.\n"
                    "Q2: What is the monthly internship stipend?\n"
                    "A2: Interns receive a monthly stipend of INR 15,000 paid at month end."
                ),
                (
                    "Section 2: Mentorship and Support\n"
                    "Q3: Who will guide me during the internship?\n"
                    "A3: Each intern is paired with a Senior Software Engineer mentor for weekly code reviews."
                ),
            ]
        )
        upload_res = client.post(
            "/rag/upload",
            files={"file": ("internship_faq.pdf", pdf_bytes, "application/pdf")},
        )
        assert upload_res.status_code == 201
        up_json = upload_res.json()
        assert up_json["filename"] == "internship_faq.pdf"
        assert up_json["page_count"] == 2
        assert up_json["chunk_count"] >= 2

        # TEST 1: Direct question available in the document
        t1 = client.post("/rag/chat", json={"question": "What is the monthly internship stipend?"})
        assert t1.status_code == 200
        t1_json = t1.json()
        assert t1_json["status"] == "answered"
        assert "15,000" in t1_json["reply"]
        assert "Page 1" in t1_json["reply"]

        # TEST 2: Same question in different wording (semantic retrieval)
        t2 = client.post(
            "/rag/chat",
            json={"question": "How much monthly compensation will interns get paid?"},
        )
        assert t2.status_code == 200
        t2_json = t2.json()
        assert t2_json["status"] == "answered"
        assert "15,000" in t2_json["reply"]

        # TEST 3: Question NOT available in the document (e.g. Python not in PDF, or parking policy)
        t3_python = client.post("/rag/chat", json={"question": "What is Python?"})
        assert t3_python.status_code == 200
        assert t3_python.json()["status"] == "unavailable"
        assert t3_python.json()["reply"] == UNAVAILABLE_RESPONSE

        t3_parking = client.post("/rag/chat", json={"question": "Does the office provide free cab pickup?"})
        assert t3_parking.status_code == 200
        assert t3_parking.json()["status"] == "unavailable"
        assert t3_parking.json()["reply"] == UNAVAILABLE_RESPONSE

        # TEST 4: Completely unrelated general knowledge question & joke
        t4_cm = client.post("/rag/chat", json={"question": "Who is the Chief Minister of Tamil Nadu?"})
        assert t4_cm.status_code == 200
        assert t4_cm.json()["status"] == "unavailable"
        assert t4_cm.json()["reply"] == UNAVAILABLE_RESPONSE

        t4_joke = client.post("/rag/chat", json={"question": "Tell me a joke."})
        assert t4_joke.status_code == 200
        assert t4_joke.json()["status"] == "unavailable"
        assert t4_joke.json()["reply"] == UNAVAILABLE_RESPONSE

        # TEST 5: Partially available question (stipend is in doc, dress code is not)
        t5 = client.post(
            "/rag/chat",
            json={"question": "What is the monthly stipend and the office dress code?"},
        )
        assert t5.status_code == 200
        t5_json = t5.json()
        assert t5_json["status"] == "partial"
        assert "15,000" in t5_json["reply"]
        assert "not available" in t5_json["reply"].lower()

        # TEST 7: Consecutive questions each pass independently through Agent Controller
        seq_1 = client.post("/rag/chat", json={"question": "How long is the internship?"})
        seq_2 = client.post("/rag/chat", json={"question": "Who is the Chief Minister of Tamil Nadu?"})
        seq_3 = client.post("/rag/chat", json={"question": "Will I have a mentor during the internship?"})
        assert seq_1.json()["status"] == "answered"
        assert "12 weeks" in seq_1.json()["reply"]
        assert seq_2.json()["status"] == "unavailable"
        assert seq_2.json()["reply"] == UNAVAILABLE_RESPONSE
        assert seq_3.json()["status"] == "answered"
        assert "Senior Software Engineer" in seq_3.json()["reply"]

        # BONUS: Upload a DOCX that DOES cover Python -> "What is Python?" should now succeed!
        docx_bytes = _build_docx_bytes(
            [
                (
                    "Technical Stack",
                    [
                        "Q1: What is Python used for in this internship?",
                        "A1: Python 3.12 with FastAPI is used to build backend microservices and RAG pipelines.",
                    ],
                )
            ]
        )
        docx_up = client.post(
            "/rag/upload",
            files={
                "file": (
                    "internship_tech.docx",
                    docx_bytes,
                    "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
                )
            },
        )
        assert docx_up.status_code == 201
        assert docx_up.json()["filename"] == "internship_tech.docx"

        # Old PDF facts should no longer be in KB after replacement
        old_q = client.post("/rag/chat", json={"question": "What is the monthly internship stipend?"})
        assert old_q.json()["status"] == "unavailable"
        assert old_q.json()["reply"] == UNAVAILABLE_RESPONSE

        # Python question IS now covered by the uploaded DOCX
        new_q = client.post("/rag/chat", json={"question": "What is Python used for in this internship?"})
        assert new_q.status_code == 200
        assert new_q.json()["status"] == "answered"
        assert "Python 3.12" in new_q.json()["reply"]
        assert "Technical Stack" in new_q.json()["reply"]

        # Verify Agent Controller blocks jokes/off-topic BEFORE calling LLM verifier or generator
        verify_before = len(llm.verify_calls)
        joke_res = client.post("/rag/chat", json={"question": "Tell me a joke please"})
        assert joke_res.status_code == 200
        assert joke_res.json()["reply"] == UNAVAILABLE_RESPONSE
        assert len(llm.verify_calls) == verify_before

        # Clear KB and verify subsequent question returns NO_DOCUMENT_RESPONSE again
        clr = client.delete("/rag/document")
        assert clr.status_code == 200
        assert clr.json()["document_loaded"] is False
        after_clr = client.post("/rag/chat", json={"question": "What is Python used for in this internship?"})
        assert after_clr.status_code == 200
        assert after_clr.json()["status"] == "no_document"
        assert after_clr.json()["reply"] == NO_DOCUMENT_RESPONSE
    finally:
        rag_router_mod.get_rag_container = orig_getter
        main_mod.get_rag_container = orig_main_getter


def test_gemini_llm_missing_key_and_strict_json_behavior(tmp_path: Path):
    from types import SimpleNamespace
    from unittest.mock import MagicMock
    from rag.answer_generator import GeminiRagLLM, LLMConfigurationError

    # Missing key raises LLMConfigurationError when invoked, never falling back to general knowledge
    unconfigured_llm = GeminiRagLLM(api_key="", model="gemini-2.5-flash")
    assert unconfigured_llm.is_configured() is False
    sample_chunk = RetrievedChunk(
        chunk_id="chunk_0000",
        text="Q1: What is the stipend?\nA1: INR 15,000 per month.",
        score=0.88,
        source_file="faq.pdf",
        page=1,
        section="Overview",
        chunk_index=0,
    )
    try:
        unconfigured_llm.verify_sufficiency("What is the stipend?", [sample_chunk])
        assert False, "Expected LLMConfigurationError when GEMINI_API_KEY is missing"
    except LLMConfigurationError:
        pass

    # Mocked Gemini Client validates strict JSON verdict + grounded answer generation
    configured_llm = GeminiRagLLM(api_key="fake-key", model="gemini-2.5-flash")
    mock_client = MagicMock()
    mock_client.models.generate_content.side_effect = [
        SimpleNamespace(
            text='{"sufficient": true, "coverage": "full", "relevant_indices": [0], "reason": "Stipend stated."}'
        ),
        SimpleNamespace(
            text="The monthly stipend is INR 15,000. (Source: faq.pdf, Page 1, Section: Overview)"
        ),
    ]
    configured_llm._client = mock_client

    verdict = configured_llm.verify_sufficiency("What is the stipend?", [sample_chunk])
    assert verdict.sufficient is True
    assert verdict.coverage == "full"
    assert verdict.relevant_indices == (0,)

    answer = configured_llm.generate_answer("What is the stipend?", [sample_chunk], coverage="full")
    assert "INR 15,000" in answer
    assert "Page 1" in answer

