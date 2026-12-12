"""Document Upload Module — validates and stores uploaded PDF and DOCX files."""

from pathlib import Path
import re

ALLOWED_EXTENSIONS = {".pdf", ".docx"}
MAX_FILE_SIZE_BYTES = 20 * 1024 * 1024  # 20 MB


class DocumentUploadError(ValueError):
    """Raised when an uploaded document fails validation."""


def sanitize_filename(filename: str) -> str:
    """Return a filesystem-safe basename preserving extension."""
    base = Path(filename or "").name.strip()
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", base).strip("._")
    return cleaned or "internship_document"


def validate_document_bytes(filename: str, content: bytes) -> str:
    """Validate extension, non-empty size, and binary signature for PDF/DOCX."""
    if not filename:
        raise DocumentUploadError("A PDF or DOCX filename is required.")

    ext = Path(filename).suffix.lower()
    if ext not in ALLOWED_EXTENSIONS:
        raise DocumentUploadError(
            f"Unsupported file type '{ext or 'unknown'}'. Only PDF (.pdf) and Word (.docx) documents are supported."
        )

    if not content:
        raise DocumentUploadError("The uploaded document is empty.")

    if len(content) > MAX_FILE_SIZE_BYTES:
        raise DocumentUploadError("Document exceeds the maximum allowed size of 20 MB.")

    if ext == ".pdf" and not content.lstrip().startswith(b"%PDF"):
        raise DocumentUploadError("Invalid PDF file signature. Please upload a valid PDF document.")

    if ext == ".docx" and not content.startswith(b"PK"):
        raise DocumentUploadError("Invalid DOCX file signature. Please upload a valid Word (.docx) document.")

    return ext


def save_uploaded_document(filename: str, content: bytes, upload_dir: Path) -> Path:
    """Validate and persist an uploaded PDF or DOCX file inside upload_dir."""
    validate_document_bytes(filename, content)
    upload_dir.mkdir(parents=True, exist_ok=True)
    safe_name = sanitize_filename(filename)
    target_path = upload_dir / safe_name
    target_path.write_bytes(content)
    return target_path
