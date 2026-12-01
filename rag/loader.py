"""Document loading: .txt, .md and .pdf -> plain text."""
from __future__ import annotations
import io


def load_text(name: str, data: bytes) -> str:
    """Extract text from a supported document or raise a readable error."""
    lower = name.lower()
    if lower.endswith(".pdf"):
        try:
            from pypdf import PdfReader
            reader = PdfReader(io.BytesIO(data))
            text = "\n".join((page.extract_text() or "") for page in reader.pages)
        except Exception as exc:
            raise ValueError(f"Could not read PDF '{name}': {exc}") from exc
        if not text.strip():
            raise ValueError(
                f"PDF '{name}' contains no selectable text. It may be scanned; "
                "use an OCR/text-enabled PDF."
            )
        return text
    try:
        text = data.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise ValueError(f"Could not decode '{name}' as UTF-8 text.") from exc
    if not text.strip():
        raise ValueError(f"'{name}' is empty or contains no readable text.")
    return text
