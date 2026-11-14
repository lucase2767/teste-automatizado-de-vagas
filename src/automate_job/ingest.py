"""Read job postings and CVs from text, markdown or PDF."""

from __future__ import annotations

import io
from pathlib import Path

MAX_BYTES = 5 * 1024 * 1024
TEXT_SUFFIXES = {".txt", ".md", ".markdown"}


class IngestError(ValueError):
    pass


def extract_text(filename: str, data: bytes) -> str:
    if len(data) > MAX_BYTES:
        raise IngestError(f"File is larger than {MAX_BYTES // (1024 * 1024)} MB.")
    suffix = Path(filename).suffix.lower()
    if suffix == ".pdf":
        from pypdf import PdfReader
        from pypdf.errors import PyPdfError

        try:
            reader = PdfReader(io.BytesIO(data))
            # Layout mode keeps words on their visual line. The default mode emits one word per
            # line on many CVs, which breaks sentences into fragments the retriever cannot use.
            text = "\n\n".join(
                (page.extract_text(extraction_mode="layout") or "") for page in reader.pages
            )
        except (PyPdfError, ValueError) as exc:
            raise IngestError(f"Could not read the PDF: {exc}") from exc
        if not text.strip():
            raise IngestError("The PDF has no extractable text (it may be a scanned image).")
        return text
    if suffix in TEXT_SUFFIXES:
        return data.decode("utf-8", errors="replace")
    raise IngestError(f"Unsupported file type {suffix!r}. Use .pdf, .txt or .md.")


def load_text(path: str | Path) -> str:
    path = Path(path)
    return extract_text(path.name, path.read_bytes())
