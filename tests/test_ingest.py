from __future__ import annotations

import pypdf
import pytest

from automate_job.ingest import IngestError, extract_text


class _FakePage:
    def __init__(self, text: str, calls: list[str]) -> None:
        self._text = text
        self._calls = calls

    def extract_text(self, extraction_mode: str = "plain") -> str:
        self._calls.append(extraction_mode)
        return self._text


class _FakeReader:
    def __init__(self, pages: list[_FakePage]) -> None:
        self.pages = pages


def _patch_reader(monkeypatch: pytest.MonkeyPatch, page_texts: list[str], calls: list[str]) -> None:
    pages = [_FakePage(text, calls) for text in page_texts]
    monkeypatch.setattr(pypdf, "PdfReader", lambda _stream: _FakeReader(pages))


def test_pdf_is_read_in_layout_mode(monkeypatch):
    # The default pypdf mode splits some CVs into one word per line. Layout mode keeps
    # words on their visual line, so the pipeline gets whole sentences.
    calls: list[str] = []
    _patch_reader(monkeypatch, ["Linguagens: Python, SQL", "Resumo profissional"], calls)
    text = extract_text("cv.pdf", b"%PDF-1.4 placeholder")
    assert calls == ["layout", "layout"]
    assert "Linguagens: Python, SQL" in text
    assert "\n\n" in text  # pages are separated


def test_empty_pdf_is_reported_as_unreadable(monkeypatch):
    _patch_reader(monkeypatch, ["   ", ""], [])
    with pytest.raises(IngestError, match="no extractable text"):
        extract_text("scan.pdf", b"%PDF-1.4 placeholder")


def test_pdf_read_error_is_wrapped(monkeypatch):
    def broken(_stream):
        raise ValueError("corrupt")

    monkeypatch.setattr(pypdf, "PdfReader", broken)
    with pytest.raises(IngestError, match="Could not read the PDF"):
        extract_text("cv.pdf", b"%PDF-1.4 placeholder")
