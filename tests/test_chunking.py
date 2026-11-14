import pytest

from automate_job.chunking import CHUNKERS, chunk_document
from automate_job.text import detect_language, sentence_spans, tokenize


@pytest.mark.parametrize("strategy", sorted(CHUNKERS))
def test_chunk_text_matches_source_offsets(strategy, cv_pt):
    chunks = chunk_document("cv", cv_pt, strategy)
    assert len(chunks) > 3
    for chunk in chunks:
        assert chunk.text == cv_pt[chunk.start : chunk.end]
        assert chunk.text == chunk.text.strip()
        assert chunk.text


@pytest.mark.parametrize("strategy", sorted(CHUNKERS))
def test_no_content_is_dropped(strategy, cv_pt):
    """Every bullet of the CV must land in at least one chunk."""
    chunks = chunk_document("cv", cv_pt, strategy)
    for line in cv_pt.splitlines():
        if line.startswith("- "):
            start = cv_pt.index(line)
            end = start + len(line)
            covered = set()
            for chunk in chunks:
                covered.update(range(max(start, chunk.start), min(end, chunk.end)))
            assert len(covered) == len(line), f"{strategy} lost part of: {line}"


def test_section_chunks_carry_heading_path(cv_pt):
    chunks = chunk_document("cv", cv_pt, "section")
    rag = next(c for c in chunks if "Qdrant" in c.text)
    assert rag.heading == "Projetos > Assistente de chamados com RAG"
    assert rag.index_text.startswith(rag.heading)
    assert "Bruno Tavares" not in rag.heading  # the level-1 title is left out


def test_bullet_chunks_are_one_line_each(cv_pt):
    chunks = chunk_document("cv", cv_pt, "bullet")
    assert all("\n" not in c.text for c in chunks)
    vlan = next(c for c in chunks if "VLANs" in c.text)
    assert (
        vlan.heading == "Experiência > Analista de Suporte N2 — Ponto Sul Tecnologia (2022 – atual)"
    )


def test_fixed_chunks_overlap_and_respect_size():
    text = " ".join(f"palavra{i}" for i in range(300))
    chunks = chunk_document("d", text, "fixed")
    assert all(len(c.text) <= 400 for c in chunks)
    assert all(b.start < a.end for a, b in zip(chunks, chunks[1:], strict=False))
    assert chunks[-1].end == len(text)


def test_unknown_chunker_is_rejected():
    with pytest.raises(ValueError, match="Unknown chunker"):
        chunk_document("d", "text", "nope")


def test_sentence_spans_keep_dotted_tokens_together():
    text = "Usei Node.js e Python 3.12. Depois migrei para Go; foi rápido."
    sentences = [text[s:e] for s, e in sentence_spans(text)]
    assert sentences == ["Usei Node.js e Python 3.12.", "Depois migrei para Go;", "foi rápido."]


def test_tokenize_keeps_tech_tokens_and_strips_accents():
    assert tokenize("Experiência com C++, C# e scikit-learn.") == [
        "experiencia",
        "c++",
        "c#",
        "scikit-learn",
    ]


def test_detect_language():
    assert detect_language("Experiência com desenvolvimento de APIs em Python") == "pt"
    assert detect_language("Experience with the development of APIs in Python") == "en"
