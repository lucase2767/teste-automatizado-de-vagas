import numpy as np
import pytest

from automate_job.chunking import chunk_document
from automate_job.embeddings import HashingEmbedder
from automate_job.retrieval import RETRIEVERS, build_retriever


@pytest.mark.parametrize("name", RETRIEVERS)
def test_retrievers_find_the_obvious_chunk(name, cv_pt):
    chunks = chunk_document("cv", cv_pt, "section")
    retriever = build_retriever(name)
    retriever.index(chunks)
    hits = retriever.search("firewalls e VPN em redes", k=3)
    assert len(hits) == 3
    assert "pfSense" in hits[0].chunk.text
    assert hits[0].score >= hits[1].score >= hits[2].score


def test_hashing_embedder_is_normalised_and_deterministic():
    embedder = HashingEmbedder()
    a = embedder.embed(["Docker e Kubernetes", "receita de bolo de cenoura"])
    b = embedder.embed(["Docker e Kubernetes", "receita de bolo de cenoura"])
    assert np.allclose(a, b)
    assert np.allclose(np.linalg.norm(a, axis=1), 1.0)
    query = embedder.embed(["experiência com Docker"])[0]
    assert a[0] @ query > a[1] @ query


def test_empty_index_returns_nothing():
    retriever = build_retriever("hybrid")
    retriever.index([])
    assert retriever.search("qualquer coisa", k=5) == []


def test_unknown_retriever_is_rejected():
    with pytest.raises(ValueError, match="Unknown retriever"):
        build_retriever("faiss")
