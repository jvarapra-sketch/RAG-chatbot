import io

import pytest

from chatbot import create_chunks, create_vector_store, load_pdf, retrieve


class DummyModel:
    def encode(self, data):
        return [[float(len(str(item))), 0.0] for item in data]


def test_create_chunks_splits_text():
    text = "hello world " * 20
    chunks = create_chunks(text, chunk_size=20)

    assert chunks
    assert all(len(chunk) <= 20 for chunk in chunks)
    assert "hello" in chunks[0]


def test_retrieve_returns_expected_results(monkeypatch):
    chunks = ["alpha", "beta", "gamma", "delta"]
    monkeypatch.setattr("chatbot.embedding_model", DummyModel())

    index = create_vector_store(chunks)
    assert index is not None

    results = retrieve("query", chunks, index, k=2)

    assert len(results) == 2
    assert all(result in chunks for result in results)


def test_load_pdf_reads_empty_pdf():
    buffer = io.BytesIO(b"%PDF-1.4\n%%EOF")

    with pytest.raises(Exception):
        load_pdf(buffer)
