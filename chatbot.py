import faiss
import numpy as np
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer

embedding_model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")


def load_pdf(pdf_file):

    reader = PdfReader(pdf_file)

    text = ""

    for page in reader.pages:
        page_text = page.extract_text()

        if page_text:
            text += page_text + "\n"

    return text


def create_chunks(text, chunk_size=500):

    if not text.strip():
        return []

    chunks = []

    for i in range(0, len(text), chunk_size):
        chunk = text[i : i + chunk_size]

        if chunk.strip():
            chunks.append(chunk)

    return chunks


def create_vector_store(chunks):

    if len(chunks) == 0:
        return None

    embeddings = embedding_model.encode(chunks)

    embeddings = np.array(embeddings, dtype=np.float32)

    if len(embeddings.shape) == 1:
        embeddings = embeddings.reshape(1, -1)

    dimension = embeddings.shape[1]

    index = faiss.IndexFlatL2(dimension)

    index.add(embeddings)

    return index


def retrieve(query, chunks, index, k=3):

    if index is None:
        return []

    query_embedding = embedding_model.encode([query])

    query_embedding = np.array(query_embedding, dtype=np.float32)

    distances, indices = index.search(query_embedding, min(k, len(chunks)))

    results = []

    for idx in indices[0]:
        if idx < len(chunks):
            results.append(chunks[idx])

    return results
