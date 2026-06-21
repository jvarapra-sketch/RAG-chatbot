import streamlit as st
from openai import OpenAI

from chatbot import (
    create_chunks,
    create_vector_store,
    load_pdf,
    retrieve,
)

st.set_page_config(page_title="PDF RAG Chatbot", page_icon="🤖", layout="wide")

# Groq API client
GROQ_API_KEY = st.secrets["GROQ_API_KEY"]

client = OpenAI(
    api_key=GROQ_API_KEY,
    base_url="https://api.groq.com/openai/v1",
)

st.title("🤖 PDF RAG Chatbot")

uploaded_file = st.file_uploader("Upload PDF", type=["pdf"])

if uploaded_file:
    try:
        text = load_pdf(uploaded_file)

        st.success("PDF uploaded successfully")
        st.write("Characters extracted:", len(text))

        if len(text.strip()) == 0:
            st.error("No text found in PDF. This is likely a scanned/image PDF.")
            st.stop()

        chunks = create_chunks(text)
        st.write("Chunks created:", len(chunks))

        if len(chunks) == 0:
            st.error("No chunks created.")
            st.stop()

        index = create_vector_store(chunks)

        if index is None:
            st.error("Failed to create vector store.")
            st.stop()

    except Exception as e:
        st.error(f"PDF Processing Error: {e}")
        st.stop()

    question = st.chat_input("Ask a question...")

    if question:
        with st.chat_message("user"):
            st.write(question)

        try:
            docs = retrieve(question, chunks, index)

            context = "\n\n".join(docs)

            st.expander("Retrieved Context").write(context)

            prompt = f"""
You are a helpful assistant.

Use the PDF context if relevant.
If not available, use your own knowledge.

PDF Context:
{context}

Question:
{question}

Answer:
"""

            response = client.chat.completions.create(
                model="llama-3.3-70b-versatile",
                messages=[{"role": "user", "content": prompt}],
                temperature=0.2,
                max_tokens=1024,
            )

            answer = response.choices[0].message.content

            with st.chat_message("assistant"):
                st.write(answer)

        except Exception as e:
            st.error(f"LLM Error: {e}")

else:
    st.info("Upload a PDF to start chatting.")
