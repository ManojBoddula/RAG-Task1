import os
import requests
import streamlit as st
from dotenv import load_dotenv

from langchain_community.vectorstores import FAISS
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings

# -----------------------------
# Load API Key
# -----------------------------
load_dotenv()
OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY")

MODEL_NAME = "mistralai/mistral-7b-instruct"
BASE_URL = "https://openrouter.ai/api/v1/chat/completions"

# -----------------------------
# Streamlit UI
# -----------------------------
st.set_page_config(page_title="Multi-PDF RAG App")
st.title("📚 Multi-PDF RAG Application (OpenRouter)")

uploaded_files = st.file_uploader(
    "Upload multiple PDFs",
    type="pdf",
    accept_multiple_files=True
)

# -----------------------------
# OpenRouter Call Function
# -----------------------------
def call_openrouter(prompt):

    headers = {
        "Authorization": f"Bearer {OPENROUTER_API_KEY}",
        "Content-Type": "application/json",
        "HTTP-Referer": "http://localhost:8501",  # Required
        "X-Title": "RAG PDF App"
    }

    data = {
        "model": MODEL_NAME,
        "messages": [
            {"role": "user", "content": prompt}
        ]
    }

    response = requests.post(BASE_URL, headers=headers, json=data)
    result = response.json()

    # Error handling
    if "choices" not in result:
        return f"❌ OpenRouter Error:\n{result}"

    return result["choices"][0]["message"]["content"]


# -----------------------------
# Process PDFs
# -----------------------------
if uploaded_files:

    documents = []

    for file in uploaded_files:
        with open(file.name, "wb") as f:
            f.write(file.getbuffer())

        loader = PyPDFLoader(file.name)
        documents.extend(loader.load())

    # Split text into chunks
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200
    )

    chunks = splitter.split_documents(documents)

    # Create embeddings
    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )

    # Create FAISS vector store
    vector_store = FAISS.from_documents(chunks, embeddings)

    st.success("✅ PDFs processed successfully!")

    # Ask question
    query = st.text_input("Ask a question from uploaded PDFs")

    if query:
        relevant_docs = vector_store.similarity_search(query, k=4)

        context = "\n\n".join([doc.page_content for doc in relevant_docs])

        prompt = f"""
You are a helpful assistant.
Answer ONLY using the context below.

Context:
{context}

Question:
{query}

Answer:
"""

        answer = call_openrouter(prompt)

        st.write("### 📌 Answer")
        st.write(answer)