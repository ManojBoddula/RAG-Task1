import streamlit as st
import os
import io
import pandas as pd
from pypdf import PdfReader
from dotenv import load_dotenv

# Direct imports to bypass circular import errors in Python 3.13
from langchain_text_splitters.character import RecursiveCharacterTextSplitter
from langchain_core.prompts import ChatPromptTemplate
from langchain_community.embeddings.spacy_embeddings import SpacyEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_openai import ChatOpenAI 
from langchain_core.tools.retriever import create_retriever_tool
from langchain_classic.agents import AgentExecutor, create_tool_calling_agent

# Load environment variables
load_dotenv()

# Initialize embeddings (ensure 'python -m spacy download en_core_web_sm' was run)
embeddings = SpacyEmbeddings(model_name="en_core_web_sm")

# ----------------- PDF & CSV Processing -----------------
def pdf_read(pdf_doc_list):
    text = ""
    for file in pdf_doc_list:
        try:
            file.seek(0)
            if file.name.endswith('.pdf'):
                pdf_reader = PdfReader(io.BytesIO(file.read()))
                for page in pdf_reader.pages:
                    extracted = page.extract_text()
                    if extracted: text += extracted + "\n"
            elif file.name.endswith('.csv'):
                df = pd.read_csv(file)
                # Convert CSV to string format suitable for text retrieval
                text += f"\n--- Data from {file.name} ---\n" + df.to_string() + "\n"
        except Exception as e:
            st.error(f"Error reading {file.name}: {e}")
    return text

def get_chunks(text):
    # Optimized for Articles and Data Tables
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1200, 
        chunk_overlap=200,
        separators=["\nArticle", "\nSection", "\n\n", "\n", " "]
    )
    return text_splitter.split_text(text)

def vector_store(text_chunks):
    vector_db = FAISS.from_texts(text_chunks, embedding=embeddings)
    vector_db.save_local("faiss_db")

# ----------------- Agent Logic (The "Expert Analyst" Fix) -----------------
def get_conversational_chain(retriever_tool, ques):
    llm = ChatOpenAI(
        model="google/gemini-2.0-flash-001",
        api_key=os.getenv("OPENROUTER_API_KEY"),
        base_url="https://openrouter.ai/api/v1",
        temperature=0,
    )

    # CRITICAL: Prompt instructions to prevent "I cannot fulfill the request"
    prompt = ChatPromptTemplate.from_messages([
        ("system", """You are a Senior Technology and Investment Analyst. 
        You have access to a specialized knowledge base: 'tech_investment_database'.
        
        RULES:
        1. Always query the 'tech_investment_database' tool for any facts, statistics, or article details.
        2. If asked about 'Equity investments', '10 of 13 trends', or specific 2024 data, the tool IS your source. 
        3. Do NOT say you lack the ability to provide info. You must use the tool.
        4. Provide the FULL details found in the context. Do not summarize unless asked."""),
        ("placeholder", "{chat_history}"),
        ("human", "{input}"),
        ("placeholder", "{agent_scratchpad}"),
    ])

    tools = [retriever_tool]
    agent = create_tool_calling_agent(llm, tools, prompt)
    agent_executor = AgentExecutor(agent=agent, tools=tools, verbose=True)
    
    try:
        response = agent_executor.invoke({"input": ques})
        st.markdown(f"**Reply:**\n\n{response['output']}")
    except Exception as e:
        st.error(f"An error occurred: {e}")

def user_input(user_question):
    # Safety flag for loading FAISS
    new_db = FAISS.load_local("faiss_db", embeddings, allow_dangerous_deserialization=True)
    
    # Increase k=8 to capture enough context for statistics spread across pages
    retriever = new_db.as_retriever(search_kwargs={"k": 8})
    
    # Give the tool a descriptive name that triggers the LLM's analytical side
    retriever_tool = create_retriever_tool(
        retriever,
        "tech_investment_database", 
        "Contains detailed 2024-2025 technology trends, equity investment stats, and legal articles."
    )
    get_conversational_chain(retriever_tool, user_question)

# ----------------- Streamlit UI -----------------
def main():
    st.set_page_config(page_title="Expert RAG Agent", layout="wide")
    st.header("📊 Expert PDF & CSV Data Agent")

    user_question = st.text_input("Ask a question :")

    if user_question:
        if os.path.exists("faiss_db"):
            user_input(user_question)
        else:
            st.error("Please upload and process documents first.")

    with st.sidebar:
        st.title("Document Manager")
        pdf_docs = st.file_uploader("Upload PDF or CSV", accept_multiple_files=True)
        if st.button("Process Documents"):
            if pdf_docs:
                with st.spinner("Analyzing data..."):
                    raw_text = pdf_read(pdf_docs)
                    if raw_text.strip():
                        text_chunks = get_chunks(raw_text)
                        vector_store(text_chunks)
                        st.success("Analysis Complete! Database is ready.")
                    else:
                        st.error("No readable text found.")
            else:
                st.warning("Please upload a file.")

if __name__ == "__main__":
    main()