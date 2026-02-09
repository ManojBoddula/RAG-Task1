## RAG-Based PDF & CSV Expert Agent ##
An advanced Retrieval-Augmented Generation (RAG) system built with LangChain, Streamlit, and FAISS. This agent is specifically engineered to extract full-text articles and precise financial statistics from legal and technical documents.

-->Key Features
Multi-Format Support: Seamlessly process both PDFs and CSV files.

High-Fidelity Retrieval: Custom chunking logic to preserve legal article integrity.

Expert Analyst Persona: Engineered prompts to prevent LLM "laziness" and ensure exhaustive answers.

Source Transparency: Interactive UI element to view the exact text chunks used for the answer.

--->System Architecture
The system follows a standard RAG pipeline enhanced with an autonomous agent loop:

Ingestion: Files are converted into standardized raw text.

Indexing: Text is split into overlapping semantic units (chunks).

Vectorization: Spacy embeddings convert text into 300-dimensional vectors.

Storage: Vectors are stored in a local FAISS index for millisecond-latency retrieval.

Agentic Loop: The LLM decides whether it needs the tool to answer the query, retrieves k=8 chunks, and synthesizes the final response.

-->Technical Deep Dive
1. Embedding Creation
Model: en_core_web_sm (via Spacy).

Logic: We chose Spacy for its reliability in handling technical terminology without high API costs. Each text chunk is mapped to a vector space where semantically similar concepts (e.g., "Equity" and "Capital") are mathematically close to each other.

2. Chunking Strategy
Method: RecursiveCharacterTextSplitter.

Parameters: chunk_size=1200, chunk_overlap=200.

Separators: Custom list ["\nArticle", "\nSection", "\n\n", "\n", " "].

Rationale: By including \nArticle as a high-priority separator, we minimize the chance of splitting a legal clause in half, which is critical for providing the "Full Info" required in legal queries.

3. Retrieval Logic
Search Type: Similarity Search (Euclidean Distance).

K-Value: 8.

Refinement: We increased the retrieval count from the default 4 to 8. This ensures that even if a relevant fact is buried in a summary or split across pages, the LLM receives enough context to reconstruct the full answer.

4. Prompt Design
The core of this system is a Constraint-Based Prompt.

Identity: "Senior Technology and Investment Analyst."

Negative Constraint: "Do NOT summarize."

Positive Instruction: "Provide the FULL TEXT exactly as written."

Fallback: Clear instructions on how to handle missing data to prevent hallucinations.

--->Demo: 5 Key Test Cases
Article Retrieval: "What is Article 4 of the constitution?" (Tests full-text extraction).

Data Extraction: "What happened to equity investments in 10 of 13 trends?" (Tests high-precision retrieval).

CSV Analysis: "What is the average value in column X of the uploaded CSV?" (Tests tabular data handling).

Comparison: "How does Section 2 differ from Section 5?" (Tests multi-chunk synthesis).

Inference: "Based on the 2024 trends, what is the biggest risk mentioned?" (Tests analytical reasoning).