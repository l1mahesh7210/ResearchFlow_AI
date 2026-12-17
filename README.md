
---

**ResearchFlow AI – Local, Evidence-Based Research Assistance.**






# ResearchFlow_AI
### Advanced AI Research Assistant using Retrieval-Augmented Generation (RAG)

ResearchFlow_AI is a locally running AI research assistant that allows users to upload research papers in PDF format, ask questions about their contents, and receive evidence-based answers with source citations.

The project combines document processing, semantic search, keyword search, hybrid retrieval, Cross-Encoder reranking, and a local Large Language Model (LLM).

## 1. Project Features

- Upload research papers in PDF format.
- Extract and clean PDF text.
- Split documents into overlapping text chunks.
- Generate text embeddings.
- Store and search embeddings using FAISS.
- Perform keyword search using BM25.
- Perform semantic search using Sentence Transformers.
- Combine search results using Reciprocal Rank Fusion (RRF).
- Rerank retrieved passages using a Cross-Encoder.
- Generate answers using a locally running Ollama model.
- Display answers with source citations.
- Reject questions that do not have sufficient supporting evidence.
- Provide a Streamlit user interface.

## 2. System Architecture

```text
              Research Paper PDF
                      |
                      v
              PDF Text Extraction
                      |
                      v
               Text Cleaning
                      |
                      v
                Text Chunking
                      |
                      v
             Embedding Generation
                      |
                      v
                FAISS Index
                      |
                      v
                User Question
                      |
                      v
               Hybrid Retrieval
                /           \
           BM25 Search   Semantic Search
                \           /
                      |
                      v
              Reciprocal Rank Fusion
                      |
                      v
              Cross-Encoder Reranking
                      |
                      v
               Relevant Context
                      |
                      v
                 Ollama LLM
                      |
                      v
              Grounded RAG Answer
                      |
                      v
             Source Citations
```

## 3. Technologies Used

| Technology | Purpose |
|---|---|
| Python | Main programming language |
| Streamlit | User interface |
| PyMuPDF | PDF text extraction |
| Sentence Transformers | Text embeddings |
| FAISS | Vector similarity search |
| BM25 | Keyword-based retrieval |
| Cross-Encoder | Search result reranking |
| Ollama | Local LLM execution |
| Qwen 2.5 3B | Answer generation |
| PyTorch | Deep learning framework |
| NumPy | Numerical operations |
| Pytest | Automated testing |

### Models

**Embedding model**

`sentence-transformers/all-MiniLM-L6-v2`

- Embedding dimension: 384

**Reranking model**

`cross-encoder/ms-marco-MiniLM-L-6-v2`

**Language model**

`qwen2.5:3b`

## 4. Project Structure

```text
ResearchFlow_AI/
│
├── app.py
├── README.md
├── requirements.txt
│
├── data/
│   ├── uploads/
│   └── processed/
│       ├── chunks.json
│       ├── embeddings.json
│       ├── chunk_metadata.json
│       └── faiss_index.bin
│
├── database/
│
├── vector_store/
│
├── src/
│   ├── chunking.py
│   ├── chunk_storage.py
│   ├── chunk_validator.py
│   ├── cross_encoder_reranker.py
│   ├── embedding_generator.py
│   ├── hybrid_search.py
│   ├── keyword_search.py
│   ├── llm_client.py
│   ├── pdf_processor.py
│   ├── rag_answer.py
│   ├── rag_pipeline.py
│   ├── retrieval_pipeline.py
│   ├── semantic_search.py
│   ├── text_cleaner.py
│   └── vector_database.py
│
└── tests/
    ├── test_rrf.py
    ├── test_hybrid_search.py
    ├── test_cross_encoder.py
    ├── test_rag_answer.py
    ├── test_rag_pipeline.py
    ├── test_llm_client.py
    ├── test_pdf_processor.py
    ├── test_vector_database.py
    └── other diagnostic and evaluation tests
```

## 5. Installation

### Prerequisites

- Python
- Anaconda or Miniconda (optional)
- Ollama
- Git (optional)

### Step 1: Open the project directory

```powershell
cd ResearchFlow_AI
```

### Step 2: Install Python dependencies

```powershell
pip install -r requirements.txt
```

### Step 3: Install and configure Ollama

Install Ollama from:

https://ollama.com/

Download the language model:

```powershell
ollama pull qwen2.5:3b
```

Make sure Ollama is running locally.

## 6. Run the Application

From the project root directory, execute:

```powershell
python -m streamlit run app.py
```

Open the local application:

http://localhost:8501

## 7. How to Use

1. Start the Streamlit application.
2. Upload a research paper in PDF format.
3. Wait for document processing to complete.
4. Enter a question related to the uploaded research paper.
5. Submit the question.
6. Review the generated answer.
7. Check the source citations and retrieved research evidence.

## 8. Retrieval-Augmented Generation Pipeline

ResearchFlow_AI uses multiple retrieval and generation techniques.

### PDF Processing
Extracts text from PDF pages and removes unnecessary publication material.

### Text Chunking
Splits extracted text into smaller overlapping passages.

### Embedding Generation
Converts text chunks into numerical vectors using Sentence Transformers.

### Vector Search
FAISS performs similarity search over the document embeddings.

### Keyword Search
BM25 retrieves passages based on matching terms.

### Hybrid Search
Combines keyword and semantic retrieval results using Reciprocal Rank Fusion.

### Reranking
A Cross-Encoder evaluates query-passage relevance and reorders candidate passages.

### Answer Generation
The retrieved evidence is provided to the local Qwen language model through Ollama.

### Citation and Grounding
The application generates source citations and checks whether sufficient relevant evidence is available.

## 9. Testing

The project uses Pytest for automated testing.

Run the complete test suite:

```powershell
python -m pytest tests -q
```

### Latest Test Results

| Metric | Result |
|---|---:|
| Total tests passed | 228 |
| Failed tests | 0 |
| Execution time | 78.43 seconds |
| Success rate | 100% |

These results represent the latest completed test run.

## 10. Example Questions

**Answerable question:**

What is generative AI?

Expected behavior: Generate an evidence-based answer with source citations.

**Unsupported question:**

What is the population of Tokyo in 2026?

Expected behavior: Explain that the uploaded research paper does not contain sufficient relevant evidence.

## 11. Key Project Highlights

- Complete local RAG pipeline.
- Hybrid keyword and semantic retrieval.
- Cross-Encoder-based reranking.
- Local LLM integration.
- Evidence-grounded answer generation.
- Source citation support.
- Automated testing.
- No paid LLM API required.

## 12. Future Improvements

- Support multiple research documents.
- Add conversation history.
- Improve citation verification.
- Add document comparison.
- Add research paper summarization.
- Improve retrieval evaluation.
- Add export options for generated answers.

## 13. Project Status

Core RAG functionality and the Streamlit application have been implemented and tested.

**Latest automated test result: 228 passed, 0 failed.**

---

**ResearchFlow_AI — Advanced AI Research Assistant**

Built using Python, Retrieval-Augmented Generation, Hybrid Search, FAISS, Cross-Encoder Reranking, and Local LLMs.