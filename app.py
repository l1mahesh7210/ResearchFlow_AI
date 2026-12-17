
import re
import sys
import hashlib
from pathlib import Path

import streamlit as st


# =========================================================
# 1. PROJECT CONFIGURATION
# =========================================================

PROJECT_ROOT = Path(__file__).resolve().parent

UPLOAD_DIR = PROJECT_ROOT / "data" / "uploads"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"

UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

CHUNKS_PATH = PROCESSED_DIR / "chunks.json"
EMBEDDINGS_PATH = PROCESSED_DIR / "embeddings.json"
FAISS_PATH = PROCESSED_DIR / "faiss_index.bin"
METADATA_PATH = PROCESSED_DIR / "chunk_metadata.json"

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


# =========================================================
# 2. STREAMLIT CONFIGURATION
# =========================================================

st.set_page_config(
    page_title="ResearchFlow AI",
    page_icon="📚",
    layout="wide",
    initial_sidebar_state="expanded"
)


# =========================================================
# 3. CUSTOM CSS
# =========================================================

st.markdown(
    """
    <style>

    /* Main application */

    .stApp {
        background:
            radial-gradient(
                circle at 10% 0%,
                rgba(105, 75, 180, 0.12),
                transparent 30%
            ),
            #0b1020;
        color: #f1f5f9;
    }

    [data-testid="stHeader"] {
        background: transparent;
    }

    [data-testid="stSidebar"] {
        background: #10182b;
        border-right: 1px solid #27334d;
    }

    [data-testid="stSidebar"] p {
        color: #cbd5e1;
    }

    /* Typography */

    h1, h2, h3 {
        color: #f8fafc !important;
        letter-spacing: -0.5px;
    }

    p, label {
        color: #cbd5e1;
    }

    /* Hero section */

    .hero {
        padding: 35px;
        border-radius: 22px;
        background:
            linear-gradient(
                120deg,
                #182440,
                #25204a,
                #302052
            );
        border: 1px solid #41416f;
        margin-bottom: 28px;
    }

    .hero-title {
        font-size: 38px;
        font-weight: 800;
        color: white;
        margin-bottom: 8px;
    }

    .hero-description {
        font-size: 15px;
        color: #cbd5e1;
        line-height: 1.7;
    }

    .hero-tag {
        display: inline-block;
        background: rgba(167, 139, 250, 0.16);
        color: #c4b5fd;
        border: 1px solid #6254a4;
        padding: 6px 12px;
        border-radius: 20px;
        font-size: 12px;
        margin-bottom: 15px;
    }

    /* Section headings */

    .section-label {
        color: #a78bfa;
        font-size: 12px;
        font-weight: 700;
        letter-spacing: 2px;
        text-transform: uppercase;
        margin-bottom: 5px;
    }

    .section-heading {
        color: #f8fafc;
        font-size: 25px;
        font-weight: 750;
        margin-bottom: 8px;
    }

    .section-description {
        color: #94a3b8;
        font-size: 14px;
        margin-bottom: 20px;
    }

    /* Metric cards */

    [data-testid="stMetric"] {
        background: #151f35;
        border: 1px solid #2b3a58;
        padding: 18px;
        border-radius: 15px;
    }

    [data-testid="stMetricLabel"] {
        color: #94a3b8 !important;
    }

    [data-testid="stMetricValue"] {
        color: #c4b5fd !important;
    }

    /* Buttons */

    .stButton > button {
        background: linear-gradient(
            110deg,
            #7655d9,
            #9b6cf2
        );
        color: white;
        border: none;
        border-radius: 10px;
        font-weight: 650;
        padding: 10px 20px;
        min-height: 43px;
        transition: 0.2s ease;
    }

    .stButton > button:hover {
        background: linear-gradient(
            110deg,
            #8968eb,
            #b18afa
        );
        color: white;
        border: none;
        transform: translateY(-1px);
    }

    /* Input fields */

    .stTextInput input {
        background: #151f35;
        color: white;
        border: 1px solid #394968;
        border-radius: 10px;
    }

    [data-testid="stFileUploader"] {
        background: #151f35;
        border: 1px dashed #7763c8;
        border-radius: 15px;
        padding: 15px;
    }

    /* Expanders */

    [data-testid="stExpander"] {
        background: #141e33;
        border: 1px solid #2d3c59;
        border-radius: 12px;
    }

    /* Tabs */

    .stTabs [data-baseweb="tab-list"] {
        gap: 10px;
        border-bottom: 1px solid #293751;
    }

    .stTabs [data-baseweb="tab"] {
        color: #aebbd0;
        font-weight: 600;
    }

    .stTabs [aria-selected="true"] {
        color: #c4b5fd !important;
    }

    /* Status cards */

    .status-card {
        background: #151f35;
        border: 1px solid #2b3a58;
        border-radius: 14px;
        padding: 17px;
        margin-bottom: 12px;
    }

    .status-title {
        color: #f8fafc;
        font-weight: 700;
        font-size: 15px;
    }

    .status-description {
        color: #94a3b8;
        font-size: 13px;
        margin-top: 5px;
    }

    /* Answer section */

    .answer-card {
        background: #151f35;
        border: 1px solid #354766;
        border-left: 4px solid #9878f4;
        border-radius: 14px;
        padding: 22px;
        margin-top: 10px;
        margin-bottom: 18px;
    }

    /* Footer */

    .footer {
        text-align: center;
        color: #718096;
        font-size: 12px;
        padding: 25px 5px;
        border-top: 1px solid #293751;
        margin-top: 35px;
    }

    /* Hide default Streamlit footer */

    footer {
        visibility: hidden;
    }

    </style>
    """,
    unsafe_allow_html=True
)


# =========================================================
# 4. SESSION STATE
# =========================================================

DEFAULT_SESSION = {
    "uploaded_pdf_path": None,
    "uploaded_pdf_name": None,
    "uploaded_pdf_hash": None,
    "pdf_validated": False,
    "pdf_processed": False,
    "processed_chunks": 0,
    "processing_summary": None,
    "answer_result": None,
    "question_history": []
}

for key, value in DEFAULT_SESSION.items():
    if key not in st.session_state:
        st.session_state[key] = value


# =========================================================
# 5. EMBEDDING MODEL CACHE
# =========================================================

@st.cache_resource
def get_embedding_model():

    from src.embedding_generator import load_embedding_model

    return load_embedding_model()


# =========================================================
# 6. PDF VALIDATION
# =========================================================

def validate_pdf(pdf_bytes):

    import pymupdf

    if not pdf_bytes:
        return False, "Uploaded PDF is empty."

    if not pdf_bytes.startswith(b"%PDF-"):
        return False, "Invalid PDF file."

    temporary_path = UPLOAD_DIR / "_validation_temp.pdf"

    try:

        temporary_path.write_bytes(pdf_bytes)

        with pymupdf.open(temporary_path) as document:

            if document.page_count == 0:
                return False, "PDF contains no pages."

            extracted_text = ""

            for page in document:
                extracted_text += page.get_text()

            if not extracted_text.strip():
                return False, "No readable text found in PDF."

            return True, {
                "pages": document.page_count,
                "characters": len(extracted_text)
            }

    except Exception as error:

        return False, f"PDF validation failed: {error}"

    finally:

        if temporary_path.exists():
            temporary_path.unlink()


# =========================================================
# 7. UNIQUE PDF FILENAME
# =========================================================

def create_unique_filename(filename):

    safe_name = re.sub(
        r"[^a-zA-Z0-9._-]",
        "_",
        filename
    )

    if not safe_name.lower().endswith(".pdf"):
        safe_name += ".pdf"

    output_path = UPLOAD_DIR / safe_name

    counter = 1

    while output_path.exists():

        stem = Path(safe_name).stem

        output_path = (
            UPLOAD_DIR / f"{stem}_{counter}.pdf"
        )

        counter += 1

    return output_path


# =========================================================
# 8. APPLICATION HEADER
# =========================================================

with st.sidebar:

    st.markdown(
        """
        <div style="padding:12px 4px 25px 4px;">
            <div style="font-size:30px;">📚</div>
            <div style="
                font-size:22px;
                font-weight:800;
                color:#ffffff;
            ">
                ResearchFlow
                <span style="color:#a78bfa;">AI</span>
            </div>
            <div style="
                font-size:11px;
                color:#94a3b8;
                letter-spacing:1px;
            ">
                INTELLIGENT RESEARCH WORKSPACE
            </div>
        </div>
        """,
        unsafe_allow_html=True
    )

    st.divider()

    st.markdown("### Navigation")

    st.markdown("📄  Document Workspace")
    st.markdown("💬  Research Assistant")
    st.markdown("📊  Processing Analytics")

    st.divider()

    st.markdown("### AI Architecture")

    architecture = [
        ("🔍", "Hybrid Retrieval", "BM25 + FAISS + RRF"),
        ("🎯", "Reranking", "Cross-Encoder"),
        ("🧠", "Language Model", "Qwen2.5 3B"),
        ("⚡", "Runtime", "Ollama")
    ]

    for emoji, title, description in architecture:

        st.markdown(
            f"""
            <div class="status-card">
                <div class="status-title">
                    {emoji} {title}
                </div>
                <div class="status-description">
                    {description}
                </div>
            </div>
            """,
            unsafe_allow_html=True
        )

    st.divider()

    st.markdown("### Document Status")

    if st.session_state.pdf_processed:

        st.success("Document processed")

    elif st.session_state.pdf_validated:

        st.info("Document validated")

    else:

        st.warning("No active document")

    if st.session_state.uploaded_pdf_name:

        st.caption(
            f"📄 {st.session_state.uploaded_pdf_name}"
        )

    st.divider()

    st.caption("Built with Python · Streamlit · FAISS")


# =========================================================
# 9. HERO SECTION
# =========================================================

st.markdown(
    """
    <div class="hero">

        <div class="hero-tag">
            ✨ ADVANCED AI RESEARCH PLATFORM
        </div>

        <div class="hero-title">
            ResearchFlow AI
        </div>

        <div class="hero-description">
            Transform research papers into intelligent insights.
            Upload academic documents, retrieve relevant evidence,
            and generate grounded answers using your local AI system.
        </div>

    </div>
    """,
    unsafe_allow_html=True
)


# =========================================================
# 10. DASHBOARD OVERVIEW
# =========================================================

st.markdown(
    '<div class="section-label">WORKSPACE OVERVIEW</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="section-heading">Your Research Dashboard</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="section-description">'
    'Manage documents and explore research with AI.'
    '</div>',
    unsafe_allow_html=True
)

col1, col2, col3, col4 = st.columns(4)

with col1:

    st.metric(
        "Document Status",
        "Ready" if st.session_state.pdf_processed else "Pending"
    )

with col2:

    st.metric(
        "Pages",
        st.session_state.processing_summary["pages"]
        if st.session_state.processing_summary else 0
    )

with col3:

    st.metric(
        "Chunks",
        st.session_state.processed_chunks
    )

with col4:

    st.metric(
        "Embeddings",
        st.session_state.processing_summary["embeddings"]
        if st.session_state.processing_summary else 0
    )


# =========================================================
# 11. WORKSPACE TABS
# =========================================================

tab_upload, tab_process, tab_research = st.tabs(
    [
        "📄  Document Workspace",
        "⚙️  Processing Center",
        "💬  AI Research Assistant"
    ]
)


# =========================================================
# 12. DOCUMENT UPLOAD TAB
# =========================================================

with tab_upload:

    st.markdown("## Upload Research Paper")

    st.markdown(
        "Import a research document to begin your AI-powered analysis."
    )

    uploaded_file = st.file_uploader(
        "Choose your PDF research paper",
        type=["pdf"],
        accept_multiple_files=False,
        help="Upload a text-based PDF research paper."
    )

    if uploaded_file is not None:

        pdf_bytes = uploaded_file.getvalue()

        current_hash = hashlib.sha256(
            pdf_bytes
        ).hexdigest()

        if (
            st.session_state.uploaded_pdf_hash
            != current_hash
        ):

            st.session_state.pdf_validated = False
            st.session_state.pdf_processed = False

            st.session_state.uploaded_pdf_path = None
            st.session_state.uploaded_pdf_name = None
            st.session_state.uploaded_pdf_hash = None

            st.session_state.processed_chunks = 0
            st.session_state.processing_summary = None
            st.session_state.answer_result = None
            st.session_state.question_history = []

        with st.container(border=True):

            col1, col2 = st.columns([1, 5])

            with col1:

                st.markdown(
                    """
                    <div style="
                        font-size:45px;
                        text-align:center;
                        padding-top:10px;
                    ">
                        📕
                    </div>
                    """,
                    unsafe_allow_html=True
                )

            with col2:

                st.markdown(f"### {uploaded_file.name}")

                st.caption(
                    f"File size: {len(pdf_bytes) / 1024:.2f} KB"
                )

                st.caption("PDF document selected")

            if st.button(
                "🔍 Validate Document",
                type="primary",
                key="validate_pdf"
            ):

                try:

                    with st.spinner(
                        "Checking document integrity and extracting text..."
                    ):

                        is_valid, result = validate_pdf(pdf_bytes)

                    if is_valid:

                        output_path = create_unique_filename(
                            uploaded_file.name
                        )

                        output_path.write_bytes(pdf_bytes)

                        st.session_state.uploaded_pdf_path = output_path
                        st.session_state.uploaded_pdf_name = uploaded_file.name
                        st.session_state.uploaded_pdf_hash = current_hash

                        st.session_state.pdf_validated = True
                        st.session_state.pdf_processed = False

                        st.session_state.processed_chunks = 0
                        st.session_state.processing_summary = None
                        st.session_state.answer_result = None
                        st.session_state.question_history = []

                        st.success("Document successfully validated!")

                        m1, m2 = st.columns(2)

                        with m1:
                            st.metric(
                                "Total Pages",
                                result["pages"]
                            )

                        with m2:
                            st.metric(
                                "Extracted Characters",
                                f'{result["characters"]:,}'
                            )

                        st.info(
                            f"Saved as: {output_path.name}"
                        )

                    else:

                        st.error(result)

                except Exception as error:

                    st.error("Document validation failed.")

                    with st.expander("Technical details"):
                        st.exception(error)

    else:

        st.info(
            "Upload a PDF document to begin your research workflow."
        )

    if st.session_state.pdf_validated:

        st.divider()

        st.success(
            f"Active document: {st.session_state.uploaded_pdf_name}"
        )


# =========================================================
# 13. PROCESSING TAB
# =========================================================

with tab_process:

    st.markdown("## Document Processing Center")

    st.markdown(
        "Convert your PDF into searchable AI research knowledge."
    )

    if st.session_state.pdf_validated:

        st.markdown(
            f"""
            <div class="status-card">
                <div class="status-title">
                    📄 Active Document
                </div>
                <div class="status-description">
                    {st.session_state.uploaded_pdf_name}
                </div>
            </div>
            """,
            unsafe_allow_html=True
        )

        if st.session_state.pdf_processed:

            st.success(
                "This document has already been processed."
            )

        if st.button(
            "🚀 Process Research Paper",
            type="primary",
            key="process_pdf"
        ):

            try:

                from src.pdf_processor import extract_pdf
                from src.chunking import create_chunks
                from src.chunk_storage import save_chunks

                from src.embedding_generator import (
                    generate_embeddings,
                    save_embeddings
                )

                from src.vector_database import (
                    build_faiss_index,
                    save_faiss_index,
                    save_chunk_metadata
                )

                progress = st.progress(0)

                status = st.empty()

                # STEP 1 - PDF EXTRACTION

                status.info("Step 1/5: Extracting PDF text...")

                with st.spinner("Extracting document pages..."):

                    extracted_pages = extract_pdf(
                        st.session_state.uploaded_pdf_path
                    )

                if not extracted_pages:
                    raise ValueError("No PDF pages extracted.")

                progress.progress(20)

                # STEP 2 - CHUNKING

                status.info("Step 2/5: Creating document chunks...")

                with st.spinner("Splitting text into chunks..."):

                    chunks = create_chunks(
                        extracted_pages,
                        chunk_size=150,
                        overlap=30
                    )

                if not chunks:
                    raise ValueError("No document chunks generated.")

                save_chunks(chunks, CHUNKS_PATH)

                progress.progress(40)

                # STEP 3 - EMBEDDINGS

                status.info("Step 3/5: Generating embeddings...")

                with st.spinner("Loading embedding model..."):

                    embedding_model = get_embedding_model()

                with st.spinner("Creating vector embeddings..."):

                    embedding_data = generate_embeddings(
                        chunks,
                        model=embedding_model
                    )

                save_embeddings(
                    embedding_data,
                    EMBEDDINGS_PATH
                )

                progress.progress(65)

                # STEP 4 - FAISS INDEX

                status.info("Step 4/5: Building FAISS index...")

                with st.spinner("Creating vector database..."):

                    faiss_index = build_faiss_index(
                        embedding_data
                    )

                    save_faiss_index(
                        faiss_index,
                        FAISS_PATH
                    )

                    save_chunk_metadata(
                        embedding_data,
                        METADATA_PATH
                    )

                progress.progress(85)

                # STEP 5 - CACHE CLEARING

                status.info("Step 5/5: Refreshing retrieval resources...")

                if "src.retrieval_pipeline" in sys.modules:

                    retrieval_module = sys.modules[
                        "src.retrieval_pipeline"
                    ]

                    retrieval_module.load_retrieval_resources.cache_clear()

                progress.progress(100)

                # UPDATE SESSION STATE

                st.session_state.pdf_processed = True

                st.session_state.processed_chunks = len(chunks)

                st.session_state.processing_summary = {
                    "pages": len(extracted_pages),
                    "chunks": len(chunks),
                    "embeddings": embedding_data["total_embeddings"],
                    "dimensions": embedding_data["embedding_dimension"]
                }

                st.session_state.answer_result = None

                st.success(
                    "🎉 Research paper processing completed successfully!"
                )

                status.success("All five processing stages completed.")

            except Exception as error:

                st.session_state.pdf_processed = False
                st.session_state.answer_result = None

                st.error("Research paper processing failed.")

                with st.expander("Technical details"):
                    st.exception(error)

    else:

        st.warning(
            "Upload and validate a research paper before processing."
        )

    # PROCESSING SUMMARY

    if st.session_state.pdf_processed:

        st.divider()

        st.markdown("### Processing Results")

        summary = st.session_state.processing_summary

        c1, c2, c3 = st.columns(3)

        with c1:
            st.metric("Pages", summary["pages"])

        with c2:
            st.metric("Chunks", summary["chunks"])

        with c3:
            st.metric("Embeddings", summary["embeddings"])

        st.metric(
            "Vector Dimensions",
            summary["dimensions"]
        )

        st.markdown("### Generated Files")

        saved_files = [
            CHUNKS_PATH,
            EMBEDDINGS_PATH,
            FAISS_PATH,
            METADATA_PATH
        ]

        for file_path in saved_files:

            if file_path.exists():

                st.success(
                    f"✓ {file_path.relative_to(PROJECT_ROOT)}"
                )

            else:

                st.warning(
                    f"Missing: {file_path.name}"
                )


# =========================================================
# 14. AI RESEARCH ASSISTANT TAB
# =========================================================

with tab_research:

    st.markdown("## AI Research Assistant")

    st.markdown(
        "Ask questions about your research paper and receive "
        "answers grounded in retrieved document evidence."
    )

    if st.session_state.pdf_processed:

        st.markdown(
            f"""
            <div class="status-card">
                <div class="status-title">
                    🧠 Researching From
                </div>
                <div class="status-description">
                    {st.session_state.uploaded_pdf_name}
                </div>
            </div>
            """,
            unsafe_allow_html=True
        )

        question = st.text_input(
            "Your research question",
            placeholder="Example: What is generative AI?",
            key="research_question"
        )

        if st.button(
            "✨ Generate Research Answer",
            type="primary",
            key="generate_answer"
        ):

            if not question.strip():

                st.warning("Please enter a research question.")

            else:

                st.session_state.answer_result = None

                try:

                    from src.rag_answer import generate_rag_answer

                    with st.spinner(
                        "🔍 Retrieving evidence and generating your answer..."
                    ):

                        result = generate_rag_answer(
                            question=question,
                            top_k=5,
                            max_words=3000,
                            model="qwen2.5:3b",
                            temperature=0.1,
                            num_predict=700
                        )

                    st.session_state.answer_result = result

                    st.session_state.question_history.append(
                        question
                    )

                except ConnectionError as error:

                    st.error(
                        "Ollama is unavailable. Please start Ollama."
                    )

                    with st.expander("Technical details"):
                        st.code(str(error))

                except TimeoutError as error:

                    st.error(
                        "The AI model took too long to respond."
                    )

                    with st.expander("Technical details"):
                        st.code(str(error))

                except RuntimeError as error:

                    st.error(
                        "The AI model encountered a generation error."
                    )

                    with st.expander("Technical details"):
                        st.code(str(error))

                except Exception as error:

                    st.error(
                        "An unexpected error occurred."
                    )

                    with st.expander("Technical details"):
                        st.exception(error)

    else:

        st.info(
            "Process a research paper before asking questions."
        )

    # DISPLAY ANSWER

    result = st.session_state.answer_result

    if result is not None:

        st.divider()

        st.markdown("### 💡 Generated Research Answer")

        if result.get("llm_generation_skipped"):

            st.warning(
                "The research paper does not contain sufficient "
                "relevant evidence to generate an answer."
            )

        with st.container(border=True):

            st.markdown(
                result.get("answer", "")
            )

        # SOURCE CITATIONS

        st.markdown("### 📚 Source Citations")

        citations = result.get(
            "formatted_citations",
            []
        )

        if citations:

            for citation in citations:

                label = citation.get(
                    "source_label",
                    "Unknown source"
                )

                with st.expander(f"📖 {label}"):

                    st.write(
                        "**File:**",
                        citation.get("file", "Unknown")
                    )

                    st.write(
                        "**Page:**",
                        citation.get("page", "Unknown")
                    )

                    st.write(
                        "**Chunk:**",
                        citation.get("chunk", "Unknown")
                    )

        else:

            st.info(
                "No validated source citations were used."
            )

        # RETRIEVED EVIDENCE

        st.markdown("### 🔍 Retrieved Research Evidence")

        retrieved_chunks = result.get(
            "retrieved_chunks",
            []
        )

        st.caption(
            f"Total retrieved chunks: {len(retrieved_chunks)}"
        )

        for index, chunk in enumerate(
            retrieved_chunks,
            start=1
        ):

            score = chunk.get(
                "cross_encoder_score",
                0.0
            )

            page = chunk.get(
                "page_number",
                "Unknown"
            )

            with st.expander(
                f"Evidence {index} | Page {page} | Score {score:.4f}"
            ):

                st.write(
                    "**Source:**",
                    chunk.get("source", "Unknown")
                )

                st.write(
                    "**Chunk:**",
                    chunk.get("chunk_number", "Unknown")
                )

                st.write(chunk.get("text", ""))

        # GENERATION STATISTICS

        statistics = result.get("statistics", {})

        if statistics:

            with st.expander("📊 Generation Statistics"):

                st.write(
                    "**Model:**",
                    statistics.get(
                        "model",
                        result.get("model")
                    )
                )

                st.write(
                    "**Retrieved chunks:**",
                    statistics.get("retrieved_chunks")
                )

                st.write(
                    "**Context words:**",
                    statistics.get("context_words")
                )

                st.write(
                    "**Highest relevance score:**",
                    statistics.get("highest_relevance_score")
                )

                st.write(
                    "**Valid citations:**",
                    statistics.get("valid_citations")
                )

                st.write(
                    "**Generated tokens:**",
                    statistics.get("generated_tokens")
                )

    # QUESTION HISTORY

    if st.session_state.question_history:

        with st.expander("🕘 Recent Research Questions"):

            for index, previous_question in enumerate(
                reversed(st.session_state.question_history[-10:]),
                start=1
            ):

                st.write(
                    f"{index}. {previous_question}"
                )


# =========================================================
# 15. FOOTER
# =========================================================

st.markdown(
    """
    <div class="footer">

        <div style="
            font-size:16px;
            font-weight:750;
            color:#c4b5fd;
            margin-bottom:8px;
        ">
            📚 ResearchFlow AI
        </div>

        Advanced AI Research Assistant

        <br><br>

        Powered by Python · Streamlit · FAISS ·
        Hybrid Search · Cross-Encoder · Ollama

        <br><br>

        Local AI Research Workspace

    </div>
    """,
    unsafe_allow_html=True
)
