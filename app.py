
import hashlib
import streamlit as st

from utils.rag_pipeline import answer_question
from utils.rag_pipeline import answer_question, create_llm
from utils.document_processor import extract_document
from utils.text_splitter import split_documents
from utils.vector_store import create_vector_store


# ==========================================
# PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="DocuMind AI",
    page_icon="📚",
    layout="wide",
    initial_sidebar_state="expanded"
)


# ==========================================
# CUSTOM CSS
# ==========================================

st.markdown("""
<style>

.main {
    background-color: #f8fafc;
}

.block-container {
    padding-top: 2rem;
    padding-bottom: 2rem;
    max-width: 1200px;
}

#MainMenu, footer, header {
    visibility: hidden;
}

.hero {
    padding: 28px;
    border-radius: 16px;
    background: linear-gradient(120deg, #172554, #334e8c);
    color: white;
    margin-bottom: 25px;
}

.hero h1 {
    color: white;
    font-size: 34px;
    font-weight: 700;
    margin-bottom: 8px;
}

.hero p {
    color: #dbeafe;
    font-size: 16px;
    margin-bottom: 0;
}

.section-title {
    font-size: 22px;
    font-weight: 650;
    color: #172554;
    margin-top: 15px;
    margin-bottom: 15px;
}

.stMetric {
    background-color: white;
    padding: 15px;
    border: 1px solid #e2e8f0;
    border-radius: 12px;
}

.stMetric label,
.stMetric [data-testid="stMetricValue"],
.stMetric [data-testid="stMetricDelta"] {
    color: #166534 !important;
}

.summary-box {
    background-color: #ffffff;
    padding: 22px;
    border: 1px solid #e2e8f0;
    border-radius: 12px;
    line-height: 1.7;
}

</style>
""", unsafe_allow_html=True)


# ==========================================
# SESSION STATE
# ==========================================

default_values = {
    "vector_store": None,
    "vector_store_ready": False,
    "extracted_pages": [],
    "chunks": [],
    "chat_history": [],
    "document_signature": None,
    "indexed_signature": None,
    "document_summary": None,
    "summary_signature": None
}

for key, value in default_values.items():
    if key not in st.session_state:
        st.session_state[key] = value


# ==========================================
# HELPER FUNCTIONS
# ==========================================

def normalize_text(value):
    """
    Convert extracted content or Gemini responses
    into a plain string.
    """

    if value is None:
        return ""

    if isinstance(value, str):
        return value

    if isinstance(value, list):
        parts = []

        for item in value:

            if isinstance(item, str):
                parts.append(item)

            elif isinstance(item, dict):
                # Handle common Gemini content-block formats.
                text = item.get("text")

                if isinstance(text, str):
                    parts.append(text)

            else:
                parts.append(str(item))

        return "\n".join(parts)

    return str(value)


def calculate_document_signature(files):

    file_hash = hashlib.sha256()

    for file in files:
        file_hash.update(file.name.encode("utf-8"))
        file_hash.update(file.getvalue())

    return file_hash.hexdigest()


def clear_index():

    st.session_state["vector_store"] = None
    st.session_state["vector_store_ready"] = False
    st.session_state["indexed_signature"] = None
    st.session_state["chat_history"] = []


def get_document_summary(pages, uploaded_files):

    documents = {}

    # Include every uploaded document.
    for file in uploaded_files:
        documents[file.name] = []

    # Group extracted text by filename.
    for item in pages:

        metadata = item.get("metadata", {})
        source = metadata.get("source", "Unknown document")

        if source not in documents:
            documents[source] = []

        documents[source].append(item)

    summaries = []

    for filename, content_units in documents.items():

        text_parts = []

        for item in content_units:

            text = normalize_text(item.get("text", ""))

            if text.strip():
                text_parts.append(text)

        full_text = "\n".join(text_parts)

        word_count = len(full_text.split())

        file_type = (
            content_units[0].get("metadata", {}).get(
                "file_type", "Document"
            )
            if content_units
            else filename.split(".")[-1].upper()
        )

        summaries.append({
            "filename": filename,
            "file_type": file_type,
            "content_units": len(content_units),
            "word_count": word_count,
            "preview": full_text[:1000].strip(),
            "full_text": full_text
        })

    return summaries


# ==========================================
# FULL DOCUMENT SUMMARIZATION
# ==========================================

def summarize_uploaded_documents(pages):

    text_parts = []

    # Collect all extracted text.
    for item in pages:

        text = normalize_text(item.get("text", ""))

        if text.strip():
            text_parts.append(text)

    full_text = "\n\n".join(text_parts)

    if not full_text.strip():
        raise ValueError(
            "No readable text was found in the uploaded documents."
        )

    llm = create_llm()

    # Split long documents into smaller sections.
    chunk_size = 12000

    text_chunks = [
        full_text[i:i + chunk_size]
        for i in range(0, len(full_text), chunk_size)
    ]

    partial_summaries = []

    # Summarize each section.
    for index, chunk in enumerate(text_chunks, start=1):

        prompt = f"""
        You are DocuMind AI, an expert document summarizer.

        Summarize the following document section.

        Include:
        1. Main topics
        2. Important facts and figures
        3. Important concepts
        4. Key findings
        5. Important conclusions

        Instructions:
        - Use simple language.
        - Do not invent information.
        - Preserve important details.
        - Avoid unnecessary repetition.

        DOCUMENT SECTION {index} OF {len(text_chunks)}:

        {chunk}

        Write a detailed summary.
        """

        response = llm.invoke(prompt)

        section_summary = normalize_text(response.content)

        if section_summary.strip():
            partial_summaries.append(section_summary)

    if not partial_summaries:
        raise ValueError(
            "The AI could not generate section summaries."
        )

    combined_summaries = "\n\n".join(partial_summaries)

    # Generate one complete summary.
    final_prompt = f"""
    You are DocuMind AI, an expert document summarizer.

    Create one complete and well-organized summary
    of the entire uploaded document collection.

    Follow this structure:

    ## 1. Overview
    Explain what the uploaded documents are about.

    ## 2. Main Topics
    Explain the major topics covered.

    ## 3. Important Information
    Include important facts, figures, dates, names and concepts.

    ## 4. Key Findings
    Explain the most important findings.

    ## 5. Important Takeaways
    List the key points a reader should remember.

    ## 6. Conclusion
    Give an overall conclusion.

    Instructions:
    - Cover all the provided section summaries.
    - Combine related information.
    - Avoid unnecessary repetition.
    - Do not invent facts.
    - Use simple professional language.

    SECTION SUMMARIES:

    {combined_summaries}

    Generate the complete summary.
    """

    final_response = llm.invoke(final_prompt)

    # IMPORTANT: Always return a plain string.
    final_summary = normalize_text(final_response.content)

    if not final_summary.strip():
        raise ValueError(
            "The AI returned an empty summary."
        )

    return final_summary


# ==========================================
# HEADER
# ==========================================

st.markdown("""
<div class="hero">
    <h1>📚 DocuMind AI</h1>
    <p>
        Your intelligent document assistant.
        Upload documents, explore their content,
        generate summaries and ask questions through natural conversations.
    </p>
</div>
""", unsafe_allow_html=True)


# ==========================================
# SIDEBAR
# ==========================================

with st.sidebar:

    st.title("📚 DocuMind AI")

    st.caption("DOCUMENT INTELLIGENCE")

    st.divider()

    st.markdown("### Your Workspace")

    st.write(
        "Upload documents and ask questions about their content."
    )

    if st.button(
        "🗑️ Clear Conversation",
        use_container_width=True
    ):

        st.session_state["chat_history"] = []
        st.rerun()

    if st.button(
        "🔄 Reset Workspace",
        use_container_width=True
    ):

        clear_index()

        st.session_state["document_signature"] = None
        st.session_state["extracted_pages"] = []
        st.session_state["chunks"] = []
        st.session_state["document_summary"] = None
        st.session_state["summary_signature"] = None

        st.rerun()

    st.divider()

    st.caption("Supported formats")

    st.write("PDF · DOCX · PPTX")


# ==========================================
# DOCUMENT UPLOAD
# ==========================================

st.markdown(
    '<div class="section-title">📂 Upload Your Documents</div>',
    unsafe_allow_html=True
)

uploaded_files = st.file_uploader(
    "Choose PDF, Word or PowerPoint files",
    type=["pdf", "docx", "pptx"],
    accept_multiple_files=True
)


if uploaded_files:

    # --------------------------------------
    # CHECK DOCUMENT CHANGES
    # --------------------------------------

    current_signature = calculate_document_signature(
        uploaded_files
    )

    if current_signature != st.session_state["document_signature"]:

        clear_index()

        st.session_state["document_signature"] = current_signature
        st.session_state["extracted_pages"] = []
        st.session_state["chunks"] = []
        st.session_state["document_summary"] = None
        st.session_state["summary_signature"] = None

    # --------------------------------------
    # DOCUMENT EXTRACTION
    # --------------------------------------

    if not st.session_state["extracted_pages"]:

        extracted_pages = []

        with st.spinner("Reading and processing your documents..."):

            progress = st.progress(0)

            for index, file in enumerate(uploaded_files):

                try:

                    extracted_data = extract_document(file)

                    extracted_pages.extend(extracted_data)

                except Exception as error:

                    st.error(
                        f"Could not process {file.name}: {error}"
                    )

                progress.progress(
                    (index + 1) / len(uploaded_files)
                )

            st.session_state["extracted_pages"] = extracted_pages

    all_pages = st.session_state["extracted_pages"]

    # ======================================
    # DOCUMENT OVERVIEW
    # ======================================

    st.divider()

    st.markdown(
        '<div class="section-title">📊 Document Overview</div>',
        unsafe_allow_html=True
    )

    document_summaries = get_document_summary(
        all_pages,
        uploaded_files
    )

    total_words = sum(
        item["word_count"]
        for item in document_summaries
    )

    total_units = sum(
        item["content_units"]
        for item in document_summaries
    )

    col1, col2, col3 = st.columns(3)

    with col1:
        st.metric(
            "Documents Uploaded",
            len(uploaded_files)
        )

    with col2:
        st.metric(
            "Total Words",
            f"{total_words:,}"
        )

    with col3:
        st.metric(
            "Content Sections",
            total_units
        )

    st.markdown("### Your Documents")

    for document in document_summaries:

        with st.container(border=True):

            col1, col2 = st.columns([4, 1])

            with col1:

                st.markdown(
                    f"**📄 {document['filename']}**"
                )

                st.caption(
                    f"{document['file_type']} · "
                    f"{document['content_units']} content sections · "
                    f"{document['word_count']:,} words"
                )

            with col2:

                if document["word_count"] > 0:
                    st.success("Processed")
                else:
                    st.warning("No text")

            if document["preview"]:

                with st.expander("View Document Preview"):

                    st.write(document["preview"])

                    if len(document["full_text"]) > 1000:
                        st.caption(
                            "This is a preview. The full extracted text "
                            "is used for summarization and questions."
                        )

            else:

                st.warning(
                    "No readable text was extracted from this file."
                )

    if total_words > 0:

        st.success(
            "Your documents have been successfully processed."
        )

    # ======================================
    # COMPLETE DOCUMENT SUMMARY
    # ======================================

    st.divider()

    st.markdown(
        '<div class="section-title">📝 Complete Document Summary</div>',
        unsafe_allow_html=True
    )

    st.write(
        "Generate a detailed summary covering the entire uploaded "
        "document collection."
    )

    summary_is_ready = (
        st.session_state["document_summary"] is not None
        and st.session_state["summary_signature"] == current_signature
    )

    if not summary_is_ready:

        if st.button(
            "✨ Generate Full Document Summary",
            type="primary",
            use_container_width=True,
            disabled=(total_words == 0)
        ):

            try:

                with st.spinner(
                    "Analyzing all uploaded documents and generating your summary..."
                ):

                    complete_summary = summarize_uploaded_documents(
                        all_pages
                    )

                    # Store only plain text.
                    st.session_state["document_summary"] = str(
                        complete_summary
                    )

                    st.session_state["summary_signature"] = current_signature

                st.success(
                    "Your complete document summary is ready!"
                )

                st.rerun()

            except Exception as error:

                st.error(
                    f"Unable to generate summary: {error}"
                )

    else:

        st.success("Complete document summary generated.")

        summary_text = st.session_state["document_summary"]

        # Display complete summary.
        with st.container(border=True):

            st.markdown(summary_text)

        st.divider()

        # Download summary as Markdown.
        st.download_button(
            label="⬇️ Download Summary",
            data=summary_text.encode("utf-8"),
            file_name="DocuMind_AI_Summary.md",
            mime="text/markdown",
            use_container_width=True,
            key="download_document_summary"
        )

    # ======================================
    # TEXT CHUNKING
    # ======================================

    if all_pages:

        if not st.session_state["chunks"]:

            st.session_state["chunks"] = split_documents(
                all_pages
            )

        all_chunks = st.session_state["chunks"]

    else:

        all_chunks = []

    # ======================================
    # PREPARE DOCUMENTS
    # ======================================

    st.divider()

    st.markdown(
        '<div class="section-title">✨ Prepare Your Documents</div>',
        unsafe_allow_html=True
    )

    if all_chunks:

        if not st.session_state["vector_store_ready"]:

            st.write(
                "Prepare your documents to start asking questions."
            )

            if st.button(
                "Prepare Documents",
                type="primary",
                use_container_width=True
            ):

                try:

                    with st.spinner(
                        "Preparing your documents..."
                    ):

                        vector_store = create_vector_store(
                            all_chunks
                        )

                        st.session_state["vector_store"] = vector_store
                        st.session_state["vector_store_ready"] = True
                        st.session_state["indexed_signature"] = current_signature
                        st.session_state["chat_history"] = []

                    st.success(
                        "Your documents are ready! You can now ask questions."
                    )

                    st.rerun()

                except Exception as error:

                    clear_index()

                    st.error(
                        f"Unable to prepare documents: {error}"
                    )

        else:

            st.success(
                "Your documents are ready for questions."
            )

    # ======================================
    # DOCUMENT QUESTION ANSWERING
    # ======================================

    vector_store_ready = (
        st.session_state["vector_store_ready"]
        and st.session_state["indexed_signature"] == current_signature
        and st.session_state["vector_store"] is not None
    )

    if vector_store_ready:

        st.divider()

        st.markdown(
            '<div class="section-title">💬 Ask Your Documents</div>',
            unsafe_allow_html=True
        )

        st.write(
            "Ask questions and get answers based on your uploaded documents."
        )

        # Display chat history.
        for chat in st.session_state["chat_history"]:

            with st.chat_message("user"):
                st.write(chat["question"])

            with st.chat_message("assistant"):

                st.markdown(chat["answer"])

                if chat["sources"]:

                    with st.expander("📚 Sources"):

                        for source in chat["sources"]:
                            st.write(f"• {source}")

        # Chat input.
        question = st.chat_input(
            "Ask a question about your documents..."
        )

        if question:

            with st.chat_message("user"):
                st.write(question)

            with st.chat_message("assistant"):

                try:

                    with st.spinner("Finding your answer..."):

                        answer, sources = answer_question(
                            st.session_state["vector_store"],
                            question
                        )

                    answer = normalize_text(answer)

                    st.markdown(answer)

                    if sources:

                        with st.expander("📚 Sources"):

                            for source in sources:
                                st.write(f"• {source}")

                    st.session_state["chat_history"].append({
                        "question": question,
                        "answer": answer,
                        "sources": sources
                    })

                except Exception as error:

                    st.error(
                        f"Unable to generate an answer: {error}"
                    )


else:

    # ======================================
    # EMPTY STATE
    # ======================================

    st.markdown("""
    <div style="
        text-align:center;
        padding:55px 20px;
        background:#ffffff;
        border:1px dashed #cbd5e1;
        border-radius:16px;
        margin-top:20px;
    ">
        <div style="font-size:48px;">📄</div>
        <h3 style="color:#172554;">Start with your documents</h3>
        <p style="color:#64748b;">
            Upload PDF, Word or PowerPoint files to explore,
            understand and ask questions about your documents.
        </p>
    </div>
    """, unsafe_allow_html=True)


# ==========================================
# FOOTER
# ==========================================

st.divider()

st.markdown(
    """
    <div style="text-align:center; color:#94a3b8; font-size:13px;">
        DocuMind AI · Intelligent Document Assistant
    </div>
    """,
    unsafe_allow_html=True
)
