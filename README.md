# DocuMind AI – Intelligent Document Q&A with Citations

DocuMind AI is a Generative AI-powered document intelligence application that enables users to interact with their documents through natural language conversations.

Built using Retrieval-Augmented Generation (RAG), LangChain, Google Gemini, Hugging Face embeddings, and ChromaDB, the application extracts and processes document content, generates comprehensive summaries, and provides context-aware answers with relevant source references.

Instead of manually searching through lengthy documents, users can upload multiple files, explore their contents, generate summaries, and ask questions through an interactive interface.

## Key Features

### 1. Multi-Document Upload
- Upload multiple documents simultaneously.
- Supports PDF, DOCX, and PPTX formats.
- Extracts text from documents while preserving relevant metadata.
- Displays document information, word counts, and content previews.

### 2. AI-Powered Document Summarization
- Generates comprehensive summaries of uploaded documents.
- Processes large documents in smaller sections.
- Combines section-level summaries into one structured summary.
- Highlights important topics, facts, findings, and conclusions.
- Allows users to download summaries in Markdown format.

### 3. Retrieval-Augmented Generation (RAG)
- Splits extracted content into manageable text chunks.
- Generates semantic embeddings using Hugging Face.
- Stores document embeddings in ChromaDB.
- Retrieves relevant document sections using similarity search.
- Uses retrieved context to generate accurate, context-aware responses.

### 4. Context-Aware Question Answering
- Ask questions in natural language.
- Generates answers based on uploaded document content.
- Uses Google Gemini for response generation.
- Restricts responses to the provided document context.
- Avoids generating unsupported information when the answer is unavailable.

### 5. Source Citations and References
- Displays source references alongside generated answers.
- Identifies the original document used to generate an answer.
- Includes relevant page, paragraph, or slide references.
- Helps users verify AI-generated responses against original content.

### 6. Interactive User Interface
- Built with Streamlit.
- Document overview dashboard.
- Interactive conversational question-answering interface.
- Maintains conversation history during the session.
- Provides document reset and conversation clearing options.

## Technology Stack

| Category | Technologies |
|---|---|
| Programming Language | Python |
| Frontend | Streamlit, HTML, CSS |
| Generative AI | Google Gemini 2.5 Flash |
| AI Framework | LangChain |
| Embedding Model | Hugging Face Sentence Transformers |
| Embedding Model Name | all-MiniLM-L6-v2 |
| Vector Database | ChromaDB |
| Document Processing | PyMuPDF, python-docx, python-pptx |
| Text Splitting | RecursiveCharacterTextSplitter |
| Environment Management | Python dotenv |

## System Architecture

The application follows a Retrieval-Augmented Generation architecture.

```text
          User
           |
           v
    Streamlit Interface
           |
           v
    Upload Documents
    (PDF / DOCX / PPTX)
           |
           v
    Document Processing
           |
           v
    Text Extraction
           |
           v
      Text Chunking
           |
           v
    Hugging Face Embeddings
           |
           v
       ChromaDB
      Vector Store
           |
           v
     User Question
           |
           v
   Similarity Search
           |
           v
  Retrieve Relevant Chunks
           |
           v
   Google Gemini LLM
           |
           v
  Context-Aware Answer
           |
           v
    Source References
```

## Project Structure

```text
Document-Q-A-guide-with-citations/
│
├── app.py
│
├── utils/
│   ├── document_processor.py
│   ├── text_splitter.py
│   ├── embeddings.py
│   ├── vector_store.py
│   └── rag_pipeline.py
│
├── requirements.txt
├── .gitignore
└── README.md
```

## Installation and Setup

### Prerequisites

- Python 3.10 or later
- Google Gemini API key
- Git

### 1. Clone the Repository

```bash
git clone https://github.com/MeghaJi15/Document-Q-A-guide-with-citations.git
```

### 2. Navigate to the Project Directory

```bash
cd Document-Q-A-guide-with-citations
```

### 3. Create a Virtual Environment

```bash
python -m venv venv
```

Activate the environment.

**Windows:**
```bash
venv\Scripts\activate
```

**macOS / Linux:**
```bash
source venv/bin/activate
```

### 4. Install Dependencies

```bash
pip install -r requirements.txt
```

### 5. Configure Environment Variables

Create a `.env` file in the root directory:

```env
GOOGLE_API_KEY=your_google_gemini_api_key
```

Get your API key from [Google AI Studio](https://aistudio.google.com/).

Keep your API key private. Do not commit your `.env` file to GitHub.

### 6. Run the Application

```bash
streamlit run app.py
```

The application will open in your browser.

## How to Use

1. Launch the DocuMind AI application.
2. Upload one or more PDF, DOCX, or PPTX documents.
3. Explore the document overview and extracted content.
4. Generate a complete AI-powered document summary.
5. Prepare your documents to create the vector store.
6. Enter questions related to the uploaded documents.
7. Review the generated answers and their source references.
8. Download the generated summary when required.

## RAG Implementation

The project implements a modular RAG pipeline:

**Document Extraction:** Extracts text and metadata from PDF, Word, and PowerPoint files.

**Text Chunking:** Uses RecursiveCharacterTextSplitter with a chunk size of 2,000 characters and an overlap of 400 characters.

**Embedding Generation:** Converts text chunks into numerical vector representations using the Hugging Face `all-MiniLM-L6-v2` model.

**Vector Storage:** Stores embeddings and associated metadata in ChromaDB.

**Semantic Retrieval:** Retrieves the seven most relevant document chunks using similarity search.

**Response Generation:** Passes the retrieved context and user question to Google Gemini 2.5 Flash to generate a grounded response.

**Source Attribution:** Uses document metadata to identify relevant source files and their corresponding page, paragraph, or slide locations.

## Future Enhancements

- Support for additional document formats.
- OCR support for scanned documents and image-based PDFs.
- Advanced document comparison across multiple research papers.
- Export summaries and answers into PDF and DOCX formats.
- Improved citation formatting with clickable source navigation.
- Enhanced conversational memory across sessions.
- Advanced retrieval techniques and reranking.

## Learning Outcomes

Through this project, I explored and implemented:

- Practical implementation of Retrieval-Augmented Generation.
- Integration of Large Language Models using LangChain.
- Semantic search and vector database operations.
- Document extraction and preprocessing.
- Embedding generation using Hugging Face models.
- Context-aware prompt engineering.
- Source-grounded AI response generation.
- Building interactive Generative AI applications with Streamlit.

## Author

**Megha Vijay More**

GitHub: [@MeghaJi15](https://github.com/MeghaJi15)

---

If you find this project useful, consider giving the repository a star.

**DocuMind AI – Making document understanding smarter, faster, and more accessible.**
