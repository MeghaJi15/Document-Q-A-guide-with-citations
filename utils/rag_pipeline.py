import os
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI

load_dotenv()


# ==========================================
# CREATE GEMINI LLM
# ==========================================

def create_llm():

    api_key = os.getenv("GOOGLE_API_KEY")

    if not api_key:
        raise ValueError(
            "GOOGLE_API_KEY not found. Add it to Streamlit Cloud Secrets."
        )

    llm = ChatGoogleGenerativeAI(
        model="gemini-2.5-flash",
        temperature=0,
        google_api_key=api_key
    )

    return llm


# ==========================================
# ANSWER QUESTIONS USING RAG
# ==========================================

def answer_question(vector_store, question):

    # Retrieve relevant document chunks
    retrieved_docs = vector_store.similarity_search(
        question,
        k=7
    )

    if not retrieved_docs:
        return "I don't know based on the uploaded documents.", []

    context_parts = []
    sources = []

    for doc in retrieved_docs:

        metadata = doc.metadata

        source = metadata.get("source", "Unknown document")
        location = metadata.get("location_type", "location")
        page = metadata.get("page", "Unknown")

        source_reference = f"{source} - {location} {page}"

        context_parts.append(
            f"""
            Source: {source_reference}

            Content:
            {doc.page_content}
            """
        )

        if source_reference not in sources:
            sources.append(source_reference)

    context = "\n\n".join(context_parts)

    prompt = f"""
    You are DocuMind AI, an intelligent document question-answering assistant.

    Answer the user's question using ONLY the provided document context.

    Instructions:
    1. Carefully examine all the provided context.
    2. Combine information from multiple sections when necessary.
    3. Give complete and meaningful answers.
    4. Do not use outside knowledge.
    5. Do not invent facts or information.
    6. If the answer is genuinely missing, say:
       "I don't know based on the uploaded documents."
    7. Use simple and professional language.
    8. Include relevant source references.

    DOCUMENT CONTEXT:

    {context}

    USER QUESTION:

    {question}

    ANSWER:
    """

    llm = create_llm()

    response = llm.invoke(prompt)

    answer = response.content

    return answer, sources
