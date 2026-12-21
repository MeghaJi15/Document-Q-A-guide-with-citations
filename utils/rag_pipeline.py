
from langchain_google_genai import ChatGoogleGenerativeAI
from dotenv import load_dotenv
import os

load_dotenv()


def create_llm():
    api_key = os.getenv("GOOGLE_API_KEY")

    if not api_key:
        raise ValueError("GOOGLE_API_KEY not found in .env file")

    llm = ChatGoogleGenerativeAI(
        model="gemini-2.5-flash",
        temperature=0,
        google_api_key=api_key
    )

    return llm


def answer_question(vector_store, question):

    # Step 1: Retrieve relevant documents
    retrieved_docs = vector_store.similarity_search(
        question,
        k=3
    )

    if not retrieved_docs:
        return "I don't know based on the uploaded documents.", []

    # Step 2: Prepare context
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

    # Step 3: Create prompt
    prompt = f"""
    You are DocuMind AI, a document question-answering assistant.

    Answer the user's question using ONLY the provided context.

    Rules:
    1. Do not use outside knowledge.
    2. Do not invent facts.
    3. If the answer is not available in the context,
       say: "I don't know based on the uploaded documents."
    4. Give clear and simple answers.
    5. Mention relevant source references in your answer.

    DOCUMENT CONTEXT:
    {context}

    USER QUESTION:
    {question}

    ANSWER:
    """

    # Step 4: Generate answer using Gemini
    llm = create_llm()

    response = llm.invoke(prompt)

    return response.content, sources
