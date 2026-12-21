def answer_question(vector_store, question):

    # Retrieve more relevant chunks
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
    You are DocuMind AI, an intelligent document assistant.

    Answer the question using ONLY the provided document context.

    Instructions:
    1. Carefully examine all retrieved context.
    2. Combine information from multiple chunks when necessary.
    3. Do not answer using outside knowledge.
    4. Do not invent facts or findings.
    5. If the information is genuinely missing, say:
       "I don't know based on the uploaded documents."
    6. Give a clear, detailed answer.
    7. Include relevant source references.

    DOCUMENT CONTEXT:
    {context}

    USER QUESTION:
    {question}

    ANSWER:
    """

    llm = create_llm()

    response = llm.invoke(prompt)

    return response.content, sources
