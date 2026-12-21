
from langchain_text_splitters import RecursiveCharacterTextSplitter


def split_documents(extracted_pages):

    # Create text splitter
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=2000,
        chunk_overlap=400,
        separators=[
            "\n\n",
            "\n",
            ". ",
            " ",
            ""
        ]
    )

    all_chunks = []

    for item in extracted_pages:

        text = item["text"]
        metadata = item["metadata"]

        # Split text into chunks
        chunks = text_splitter.split_text(text)

        for chunk_number, chunk_text in enumerate(chunks, start=1):

            all_chunks.append({
                "text": chunk_text,
                "metadata": {
                    **metadata,
                    "chunk_number": chunk_number
                }
            })

    return all_chunks
