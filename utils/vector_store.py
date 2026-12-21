
import chromadb

from langchain_chroma import Chroma

from utils.embeddings import load_embedding_model


# ChromaDB storage directory
CHROMA_PATH = "chroma_db"

# Collection name
COLLECTION_NAME = "documind_documents"


def create_vector_store(chunks):

    # Load embedding model
    embeddings = load_embedding_model()

    # Create persistent ChromaDB client
    client = chromadb.PersistentClient(
        path=CHROMA_PATH
    )

    # Remove the previous collection to avoid
    # retaining outdated document chunks.
    try:
        client.delete_collection(
            name=COLLECTION_NAME
        )
    except Exception:
        pass

    # Create collection
    vector_store = Chroma(
        client=client,
        collection_name=COLLECTION_NAME,
        embedding_function=embeddings
    )

    # Extract text and metadata
    texts = [
        chunk["text"]
        for chunk in chunks
    ]

    metadatas = [
        chunk["metadata"]
        for chunk in chunks
    ]

    # Generate unique IDs
    ids = [
        f"chunk_{index}"
        for index in range(len(chunks))
    ]

    # Generate embeddings and store in ChromaDB
    vector_store.add_texts(
        texts=texts,
        metadatas=metadatas,
        ids=ids
    )

    return vector_store


def search_documents(vector_store, query, k=3):

    results = vector_store.similarity_search(
        query,
        k=k
    )

    return results
