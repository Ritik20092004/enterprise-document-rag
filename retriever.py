"""
Retrieval logic: given a question, find the most relevant chunks
already stored in ChromaDB.
"""
from langchain_chroma import Chroma

import config
from ingest import get_embeddings


def get_vectorstore():
    """Loads the existing persisted Chroma vector store."""
    embeddings = get_embeddings()
    return Chroma(
        collection_name=config.COLLECTION_NAME,
        embedding_function=embeddings,
        persist_directory=config.CHROMA_DIR,
    )


def retrieve_relevant_chunks(question: str, k: int = None):
    """
    Returns the top-k most relevant (document, similarity_score) pairs
    for the given question. Lower score = more similar (it's a distance).
    """
    k = k or config.TOP_K
    vectorstore = get_vectorstore()
    results = vectorstore.similarity_search_with_score(question, k=k)
    return results  # list of (Document, score) tuples


def has_documents() -> bool:
    """Checks whether anything has been ingested yet."""
    vectorstore = get_vectorstore()
    try:
        return vectorstore._collection.count() > 0
    except Exception:
        return False
