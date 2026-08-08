"""
Generation logic: takes retrieved chunks + the user's question,
builds a grounded prompt, and calls Gemini for the final answer.
"""
import time

from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.messages import HumanMessage, SystemMessage

import config
from retriever import retrieve_relevant_chunks

SYSTEM_PROMPT = """You are a helpful assistant that answers questions using ONLY \
the provided context extracted from a PDF document.

Rules:
- Base your answer strictly on the given context.
- If the context does not contain enough information to answer, say clearly: \
"I couldn't find this in the document." Do not make up information.
- When useful, mention which page(s) the information came from.
- Keep answers concise and directly address the question.
"""


def get_llm():
    return ChatGoogleGenerativeAI(
        model=config.CHAT_MODEL,
        google_api_key=config.GOOGLE_API_KEY,
        temperature=0.2,  # low temperature = more grounded, less creative
    )


def build_context_block(retrieved_chunks) -> str:
    """Formats retrieved (Document, score) pairs into a readable context string."""
    blocks = []
    for doc, score in retrieved_chunks:
        page = doc.metadata.get("page", "unknown")
        source = doc.metadata.get("source", "document")
        blocks.append(f"[Source: {source}, Page: {page}]\n{doc.page_content}")
    return "\n\n---\n\n".join(blocks)


def extract_answer_text(response) -> str:
    """
    Extracts plain text from the LLM response.
    Newer Gemini models sometimes return response.content as a list of
    structured content blocks (e.g. [{"type": "text", "text": "...", "extras": {...}}])
    instead of a plain string. This normalizes both cases.
    """
    content = response.content

    if isinstance(content, str):
        return content

    if isinstance(content, list):
        text_parts = []
        for block in content:
            if isinstance(block, dict) and block.get("type") == "text":
                text_parts.append(block.get("text", ""))
            elif isinstance(block, str):
                text_parts.append(block)
        return "".join(text_parts).strip()

    return str(content)


def call_llm_with_retry(llm, messages, max_retries: int = 3):
    """
    Calls the LLM with automatic retry on transient server errors (503
    UNAVAILABLE, rate limits, etc). Uses exponential backoff between tries.
    """
    last_error = None
    for attempt in range(max_retries):
        try:
            return llm.invoke(messages)
        except Exception as e:
            last_error = e
            error_str = str(e)
            is_transient = "503" in error_str or "UNAVAILABLE" in error_str or "429" in error_str
            if is_transient and attempt < max_retries - 1:
                wait_time = 2 ** attempt  # 1s, 2s, 4s...
                time.sleep(wait_time)
                continue
            raise last_error
    raise last_error


def answer_question(question: str):
    """
    Full RAG query: retrieve relevant chunks, build prompt, call Gemini.
    Returns a dict with the answer and the source chunks used (for citation display).
    """
    retrieved = retrieve_relevant_chunks(question)

    if not retrieved:
        return {
            "answer": "No documents have been ingested yet. Please upload a PDF first.",
            "sources": [],
        }

    context = build_context_block(retrieved)

    user_prompt = f"""Context from the document:
{context}

Question: {question}

Answer the question using only the context above."""

    llm = get_llm()
    try:
        response = call_llm_with_retry(llm, [
            SystemMessage(content=SYSTEM_PROMPT),
            HumanMessage(content=user_prompt),
        ])
    except Exception as e:
        error_str = str(e)
        if "503" in error_str or "UNAVAILABLE" in error_str:
            return {
                "answer": (
                    "Gemini's servers are currently overloaded (this is on "
                    "Google's end, not a bug in the app). Please wait a "
                    "moment and ask your question again."
                ),
                "sources": [],
            }
        raise

    sources = [
        {"page": doc.metadata.get("page", "unknown"),
         "source": doc.metadata.get("source", "document"),
         "snippet": doc.page_content[:200] + "..."}
        for doc, score in retrieved
    ]

    return {"answer": extract_answer_text(response), "sources": sources}
