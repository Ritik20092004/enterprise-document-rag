"""
Ingestion pipeline:
PDF file -> extract text -> split into chunks -> embed -> store in ChromaDB

Automatically falls back to OCR if the PDF has no extractable text layer
(e.g. scanned documents, photographed pages).

Run standalone for testing:
    python ingest.py path/to/file.pdf
"""
import os
import sys

import fitz  # PyMuPDF, used for OCR fallback
import pytesseract
from PIL import Image
import io

from langchain_community.document_loaders import PyPDFLoader
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_chroma import Chroma

import config

# On Windows, if Tesseract isn't on PATH, uncomment and set this to your
# install location, e.g.:
# pytesseract.pytesseract.tesseract_cmd = r"C:\Program Files\Tesseract-OCR\tesseract.exe"


def get_embeddings():
    """Returns the Gemini embedding model wrapper (shared by ingest + retrieve)."""
    return GoogleGenerativeAIEmbeddings(
        model=config.EMBEDDING_MODEL,
        google_api_key=config.GOOGLE_API_KEY,
    )


def extract_text_via_ocr(pdf_path: str, dpi: int = 200):
    """
    Fallback extraction for scanned/image-based PDFs.
    Renders each page as an image and runs Tesseract OCR on it.
    Returns one Document per page, matching PyPDFLoader's shape.
    """
    doc = fitz.open(pdf_path)
    pages = []

    zoom = dpi / 72  # PDF default is 72 dpi
    matrix = fitz.Matrix(zoom, zoom)

    for page_num, page in enumerate(doc):
        pix = page.get_pixmap(matrix=matrix)
        img = Image.open(io.BytesIO(pix.tobytes("png")))
        text = pytesseract.image_to_string(img)

        pages.append(Document(
            page_content=text,
            metadata={"page": page_num, "page_label": str(page_num + 1)},
        ))

    doc.close()
    return pages


def load_and_split_pdf(pdf_path: str):
    """
    Loads a PDF and splits it into overlapping text chunks.
    Tries normal text extraction first; if the PDF has no real text layer
    (e.g. it's scanned), automatically falls back to OCR.
    """
    loader = PyPDFLoader(pdf_path)
    pages = loader.load()  # one Document per page, with page metadata attached

    # Check if we actually got usable text out of the normal extraction
    total_text = "".join(p.page_content.strip() for p in pages)
    if len(total_text) < 20:  # essentially empty -> treat as scanned
        print(f"No extractable text found in {pdf_path}, falling back to OCR...")
        pages = extract_text_via_ocr(pdf_path)

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=config.CHUNK_SIZE,
        chunk_overlap=config.CHUNK_OVERLAP,
        separators=["\n\n", "\n", ". ", " ", ""],  # tries paragraph breaks first
    )
    chunks = splitter.split_documents(pages)

    # Drop any chunks that are still empty/whitespace after splitting
    chunks = [c for c in chunks if c.page_content.strip()]

    if not chunks:
        raise ValueError(
            f"Could not extract any text from {pdf_path}, even with OCR. "
            "The file may be corrupted or the scan quality too low."
        )

    # Tag each chunk with its source filename for citation later
    source_name = os.path.basename(pdf_path)
    for chunk in chunks:
        chunk.metadata["source"] = source_name

    return chunks


def ingest_pdf(pdf_path: str):
    """
    Full ingestion: load PDF, chunk it, embed chunks, and persist to ChromaDB.
    Returns the number of chunks stored.
    """
    chunks = load_and_split_pdf(pdf_path)

    embeddings = get_embeddings()

    vectorstore = Chroma(
        collection_name=config.COLLECTION_NAME,
        embedding_function=embeddings,
        persist_directory=config.CHROMA_DIR,
    )
    vectorstore.add_documents(chunks)

    return len(chunks)


def reset_vectorstore():
    """
    Wipes the persisted vector store (useful when starting fresh with new PDFs).
    Handles Windows file-lock errors gracefully (e.g. from OneDrive sync or a
    still-running Streamlit process holding the sqlite file open).
    """
    import shutil
    import time

    if not os.path.exists(config.CHROMA_DIR):
        os.makedirs(config.CHROMA_DIR, exist_ok=True)
        return

    def _on_error(func, path, exc_info):
        # Retry once after a short delay -- helps with transient Windows locks
        try:
            time.sleep(0.5)
            os.chmod(path, 0o777)
            func(path)
        except Exception:
            pass  # leave it; we'll surface a clear message below

    shutil.rmtree(config.CHROMA_DIR, onerror=_on_error)

    if os.path.exists(config.CHROMA_DIR) and os.listdir(config.CHROMA_DIR):
        raise PermissionError(
            "Could not fully clear the vector store folder -- a file inside "
            f"'{config.CHROMA_DIR}' is still locked.\n"
            "Fix: close any running Streamlit/Python process using this app, "
            "pause OneDrive syncing if the project lives in a OneDrive folder, "
            "then try again."
        )

    os.makedirs(config.CHROMA_DIR, exist_ok=True)


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python ingest.py path/to/file.pdf")
        sys.exit(1)

    path = sys.argv[1]
    count = ingest_pdf(path)
    print(f"Ingested {count} chunks from {path}")
