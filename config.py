"""
Central configuration for the PDF RAG app.
All tunable parameters live here so you don't have to hunt through every file.
"""
import os
from dotenv import load_dotenv

load_dotenv()  # reads variables from a .env file if present

# ---- API Key ----
GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")
if not GOOGLE_API_KEY:
    raise ValueError(
        "GOOGLE_API_KEY not found. Create a .env file in the project root "
        "with: GOOGLE_API_KEY=your_key_here\n"
        "Get a free key at https://aistudio.google.com/apikey"
    )

# ---- Models ----
# Embedding model: converts text chunks into vectors
# NOTE: "text-embedding-004" was deprecated by Google. Using the current
# stable embedding model as of mid-2026.
EMBEDDING_MODEL = "models/gemini-embedding-001"

# Chat model: generates the final answer
# Using Google's auto-updating alias instead of a pinned version number --
# this always resolves to their current GA Flash model, so it won't break
# every time Google deprecates a specific dated model (as happened twice
# already: gemini-2.0-flash, then gemini-2.5-flash).
CHAT_MODEL = "gemini-flash-latest"

# ---- Chunking ----
CHUNK_SIZE = 1000        # characters per chunk
CHUNK_OVERLAP = 150      # overlap between consecutive chunks

# ---- Retrieval ----
TOP_K = 4                # how many chunks to retrieve per question

# ---- Storage paths ----
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
UPLOAD_DIR = os.path.join(BASE_DIR, "data", "uploaded_pdfs")
CHROMA_DIR = os.path.join(BASE_DIR, "vectorstore", "chroma_db")
COLLECTION_NAME = "pdf_rag_collection"

os.makedirs(UPLOAD_DIR, exist_ok=True)
os.makedirs(CHROMA_DIR, exist_ok=True)
