# PDF RAG Chat App

Upload a PDF, ask questions about it, get answers grounded in the actual document content — with page-level citations.

**Stack:** LangChain · ChromaDB · Gemini API · Streamlit

## Architecture

```
PDF Upload → Text Extraction (pypdf) → Chunking (RecursiveCharacterTextSplitter)
    → Embedding (Gemini text-embedding-004) → Stored in ChromaDB

User Question → Embed Question → Similarity Search in ChromaDB
    → Top-K Relevant Chunks → Prompt + Context → Gemini (gemini-2.0-flash)
    → Answer + Source Citations
```

## Project Structure

```
pdf-rag-app/
├── app.py             # Streamlit UI (entry point)
├── ingest.py           # PDF -> chunks -> embeddings -> ChromaDB
├── retriever.py         # Question -> similarity search -> relevant chunks
├── generator.py          # Prompt building + Gemini call
├── config.py             # All settings (models, chunk size, paths)
├── requirements.txt
├── .env.example           # Template for your API key
├── data/uploaded_pdfs/     # Uploaded PDFs land here
└── vectorstore/chroma_db/   # Persisted vector database
```

## Setup

1. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

2. **Get a free Gemini API key:**
   Go to https://aistudio.google.com/apikey and generate a key.

3. **Set your API key:**
   Copy `.env.example` to `.env` and paste your key in:
   ```bash
   cp .env.example .env
   ```
   Then edit `.env`:
   ```
   GOOGLE_API_KEY=your_actual_key_here
   ```

4. **Run the app:**
   ```bash
   streamlit run app.py
   ```
   This opens the app in your browser (usually http://localhost:8501).

## How to Use

1. Upload a PDF from the sidebar — it gets chunked, embedded, and stored automatically.
2. Ask a question in the chat box at the bottom.
3. Expand "View sources" under any answer to see exactly which pages the answer was pulled from.
4. Upload multiple PDFs — they all get added to the same searchable collection.
5. Use "Clear all documents" in the sidebar to wipe everything and start fresh.

## Testing Without the UI (CLI)

You can test ingestion directly:
```bash
python ingest.py path/to/your/file.pdf
```

## Configuration Knobs (in `config.py`)

| Setting | Default | What it controls |
|---|---|---|
| `CHUNK_SIZE` | 1000 | Characters per chunk. Larger = more context per chunk, less precision. |
| `CHUNK_OVERLAP` | 150 | Overlap between chunks, prevents losing context at boundaries. |
| `TOP_K` | 4 | How many chunks are retrieved per question. |
| `EMBEDDING_MODEL` | text-embedding-004 | Gemini's embedding model. |
| `CHAT_MODEL` | gemini-2.0-flash | Gemini's chat model for answer generation. |

## Common Issues

- **"GOOGLE_API_KEY not found"** — make sure `.env` exists in the project root (not in a subfolder) and has no quotes around the key.
- **Scanned/image-only PDFs return no text** — `pypdf` only extracts real text layers. Scanned PDFs need OCR (e.g., `pytesseract`) first — not included in this starter.
- **Answers seem off-topic** — try lowering `CHUNK_SIZE` for denser documents, or increasing `TOP_K` to retrieve more context.
- **Rate limit errors from Gemini** — the free tier has request-per-minute limits; add a short delay between rapid questions if you hit this.

## Next Steps to Level This Up

- Add conversation memory so follow-up questions understand prior context
- Add hybrid search (keyword + vector) for better retrieval on exact terms/names
- Add a re-ranking step to improve chunk relevance before generation
- Support per-document filtering when multiple PDFs are loaded
- Swap Streamlit for a FastAPI backend + React frontend for production use
