"""
Streamlit UI for the PDF RAG app.

Run with:
    streamlit run app.py
"""
import os
import streamlit as st

import config
from ingest import ingest_pdf, reset_vectorstore
from generator import answer_question
from retriever import has_documents

st.set_page_config(page_title="PDF RAG Chat", page_icon="📄", layout="wide")

st.title("📄 Chat With Your PDF")
st.caption("Powered by LangChain + ChromaDB + Gemini")

# ---- Session state setup ----
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []  # list of {"question": ..., "answer": ..., "sources": [...]}
if "ingested_files" not in st.session_state:
    st.session_state.ingested_files = []

# ---- Sidebar: upload & manage documents ----
with st.sidebar:
    st.header("Upload Documents")
    uploaded_file = st.file_uploader("Choose a PDF", type=["pdf"])

    if uploaded_file is not None:
        if uploaded_file.name not in st.session_state.ingested_files:
            save_path = os.path.join(config.UPLOAD_DIR, uploaded_file.name)
            with open(save_path, "wb") as f:
                f.write(uploaded_file.getbuffer())

            with st.spinner(f"Processing {uploaded_file.name}..."):
                num_chunks = ingest_pdf(save_path)

            st.session_state.ingested_files.append(uploaded_file.name)
            st.success(f"Ingested {num_chunks} chunks from {uploaded_file.name}")
        else:
            st.info(f"{uploaded_file.name} already ingested this session.")

    st.divider()
    st.subheader("Ingested files")
    if st.session_state.ingested_files:
        for f in st.session_state.ingested_files:
            st.write(f"- {f}")
    else:
        st.write("No files uploaded yet.")

    st.divider()
    if st.button("Clear all documents", type="secondary"):
        reset_vectorstore()
        st.session_state.ingested_files = []
        st.session_state.chat_history = []
        st.rerun()

# ---- Main chat area ----
if not has_documents():
    st.info("Upload a PDF from the sidebar to get started.")
else:
    # Show past conversation
    for turn in st.session_state.chat_history:
        with st.chat_message("user"):
            st.write(turn["question"])
        with st.chat_message("assistant"):
            st.write(turn["answer"])
            if turn["sources"]:
                with st.expander("View sources"):
                    for s in turn["sources"]:
                        st.markdown(f"**{s['source']}, page {s['page']}**")
                        st.caption(s["snippet"])

    # New question input
    question = st.chat_input("Ask a question about your document...")
    if question:
        with st.chat_message("user"):
            st.write(question)

        with st.chat_message("assistant"):
            with st.spinner("Thinking..."):
                result = answer_question(question)
            st.write(result["answer"])
            if result["sources"]:
                with st.expander("View sources"):
                    for s in result["sources"]:
                        st.markdown(f"**{s['source']}, page {s['page']}**")
                        st.caption(s["snippet"])

        st.session_state.chat_history.append({
            "question": question,
            "answer": result["answer"],
            "sources": result["sources"],
        })
