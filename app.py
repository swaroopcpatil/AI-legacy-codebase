"""
app.py - Streamlit UI for the Legacy Codebase Guide.

Run:
    streamlit run app.py
"""

from __future__ import annotations

import logging
import os
from pathlib import Path

import streamlit as st
from dotenv import load_dotenv

from engine import LegacyCodebaseEngine, ollama_healthcheck
from ingest import ingest_folder, supported_extensions

load_dotenv()

log = logging.getLogger(__name__)

DEFAULT_DB_DIR = os.getenv("CHROMA_PERSIST_DIR", "chroma_db")
DEFAULT_MODEL = os.getenv("OLLAMA_MODEL", "deepseek-coder:6.7b")
DEFAULT_EMBED_MODEL = os.getenv("OLLAMA_EMBED_MODEL", "nomic-embed-text")
DEFAULT_OLLAMA_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
DEFAULT_TOP_K = int(os.getenv("CODEBASE_TOP_K", "3"))
DEFAULT_MEMORY_WINDOW = int(os.getenv("CODEBASE_MEMORY_WINDOW", "3"))
DEFAULT_NUM_PREDICT = int(os.getenv("OLLAMA_NUM_PREDICT", "256"))
DEFAULT_NUM_CTX = int(os.getenv("OLLAMA_NUM_CTX", "2048"))
DEFAULT_TIMEOUT = int(os.getenv("OLLAMA_TIMEOUT_SECONDS", "120"))

st.set_page_config(
    page_title="Legacy Codebase Guide",
    page_icon="files",
    layout="wide",
    initial_sidebar_state="expanded",
)


def _init_state() -> None:
    defaults = {
        "messages": [],
        "raw_retrieval": [],
        "last_context": "",
        "engine": None,
        "indexed_path": "",
        "ollama_status": None,
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


def get_engine() -> LegacyCodebaseEngine:
    if st.session_state.engine is None:
        with st.spinner("Connecting to ChromaDB and Ollama..."):
            st.session_state.engine = LegacyCodebaseEngine(
                persist_directory=DEFAULT_DB_DIR,
                model=DEFAULT_MODEL,
                embed_model=DEFAULT_EMBED_MODEL,
                ollama_base_url=DEFAULT_OLLAMA_URL,
                top_k=DEFAULT_TOP_K,
                memory_window=DEFAULT_MEMORY_WINDOW,
            )
    return st.session_state.engine


def reset_engine() -> None:
    st.session_state.engine = None


def refresh_ollama_status() -> None:
    st.session_state.ollama_status = ollama_healthcheck(DEFAULT_OLLAMA_URL)


_init_state()
if st.session_state.ollama_status is None:
    refresh_ollama_status()

with st.sidebar:
    st.title("Legacy Codebase Guide")
    st.caption("Index a local repository and ask architectural questions about it.")
    status = st.session_state.ollama_status or {}
    if status.get("ok"):
        st.success(f"Ollama reachable at {status['base_url']}")
    else:
        st.warning(
            f"{status.get('message', 'Ollama is not reachable.')}\n\n"
            f"{status.get('error', 'Start Ollama and make sure the configured URL is correct.')}"
        )
    if st.button("Refresh Ollama status", use_container_width=True):
        refresh_ollama_status()
        st.rerun()
    st.divider()

    st.subheader("Index codebase")
    source_folder = st.text_input(
        "Source folder path",
        value=st.session_state.indexed_path or str(Path.cwd()),
        help="Absolute or relative path to the codebase root you want to index.",
    )
    st.caption(f"Supported extensions: {' '.join(supported_extensions())}")
    column_index, column_reindex = st.columns(2)
    with column_index:
        do_index = st.button("Index", use_container_width=True, type="primary")
    with column_reindex:
        do_reindex = st.button("Re-index", use_container_width=True)

    if do_index or do_reindex:
        with st.spinner(f"Indexing {source_folder} ..."):
            try:
                count = ingest_folder(
                    source_dir=source_folder,
                    persist_directory=DEFAULT_DB_DIR,
                    reset=do_reindex,
                )
                st.session_state.indexed_path = source_folder
                reset_engine()
                st.success(f"Indexed {count} chunks.")
            except Exception as exc:
                st.error(f"Indexing failed: {exc}")

    if st.button("Show index stats", use_container_width=True):
        try:
            info = get_engine().collection_info(
                indexed_root=st.session_state.indexed_path or None
            )
            st.info(
                f"Collection: {info['name']}\n\n"
                f"Chunks: {info['count']}\n\n"
                f"Persist dir: {info['path']}\n\n"
                f"Active root: {info.get('indexed_root') or 'all indexed folders'}"
            )
        except Exception as exc:
            st.warning(f"Could not read index stats: {exc}")

    clear_index = st.button(
        "Clear indexed folder",
        use_container_width=True,
        disabled=not bool(st.session_state.indexed_path),
    )
    if clear_index:
        try:
            get_engine().remove_indexed_root(st.session_state.indexed_path)
            st.session_state.raw_retrieval = []
            st.session_state.last_context = ""
            st.success("Removed indexed chunks for the active folder.")
        except Exception as exc:
            st.warning(f"Could not clear the indexed folder: {exc}")

    st.divider()
    st.subheader("Conversation")
    if st.button("Clear conversation", use_container_width=True):
        st.session_state.messages = []
        st.session_state.raw_retrieval = []
        st.session_state.last_context = ""
        try:
            get_engine().clear_memory()
        except Exception:
            pass
        st.rerun()

    st.divider()
    st.subheader("Raw retrieval")
    st.caption("These are the chunks retrieved for the last answer.")
    if st.session_state.raw_retrieval:
        for index, metadata in enumerate(st.session_state.raw_retrieval, start=1):
            source_file = metadata.get("source_file", "unknown")
            start_line = metadata.get("start_line", "?")
            end_line = metadata.get("end_line", "?")
            language = metadata.get("language", "")
            label = f"{index}. {source_file}:{start_line}-{end_line} ({language})"
            with st.expander(label):
                imports = metadata.get("imports", "")
                if imports:
                    st.caption(f"Imports: {imports}")
                st.code(metadata.get("absolute_path", ""), language="text")
        if st.session_state.last_context:
            with st.expander("Full context sent to the model"):
                st.code(st.session_state.last_context, language="text")
    else:
        st.caption("No retrieval yet. Ask a question after indexing a folder.")

    st.divider()
    with st.expander("Model settings"):
        st.code(
            "\n".join(
                [
                    f"Ollama URL: {DEFAULT_OLLAMA_URL}",
                    f"Chat model: {DEFAULT_MODEL}",
                    f"Embedding model: {DEFAULT_EMBED_MODEL}",
                    f"Chroma DB: {DEFAULT_DB_DIR}",
                    f"Top K retrieval: {DEFAULT_TOP_K}",
                    f"Memory window: {DEFAULT_MEMORY_WINDOW}",
                    f"Max output tokens: {DEFAULT_NUM_PREDICT}",
                    f"LLM context window: {DEFAULT_NUM_CTX}",
                    f"LLM timeout seconds: {DEFAULT_TIMEOUT}",
                ]
            ),
            language="text",
        )

st.header("Legacy Codebase Guide")
st.caption("A local LangChain + LangGraph + Ollama + Chroma workflow for legacy-code analysis.")

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

question = st.chat_input("Ask a question about the indexed codebase...")

if question and question.strip():
    question = question.strip()
    if not st.session_state.indexed_path:
        st.error("Index a source folder before asking a question.")
        st.stop()
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        with st.spinner("Retrieving code and generating answer..."):
            try:
                result = get_engine().ask(
                    question,
                    indexed_root=st.session_state.indexed_path,
                )
                answer = result["answer"]
                st.session_state.raw_retrieval = result["retrieved"]
                st.session_state.last_context = result["context"]
            except Exception as exc:
                answer = f"Error: {exc}"
                log.error("ask() failed: %s", exc)
        st.markdown(answer)
        st.session_state.messages.append({"role": "assistant", "content": answer})

    st.rerun()
