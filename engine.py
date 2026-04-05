"""
engine.py - LangGraph-powered RAG engine for the Legacy Codebase Guide.

Public API:
    engine = LegacyCodebaseEngine(persist_directory="chroma_db")
    result = engine.ask("How does authentication work?")
"""

from __future__ import annotations

import argparse
import logging
import os
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, TypedDict

import chromadb
from dotenv import load_dotenv
from langchain_community.embeddings import OllamaEmbeddings
from langchain_community.llms import Ollama
from langchain_community.vectorstores import Chroma
from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import PromptTemplate
from langgraph.graph import END, START, StateGraph

load_dotenv()

log = logging.getLogger(__name__)

COLLECTION = "codebase"
OVERVIEW_KEYWORDS = (
    "project structure",
    "project overview",
    "how is this project structured",
    "how is this codebase structured",
    "how is the project organized",
    "how is the codebase organized",
    "architecture overview",
    "repo overview",
    "repository overview",
    "high level overview",
)

_SYSTEM_PROMPT = """\
You are an expert software architect analyzing a legacy codebase.

Rules you must follow in every answer:
1. Cite every code reference as <file>:<start_line>-<end_line>.
2. Explain the architectural role of the referenced code, not just the syntax.
3. Call out cross-file dependencies explicitly when one snippet imports, instantiates, or calls code from another file.
4. If the provided context is insufficient, say so clearly and suggest which files or modules to inspect next.
5. Keep the answer structured in this order:
   Summary
   Architectural details
   Cross-file dependencies
   Gaps or follow-up checks

Conversation so far:
{chat_history}

Retrieved code snippets:
{context}

Question: {question}
Answer:
"""

_PROMPT = PromptTemplate(
    input_variables=["chat_history", "context", "question"],
    template=_SYSTEM_PROMPT,
)


class GraphState(TypedDict, total=False):
    question: str
    chat_history: str
    indexed_root: Optional[str]
    question_mode: str
    documents: List[Document]
    context: str
    retrieved: List[Dict[str, Any]]
    answer: str


def normalize_indexed_root(indexed_root: str | os.PathLike[str] | None) -> Optional[str]:
    """Normalize a filesystem path for metadata filtering."""
    if indexed_root in (None, ""):
        return None
    return str(Path(indexed_root).resolve()).replace("\\", "/")


def ollama_healthcheck(base_url: str | None = None, timeout: float = 2.0) -> Dict[str, Any]:
    """Return a lightweight readiness check for the local Ollama instance."""
    resolved_base_url = (base_url or os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")).rstrip("/")
    url = f"{resolved_base_url}/api/tags"
    try:
        with urllib.request.urlopen(url, timeout=timeout) as response:
            payload = response.read().decode("utf-8", errors="ignore")
        return {
            "ok": True,
            "base_url": resolved_base_url,
            "message": "Ollama is reachable.",
            "raw": payload,
        }
    except urllib.error.URLError as exc:
        return {
            "ok": False,
            "base_url": resolved_base_url,
            "message": f"Could not reach Ollama at {resolved_base_url}.",
            "error": str(exc),
        }


def format_code_citation(metadata: Dict[str, Any]) -> str:
    """Format a metadata record as a file:line-range citation."""
    source_file = metadata.get("source_file", "unknown")
    start_line = metadata.get("start_line")
    end_line = metadata.get("end_line")
    if start_line and end_line:
        return f"{source_file}:{start_line}-{end_line}"
    return source_file


class LegacyCodebaseEngine:
    """Stateful local codebase Q&A engine backed by Chroma, Ollama, and LangGraph."""

    def __init__(
        self,
        persist_directory: str | None = None,
        model: str | None = None,
        embed_model: str | None = None,
        ollama_base_url: str | None = None,
        top_k: int = 3,
        memory_window: int = 3,
        max_snippet_chars: int | None = None,
        overview_file_limit: int | None = None,
    ) -> None:
        self.persist_directory = persist_directory or os.getenv("CHROMA_PERSIST_DIR", "chroma_db")
        self.model = model or os.getenv("OLLAMA_MODEL", "deepseek-coder:6.7b")
        self.embed_model = embed_model or os.getenv("OLLAMA_EMBED_MODEL", "nomic-embed-text")
        self.ollama_base_url = ollama_base_url or os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
        self.top_k = top_k
        self.memory_window = memory_window
        self.max_snippet_chars = max_snippet_chars or int(os.getenv("CODEBASE_MAX_SNIPPET_CHARS", "900"))
        self.overview_file_limit = overview_file_limit or int(os.getenv("CODEBASE_OVERVIEW_FILE_LIMIT", "25"))
        self.history: List[Dict[str, str]] = []
        self.ollama_timeout = int(os.getenv("OLLAMA_TIMEOUT_SECONDS", "120"))
        self.ollama_num_predict = int(os.getenv("OLLAMA_NUM_PREDICT", "256"))
        self.ollama_num_ctx = int(os.getenv("OLLAMA_NUM_CTX", "2048"))

        num_thread = os.getenv("OLLAMA_NUM_THREAD")
        llm_kwargs: Dict[str, Any] = {
            "model": self.model,
            "base_url": self.ollama_base_url,
            "temperature": 0.0,
            "timeout": self.ollama_timeout,
            "num_predict": self.ollama_num_predict,
            "num_ctx": self.ollama_num_ctx,
            "keep_alive": os.getenv("OLLAMA_KEEP_ALIVE", "15m"),
        }
        if num_thread:
            llm_kwargs["num_thread"] = int(num_thread)

        self.embeddings = OllamaEmbeddings(
            model=self.embed_model,
            base_url=self.ollama_base_url,
        )
        self.llm = Ollama(**llm_kwargs)
        self.answer_chain = _PROMPT | self.llm | StrOutputParser()

        client = chromadb.PersistentClient(path=self.persist_directory)
        self.vectorstore = Chroma(
            client=client,
            collection_name=COLLECTION,
            embedding_function=self.embeddings,
        )
        self.graph = self._build_graph()

    def _build_graph(self):
        graph = StateGraph(GraphState)
        graph.add_node("retrieve", self._retrieve_node)
        graph.add_node("format_context", self._format_context_node)
        graph.add_node("generate_answer", self._generate_answer_node)
        graph.add_edge(START, "retrieve")
        graph.add_edge("retrieve", "format_context")
        graph.add_edge("format_context", "generate_answer")
        graph.add_edge("generate_answer", END)
        return graph.compile()

    def _recent_history(self) -> str:
        window = self.history[-self.memory_window :]
        if not window:
            return "No previous conversation."
        return "\n".join(f"{item['role'].title()}: {item['content']}" for item in window)

    def _question_mode(self, question: str) -> str:
        lowered = question.lower()
        if any(keyword in lowered for keyword in OVERVIEW_KEYWORDS):
            return "overview"
        if "structure" in lowered and ("project" in lowered or "codebase" in lowered or "repo" in lowered):
            return "overview"
        if "overview" in lowered and ("project" in lowered or "codebase" in lowered or "repo" in lowered):
            return "overview"
        return "code"

    def _overview_entries(self, indexed_root: str | os.PathLike[str] | None) -> List[Dict[str, Any]]:
        collection = self.vectorstore._collection  # type: ignore[attr-defined]
        results = collection.get(
            where=self._root_filter(indexed_root),
            include=["metadatas"],
        )
        grouped: Dict[str, Dict[str, Any]] = {}
        for metadata in results.get("metadatas", []):
            if not metadata:
                continue
            source_file = metadata.get("source_file", "unknown")
            entry = grouped.setdefault(
                source_file,
                {
                    "source_file": source_file,
                    "language": metadata.get("language", ""),
                    "chunk_count": 0,
                    "start_line": metadata.get("start_line"),
                    "end_line": metadata.get("end_line"),
                },
            )
            entry["chunk_count"] += 1
            start_line = metadata.get("start_line")
            end_line = metadata.get("end_line")
            if start_line and (
                entry.get("start_line") is None or int(start_line) < int(entry["start_line"])
            ):
                entry["start_line"] = start_line
            if end_line and (
                entry.get("end_line") is None or int(end_line) > int(entry["end_line"])
            ):
                entry["end_line"] = end_line

        entries = sorted(grouped.values(), key=lambda item: item["source_file"])
        return entries[: self.overview_file_limit]

    def _trim_snippet(self, text: str) -> str:
        stripped = text.strip()
        if len(stripped) <= self.max_snippet_chars:
            return stripped
        return stripped[: self.max_snippet_chars].rstrip() + "\n... [truncated for speed]"

    def _root_filter(self, indexed_root: str | os.PathLike[str] | None) -> Optional[Dict[str, str]]:
        normalized_root = normalize_indexed_root(indexed_root)
        if not normalized_root:
            return None
        return {"indexed_root": normalized_root}

    def retrieve(self, query: str, indexed_root: str | os.PathLike[str] | None = None) -> List[Document]:
        """Return top-k chunks for a query, optionally scoped to a single indexed root."""
        docs = self.vectorstore.similarity_search(
            query,
            k=self.top_k,
            filter=self._root_filter(indexed_root),
        )
        docs.sort(
            key=lambda doc: (
                doc.metadata.get("source_file", ""),
                int(doc.metadata.get("start_line", 0)),
            )
        )
        return docs

    def _retrieve_node(self, state: GraphState) -> GraphState:
        question_mode = state.get("question_mode") or self._question_mode(state["question"])
        if question_mode == "overview":
            entries = self._overview_entries(state.get("indexed_root"))
            return {
                "question_mode": question_mode,
                "documents": [],
                "retrieved": entries,
            }
        docs = self.retrieve(
            state["question"],
            indexed_root=state.get("indexed_root"),
        )
        return {
            "question_mode": question_mode,
            "documents": docs,
            "retrieved": [doc.metadata for doc in docs],
        }

    def _format_context_node(self, state: GraphState) -> GraphState:
        if state.get("question_mode") == "overview":
            entries = state.get("retrieved", [])
            if not entries:
                return {"context": "No indexed files were found for this codebase."}
            lines = ["Project file map:"]
            for entry in entries:
                lines.append(
                    f"- {format_code_citation(entry)} "
                    f"({entry.get('language', '')}, {entry.get('chunk_count', 0)} chunks)"
                )
            if len(entries) >= self.overview_file_limit:
                lines.append("- Additional files omitted for brevity.")
            return {"context": "\n".join(lines)}

        parts: List[str] = []
        for index, doc in enumerate(state.get("documents", []), start=1):
            metadata = doc.metadata
            source_file = metadata.get("source_file", "unknown")
            start_line = metadata.get("start_line", "?")
            end_line = metadata.get("end_line", "?")
            language = metadata.get("language", "")
            imports = metadata.get("imports", "")
            absolute_path = metadata.get("absolute_path", "")
            header = f"[{index}] {source_file}:{start_line}-{end_line} ({language})"
            if imports:
                header += f"\nimports: {imports}"
            if absolute_path:
                header += f"\npath: {absolute_path}"
            parts.append(f"{header}\n{self._trim_snippet(doc.page_content)}")
        return {"context": "\n\n---\n\n".join(parts) if parts else "No relevant code snippets were retrieved."}

    def _overview_answer(self, state: GraphState) -> str:
        entries = state.get("retrieved", [])
        indexed_root = state.get("indexed_root") or "the indexed project"
        if not entries:
            return (
                "Summary\n"
                "I could not find any indexed files for this codebase.\n\n"
                "Architectural details\n"
                "The active index appears empty, so there is no file structure to summarize.\n\n"
                "Cross-file dependencies\n"
                "No dependency hints are available because no files were retrieved.\n\n"
                "Gaps or follow-up checks\n"
                "Re-index the target folder and then ask the question again."
            )

        summary = (
            f"Summary\n"
            f"This project is a small local RAG application centered on ingestion, retrieval, and a Streamlit UI for the indexed root `{indexed_root}`.\n\n"
            f"Architectural details\n"
        )
        detail_lines = []
        for entry in entries[:10]:
            detail_lines.append(
                f"- {format_code_citation(entry)}: {entry.get('language', '')} file with {entry.get('chunk_count', 0)} indexed chunks."
            )

        dependency_lines = [
            "- Cross-file dependencies are inferred from imports inside retrieved code chunks; use a targeted question about a module for a deeper dependency walkthrough."
        ]

        follow_up = (
            "Gaps or follow-up checks\n"
            "Ask about a specific module, flow, or file if you want a deeper explanation with function-level detail."
        )

        return "\n".join(
            [
                summary.rstrip(),
                *detail_lines,
                "",
                "Cross-file dependencies",
                *dependency_lines,
                "",
                follow_up,
            ]
        )

    def _generate_answer_node(self, state: GraphState) -> GraphState:
        if state.get("question_mode") == "overview":
            return {"answer": self._overview_answer(state)}
        answer = self.answer_chain.invoke(
            {
                "chat_history": state["chat_history"],
                "context": state["context"],
                "question": state["question"],
            }
        )
        return {"answer": answer.strip()}

    def ask(
        self,
        question: str,
        indexed_root: str | os.PathLike[str] | None = None,
    ) -> Dict[str, Any]:
        """Run the retrieval and generation graph for a single user question."""
        initial_state: GraphState = {
            "question": question,
            "chat_history": self._recent_history(),
            "indexed_root": normalize_indexed_root(indexed_root),
            "question_mode": self._question_mode(question),
        }
        try:
            result = self.graph.invoke(initial_state)
        except Exception as exc:
            log.error("Graph execution failed: %s", exc)
            result = {
                "answer": f"[Error] Graph execution failed: {exc}",
                "retrieved": [],
                "context": "",
            }

        self.history.append({"role": "user", "content": question})
        self.history.append({"role": "assistant", "content": result["answer"]})

        return {
            "answer": result["answer"],
            "retrieved": result.get("retrieved", []),
            "context": result.get("context", ""),
        }

    def clear_memory(self) -> None:
        """Remove the in-memory conversation history."""
        self.history = []

    def collection_info(
        self,
        indexed_root: str | os.PathLike[str] | None = None,
    ) -> Dict[str, Any]:
        """Return basic stats about the loaded collection."""
        collection = self.vectorstore._collection  # type: ignore[attr-defined]
        root_filter = self._root_filter(indexed_root)
        count = collection.count()
        if root_filter:
            count = len(collection.get(where=root_filter, include=[])["ids"])
        return {
            "name": collection.name,
            "count": count,
            "path": self.persist_directory,
            "indexed_root": normalize_indexed_root(indexed_root),
        }

    def remove_indexed_root(self, indexed_root: str | os.PathLike[str]) -> None:
        """Delete all chunks for a specific indexed folder."""
        root_filter = self._root_filter(indexed_root)
        if not root_filter:
            return
        self.vectorstore.delete(where=root_filter)

    def peek(
        self,
        query: str,
        indexed_root: str | os.PathLike[str] | None = None,
    ) -> Sequence[Document]:
        """Convenience helper for inspecting raw retrieval without generation."""
        return self.retrieve(query, indexed_root=indexed_root)


def main() -> None:
    parser = argparse.ArgumentParser(description="Query the legacy codebase index.")
    parser.add_argument("question", help="Question to ask")
    parser.add_argument("--db", default=os.getenv("CHROMA_PERSIST_DIR", "chroma_db"))
    parser.add_argument("--model", default=os.getenv("OLLAMA_MODEL", "deepseek-coder:6.7b"))
    parser.add_argument("--root", help="Only search chunks indexed from this folder")
    parser.add_argument("--top-k", type=int, default=int(os.getenv("CODEBASE_TOP_K", "3")))
    parser.add_argument(
        "--memory-window",
        type=int,
        default=int(os.getenv("CODEBASE_MEMORY_WINDOW", "3")),
    )
    args = parser.parse_args()

    engine = LegacyCodebaseEngine(
        persist_directory=args.db,
        model=args.model,
        top_k=args.top_k,
        memory_window=args.memory_window,
    )
    info = engine.collection_info(indexed_root=args.root)
    print(f"Collection '{info['name']}' - {info['count']} chunks from {Path(info['path']).resolve()}\n")
    result = engine.ask(args.question, indexed_root=args.root)
    print(result["answer"])


if __name__ == "__main__":
    main()
