"""
ingest.py - Crawl a local codebase, split source files by language-aware logic,
and persist chunks to ChromaDB.

Usage:
    python ingest.py <source_dir> [--persist-dir chroma_db] [--reset]
"""

from __future__ import annotations

import argparse
import hashlib
import logging
import os
import sys
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

import chromadb
from dotenv import load_dotenv
from langchain_community.embeddings import OllamaEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_core.documents import Document
from langchain_text_splitters import Language, RecursiveCharacterTextSplitter
from tqdm import tqdm

load_dotenv()

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
log = logging.getLogger(__name__)

EXT_MAP: Dict[str, Tuple[Language, str]] = {
    ".py": (Language.PYTHON, "python"),
    ".js": (Language.JS, "javascript"),
    ".jsx": (Language.JS, "javascript"),
    ".ts": (Language.TS, "typescript"),
    ".tsx": (Language.TS, "typescript"),
    ".java": (Language.JAVA, "java"),
    ".cs": (Language.CSHARP, "csharp"),
    ".go": (Language.GO, "go"),
    ".rb": (Language.RUBY, "ruby"),
    ".rs": (Language.RUST, "rust"),
    ".cpp": (Language.CPP, "cpp"),
    ".cc": (Language.CPP, "cpp"),
    ".c": (Language.C, "c"),
    ".kt": (Language.KOTLIN, "kotlin"),
    ".swift": (Language.SWIFT, "swift"),
    ".php": (Language.PHP, "php"),
}

IGNORED_PARTS = {
    ".git",
    ".hg",
    ".svn",
    ".venv",
    "venv",
    "node_modules",
    "__pycache__",
    "dist",
    "build",
    ".next",
    ".idea",
    ".vscode",
}

CHUNK_SIZE = 1200
CHUNK_OVERLAP = 200
COLLECTION = "codebase"


def normalize_root(source_dir: Path) -> str:
    """Normalize an indexed root path for metadata storage and filtering."""
    return str(source_dir.resolve()).replace("\\", "/")


def supported_extensions() -> List[str]:
    """Return the sorted list of file extensions this ingester supports."""
    return sorted(EXT_MAP)


def make_chunk_id(indexed_root: str, relative_path: str, chunk_index: int) -> str:
    """Generate a stable, compact ID for a code chunk."""
    raw = f"{indexed_root}:{relative_path}:{chunk_index}"
    return hashlib.sha1(raw.encode("utf-8")).hexdigest()


def collect_files(source_dir: Path) -> List[Path]:
    """Return supported source files under source_dir, skipping common generated folders."""
    files: List[Path] = []
    for path in source_dir.rglob("*"):
        if not path.is_file():
            continue
        if path.suffix.lower() not in EXT_MAP:
            continue
        if any(part in IGNORED_PARTS for part in path.parts):
            continue
        files.append(path)
    return sorted(files)


def line_bounds(full_text: str, chunk: str, cursor: int) -> Tuple[int, int, int]:
    """Estimate the chunk's original start and end line numbers."""
    index = full_text.find(chunk, cursor)
    if index < 0:
        index = full_text.find(chunk)
    if index < 0:
        return 1, max(1, chunk.count("\n") + 1), cursor
    start = full_text.count("\n", 0, index) + 1
    end = start + chunk.count("\n")
    return start, end, index + len(chunk)


def parse_imports(chunk: str, language: str) -> List[str]:
    """Extract lightweight dependency hints from a chunk."""
    imports: List[str] = []
    for raw_line in chunk.splitlines():
        line = raw_line.strip()
        if language == "python" and (line.startswith("import ") or line.startswith("from ")):
            imports.append(line)
        elif language in {"javascript", "typescript"} and (
            line.startswith("import ") or "require(" in line or line.startswith("export ")
        ):
            imports.append(line)
        elif language == "java" and line.startswith("import "):
            imports.append(line)
        elif language == "go" and line.startswith("import "):
            imports.append(line)
        elif language == "rust" and line.startswith("use "):
            imports.append(line)
    return imports


def chunk_file(path: Path, source_dir: Path, indexed_root: str) -> Iterable[Document]:
    """Read and split a single file into language-aware chunks with metadata."""
    lang_enum, lang_name = EXT_MAP[path.suffix.lower()]
    try:
        raw = path.read_text(encoding="utf-8", errors="ignore")
    except Exception as exc:
        log.warning("Skipping unreadable file %s: %s", path, exc)
        return []

    splitter = RecursiveCharacterTextSplitter.from_language(
        language=lang_enum,
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
    )
    chunks = splitter.split_text(raw)
    cursor = 0
    documents: List[Document] = []

    for index, chunk in enumerate(chunks):
        if not chunk.strip():
            continue
        start_line, end_line, cursor = line_bounds(raw, chunk, cursor)
        imports = parse_imports(chunk, lang_name)
        relative_path = str(path.relative_to(source_dir)).replace("\\", "/")
        chunk_id = make_chunk_id(indexed_root, relative_path, index)
        documents.append(
            Document(
                page_content=chunk,
                metadata={
                    "source_file": relative_path,
                    "absolute_path": str(path.resolve()),
                    "indexed_root": indexed_root,
                    "language": lang_name,
                    "extension": path.suffix.lower(),
                    "chunk_id": chunk_id,
                    "chunk_index": str(index),
                    "start_line": str(start_line),
                    "end_line": str(end_line),
                    "imports": " | ".join(imports),
                },
            )
        )

    return documents


def build_documents(source_dir: Path) -> List[Document]:
    """Build Chroma-ready documents for every supported file in the tree."""
    files = collect_files(source_dir)
    if not files:
        log.warning("No supported source files found in %s", source_dir)
        return []

    indexed_root = normalize_root(source_dir)
    documents: List[Document] = []
    for path in tqdm(files, desc="Reading files", unit="file"):
        documents.extend(chunk_file(path, source_dir, indexed_root))
    return documents


def ingest_folder(
    source_dir: str = ".",
    persist_directory: str | None = None,
    reset: bool = False,
) -> int:
    """Index a source tree into a persistent Chroma collection."""
    source_path = Path(source_dir).resolve()
    if not source_path.is_dir():
        raise ValueError(f"Source directory does not exist: {source_path}")

    persist_dir = persist_directory or os.getenv("CHROMA_PERSIST_DIR", "chroma_db")
    client = chromadb.PersistentClient(path=persist_dir)
    indexed_root = normalize_root(source_path)

    if reset:
        try:
            client.delete_collection(COLLECTION)
            log.info("Deleted existing collection '%s'.", COLLECTION)
        except Exception:
            log.info("No existing collection to delete.")

    documents = build_documents(source_path)
    embeddings = OllamaEmbeddings(
        model=os.getenv("OLLAMA_EMBED_MODEL", "nomic-embed-text"),
        base_url=os.getenv("OLLAMA_BASE_URL", "http://localhost:11434"),
    )
    vectorstore = Chroma(
        client=client,
        collection_name=COLLECTION,
        embedding_function=embeddings,
    )

    try:
        vectorstore.delete(where={"indexed_root": indexed_root})
        log.info("Removed any previous chunks for %s.", indexed_root)
    except Exception:
        log.info("No previous chunks found for %s.", indexed_root)

    if not documents:
        return 0

    log.info("Embedding %d chunks. This may take a while.", len(documents))
    vectorstore.add_documents(
        documents=documents,
        ids=[doc.metadata["chunk_id"] for doc in documents],
    )
    log.info("Indexed %d chunks into %s.", len(documents), Path(persist_dir).resolve())
    return len(documents)


def main() -> None:
    parser = argparse.ArgumentParser(description="Index a local source directory into ChromaDB.")
    parser.add_argument("source_dir", nargs="?", default=".", help="Folder to index")
    parser.add_argument(
        "--persist-dir",
        default=os.getenv("CHROMA_PERSIST_DIR", "chroma_db"),
        help="Folder used by ChromaDB for persistence",
    )
    parser.add_argument(
        "--reset",
        action="store_true",
        help="Delete the existing collection before re-indexing",
    )
    args = parser.parse_args()

    try:
        count = ingest_folder(args.source_dir, args.persist_dir, reset=args.reset)
        print(f"Indexed {count} chunks from '{args.source_dir}' into '{args.persist_dir}'")
    except Exception as exc:
        log.error("Ingestion failed: %s", exc)
        sys.exit(1)


if __name__ == "__main__":
    main()
