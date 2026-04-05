# Legacy Codebase Guide

A local RAG system that indexes a source tree and answers architectural questions about it using LangChain, LangGraph, Ollama, and ChromaDB.

## What it does

- Indexes Python, JavaScript, TypeScript, Java, C#, Go, Ruby, Rust, C/C++, Kotlin, Swift, and PHP files from a local folder.
- Splits code with `RecursiveCharacterTextSplitter.from_language(...)` so chunks follow code structure more closely than naive fixed-size splitting.
- Stores chunks in a persistent local Chroma collection under `./chroma_db`.
- Uses Ollama for both embeddings (`nomic-embed-text`) and generation (`deepseek-coder:6.7b` by default).
- Runs a small LangGraph workflow for retrieval, context assembly, and answer generation.
- Re-indexes a folder idempotently by replacing prior chunks for that same source root instead of duplicating them.
- Scopes retrieval to the active indexed folder, so different codebases can coexist in one Chroma collection.
- Shows the raw retrieved chunks in Streamlit so you can inspect exactly what the model saw.

## Project structure

- `ingest.py` - crawls the target directory, filters supported source files, chunks them, and writes them to ChromaDB with file and line metadata
- `engine.py` - LangGraph-powered RAG engine that retrieves relevant chunks and generates an answer with citations
- `app.py` - Streamlit UI for indexing, chat, memory reset, and raw retrieval inspection
- `requirements.txt` - Python dependencies
- `.env.example` - optional local configuration overrides
- `tests/` - unit tests for ingestion and engine behavior that run without Ollama

## Setup

1. Install Python 3.10+ and Ollama.
2. Pull the local models:

```bash
ollama pull deepseek-coder:6.7b
ollama pull nomic-embed-text
```

3. Create and activate a virtual environment:

```bash
python -m venv .venv
.\.venv\Scripts\activate
```

4. Install dependencies:

```bash
pip install --upgrade pip
pip install -r requirements.txt
```

5. Optionally copy `.env.example` to `.env` and change model or path settings.

## Optional configuration

The app reads these environment variables from `.env` if present:

- `OLLAMA_BASE_URL`
- `OLLAMA_MODEL`
- `OLLAMA_EMBED_MODEL`
- `CHROMA_PERSIST_DIR`
- `CODEBASE_TOP_K`
- `CODEBASE_MEMORY_WINDOW`
- `CODEBASE_MAX_SNIPPET_CHARS`
- `CODEBASE_OVERVIEW_FILE_LIMIT`
- `OLLAMA_NUM_PREDICT`
- `OLLAMA_NUM_CTX`
- `OLLAMA_TIMEOUT_SECONDS`
- `OLLAMA_NUM_THREAD`

## Run it

Start the UI:

```bash
streamlit run app.py
```

Then:

1. Enter the folder you want to index in the sidebar.
2. Click `Index` or `Re-index`.
3. Ask architectural questions in the chat box.
4. Open `Raw retrieval` in the sidebar to inspect the supporting code chunks.
5. Use `Clear indexed folder` if you want to remove one codebase from the shared Chroma collection.

## CLI usage

Index a folder directly:

```bash
python ingest.py path/to/project --persist-dir chroma_db --reset
```

Ask a one-off question without Streamlit:

```bash
python engine.py "How is authentication wired together?" --root path/to/project
```

Run the test suite:

```bash
python -m unittest discover -s tests -v
```

## Metadata and traceability

Each stored chunk includes:

- relative source file path
- absolute path
- language and extension
- chunk index
- start and end line numbers
- lightweight import statements for dependency hints

The answer prompt tells the model to cite file paths and line ranges for the code it references.

## Notes

- This project uses similarity search over code chunks, then context stuffing of the top retrieved snippets into the answer prompt.
- Broad repository questions such as "How is this project structured?" use a compact file-map path instead of full code-snippet retrieval, which is much faster on local models.
- Cross-file dependency detection is currently heuristic. It highlights import-like signals, which works well for many repositories but is not a full static call graph.
- The sidebar includes an Ollama health check so it is obvious when the local model server is missing or not listening on the configured URL.
- If answers are weak, re-index with `--reset` and inspect the retrieved chunks to verify that the right files are being surfaced.

## Performance tips

- `deepseek-coder:6.7b` can be slow on CPU-only Windows machines. If replies are still too slow, switch `OLLAMA_MODEL` in `.env` to a smaller coding model you already have locally.
- The default settings in `.env.example` are tuned for lower latency: fewer retrieved chunks, shorter retained chat history, smaller effective context, and capped output length.
