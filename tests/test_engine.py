import unittest

from langchain_core.documents import Document

from engine import LegacyCodebaseEngine, format_code_citation, normalize_indexed_root, ollama_healthcheck


class StubCollection:
    def __init__(self) -> None:
        self.name = "codebase"
        self.deleted_where = None

    def count(self) -> int:
        return 4

    def get(self, where=None, include=None):  # noqa: ANN001, D401
        if include == ["metadatas"]:
            return {
                "metadatas": [
                    {"source_file": "app.py", "language": "python"},
                    {"source_file": "app.py", "language": "python"},
                    {"source_file": "engine.py", "language": "python"},
                ]
            }
        if where == {"indexed_root": "E:/repo"}:
            return {"ids": ["1", "2"]}
        return {"ids": ["1", "2", "3", "4"]}


class StubVectorstore:
    def __init__(self, docs) -> None:
        self.docs = docs
        self.calls = []
        self.deleted_where = None
        self._collection = StubCollection()

    def similarity_search(self, query, k=4, filter=None):  # noqa: ANN001, D401
        self.calls.append({"query": query, "k": k, "filter": filter})
        return list(self.docs)

    def delete(self, where=None):  # noqa: ANN001, D401
        self.deleted_where = where


class EngineTests(unittest.TestCase):
    def _make_engine(self, docs) -> LegacyCodebaseEngine:
        engine = LegacyCodebaseEngine.__new__(LegacyCodebaseEngine)
        engine.top_k = 5
        engine.memory_window = 3
        engine.max_snippet_chars = 100
        engine.overview_file_limit = 10
        engine.history = []
        engine.persist_directory = "chroma_db"
        engine.vectorstore = StubVectorstore(docs)
        return engine

    def test_retrieve_scopes_to_indexed_root_and_sorts(self) -> None:
        docs = [
            Document(page_content="b", metadata={"source_file": "z.py", "start_line": "20"}),
            Document(page_content="a", metadata={"source_file": "a.py", "start_line": "10"}),
        ]
        engine = self._make_engine(docs)

        result = engine.retrieve("auth flow", indexed_root="E:\\repo")

        self.assertEqual([doc.metadata["source_file"] for doc in result], ["a.py", "z.py"])
        self.assertEqual(
            engine.vectorstore.calls[0],
            {"query": "auth flow", "k": 5, "filter": {"indexed_root": "E:/repo"}},
        )

    def test_format_context_includes_paths_and_imports(self) -> None:
        docs = [
            Document(
                page_content="def run():\n    return 1",
                metadata={
                    "source_file": "src/app.py",
                    "start_line": "4",
                    "end_line": "5",
                    "language": "python",
                    "imports": "from core import dep",
                    "absolute_path": "E:/repo/src/app.py",
                },
            )
        ]
        engine = self._make_engine(docs)

        context = engine._format_context_node({"documents": docs})["context"]

        self.assertIn("src/app.py:4-5 (python)", context)
        self.assertIn("imports: from core import dep", context)
        self.assertIn("path: E:/repo/src/app.py", context)

    def test_collection_info_can_count_specific_root(self) -> None:
        engine = self._make_engine([])

        info = engine.collection_info(indexed_root="E:\\repo")

        self.assertEqual(info["count"], 2)
        self.assertEqual(info["indexed_root"], "E:/repo")

    def test_remove_indexed_root_uses_metadata_filter(self) -> None:
        engine = self._make_engine([])

        engine.remove_indexed_root("E:\\repo")

        self.assertEqual(engine.vectorstore.deleted_where, {"indexed_root": "E:/repo"})

    def test_normalize_indexed_root(self) -> None:
        self.assertIsNone(normalize_indexed_root(None))
        self.assertTrue(normalize_indexed_root("E:\\repo").endswith("E:/repo"))

    def test_ollama_healthcheck_reports_connection_failure(self) -> None:
        status = ollama_healthcheck("http://127.0.0.1:9", timeout=0.1)

        self.assertFalse(status["ok"])
        self.assertIn("Could not reach Ollama", status["message"])

    def test_question_mode_detects_overview_questions(self) -> None:
        engine = self._make_engine([])

        self.assertEqual(engine._question_mode("How is this project structured?"), "overview")
        self.assertEqual(engine._question_mode("Where is authentication implemented?"), "code")

    def test_overview_context_is_compact(self) -> None:
        engine = self._make_engine([])

        retrieved = engine._retrieve_node(
            {"question": "How is this project structured?", "indexed_root": "E:\\repo"}
        )
        context = engine._format_context_node(retrieved)["context"]

        self.assertIn("Project file map:", context)
        self.assertIn("app.py (python, 2 chunks)", context)
        self.assertIn("engine.py (python, 1 chunks)", context)

    def test_overview_answer_does_not_need_llm(self) -> None:
        engine = self._make_engine([])

        result = engine._generate_answer_node(
            {
                "question_mode": "overview",
                "indexed_root": "E:/repo",
                "retrieved": [
                    {
                        "source_file": "app.py",
                        "language": "python",
                        "chunk_count": 2,
                        "start_line": "1",
                        "end_line": "120",
                    }
                ],
            }
        )

        self.assertIn("Summary", result["answer"])
        self.assertIn("app.py:1-120", result["answer"])

    def test_format_code_citation_uses_line_range(self) -> None:
        citation = format_code_citation(
            {"source_file": "engine.py", "start_line": "10", "end_line": "20"}
        )

        self.assertEqual(citation, "engine.py:10-20")


if __name__ == "__main__":
    unittest.main()
