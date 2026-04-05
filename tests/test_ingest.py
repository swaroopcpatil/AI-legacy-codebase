import tempfile
import unittest
from pathlib import Path

from ingest import chunk_file, collect_files, normalize_root, parse_imports, supported_extensions


class IngestTests(unittest.TestCase):
    def test_supported_extensions_are_sorted(self) -> None:
        extensions = supported_extensions()
        self.assertEqual(extensions, sorted(extensions))
        self.assertIn(".py", extensions)

    def test_collect_files_skips_generated_directories(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "src").mkdir()
            (root / "node_modules").mkdir()
            (root / "src" / "main.py").write_text("print('ok')\n", encoding="utf-8")
            (root / "node_modules" / "ignored.js").write_text("console.log('ignore')\n", encoding="utf-8")

            files = collect_files(root)

            self.assertEqual([file.relative_to(root).as_posix() for file in files], ["src/main.py"])

    def test_chunk_file_includes_traceability_metadata(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            path = root / "pkg" / "service.py"
            path.parent.mkdir(parents=True)
            path.write_text(
                "import os\n\n\ndef greet(name: str) -> str:\n    return f'hi {name}'\n",
                encoding="utf-8",
            )

            docs = list(chunk_file(path, root, normalize_root(root)))

            self.assertGreaterEqual(len(docs), 1)
            metadata = docs[0].metadata
            self.assertEqual(metadata["source_file"], "pkg/service.py")
            self.assertEqual(metadata["indexed_root"], normalize_root(root))
            self.assertEqual(metadata["language"], "python")
            self.assertTrue(metadata["chunk_id"])
            self.assertIn("import os", metadata["imports"])

    def test_parse_imports_handles_python_and_javascript(self) -> None:
        python_imports = parse_imports("import os\nfrom pkg import thing\nx = 1\n", "python")
        js_imports = parse_imports("import x from 'y'\nconst z = require('z')\n", "javascript")

        self.assertEqual(python_imports, ["import os", "from pkg import thing"])
        self.assertEqual(js_imports, ["import x from 'y'", "const z = require('z')"])


if __name__ == "__main__":
    unittest.main()
