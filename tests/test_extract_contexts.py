import hashlib
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from preprocess.extract_contexts import extract_corpus, parse_contexts


def record(*documents):
    return "# Question\n\n## Answer\n\nAnswer\n\n## Context\n\n" + "".join(
        f"### {title}\n\n{body}\n\n" for title, body in documents
    )


class ContextExtractionTests(unittest.TestCase):
    def test_extraction_import_does_not_require_parquet_dependencies(self):
        source = Path(__file__).resolve().parents[1] / "src"
        result = subprocess.run(
            [sys.executable, "-S", "-c",
             f"import sys; sys.path.insert(0, {str(source)!r}); "
             "from preprocess.extract_contexts import parse_contexts"],
            capture_output=True, text=True, check=False,
        )
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_parse_contexts_preserves_text_and_ignores_question(self):
        text = record(("First", "Line one.\nLine two.  "), ("A / B", "Second."))
        self.assertEqual(parse_contexts(text), [
            ("First", "Line one.\nLine two.  "), ("A / B", "Second.")
        ])
        self.assertEqual(parse_contexts(record()), [])

    def test_invalid_input_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "Missing context"):
            parse_contexts("# Question\n")
        with self.assertRaisesRegex(ValueError, "Invalid context"):
            parse_contexts("# Question\n\n## Context\n\nnot a document")
        with self.assertRaisesRegex(ValueError, "separator"):
            parse_contexts("# Question\n\n## Context\n\n### Title\n\nno final separator")

    def test_extract_deduplicates_across_files_and_preserves_variants(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            source = root / "raw"
            (source / "train").mkdir(parents=True)
            (source / "test").mkdir()
            (source / "train/first.md").write_text(
                record(("Same", "Text."), ("Same", "Other text.")), encoding="utf-8"
            )
            (source / "test/second.md").write_text(
                record(("Same", "Text."), ("../Unsafe", "Different.")), encoding="utf-8"
            )
            output = root / "prepared"
            self.assertEqual(extract_corpus(source, output), 4)
            self.assertEqual(len(list((output / "train").rglob("*.md"))), 2)
            self.assertEqual(len(list((output / "test").rglob("*.md"))), 2)
            files = list(output.rglob("*.md"))
            self.assertEqual(len(files), 4)
            self.assertEqual({f.read_text(encoding="utf-8") for f in files}, {
                "# Same\n\nText.\n", "# Same\n\nOther text.\n", "# ../Unsafe\n\nDifferent.\n"
            })
            self.assertEqual(extract_corpus(source, output), 4)
            self.assertEqual(len(list(output.rglob("*.md"))), 4)

    def test_extract_only_the_selected_folder(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            source = root / "raw"
            for name in ("train", "test"):
                (source / name).mkdir(parents=True)
                (source / name / "q.md").write_text(record((name, "Body")), encoding="utf-8")
            output = root / "prepared"
            self.assertEqual(extract_corpus(source, output, "test"), 1)
            self.assertEqual([p.name for p in output.iterdir()], ["test"])
            with self.assertRaises(NotADirectoryError):
                extract_corpus(source, output, "missing")
            with self.assertRaisesRegex(ValueError, "single folder"):
                extract_corpus(source, output, "../train")

    def test_existing_different_file_is_not_overwritten(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            source = root / "raw"
            source.mkdir()
            (source / "a.md").write_text(record(("Title", "Body")), encoding="utf-8")
            output = root / "prepared"
            digest = hashlib.sha256(b"# Title\n\nBody\n").hexdigest()
            destination = output / digest[:2] / f"{digest}.md"
            destination.parent.mkdir(parents=True)
            destination.write_text("existing", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "Existing output differs"):
                extract_corpus(source, output)
            self.assertEqual(destination.read_text(encoding="utf-8"), "existing")

    def test_missing_empty_and_overlapping_input(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            with self.assertRaises(NotADirectoryError):
                extract_corpus(root / "missing", root / "prepared")
            with self.assertRaises(FileNotFoundError):
                extract_corpus(root, root.parent / "unused-output")
            with self.assertRaisesRegex(ValueError, "must not overlap"):
                extract_corpus(root, root / "prepared")


if __name__ == "__main__":
    unittest.main()
