import tempfile
import unittest
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from preprocess.parquet_to_markdown import convert_corpus, convert_parquet, record_to_markdown


def example_record(record_id="example"):
    return {
        "id": record_id,
        "question": "Which came first?",
        "answer": "The first.",
        "type": "comparison",
        "level": "medium",
        "supporting_facts": {"title": ["First", "Second"], "sent_id": [0, 1]},
        "context": {
            "title": ["First", "Second"],
            "sentences": [["First sentence. ", "Next sentence."], ["Second article."]],
        },
    }


class ConverterTests(unittest.TestCase):
    def test_record_contains_all_fields_and_context(self):
        output = record_to_markdown(example_record())
        for expected in (
            "# Which came first?", "**ID:** example", "**Type:** comparison",
            "**Level:** medium", "The first.", "- First (sentence 0)",
            "- Second (sentence 1)", "### First", "First sentence. Next sentence.",
            "### Second", "Second article.",
        ):
            self.assertIn(expected, output)

    def test_invalid_parallel_lists_are_rejected(self):
        record = example_record()
        record["context"]["sentences"].pop()
        with self.assertRaisesRegex(ValueError, "equal lengths"):
            record_to_markdown(record)
        record = example_record()
        record["supporting_facts"]["sent_id"].pop()
        with self.assertRaisesRegex(ValueError, "equal lengths"):
            record_to_markdown(record)

    def test_unlabeled_test_record(self):
        record = example_record()
        record.update(answer=None, type=None, level=None)
        record["supporting_facts"] = {"title": [], "sent_id": []}
        output = record_to_markdown(record)
        self.assertIn("**Type:** *Not provided*", output)
        self.assertIn("**Level:** *Not provided*", output)
        self.assertIn("## Answer\n\n*Not provided*", output)
        self.assertIn("## Supporting facts\n\n*None provided*", output)

    def test_corpus_preserves_split_and_shard_and_streams_batches(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            source = root / "parquet"
            for shard in ("one", "two"):
                directory = source / "train"
                directory.mkdir(parents=True, exist_ok=True)
                pq.write_table(
                    pa.Table.from_pylist([example_record(shard), example_record("other")]),
                    directory / f"{shard}.parquet",
                )
            target = root / "markdown"
            self.assertEqual(convert_corpus(source, target, batch_size=1), 4)
            self.assertEqual(len(list(target.rglob("*.md"))), 4)
            self.assertIn("**ID:** one", (target / "train/one/000000.md").read_text())
            self.assertIn("**ID:** two", (target / "train/two/000000.md").read_text())
            self.assertIn("**ID:** other", (target / "train/two/000001.md").read_text())

    def test_corpus_converts_only_the_selected_folder(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            source = root / "parquet"
            for name in ("train", "test"):
                (source / name).mkdir(parents=True)
                pq.write_table(
                    pa.Table.from_pylist([example_record(name)]), source / name / "s.parquet"
                )
            target = root / "markdown"
            self.assertEqual(convert_corpus(source, target, folder="test"), 1)
            self.assertEqual([p.name for p in target.iterdir()], ["test"])
            with self.assertRaises(NotADirectoryError):
                convert_corpus(source, target, folder="missing")
            with self.assertRaisesRegex(ValueError, "single folder"):
                convert_corpus(source, target, folder="a/b")

    def test_errors_are_explicit(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            with self.assertRaises(FileNotFoundError):
                convert_corpus(root, root / "output")
            source = root / "bad.parquet"
            pq.write_table(pa.Table.from_pylist([{"id": "missing fields"}]), source)
            with self.assertRaisesRegex(ValueError, "missing required columns"):
                convert_parquet(source, root / "output")
            with self.assertRaisesRegex(ValueError, "batch_size"):
                convert_parquet(source, root / "output", batch_size=0)


if __name__ == "__main__":
    unittest.main()
