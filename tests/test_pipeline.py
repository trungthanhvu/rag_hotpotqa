"""Integration checks for the two command-line steps."""

import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import pyarrow as pa
import pyarrow.parquet as pq

from preprocess.extract_contexts import __main__ as extract_cli
from preprocess.parquet_to_markdown import __main__ as convert_cli

CONVERT_ROOT = convert_cli.PROJECT_ROOT


class PipelineTests(unittest.TestCase):
    def test_project_root_is_shared(self):
        self.assertEqual(CONVERT_ROOT, extract_cli.PROJECT_ROOT)
        self.assertTrue((CONVERT_ROOT / "pyproject.toml").is_file())

    def test_command_defaults_show_the_connected_pipeline(self):
        with patch.object(sys, "argv", ["parquet_to_markdown"]), \
                patch.object(convert_cli, "convert_corpus", return_value=0) as convert, \
                patch("builtins.print"):
            convert_cli.main()
        convert.assert_called_once_with(
            CONVERT_ROOT / "data/corpus/raw/parquet",
            CONVERT_ROOT / "data/corpus/raw/markdown",
            1024,
            None,
        )
        with patch.object(sys, "argv", ["extract_contexts"]), \
                patch.object(extract_cli, "extract_corpus", return_value=0) as extract, \
                patch("builtins.print"):
            extract_cli.main()
        extract.assert_called_once_with(
            CONVERT_ROOT / "data/corpus/raw/markdown",
            CONVERT_ROOT / "data/corpus/prepared",
            None,
        )

    def test_both_commands_work_together_without_touching_project_data(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            parquet_dir = root / "parquet" / "train"
            parquet_dir.mkdir(parents=True)
            question_dir = root / "questions"
            prepared_dir = root / "prepared"
            record = {
                "id": "test-id",
                "question": "What is the answer?",
                "answer": "Answer",
                "type": "bridge",
                "level": "easy",
                "supporting_facts": {"title": ["Article"], "sent_id": [0]},
                "context": {"title": ["Article"], "sentences": [["First. ", "Second."]]},
            }
            pq.write_table(pa.Table.from_pylist([record, record]), parquet_dir / "shard.parquet")

            # Run the same commands as the README, with temporary input and output paths.
            for module, input_dir, output_dir in (
                ("preprocess.parquet_to_markdown", root / "parquet", question_dir),
                ("preprocess.extract_contexts", question_dir, prepared_dir),
            ):
                subprocess.run(
                    [sys.executable, "-m", module, "--input-dir", str(input_dir),
                     "--output-dir", str(output_dir)],
                    cwd=CONVERT_ROOT,
                    env={**os.environ, "PYTHONPATH": str(CONVERT_ROOT / "src")},
                    check=True,
                    capture_output=True,
                    text=True,
                )

            self.assertEqual(len(list(question_dir.rglob("*.md"))), 2)
            documents = list(prepared_dir.rglob("*.md"))
            self.assertEqual(len(documents), 1)
            self.assertEqual(documents[0].read_text(encoding="utf-8"), "# Article\n\nFirst. Second.\n")

    def test_index_launcher_forwards_arguments_from_another_directory(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            script = root / "build_index.sh"
            script.write_text((CONVERT_ROOT / "build_index.sh").read_text(encoding="utf-8"), encoding="utf-8")
            (root / ".env").write_text("EMBEDDING_MODEL=bge-m3\n", encoding="utf-8")
            bin_dir = root / "bin"
            bin_dir.mkdir()
            uv = bin_dir / "uv"
            uv.write_text(
                '#!/bin/sh\nprintf "%s\\n" "$PWD" "$PYTHONPATH" "$UV_PROJECT_ENVIRONMENT" '
                '"$UV_ISOLATED" "$UV_NO_PROJECT" "$@"\n',
                encoding="utf-8",
            )
            uv.chmod(0o755)
            env = {**os.environ, "PATH": f"{bin_dir}:{os.environ['PATH']}",
                   "UV_PROJECT_ENVIRONMENT": "other-env", "UV_ISOLATED": "1", "UV_NO_PROJECT": "1"}
            result = subprocess.run(
                ["sh", str(script), "--folder", "test", "--corpus-dir", "corpus with spaces", "--index-dir", "index"],
                cwd=bin_dir, env=env, capture_output=True, text=True, check=True,
            )
            lines = result.stdout.splitlines()
            self.assertEqual(Path(lines[0]).resolve(), root.resolve())
            self.assertEqual(lines[1], "src")
            self.assertEqual(Path(lines[2]).resolve(), (root / ".venv_rag_hotpotqa").resolve())
            self.assertEqual(lines[3:], [
                "0", "0",
                "run", "--env-file", ".env", "python", "-m",
                "harness.semantic_tools.index_markdown",
                "--folder", "test", "--corpus-dir", "corpus with spaces", "--index-dir", "index",
            ])

    def test_index_launcher_reports_missing_env(self):
        with tempfile.TemporaryDirectory() as temp:
            script = Path(temp) / "build_index.sh"
            script.write_text((CONVERT_ROOT / "build_index.sh").read_text(encoding="utf-8"), encoding="utf-8")
            result = subprocess.run(["sh", str(script)], capture_output=True, text=True)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("Missing .env", result.stderr)


if __name__ == "__main__":
    unittest.main()
