"""Tests for local embedding, indexing, and semantic retrieval."""

import io
import json
import os
import sys
import tempfile
import threading
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

from harness.semantic_tools import index_markdown
from harness.semantic_tools import retrieve as retrieve_module
from harness.semantic_tools.index_markdown import (
    build_semantic_index,
    chunks_from_markdown,
)
from harness.semantic_tools.retrieve import semantic_search
from harness.semantic_tools.settings import (
    PROJECT_ROOT, EmbeddingResult, Settings, embed_texts, embed_texts_with_usage,
)


class EmbeddingClientTests(unittest.TestCase):
    @patch("harness.semantic_tools.settings.urlopen")
    def test_embed_texts_uses_local_ollama_and_validates_batch(self, urlopen):
        response_body = json.dumps({"embeddings": [[1.0, 0.0], [0.0, 1.0]]}).encode()
        urlopen.return_value.__enter__.return_value = io.BytesIO(response_body)
        settings = Settings(
            ollama_host="http://localhost:11434",
            embedding_model="bge-m3",
            corpus_directory=Path("/tmp/corpus"),
            index_directory=Path("/tmp/index"),
            embedding_batch_size=2,
        )

        self.assertEqual(embed_texts(["English", "Français"], settings), [[1.0, 0.0], [0.0, 1.0]])
        request = urlopen.call_args.args[0]
        self.assertEqual(request.full_url, "http://localhost:11434/api/embed")
        payload = json.loads(request.data)
        self.assertEqual(payload["model"], "bge-m3")
        self.assertEqual(payload["input"], ["English", "Français"])
        self.assertFalse(payload["truncate"])

    @patch("harness.semantic_tools.settings.urlopen")
    def test_embedding_token_usage_is_validated(self, urlopen):
        settings = Settings("http://localhost:11434", "model", Path("/tmp/corpus"), Path("/tmp/index"), 1)
        for token_count in (5, 0, None):
            with self.subTest(token_count=token_count):
                body = {"embeddings": [[1.0]], "prompt_eval_count": token_count}
                urlopen.return_value.__enter__.return_value = io.BytesIO(json.dumps(body).encode())
                self.assertEqual(embed_texts_with_usage(["text"], settings).number_tokens_embedded, token_count)
        for token_count in (-1, True, 1.5, "5"):
            with self.subTest(token_count=token_count):
                body = {"embeddings": [[1.0]], "prompt_eval_count": token_count}
                urlopen.return_value.__enter__.return_value = io.BytesIO(json.dumps(body).encode())
                with self.assertRaisesRegex(ValueError, "prompt_eval_count"):
                    embed_texts_with_usage(["text"], settings)

    def test_settings_validate_batch_size(self):
        with patch.dict(os.environ, {"EMBEDDING_BATCH_SIZE": "0"}):
            with self.assertRaisesRegex(ValueError, "positive integer"):
                Settings.from_environment()

    def test_settings_validate_embedding_workers(self):
        for value in ("0", "-1", "invalid"):
            with self.subTest(value=value), patch.dict(os.environ, {"EMBEDDING_WORKERS": value}):
                with self.assertRaisesRegex(ValueError, "EMBEDDING_WORKERS"):
                    Settings.from_environment()
        with patch.dict(os.environ, {}, clear=True), \
                patch("harness.semantic_tools.settings.os.cpu_count", return_value=32):
            self.assertEqual(Settings.from_environment().embedding_workers, 32)
        with patch.dict(os.environ, {"EMBEDDING_WORKERS": "auto"}), \
                patch("harness.semantic_tools.settings.os.cpu_count", return_value=4):
            self.assertEqual(Settings.from_environment().embedding_workers, 4)
        with patch.dict(os.environ, {"EMBEDDING_WORKERS": "17"}), \
                patch("harness.semantic_tools.settings.os.cpu_count", return_value=None):
            self.assertEqual(Settings.from_environment().embedding_workers, 17)
        with patch.dict(os.environ, {"EMBEDDING_WORKERS": "auto"}), \
                patch("harness.semantic_tools.settings.os.cpu_count", return_value=None):
            with self.assertRaisesRegex(ValueError, "Cannot detect CPU count"):
                Settings.from_environment()

    def test_default_index_directory(self):
        with patch.dict(os.environ, {}, clear=True):
            self.assertEqual(Settings.from_environment().index_directory, PROJECT_ROOT / "data/vector_store")


class SemanticIndexTests(unittest.TestCase):
    def setUp(self):
        retrieve_module._INDEX_CACHE.clear()
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.corpus = self.root / "corpus"
        self.corpus.mkdir()
        self.index = self.root / "index"
        (self.corpus / "fruit.md").write_text(
            "# Fruit\n\nAn apple is a red fruit.\n\nApples grow on trees.\n",
            encoding="utf-8",
        )
        (self.corpus / "vehicle.md").write_text(
            "# Vehicle\n\nA train carries passengers by rail.\n",
            encoding="utf-8",
        )
        self.settings = Settings(
            ollama_host="http://localhost:11434",
            embedding_model="bge-m3",
            corpus_directory=self.corpus,
            index_directory=self.index,
            embedding_batch_size=2,
            embedding_workers=1,
        )

    def test_markdown_is_split_into_title_aware_paragraphs(self):
        chunks = chunks_from_markdown(self.corpus / "fruit.md", self.corpus)
        self.assertEqual(len(chunks), 2)
        self.assertEqual(chunks[0].text, "Fruit\n\nAn apple is a red fruit.")
        self.assertEqual(chunks[0].metadata["source"], "fruit.md")
        self.assertEqual(chunks[1].metadata["paragraph"], 2)

    def test_semantic_index_cache_reuses_loaded_vectors(self):
        fake_manifest = {"format_version": 3, "embedding_model": "bge-m3", "embedding_dimensions": 1, "chunk_count": 2}
        fake_cache = retrieve_module._SemanticIndexCache(
            signature=(str(self.index), 3, "bge-m3", 1, 2, None, 1, 1),
            matrix=retrieve_module.np.asarray([[1.0], [0.5]], dtype=retrieve_module.np.float32),
            records=(
                {"chunk_id": "a", "text": "first", "metadata": {"source": "a.md"}},
                {"chunk_id": "b", "text": "second", "metadata": {"source": "b.md"}},
            ),
        )
        with patch("harness.semantic_tools.retrieve._read_manifest", return_value=fake_manifest), \
                patch("harness.semantic_tools.retrieve.embed_texts", return_value=[[1.0]]), \
                patch("harness.semantic_tools.retrieve._manifest_signature", return_value=fake_cache.signature), \
                patch("harness.semantic_tools.retrieve._build_index_cache", return_value=fake_cache) as build_cache, \
                patch.dict(os.environ, {"EMBEDDING_MODEL": "bge-m3", "SEMANTIC_INDEX_DIR": str(self.index)}):
            first = semantic_search("first")
            second = semantic_search("second")
        self.assertEqual(build_cache.call_count, 1)
        self.assertEqual([row["chunk_id"] for row in first], ["a", "b"])
        self.assertEqual([row["chunk_id"] for row in second], ["a", "b"])

    def test_long_paragraph_is_balanced_without_splitting_sentences(self):
        sentences = ["A" * 2999 + ".", "B" * 2999 + "."]
        pieces = index_markdown._split_long_paragraph(" ".join(sentences))

        self.assertEqual(pieces, sentences)
        self.assertLessEqual(max(map(len, pieces)) - min(map(len, pieces)), 1)

    def test_long_markdown_table_is_split_only_between_complete_rows(self):
        rows = [
            "| " + "H" * 1296 + " |",
            "| " + "-" * 1296 + " |",
            "| " + "A" * 1296 + " |",
            "| " + "B" * 1296 + " |",
        ]
        pieces = index_markdown._split_long_paragraph("\n".join(rows))

        self.assertEqual(len(pieces), 2)
        self.assertEqual("\n".join(pieces).splitlines(), rows)
        self.assertLessEqual(max(map(len, pieces)) - min(map(len, pieces)), 20)

    def test_sentence_longer_than_limit_remains_intact(self):
        sentence = "A" * (index_markdown.MAX_CHUNK_CHARACTERS + 1) + "."

        self.assertEqual(index_markdown._split_long_paragraph(sentence), [sentence])

    def test_long_paragraph_is_balanced_in_the_written_index(self):
        sentences = [f"{number}" * 989 + "." for number in range(6)]
        (self.corpus / "long.md").write_text(
            "# Long\n\n" + " ".join(sentences) + "\n", encoding="utf-8"
        )

        def embed(texts, settings):
            return EmbeddingResult([[1.0, 0.0] for _ in texts], len(texts))

        with patch("harness.semantic_tools.index_markdown.embed_texts_with_usage", side_effect=embed):
            self.assertEqual(build_semantic_index(self.corpus, self.index, self.settings), 5)

        records = [
            json.loads(path.read_text(encoding="utf-8"))
            for path in sorted(self.index.glob("vector-*.json"))
        ]
        long_records = [record for record in records if record["metadata"]["source"] == "long.md"]
        self.assertEqual([record["text"] for record in long_records], [
            "Long\n\n" + " ".join(sentences[:3]),
            "Long\n\n" + " ".join(sentences[3:]),
        ])
        self.assertEqual([record["metadata"]["piece"] for record in long_records], [1, 2])
        manifest = json.loads((self.index / "manifest.json").read_text(encoding="utf-8"))
        self.assertEqual((manifest["document_count"], manifest["chunk_count"]), (3, 5))

    def test_selected_folder_indexes_only_its_documents_with_root_relative_sources(self):
        for folder in ("train", "test"):
            directory = self.corpus / folder / "ab"
            directory.mkdir(parents=True)
            (directory / "doc.md").write_text(f"# {folder}\n\n{folder} body.\n", encoding="utf-8")

        def embed(texts, settings):
            return EmbeddingResult([[1.0, 0.0] for _ in texts], len(texts))

        with patch("harness.semantic_tools.index_markdown.embed_texts_with_usage", side_effect=embed):
            self.assertEqual(build_semantic_index(self.corpus, self.index, self.settings, folder="test"), 1)
            manifest = json.loads((self.index / "manifest.json").read_text())
            vector = json.loads((self.index / "vector-00000001.json").read_text())
            self.assertEqual(manifest["document_count"], 1)
            self.assertEqual(vector["metadata"]["source"], "test/ab/doc.md")
            self.assertEqual(vector["chunk_id"], "test/ab/doc.md#p1-c1")
            self.assertEqual(build_semantic_index(self.corpus, self.index, self.settings), 5)
            sources = {
                json.loads(path.read_text())["metadata"]["source"]
                for path in self.index.glob("vector-*.json")
            }
            self.assertEqual(sources, {"fruit.md", "vehicle.md", "test/ab/doc.md", "train/ab/doc.md"})

    def test_folder_errors_do_not_replace_existing_index(self):
        with patch("harness.semantic_tools.index_markdown.embed_texts_with_usage",
                   side_effect=lambda texts, settings: EmbeddingResult([[1.0, 0.0] for _ in texts], 1)):
            build_semantic_index(self.corpus, self.index, self.settings)
        manifest = (self.index / "manifest.json").read_text()
        for folder in ("", ".", "..", "../test", "test/nested", r"test\nested"):
            with self.subTest(folder=folder), self.assertRaisesRegex(ValueError, "single folder"):
                build_semantic_index(self.corpus, self.index, self.settings, folder=folder)
        with self.assertRaises(NotADirectoryError):
            build_semantic_index(self.corpus, self.index, self.settings, folder="missing")
        (self.corpus / "empty").mkdir()
        with self.assertRaises(FileNotFoundError):
            build_semantic_index(self.corpus, self.index, self.settings, folder="empty")
        (self.corpus / "outside").symlink_to(self.root, target_is_directory=True)
        with self.assertRaisesRegex(ValueError, "outside the prepared corpus"):
            build_semantic_index(self.corpus, self.index, self.settings, folder="outside")
        self.assertEqual((self.index / "manifest.json").read_text(), manifest)

    def test_cli_passes_selected_folder_and_configured_paths(self):
        for folder_args, expected in ((["--folder", "test"], "test"), (["test"], "test"), ([], None)):
            with self.subTest(folder_args=folder_args), \
                    patch.object(sys, "argv", ["index_markdown", *folder_args, "--corpus-dir", str(self.corpus),
                                               "--index-dir", str(self.index)]), \
                    patch.object(index_markdown.Settings, "from_environment", return_value=self.settings), \
                    patch.object(index_markdown, "build_semantic_index") as build:
                index_markdown.main()
            build.assert_called_once_with(self.corpus, self.index, self.settings, folder=expected)

    def test_cli_rejects_both_folder_forms(self):
        with patch.object(sys, "argv", ["index_markdown", "train", "--folder", "test"]), \
                patch.object(index_markdown.Settings, "from_environment", return_value=self.settings), \
                patch.object(index_markdown, "build_semantic_index") as build, \
                patch("sys.stderr", new_callable=io.StringIO) as stderr:
            with self.assertRaises(SystemExit) as error:
                index_markdown.main()
        self.assertEqual(error.exception.code, 2)
        self.assertIn("not both", stderr.getvalue())
        build.assert_not_called()

    def test_vectors_are_written_to_target_before_build_finishes(self):
        requests = 0

        def embed(texts, settings):
            nonlocal requests
            requests += 1
            if requests == 2:
                self.assertEqual(
                    {path.name for path in self.index.iterdir()},
                    {"vector-00000001.json", "vector-00000002.json"},
                )
                self.assertEqual({path.name for path in self.root.iterdir()}, {"corpus", "index"})
            return EmbeddingResult([[1.0, 0.0] for _ in texts], 5)

        with patch("harness.semantic_tools.index_markdown.embed_texts_with_usage", side_effect=embed):
            self.assertEqual(build_semantic_index(self.corpus, self.index, self.settings), 3)
        self.assertEqual(requests, 2)
        self.assertTrue((self.index / "manifest.json").is_file())

    def test_failed_first_build_removes_partial_index(self):
        with patch("harness.semantic_tools.index_markdown.embed_texts_with_usage",
                   side_effect=[EmbeddingResult([[1, 0], [1, 0]], 5), RuntimeError("Embedding request failed")]):
            with self.assertRaisesRegex(RuntimeError, "Embedding request failed"):
                build_semantic_index(self.corpus, self.index, self.settings)
        self.assertFalse(self.index.exists())
        self.assertEqual({path.name for path in self.root.iterdir()}, {"corpus"})

    def test_parallel_requests_keep_batch_order_and_retrieval(self):
        barrier = threading.Barrier(2)
        second_started = threading.Event()
        lock = threading.Lock()
        active = 0
        peak = 0

        def embed(texts, settings):
            nonlocal active, peak
            with lock:
                active += 1
                peak = max(peak, active)
            try:
                if "apple is" in texts[0] or "Apples grow" in texts[0]:
                    barrier.wait(timeout=5)
                if "apple is" in texts[0]:
                    if not second_started.wait(timeout=5):
                        raise TimeoutError("Second batch did not start")
                if "Apples grow" in texts[0]:
                    second_started.set()
                return EmbeddingResult([[1.0, 0.0] for _ in texts], 5)
            finally:
                with lock:
                    active -= 1

        settings = replace(self.settings, embedding_batch_size=1, embedding_workers=2)
        with patch("harness.semantic_tools.index_markdown.embed_texts_with_usage", side_effect=embed):
            self.assertEqual(build_semantic_index(self.corpus, self.index, settings), 3)
        self.assertEqual(peak, 2)
        manifest = json.loads((self.index / "manifest.json").read_text(encoding="utf-8"))
        self.assertEqual(manifest["number_tokens_embedded"], 15)
        vectors = sorted(self.index.glob("vector-*.json"))
        records = [json.loads(path.read_text(encoding="utf-8")) for path in vectors]
        self.assertEqual([record["chunk_id"] for record in records], [
            "fruit.md#p1-c1", "fruit.md#p2-c1", "vehicle.md#p1-c1",
        ])
        with patch("harness.semantic_tools.retrieve.embed_texts", return_value=[[1.0, 0.0]]), \
                patch.dict(os.environ, {"SEMANTIC_INDEX_DIR": str(self.index), "EMBEDDING_MODEL": "bge-m3"}):
            results = semantic_search("fruit", top_k=3)
        self.assertEqual([result["chunk_id"] for result in results], [record["chunk_id"] for record in records])

    def test_manifest_latency_and_unknown_token_count(self):
        batches = [EmbeddingResult([[1, 0], [1, 0]], 10), EmbeddingResult([[0, 1]], None)]
        with patch("harness.semantic_tools.index_markdown.embed_texts_with_usage", side_effect=batches), \
                patch("harness.semantic_tools.index_markdown.time.perf_counter", side_effect=[100.0, 102.5]):
            build_semantic_index(self.corpus, self.index, self.settings)
        manifest = json.loads((self.index / "manifest.json").read_text(encoding="utf-8"))
        self.assertIsNone(manifest["number_tokens_embedded"])
        self.assertEqual(manifest["indexing_latency_seconds"], 2.5)

    @patch("harness.semantic_tools.settings.urlopen")
    def test_manifest_sums_ollama_response_tokens(self, urlopen):
        responses = [
            {"embeddings": [[1, 0], [1, 0]], "prompt_eval_count": 24},
            {"embeddings": [[0, 1]], "prompt_eval_count": 9},
        ]
        urlopen.side_effect = [
            unittest.mock.MagicMock(**{"__enter__.return_value": io.BytesIO(json.dumps(body).encode())})
            for body in responses
        ]
        build_semantic_index(self.corpus, self.index, self.settings)
        manifest = json.loads((self.index / "manifest.json").read_text(encoding="utf-8"))
        self.assertEqual(manifest["number_tokens_embedded"], 33)
        self.assertNotIn("input_tokens", manifest)

    def test_parallel_dimension_mismatch_preserves_existing_index(self):
        with patch("harness.semantic_tools.index_markdown.embed_texts_with_usage",
                   side_effect=[EmbeddingResult([[1, 0], [1, 0]], 5), EmbeddingResult([[0, 1]], 3)]):
            build_semantic_index(self.corpus, self.index, self.settings)
        previous = {path.name: path.read_bytes() for path in self.index.iterdir()}

        def different_dimensions(texts, settings):
            return EmbeddingResult([[1.0, 0.0] if "Fruit" in text else [1.0, 0.0, 0.0] for text in texts], 5)

        settings = replace(self.settings, embedding_workers=2)
        with patch("harness.semantic_tools.index_markdown.embed_texts_with_usage", side_effect=different_dimensions):
            with self.assertRaisesRegex(ValueError, "inconsistent dimensions"):
                build_semantic_index(self.corpus, self.index, settings)
        self.assertEqual({path.name: path.read_bytes() for path in self.index.iterdir()}, previous)
        self.assertEqual({path.name for path in self.root.iterdir()}, {"corpus", "index"})

    def test_parallel_request_failure_preserves_existing_index(self):
        with patch("harness.semantic_tools.index_markdown.embed_texts_with_usage",
                   side_effect=[EmbeddingResult([[1, 0], [1, 0]], 5), EmbeddingResult([[0, 1]], 3)]):
            build_semantic_index(self.corpus, self.index, self.settings)
        previous = {path.name: path.read_bytes() for path in self.index.iterdir()}
        barrier = threading.Barrier(2)

        def failing_embed(texts, settings):
            barrier.wait(timeout=5)
            if "Vehicle" in texts[0]:
                raise RuntimeError("Embedding request failed")
            return EmbeddingResult([[1.0, 0.0] for _ in texts], 5)

        with patch("harness.semantic_tools.index_markdown.embed_texts_with_usage", side_effect=failing_embed):
            with self.assertRaisesRegex(RuntimeError, "Embedding request failed"):
                build_semantic_index(self.corpus, self.index, replace(self.settings, embedding_workers=2))
        self.assertEqual({path.name: path.read_bytes() for path in self.index.iterdir()}, previous)
        self.assertEqual({path.name for path in self.root.iterdir()}, {"corpus", "index"})

    @patch("harness.semantic_tools.retrieve.embed_texts", return_value=[[1, 0, 0]])
    @patch("harness.semantic_tools.index_markdown.embed_texts_with_usage")
    def test_build_and_search_local_index(self, index_embeddings, query_embedding):
        index_embeddings.side_effect = [
            EmbeddingResult([[1, 0, 0], [0.8, 0.2, 0]], 12),
            EmbeddingResult([[0, 1, 0]], 7),
        ]
        with patch.dict(os.environ, {
            "OLLAMA_HOST": "http://localhost:11434",
            "EMBEDDING_MODEL": "bge-m3",
            "EMBEDDING_BATCH_SIZE": "2",
            "SEMANTIC_INDEX_DIR": str(self.index),
        }):
            count = build_semantic_index(self.corpus, self.index, self.settings)
            results = semantic_search("Where does the fruit grow?", top_k=2)

        self.assertEqual(count, 3)
        self.assertEqual(index_embeddings.call_count, 2)
        self.assertEqual(query_embedding.call_count, 1)
        self.assertEqual(results[0]["metadata"]["source"], "fruit.md")
        self.assertEqual(results[0]["score"], 1.0)
        self.assertEqual(len(results), 2)
        self.assertEqual(results[1]["metadata"]["paragraph"], 2)
        manifest = json.loads((self.index / "manifest.json").read_text(encoding="utf-8"))
        vectors = sorted(self.index.glob("vector-*.json"))
        self.assertEqual(manifest["format_version"], 3)
        self.assertEqual(manifest["chunk_count"], 3)
        self.assertEqual(manifest["number_tokens_embedded"], 19)
        self.assertGreaterEqual(manifest["indexing_latency_seconds"], 0)
        self.assertEqual(len(vectors), 3)
        records = [json.loads(path.read_text(encoding="utf-8")) for path in vectors]
        self.assertEqual(len(records), 3)
        self.assertEqual(records[0]["embedding"], [1, 0, 0])
        self.assertEqual(records[0]["metadata"]["source"], "fruit.md")
        self.assertEqual({path.suffix for path in self.index.iterdir()}, {".json"})

    def test_invalid_queries_and_missing_index_are_errors(self):
        with self.assertRaisesRegex(ValueError, "non-empty"):
            semantic_search(" ")
        for value in (0, 51, True, 5.5, "5.5", "-1", "", "51"):
            with self.subTest(top_k=value), self.assertRaisesRegex(ValueError, "between 1 and 50"):
                semantic_search("question", top_k=value)
        with patch.dict(os.environ, {"SEMANTIC_INDEX_DIR": str(self.index)}):
            with self.assertRaises(FileNotFoundError):
                semantic_search("question")

    def test_numeric_string_top_k_from_model_is_accepted(self):
        with patch("harness.semantic_tools.retrieve._read_manifest",
                   return_value={"embedding_model": "bge-m3"}), \
                patch("harness.semantic_tools.retrieve.embed_texts", return_value=[[1.0]]), \
                patch("harness.semantic_tools.retrieve._rank_batches", return_value=[]) as rank, \
                patch.dict(os.environ, {"EMBEDDING_MODEL": "bge-m3"}):
            self.assertEqual(semantic_search("question", top_k="5"), [])
        self.assertEqual(rank.call_args.args[-1], 5)

    @patch("harness.semantic_tools.index_markdown.embed_texts_with_usage")
    def test_failed_rebuild_keeps_the_existing_index(self, embed_texts_mock):
        embed_texts_mock.side_effect = [
            EmbeddingResult([[1, 0, 0], [0, 1, 0]], 5),
            EmbeddingResult([[0, 0, 1]], 3),
        ]
        build_semantic_index(self.corpus, self.index, self.settings)
        previous_manifest = (self.index / "manifest.json").read_bytes()

        embed_texts_mock.side_effect = RuntimeError("Ollama is unavailable")
        with self.assertRaisesRegex(RuntimeError, "Ollama is unavailable"):
            build_semantic_index(self.corpus, self.index, self.settings)

        self.assertEqual((self.index / "manifest.json").read_bytes(), previous_manifest)

    @patch("harness.semantic_tools.index_markdown.embed_texts_with_usage")
    def test_existing_unrelated_directory_is_not_replaced(self, embed_texts_mock):
        self.index.mkdir()
        important_file = self.index / "important.txt"
        important_file.write_text("keep", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "Refusing to replace"):
            build_semantic_index(self.corpus, self.index, self.settings)
        embed_texts_mock.assert_not_called()
        self.assertEqual(important_file.read_text(encoding="utf-8"), "keep")

    @patch("harness.semantic_tools.retrieve.embed_texts", return_value=[[1, 0, 0]])
    @patch("harness.semantic_tools.index_markdown.embed_texts_with_usage")
    def test_rebuild_replaces_old_json_vectors(self, index_embeddings, query_embedding):
        index_embeddings.side_effect = [
            EmbeddingResult([[1, 0, 0], [0, 1, 0]], 5), EmbeddingResult([[0, 0, 1]], 3),
            EmbeddingResult([[1, 0, 0]], 2),
        ]
        build_semantic_index(self.corpus, self.index, self.settings)
        self.assertTrue((self.index / "vector-00000003.json").is_file())

        # A smaller corpus must replace the old vectors, not leave stale data.
        (self.corpus / "vehicle.md").unlink()
        (self.corpus / "fruit.md").write_text("# Fruit\n\nNew fruit passage.\n", encoding="utf-8")
        build_semantic_index(self.corpus, self.index, self.settings)
        with patch.dict(os.environ, {"SEMANTIC_INDEX_DIR": str(self.index), "EMBEDDING_MODEL": "bge-m3"}):
            results = semantic_search("fruit", top_k=1)
        self.assertEqual(results[0]["text"], "Fruit\n\nNew fruit passage.")
        self.assertEqual(
            {path.name for path in self.index.iterdir()},
            {"manifest.json", "vector-00000001.json"},
        )
        manifest = json.loads((self.index / "manifest.json").read_text(encoding="utf-8"))
        self.assertEqual((manifest["document_count"], manifest["chunk_count"]), (1, 1))

    @patch("harness.semantic_tools.retrieve.embed_texts", return_value=[[1, 0, 0]])
    @patch("harness.semantic_tools.index_markdown.embed_texts_with_usage")
    def test_invalid_stored_vector_is_reported(self, index_embeddings, query_embedding):
        index_embeddings.side_effect = [EmbeddingResult([[1, 0, 0], [0, 1, 0]], 5), EmbeddingResult([[0, 0, 1]], 3)]
        build_semantic_index(self.corpus, self.index, self.settings)
        vector_path = self.index / "vector-00000001.json"
        record = json.loads(vector_path.read_text(encoding="utf-8"))
        record["embedding"] = [0, 0, 0]
        vector_path.write_text(json.dumps(record), encoding="utf-8")
        with patch.dict(os.environ, {"SEMANTIC_INDEX_DIR": str(self.index), "EMBEDDING_MODEL": "bge-m3"}):
            with self.assertRaisesRegex(ValueError, "zero-length"):
                semantic_search("fruit")

    @patch("harness.semantic_tools.retrieve.embed_texts", return_value=[[1, 0]])
    @patch("harness.semantic_tools.index_markdown.embed_texts_with_usage")
    def test_missing_vector_prevents_search_and_rebuild(self, index_embeddings, query_embedding):
        index_embeddings.side_effect = [EmbeddingResult([[1, 0], [1, 0]], 5), EmbeddingResult([[0, 1]], 3)]
        build_semantic_index(self.corpus, self.index, self.settings)
        (self.index / "vector-00000002.json").unlink()
        with patch.dict(os.environ, {"SEMANTIC_INDEX_DIR": str(self.index), "EMBEDDING_MODEL": "bge-m3"}):
            with self.assertRaises(FileNotFoundError):
                semantic_search("fruit")
        with self.assertRaisesRegex(ValueError, "missing or extra files"):
            build_semantic_index(self.corpus, self.index, self.settings)

    @patch("harness.semantic_tools.retrieve.embed_texts", return_value=[[1, 0]])
    @patch("harness.semantic_tools.index_markdown.embed_texts_with_usage")
    def test_legacy_batch_index_can_be_searched_and_rebuilt(self, index_embeddings, query_embedding):
        self.index.mkdir()
        manifest = {
            "format_version": 2, "embedding_model": "bge-m3", "document_count": 1,
            "chunk_count": 2, "embedding_dimensions": 2, "batch_count": 1,
        }
        records = [
            {"chunk_id": "first", "text": "first", "metadata": {}, "embedding": [1, 0]},
            {"chunk_id": "second", "text": "second", "metadata": {}, "embedding": [0, 1]},
        ]
        (self.index / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
        (self.index / "batch-00000001.json").write_text(json.dumps(records), encoding="utf-8")
        with patch.dict(os.environ, {"SEMANTIC_INDEX_DIR": str(self.index), "EMBEDDING_MODEL": "bge-m3"}):
            self.assertEqual([r["chunk_id"] for r in semantic_search("first", top_k=2)], ["first", "second"])
        index_embeddings.side_effect = [EmbeddingResult([[1, 0], [1, 0]], 5), EmbeddingResult([[0, 1]], 3)]
        build_semantic_index(self.corpus, self.index, self.settings)
        self.assertEqual(
            {path.name for path in self.index.iterdir()},
            {"manifest.json", "vector-00000001.json", "vector-00000002.json", "vector-00000003.json"},
        )


if __name__ == "__main__":
    unittest.main()
