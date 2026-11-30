"""Tests for the cross-encoder reranking tool."""

import unittest
from unittest.mock import patch

from harness.reranker import cross_encoder_rerank


class RerankerTests(unittest.TestCase):
    @patch("harness.reranker.reranker._ollama_json")
    def test_rerank_strings_and_top_k_string(self, model):
        model.return_value = {"scores": [0.2, 0.9, 0.4]}
        result = cross_encoder_rerank(
            "Where is the tower?",
            ["Rome", "Paris", "London"],
            top_k="2",
        )
        self.assertEqual(result["top_k"], 2)
        self.assertEqual(result["total_candidates"], 3)
        self.assertEqual([item["text"] for item in result["result"]], ["Paris", "London"])
        self.assertEqual([item["rerank_score"] for item in result["result"]], [0.9, 0.4])

    @patch("harness.reranker.reranker._ollama_json")
    def test_rerank_candidate_objects(self, model):
        model.return_value = {"scores": [0.8, 0.1]}
        result = cross_encoder_rerank(
            "Where is the tower?",
            [{"text": "The tower is in Paris.", "path": "tower.md"},
             {"text": "The bridge is in London.", "path": "bridge.md"}],
        )
        self.assertEqual(result["result"][0]["path"], "tower.md")
        self.assertGreater(result["result"][0]["rerank_score"], result["result"][1]["rerank_score"])

    @patch("harness.reranker.reranker._ollama_json")
    def test_invalid_scores_are_rejected(self, model):
        model.return_value = {"scores": [0.5]}
        with self.assertRaises(ValueError):
            cross_encoder_rerank("Q", ["a", "b"])

    @patch("harness.reranker.reranker._ollama_json")
    def test_structured_response_error_retries_once(self, model):
        model.side_effect = [
            ValueError("Ollama returned an invalid structured response"),
            {"scores": [0.9, 0.1]},
        ]
        result = cross_encoder_rerank("Q", ["first", "second"])
        self.assertEqual(model.call_count, 2)
        self.assertEqual([item["text"] for item in result["result"]], ["first", "second"])

    @patch("harness.reranker.reranker._ollama_json")
    def test_structured_response_error_fails_after_retry(self, model):
        model.side_effect = ValueError("Ollama returned an invalid structured response")
        with self.assertRaisesRegex(ValueError, "failed to return valid structured scores after retry"):
            cross_encoder_rerank("Q", ["first", "second"])

    def test_invalid_inputs_are_rejected(self):
        with self.assertRaises(ValueError):
            cross_encoder_rerank("", ["a"])
        with self.assertRaises(ValueError):
            cross_encoder_rerank("Q", [])
        with self.assertRaises(ValueError):
            cross_encoder_rerank("Q", ["a"], top_k=0)


if __name__ == "__main__":
    unittest.main()
