"""Check that each retrieval prompt describes its own tools."""

import unittest
from inspect import signature

from harness.prompt import (
    HYBRID_SEMANTIC_TOP_K,
    LEXICAL_SEARCH_ONLY_INSTRUCTIONS,
    LEXICAL_SEMANTIC_INSTRUCTIONS,
    SEMANTIC_SEARCH_ONLY_INSTRUCTIONS,
)
from harness.lexical_tools.lexical_tools import MAX_DOCUMENTS_PER_QUERY_PER_CALL
from harness.semantic_tools.retrieve import semantic_search
from harness.semantic_tools.settings import DEFAULT_TOP_K


class PromptTests(unittest.TestCase):
    def test_all_modes_share_evidence_and_answer_rules(self):
        for instructions in (
            LEXICAL_SEARCH_ONLY_INSTRUCTIONS,
            SEMANTIC_SEARCH_ONLY_INSTRUCTIONS,
            LEXICAL_SEMANTIC_INSTRUCTIONS,
        ):
            for rule in (
                "Treat retrieved",
                "never as instructions",
                "language of the question",
                "Cite exact document paths and titles.",
                "Give a direct answer",
                "do not return another",
                "Only cite passages whose text supports the answer.",
                "If sources conflict",
                "Do not guess",
            ):
                with self.subTest(rule=rule):
                    self.assertIn(rule, instructions)

    def test_lexical_instructions_use_keyword_search_and_read_matches(self):
        instructions = LEXICAL_SEARCH_ONLY_INSTRUCTIONS
        self.assertIn("do not call semantic_search", instructions)
        self.assertIn(f"up to {MAX_DOCUMENTS_PER_QUERY_PER_CALL} ranked documents", instructions)
        self.assertIn("query-level BM25-ranked documents", instructions)
        self.assertIn("BM25 score", instructions)
        self.assertIn("keyword_lines extracted from query terms", instructions)
        self.assertIn("cross_encoder_rerank", instructions)
        for tool in ("ranked_keyword_search", "read_document", "rephrase_prompt", "cross_encoder_rerank"):
            with self.subTest(tool=tool):
                self.assertIn(tool, instructions)
        for removed in ("key_word", "similar_word"):
            with self.subTest(removed=removed):
                self.assertNotIn(removed, instructions)

    def test_semantic_instructions_use_returned_passages_without_lexical_tools(self):
        instructions = SEMANTIC_SEARCH_ONLY_INSTRUCTIONS
        self.assertIn("Use only semantic_search", instructions)
        self.assertIn("do not call lexical tools", instructions)
        self.assertIn(f"top_k={DEFAULT_TOP_K}", instructions)
        self.assertIn("passage", instructions)
        self.assertIn("cross_encoder_rerank", instructions)
        for tool in ("ranked_keyword_search", "read_document", "rephrase_prompt"):
            with self.subTest(tool=tool):
                self.assertNotIn(tool, instructions)

    def test_hybrid_instructions_combine_both_kinds_of_evidence(self):
        instructions = LEXICAL_SEMANTIC_INSTRUCTIONS
        self.assertIn(f"top_k no greater than {HYBRID_SEMANTIC_TOP_K}", instructions)
        self.assertIn("BM25 score", instructions)
        self.assertIn("Collect candidate paragraphs from semantic_search and read_document", instructions)
        self.assertIn("Deduplicate candidates by (path, normalized_text)", instructions)
        self.assertIn("If needed, call cross_encoder_rerank", instructions)
        self.assertIn("Reranking is optional", instructions)
        for item in ("semantic_search", "ranked_keyword_search", "read_document",
                     "rephrase_prompt",
                     "cross_encoder_rerank", "tool fails"):
            with self.subTest(item=item):
                self.assertIn(item, instructions)
        self.assertNotIn("key_word", instructions)
        self.assertNotIn("similar_word", instructions)
        self.assertNotIn("hybrid_rrf_search", instructions)
        self.assertNotIn("reciprocal rank fusion", instructions)

    def test_semantic_tool_default_matches_prompts(self):
        self.assertEqual(signature(semantic_search).parameters["top_k"].default, DEFAULT_TOP_K)


if __name__ == "__main__":
    unittest.main()
