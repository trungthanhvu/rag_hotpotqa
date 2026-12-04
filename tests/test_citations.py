"""Verify citation provenance, retries, and per-invocation evidence isolation."""

import asyncio
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from google.adk.models.llm_response import LlmResponse
from google.genai import types

from harness.citations import CITATION_WARNINGS_KEY, CitationGuard


class CitationTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.guard = CitationGuard()
        self.context = SimpleNamespace(
            invocation_id="first",
            user_content=types.Content(parts=[types.Part(text="Where is the tower?")]),
            state={},
        )
        self.response = LlmResponse(content=types.Content(parts=[types.Part(text="Paris")]))
        self.semantic = SimpleNamespace(name="semantic_search")
        self.reader = SimpleNamespace(name="read_document")
        self.ranked = SimpleNamespace(name="ranked_keyword_search")

    def add_semantic(self):
        self.guard.after_tool(self.semantic, {}, self.context, [{
            "text": "The tower is in Paris.",
            "metadata": {"source": "tower.md", "title": "Tower"},
        }])

    async def test_cited_answer_uses_retrieved_path_title_and_quote(self):
        self.add_semantic()
        self.guard.after_tool(self.reader, {}, self.context, {
            "path": "other.md", "title": "Other", "paragraphs": {"tower": ["Unrelated."]},
        })
        with patch("harness.citations._ollama_json", return_value={
            "answer": "Paris, because the passage says so.", "sufficient": True,
            "explanation": "The passage states the tower's location.",
            "sources": [{"id": 1, "quote": "The tower is in Paris."}],
        }) as model:
            response = await self.guard.after_model(self.context, self.response)
        self.assertIsNotNone(response)
        text = response.content.parts[0].text
        self.assertIn("Tower — tower.md", text)
        self.assertIn('"The tower is in Paris."', text)
        self.assertIn("Paragraph:\n    The tower is in Paris.", text)
        self.assertNotIn("other.md", text)
        self.assertEqual(len(model.call_args.args[1]["passages"]), 2)
        self.assertNotIn(CITATION_WARNINGS_KEY, self.context.state)

    async def test_ranked_search_snippets_can_be_cited_without_read_document(self):
        self.guard.after_tool(self.ranked, {}, self.context, {
            "matches": {
                "tower": [{
                    "path": "tower.md",
                    "title": "Tower",
                    "lines": [3],
                    "snippets": ["The tower is in Paris."],
                }]
            }
        })
        with patch("harness.citations._ollama_json", return_value={
            "answer": "Paris.", "sufficient": True,
            "explanation": "The snippet gives the location directly.",
            "sources": [{"id": 1, "quote": "The tower is in Paris."}],
        }) as model:
            response = await self.guard.after_model(self.context, self.response)
        self.assertIn("Tower — tower.md", response.content.parts[0].text)
        self.assertIn('"The tower is in Paris."', response.content.parts[0].text)
        self.assertIn("Paragraph:\n    The tower is in Paris.", response.content.parts[0].text)
        self.assertEqual(len(model.call_args.args[1]["passages"]), 1)

    async def test_evidence_payload_is_capped_before_generation(self):
        for index in range(40):
            self.guard.after_tool(self.ranked, {}, self.context, {
                "matches": {
                    f"k{index}": [{
                        "path": f"doc-{index}.md",
                        "title": f"Doc {index}",
                        "lines": [3],
                        "snippets": [f"Paragraph {index}. " + ("x" * 1200)],
                    }]
                }
            })
        with patch("harness.citations._ollama_json", return_value={
            "answer": "Paris.", "sufficient": True,
            "explanation": "The retained passage gives the location directly.",
            "sources": [{"id": 1, "quote": "Paragraph 0."}],
        }) as model:
            response = await self.guard.after_model(self.context, self.response)
        payload = model.call_args.args[1]
        self.assertLessEqual(len(payload["passages"]), 18)
        self.assertLessEqual(sum(len(item["text"]) for item in payload["passages"]), 12000)
        self.assertIn("Doc 0 — doc-0.md", response.content.parts[0].text)

    async def test_non_verbatim_quote_is_kept_with_warning(self):
        self.add_semantic()
        non_verbatim = {"answer": "Paris", "sufficient": True,
                   "explanation": "The passage states the tower's location.",
                   "sources": [{"id": 1, "quote": "invented"}]}
        with patch("harness.citations._ollama_json", return_value=non_verbatim) as model:
            response = await self.guard.after_model(self.context, self.response)
        self.assertIn('Tower — tower.md\n  "invented"', response.content.parts[0].text)
        self.assertEqual(model.call_count, 1)
        self.assertEqual(self.context.state[CITATION_WARNINGS_KEY], [{
            "type": "non_verbatim_quote", "source_id": 1, "path": "tower.md",
            "quote": "invented", "message": "Quote is not an exact substring of the cited passage",
        }])

    async def test_invalid_source_is_retried_and_never_accepted(self):
        self.add_semantic()
        invalid = {"answer": "Paris", "sufficient": True,
                   "explanation": "The passage states the tower's location.",
                   "sources": [{"id": 2, "quote": "invented"}]}
        valid = {"answer": "Paris", "sufficient": True,
                 "explanation": "The passage states the tower's location.",
                 "sources": [{"id": 1, "quote": "The tower is in Paris."}]}
        with patch("harness.citations._ollama_json", side_effect=[invalid, valid]) as model:
            response = await self.guard.after_model(self.context, self.response)
        self.assertIn("tower.md", response.content.parts[0].text)
        self.assertEqual(model.call_count, 2)
        with patch("harness.citations._ollama_json", return_value=invalid):
            with self.assertRaisesRegex(ValueError, "Unable to produce a valid cited answer"):
                await self.guard.after_model(self.context, self.response)

    async def test_invalid_structured_citation_output_falls_back_to_original_answer(self):
        self.add_semantic()
        with patch("harness.citations._ollama_json", side_effect=ValueError(
            "Ollama returned an invalid structured response"
        )) as model:
            response = await self.guard.after_model(self.context, self.response)
        self.assertIsNone(response)
        self.assertEqual(model.call_count, 4)
        self.assertEqual(self.context.state[CITATION_WARNINGS_KEY], [{
            "type": "citation_generation_error",
            "message": "Unable to generate structured cited answer; using model answer without citation rewrite.",
        }])

    async def test_citation_timeout_falls_back_to_original_answer(self):
        self.add_semantic()
        with patch("harness.citations._ollama_json", side_effect=TimeoutError("timed out")) as model:
            response = await self.guard.after_model(self.context, self.response)
        self.assertIsNone(response)
        self.assertEqual(model.call_count, 4)
        self.assertEqual(self.context.state[CITATION_WARNINGS_KEY], [{
            "type": "citation_generation_error",
            "message": "Citation generation timed out; using model answer without citation rewrite.",
        }])

    async def test_context_overflow_retries_with_smaller_passages(self):
        self.guard.after_tool(self.ranked, {}, self.context, {
            "matches": {
                "tower": [{
                    "path": "tower.md",
                    "title": "Tower",
                    "lines": [3],
                    "snippets": ["x" * 3000],
                }],
            }
        })
        valid = {
            "answer": "Paris.",
            "sufficient": True,
            "explanation": "The passage gives the location.",
            "sources": [{"id": 1, "quote": "x" * 40}],
        }
        observed_lengths: list[int] = []

        def model_response(*args, **kwargs):
            payload = args[1]
            observed_lengths.append(len(payload["passages"][0]["text"]))
            if len(observed_lengths) == 1:
                raise RuntimeError("Ollama request failed (400): exceed_context_size_error")
            return valid

        with patch("harness.citations._ollama_json", side_effect=model_response):
            response = await self.guard.after_model(self.context, self.response)
        self.assertIsNotNone(response)
        self.assertEqual(len(observed_lengths), 2)
        self.assertGreater(observed_lengths[0], observed_lengths[1])

    async def test_parallel_warnings_are_isolated_by_invocation(self):
        self.add_semantic()
        other = SimpleNamespace(
            invocation_id="second",
            user_content=types.Content(parts=[types.Part(text="Where is the bridge?")]),
            state={},
        )
        self.guard.after_tool(self.semantic, {}, other, [{
            "text": "The bridge is in London.",
            "metadata": {"source": "bridge.md", "title": "Bridge"},
        }])

        def generate(instruction, payload, schema):
            quote = "The tower is in Paris." if "tower" in payload["question"] else "London bridge"
            return {"answer": "A city", "explanation": "The passage states the location.",
                    "sufficient": True, "sources": [{"id": 1, "quote": quote}]}

        with patch("harness.citations._ollama_json", side_effect=generate):
            first, second = await asyncio.gather(
                self.guard.after_model(self.context, self.response),
                self.guard.after_model(other, self.response),
            )
        self.assertIn("tower.md", first.content.parts[0].text)
        self.assertIn("bridge.md", second.content.parts[0].text)
        self.assertNotIn(CITATION_WARNINGS_KEY, self.context.state)
        self.assertEqual(other.state[CITATION_WARNINGS_KEY][0]["path"], "bridge.md")

    async def test_insufficient_evidence_and_invocation_isolation(self):
        self.add_semantic()
        other = SimpleNamespace(invocation_id="second", user_content=self.context.user_content, state={})
        with patch("harness.citations._ollama_json", return_value={
            "answer": "The evidence is insufficient.", "sufficient": False, "sources": [],
            "explanation": "No passage was retrieved for this question.",
        }) as model:
            response = await self.guard.after_model(other, self.response)
        self.assertEqual(response.content.parts[0].text,
                         "The evidence is insufficient.\n\nNo passage was retrieved for this question.")
        self.assertEqual(model.call_args.args[1]["passages"], [])
        self.guard.after_agent(self.context)
        self.assertEqual(self.guard._evidence, {})

    async def test_calls_and_partial_responses_are_not_replaced(self):
        call = LlmResponse(content=types.Content(parts=[
            types.Part(function_call=types.FunctionCall(name="read_document", args={}))
        ]))
        with patch("harness.citations._ollama_json") as model:
            self.assertIsNone(await self.guard.after_model(self.context, call))
            self.assertIsNone(await self.guard.after_model(
                self.context, self.response.model_copy(update={"partial": True})
            ))
        model.assert_not_called()

    def test_bad_citation_shapes_and_missing_citations_are_rejected(self):
        self.add_semantic()
        evidence = self.guard._evidence["first"]
        for sources in ([], [{"id": 2, "quote": "Paris"}], [{"id": True, "quote": "Paris"}],
                        [{"id": 1, "quote": ""}]):
            with self.subTest(sources=sources), self.assertRaises(ValueError):
                self.guard._format_answer({
                    "answer": "Paris", "explanation": "The passage states the tower's location.",
                    "sufficient": True, "sources": sources,
                }, evidence)

    async def test_unexplained_insufficient_answer_is_retried(self):
        invalid = {"answer": "false", "explanation": "No sources found.",
                   "sufficient": False, "sources": []}
        valid = {"answer": "I cannot answer from the evidence.",
                 "explanation": "No relevant passages were retrieved.",
                 "sufficient": False, "sources": []}
        with patch("harness.citations._ollama_json", side_effect=[invalid, valid]) as model:
            response = await self.guard.after_model(self.context, self.response)
        self.assertIn("cannot answer", response.content.parts[0].text)
        self.assertEqual(model.call_count, 2)

    async def test_implicit_insufficient_answer_is_normalized(self):
        with patch("harness.citations._ollama_json", return_value={
            "answer": "I don't know.",
            "explanation": "No relevant passages were retrieved for this question.",
            "sufficient": False,
            "sources": [],
        }):
            response = await self.guard.after_model(self.context, self.response)
        self.assertIn("cannot be answered from the retrieved evidence", response.content.parts[0].text)

    async def test_single_token_insufficient_answer_is_replaced(self):
        with patch("harness.citations._ollama_json", return_value={
            "answer": "Fazoli's",
            "explanation": "No relevant passages were retrieved for this question.",
            "sufficient": False,
            "sources": [],
        }):
            response = await self.guard.after_model(self.context, self.response)
        self.assertTrue(
            response.content.parts[0].text.startswith(
                "The question cannot be answered from the retrieved evidence."
            )
        )


if __name__ == "__main__":
    unittest.main()
