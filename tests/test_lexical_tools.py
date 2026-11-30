"""Tests for corpus tools and the ADK agent's tool-calling integration."""

import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from google.adk.agents import Agent
from google.adk.models.base_llm import BaseLlm
from google.adk.models.llm_response import LlmResponse
from google.adk.runners import InMemoryRunner
from google.adk.tools import FunctionTool
from google.genai import types

from harness.agent import SYSTEM_INSTRUCTION, root_agent
from harness.controls import normalize_read_arguments, report_lexical_input_error
from harness.prompt import LEXICAL_SEARCH_ONLY_INSTRUCTIONS
from harness.lexical_tools import (
    key_word, ranked_keyword_search, read_catalog, read_document, rephrase_prompt, search_word_in_document, similar_word,
)


class LexicalSearchTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.corpus = Path(self.temp.name)
        patcher = patch("harness.lexical_tools.lexical_tools.CORPUS_DIR", self.corpus)
        patcher.start()
        self.addCleanup(patcher.stop)

    def write_document(self, path, title, body):
        destination = self.corpus / path
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(f"# {title}\n\n{body}\n", encoding="utf-8")

    def test_agent_registers_real_adk_tools(self):
        self.assertIsInstance(root_agent, Agent)
        self.assertIn(LEXICAL_SEARCH_ONLY_INSTRUCTIONS, root_agent.instruction)
        self.assertEqual([tool.__name__ for tool in root_agent.tools], [
            "key_word", "ranked_keyword_search", "read_catalog", "read_document", "rephrase_prompt", "similar_word",
            "cross_encoder_rerank",
        ])
        required_fields: dict[str, set[str]] = {
            "key_word": {"prompt"},
            "rephrase_prompt": {"prompt"},
            "similar_word": {"word"},
            "cross_encoder_rerank": {"query", "candidates"},
        }
        for tool in root_agent.tools:
            declaration = FunctionTool(tool)._get_declaration()
            self.assertEqual(declaration.name, tool.__name__)
            required = set(declaration.parameters_json_schema.get("required", []))
            expected = required_fields.get(tool.__name__, set())
            self.assertEqual(required, expected)

    @patch("harness.lexical_tools.lexical_tools._ollama_json")
    def test_model_powered_tools(self, model):
        model.side_effect = [
            {"keywords": ["Olympic", "Games", "olympic"]},
            {"prompt": "Where did the Olympic Games begin?"},
            {"words": ["competition", "contest", "competition"]},
        ]
        self.assertEqual(key_word("Where were the Olympic Games?"), ["Olympic", "Games"])
        self.assertEqual(rephrase_prompt("Where were the Games?"), "Where did the Olympic Games begin?")
        self.assertEqual(similar_word("games"), ["competition", "contest"])

    @patch("harness.lexical_tools.lexical_tools._ollama_json")
    def test_keyword_model_must_return_words_in_prompt(self, model):
        model.return_value = {"keywords": ["invented"]}
        with self.assertRaises(ValueError):
            key_word("Where are the games?")

    @patch("harness.lexical_tools.lexical_tools._ollama_json")
    def test_keyword_model_accepts_minor_spelling_normalization(self, model):
        model.return_value = {"keywords": ["United", "States", "Dayton"]}
        self.assertEqual(
            key_word("... neighborhood in Dayton, Ohio, Unoited States?"),
            ["United", "States", "Dayton"],
        )

    def test_search_returns_all_documents_and_reads_all_paragraphs(self):
        self.write_document(
            "ab/one.md", "First",
            "A Cat sleeps.\nAnother cat plays.\n\nA CAT wakes. A dog barks.\n\nDog sleeps.",
        )
        self.write_document("cd/two.md", "cat", "A cat is here.")
        self.write_document("ef/three.md", "Cat", "Only a dog is here.")
        result = search_word_in_document(["cat", "dog"])
        self.assertEqual(result["cat"], [
            {"path": "ab/one.md", "lines": [3, 4, 6]},
            {"path": "cd/two.md", "lines": [3]},
        ])
        self.assertEqual(result["dog"], [
            {"path": "ab/one.md", "lines": [6, 8]},
            {"path": "ef/three.md", "lines": [3]},
        ])
        document = read_document("ab/one.md", {"cat": [3, 4, 6], "dog": [6, 8]})
        self.assertEqual(document["title"], "First")
        self.assertEqual(document["paragraphs"]["cat"], [
            "A Cat sleeps.\nAnother cat plays.", "A CAT wakes. A dog barks.",
        ])
        self.assertEqual(document["paragraphs"]["dog"], [
            "A CAT wakes. A dog barks.", "Dog sleeps.",
        ])

    def test_search_accepts_a_model_serialized_keyword_list(self):
        self.write_document("one.md", "Title", "A cat and a dog.")
        expected = search_word_in_document(["cat", "dog"])
        self.assertEqual(search_word_in_document("['cat', 'dog']"), expected)
        self.assertEqual(search_word_in_document('["cat", "dog"]'), expected)
        for invalid in ("cat, dog", "[]", "['cat', 1]", "{'cat': 3}"):
            with self.subTest(keywords=invalid), self.assertRaises(ValueError):
                search_word_in_document(invalid)

    def test_read_document_validates_line_numbers_and_stale_matches(self):
        self.write_document("one.md", "Title", "A cat.\nAnother line.\n\nA dog.")
        for keyword_lines in (
            {"cat": [1]}, {"cat": [2]}, {"cat": [0]}, {"cat": [4]},
            {"cat": [99]}, {"cat": [True]}, {"cat": []}, {},
        ):
            with self.subTest(keyword_lines=keyword_lines), self.assertRaises(ValueError):
                read_document("one.md", keyword_lines)
        self.assertEqual(
            read_document("one.md", {"cat": [3, 3]})["paragraphs"]["cat"],
            ["A cat.\nAnother line."],
        )
        self.assertEqual(
            read_document("one.md", "{'cat': [3]}")["paragraphs"]["cat"],
            ["A cat.\nAnother line."],
        )
        for invalid in ("not a mapping", "[]", "{'cat': [True]}", "{'cat': [99]}"):
            with self.subTest(keyword_lines=invalid), self.assertRaises(ValueError):
                read_document("one.md", invalid)

    def test_phrase_search_and_serialized_read_arguments(self):
        self.write_document("one.md", "Title", "Vocelli Pizza is based in Kentucky.")
        self.write_document("two.md", "Other", "Vocelli opened a Pizza restaurant.")
        result = ranked_keyword_search("['Kentucky', 'Vocelli Pizza', 'Fazoli']", "0")
        self.assertEqual(result["matches"]["Vocelli Pizza"][0]["path"], "one.md")
        self.assertIn("Vocelli Pizza is based in Kentucky.", result["matches"]["Vocelli Pizza"][0]["snippets"])
        self.assertEqual(len(result["matches"]["Vocelli Pizza"]), 1)
        document = read_document("one.md", "{'Kentucky': [3], 'Vocelli Pizza': [3]}")
        self.assertEqual(document["paragraphs"]["Vocelli Pizza"],
                         ["Vocelli Pizza is based in Kentucky."])
        placeholder = read_document("/path/to/document1", "{'Vocelli Pizza': [3]}")
        self.assertEqual(placeholder["path"], "one.md")
        self.assertEqual(placeholder["paragraphs"]["Vocelli Pizza"],
                         ["Vocelli Pizza is based in Kentucky."])

    def test_read_document_accepts_noisy_model_path_formats(self):
        self.write_document("validation/one.md", "Title", "A cat appears here.")
        expected = ["A cat appears here."]
        for value in (
            "validation/one.md",
            "data/corpus/prepared/validation/one.md",
            "Title — validation/one.md",
            "Use this file: validation/one.md (line 3)",
        ):
            with self.subTest(document=value):
                result = read_document(value, {"cat": [3]})
                self.assertEqual(result["path"], "validation/one.md")
                self.assertEqual(result["paragraphs"]["cat"], expected)

    def test_ranked_search_accepts_query_aliases_and_plain_text(self):
        self.write_document("bird.md", "Bird Team", "Bird-themed team includes Cardinals.")
        query_alias = ranked_keyword_search(q="bird-themed team")
        direct_alias = ranked_keyword_search(query=["bird", "team"])
        self.assertTrue(query_alias["matches"]["bird"])
        self.assertEqual(query_alias["matches"]["bird"][0]["path"], "bird.md")
        self.assertEqual(direct_alias["matches"]["bird"][0]["path"], "bird.md")

    def test_search_errors_and_invalid_paths_are_explicit(self):
        with self.assertRaises(FileNotFoundError):
            search_word_in_document(["word"])
        self.write_document("one.md", "Title", "Words.")
        self.assertEqual(search_word_in_document(["absent"]), {"absent": []})
        for word in ("", "abc.*", " word"):
            with self.subTest(word=word), self.assertRaises(ValueError):
                search_word_in_document([word])
        for path in ("../outside.md", "/tmp/outside.md", "one.txt"):
            with self.subTest(path=path), self.assertRaises(ValueError):
                read_document(path, {"word": [3]})
        with patch("harness.lexical_tools.lexical_tools.CORPUS_DIR", self.corpus / "missing"):
            with self.assertRaises(NotADirectoryError):
                search_word_in_document(["word"])
        (self.corpus / "bad.md").write_text("bad", encoding="utf-8")
        with self.assertRaises(ValueError):
            search_word_in_document(["word"])


class CatalogToolTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.catalog_dir = Path(self.temp.name)
        self.index = self.catalog_dir / "corpus_catalog_index.json"
        self.part_1 = self.catalog_dir / "corpus_catalog_part_1.json"
        self.part_2 = self.catalog_dir / "corpus_catalog_part_2.json"
        self.index.write_text(
            '{"catalog_split_index":{"parts":["corpus_catalog_part_1.json","corpus_catalog_part_2.json"]}}',
            encoding="utf-8",
        )
        self.part_1.write_text(
            (
                '{"documents":[{"file_path":"set/a.md","title":"Alpha","summary":"rome city",'
                '"topics":["history"],"keywords":["rome","city"]}]}'
            ),
            encoding="utf-8",
        )
        self.part_2.write_text(
            (
                '{"documents":[{"file_path":"set/b.md","title":"Beta","summary":"paris city",'
                '"topics":["geography"],"keywords":["paris","capital"]}]}'
            ),
            encoding="utf-8",
        )
        patch_dir = patch("harness.catalog.catalog_tools.CATALOG_DIR", self.catalog_dir)
        patch_index = patch("harness.catalog.catalog_tools.CATALOG_INDEX", self.index)
        patch_dir.start()
        patch_index.start()
        self.addCleanup(patch_dir.stop)
        self.addCleanup(patch_index.stop)

    def test_read_catalog_finds_document_by_exact_path(self):
        result = read_catalog(file_path="data/corpus/prepared/set/a.md")
        self.assertEqual(result["result_count"], 1)
        self.assertEqual(result["results"][0]["title"], "Alpha")

    def test_read_catalog_searches_query_and_respects_part_filter(self):
        result = read_catalog(query="city", top_k=1, part=2)
        self.assertEqual(result["mode"], "query")
        self.assertEqual(result["result_count"], 1)
        self.assertEqual(result["results"][0]["file_path"], "set/b.md")


class ScriptedModel(BaseLlm):
    """Supply model-chosen tool calls to exercise ADK's actual tool dispatch."""

    responses: list[types.Part]
    requests: list = []

    async def generate_content_async(self, llm_request, stream=False):
        self.requests.append(llm_request)
        if not self.responses:
            raise AssertionError("The agent requested more model responses than expected")
        yield LlmResponse(content=types.Content(role="model", parts=[self.responses.pop(0)]))


def tool_call(name, args):
    return types.Part(function_call=types.FunctionCall(name=name, args=args))


class AgentIntegrationTests(unittest.IsolatedAsyncioTestCase):
    async def run_agent(self, responses):
        model = ScriptedModel(model="test", responses=responses)
        agent = Agent(
            name="test_agent", model=model, instruction=SYSTEM_INSTRUCTION,
            tools=list(root_agent.tools),
            before_tool_callback=normalize_read_arguments,
            on_tool_error_callback=report_lexical_input_error,
        )
        runner = InMemoryRunner(agent=agent)
        session = await runner.session_service.create_session(
            app_name=runner.app_name, user_id="test"
        )
        events = [
            event async for event in runner.run_async(
                user_id="test", session_id=session.id,
                new_message=types.Content(role="user", parts=[types.Part(text="Where is the tower?")]),
            )
        ]
        return events, model

    async def test_invalid_keyword_is_reported_to_agent_for_correction(self):
        with tempfile.TemporaryDirectory() as directory:
            corpus = Path(directory)
            (corpus / "tower.md").write_text("# Tower\n\nThe tower is in Paris.\n", encoding="utf-8")
            responses = [
                tool_call("ranked_keyword_search", {"keywords": "['Kentucky', 'Vocelli.*', 'Fazoli']"}),
                tool_call("ranked_keyword_search", {"keywords": ["tower"]}),
                types.Part(text="The search succeeded."),
            ]
            with patch("harness.lexical_tools.lexical_tools.CORPUS_DIR", corpus), \
                 self.assertLogs("harness.controls", level="WARNING"):
                events, model = await self.run_agent(responses)
        tool_responses = [
            part.function_response.response for event in events if event.content and event.content.parts
            for part in event.content.parts if part.function_response
        ]
        self.assertIn("word or space-separated phrase", str(tool_responses[0]))
        self.assertIn("tower.md", str(tool_responses[1]))
        self.assertEqual(model.responses, [])
        self.assertIn("search succeeded", events[-1].content.parts[0].text)

    async def test_phrase_and_serialized_mapping_via_adk_tools(self):
        with tempfile.TemporaryDirectory() as directory:
            corpus = Path(directory)
            (corpus / "pizza.md").write_text(
                "# Pizza\n\nVocelli Pizza is based in Kentucky.\n", encoding="utf-8"
            )
            responses = [
                tool_call("ranked_keyword_search", {
                    "keywords": "['Kentucky', 'Vocelli Pizza', 'Fazoli']", "offset": "0",
                }),
                tool_call("read_document", {
                    "document": "pizza.md", "keyword_lines": "{'Vocelli Pizza': [3]}",
                }),
                types.Part(text="The search succeeded."),
            ]
            with patch("harness.lexical_tools.lexical_tools.CORPUS_DIR", corpus):
                events, model = await self.run_agent(responses)
        tool_responses = [
            part.function_response.response for event in events if event.content and event.content.parts
            for part in event.content.parts if part.function_response
        ]
        self.assertIn("pizza.md", str(tool_responses[0]))
        self.assertIn("Vocelli Pizza is based in Kentucky.", str(tool_responses[1]))
        self.assertEqual(model.responses, [])

    async def test_read_aliases_use_only_previously_returned_matches(self):
        with tempfile.TemporaryDirectory() as directory:
            corpus = Path(directory)
            (corpus / "pizza.md").write_text(
                "# Pizza\n\nVocelli Pizza is based in Kentucky.\n", encoding="utf-8"
            )
            responses = [
                tool_call("ranked_keyword_search", {"keywords": ["Vocelli Pizza"]}),
                tool_call("read_document", {"path": "pizza.md", "lines": "[3]"}),
                types.Part(text="The search succeeded."),
            ]
            with patch("harness.lexical_tools.lexical_tools.CORPUS_DIR", corpus):
                events, model = await self.run_agent(responses)
        results = [
            part.function_response.response for event in events if event.content and event.content.parts
            for part in event.content.parts if part.function_response
        ]
        self.assertIn("Vocelli Pizza is based in Kentucky.", str(results[1]))
        self.assertEqual(model.responses, [])

    async def test_read_paths_alias_is_normalized_from_search_matches(self):
        with tempfile.TemporaryDirectory() as directory:
            corpus = Path(directory)
            (corpus / "pizza.md").write_text(
                "# Pizza\n\nVocelli Pizza is based in Kentucky.\n", encoding="utf-8"
            )
            responses = [
                tool_call("ranked_keyword_search", {"keywords": ["Vocelli Pizza"]}),
                tool_call("read_document", {"paths": "['pizza.md']"}),
                types.Part(text="The search succeeded."),
            ]
            with patch("harness.lexical_tools.lexical_tools.CORPUS_DIR", corpus):
                events, model = await self.run_agent(responses)
        results = [
            part.function_response.response for event in events if event.content and event.content.parts
            for part in event.content.parts if part.function_response
        ]
        self.assertIn("Vocelli Pizza is based in Kentucky.", str(results[1]))
        self.assertEqual(model.responses, [])

    async def test_ranked_search_query_alias_works_with_extra_model_fields(self):
        with tempfile.TemporaryDirectory() as directory:
            corpus = Path(directory)
            (corpus / "bird.md").write_text(
                "# Team\n\nDizzy Dean played for the bird-themed St. Louis Cardinals.\n",
                encoding="utf-8",
            )
            responses = [
                tool_call("ranked_keyword_search", {"q": "bird-themed team", "k": "5", "x": "10"}),
                types.Part(text="The search succeeded."),
            ]
            with patch("harness.lexical_tools.lexical_tools.CORPUS_DIR", corpus):
                events, model = await self.run_agent(responses)
        tool_responses = [
            part.function_response.response for event in events if event.content and event.content.parts
            for part in event.content.parts if part.function_response
        ]
        self.assertIn("bird.md", str(tool_responses[0]))
        self.assertEqual(model.responses, [])

    def test_read_aliases_do_not_accept_unverified_paths_or_lines(self):
        tool = Mock(name="read_document")
        tool.name = "read_document"
        context = Mock()
        context.invocation_id = "invocation"
        context.session.events = []
        args = {"path": "../outside.md", "lines": "[3]"}
        normalize_read_arguments(tool, args, context)
        self.assertEqual(args, {"path": "../outside.md", "lines": "[3]"})
        response = SimpleNamespace(
            name="ranked_keyword_search",
            response={"matches": {"pizza": [{"path": "pizza.md", "lines": [3]}]}},
        )
        context.session.events = [SimpleNamespace(
            invocation_id="other", content=SimpleNamespace(parts=[SimpleNamespace(function_response=response)])
        )]
        for invocation, lines in (("invocation", "[3]"), ("other", "[4]"), ("other", "[3, 4]")):
            with self.subTest(invocation=invocation, lines=lines):
                context.invocation_id = invocation
                args = {"path": "pizza.md", "lines": lines}
                normalize_read_arguments(tool, args, context)
                self.assertEqual(args, {"path": "pizza.md", "lines": lines})

    def test_unrelated_errors_are_not_suppressed(self):
        self.assertIsNone(report_lexical_input_error(
            Mock(), {}, Mock(), ValueError("invalid corpus")
        ))

    async def test_first_search_can_answer_without_expansion(self):
        with tempfile.TemporaryDirectory() as directory:
            corpus = Path(directory)
            (corpus / "tower.md").write_text(
                "# Tower\n\nThe tower is in Paris.\n", encoding="utf-8"
            )
            responses = [
                tool_call("key_word", {"prompt": "Where is the tower?"}),
                tool_call("ranked_keyword_search", {"keywords": ["tower"]}),
                tool_call("read_document", {"document": "tower.md", "keyword_lines": {"tower": [3]}}),
                types.Part(text="The tower is in Paris. The passage states its location. Source: tower.md."),
            ]
            with patch("harness.lexical_tools.lexical_tools.CORPUS_DIR", corpus), patch(
                "harness.lexical_tools.lexical_tools._ollama_json", return_value={"keywords": ["tower"]}
            ):
                events, model = await self.run_agent(responses)
        calls = [
            part.function_call.name for event in events if event.content and event.content.parts
            for part in event.content.parts if part.function_call
        ]
        self.assertEqual(calls, ["key_word", "ranked_keyword_search", "read_document"])
        self.assertIn("Paris", events[-1].content.parts[0].text)
        self.assertEqual(model.responses, [])

    async def test_second_search_can_use_rephrasing_and_synonyms(self):
        with tempfile.TemporaryDirectory() as directory:
            corpus = Path(directory)
            (corpus / "building.md").write_text(
                "# Building\n\nThe building is in Paris.\n", encoding="utf-8"
            )
            responses = [
                tool_call("key_word", {"prompt": "Where is the tower?"}),
                tool_call("ranked_keyword_search", {"keywords": ["tower"]}),
                tool_call("rephrase_prompt", {"prompt": "Where is the tower?"}),
                tool_call("similar_word", {"word": "tower"}),
                tool_call("key_word", {"prompt": "Where is the building?"}),
                tool_call("ranked_keyword_search", {"keywords": ["tower", "building"]}),
                tool_call("read_document", {"document": "building.md", "keyword_lines": {"building": [3]}}),
                types.Part(text="The corpus does not establish that the building is the tower."),
            ]
            with patch("harness.lexical_tools.lexical_tools.CORPUS_DIR", corpus), patch(
                "harness.lexical_tools.lexical_tools._ollama_json",
                side_effect=[
                    {"keywords": ["tower"]}, {"prompt": "Where is the building?"},
                    {"words": ["building"]}, {"keywords": ["building"]},
                ],
            ):
                events, model = await self.run_agent(responses)
        calls = [
            part.function_call.name for event in events if event.content and event.content.parts
            for part in event.content.parts if part.function_call
        ]
        self.assertEqual(calls, [
            "key_word", "ranked_keyword_search", "rephrase_prompt", "similar_word",
            "key_word", "ranked_keyword_search", "read_document",
        ])
        self.assertIn("does not establish", events[-1].content.parts[0].text)
        self.assertEqual(model.responses, [])


@unittest.skipUnless(os.environ.get("RUN_OLLAMA_INTEGRATION") == "1", "requires local Ollama")
class LiveOllamaAgentTests(unittest.IsolatedAsyncioTestCase):
    async def test_model_searches_reads_and_answers_from_local_corpus(self):
        with tempfile.TemporaryDirectory() as directory:
            corpus = Path(directory)
            (corpus / "tower.md").write_text(
                "# Eiffel Tower\n\nThe Eiffel Tower is located in Paris, France.\n",
                encoding="utf-8",
            )
            runner = InMemoryRunner(agent=root_agent)
            session = await runner.session_service.create_session(
                app_name=runner.app_name, user_id="test"
            )
            with patch("harness.lexical_tools.lexical_tools.CORPUS_DIR", corpus):
                events = [
                    event async for event in runner.run_async(
                        user_id="test", session_id=session.id,
                        new_message=types.Content(
                            role="user", parts=[types.Part(text="Where is the Eiffel Tower located?")]
                        ),
                    )
                ]
        calls = [
            part.function_call.name for event in events if event.content and event.content.parts
            for part in event.content.parts if part.function_call
        ]
        self.assertIn("key_word", calls)
        details = [(event.content, event.error_message) for event in events]
        self.assertIn("ranked_keyword_search", calls, details)
        self.assertIn("read_document", calls, details)
        self.assertIn("paris", events[-1].content.parts[0].text.lower())


if __name__ == "__main__":
    unittest.main()
