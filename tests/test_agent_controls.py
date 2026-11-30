"""Verify unrestricted lexical results and tool-call budgets."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from google.adk.agents import Agent
from google.adk.runners import InMemoryRunner
from google.genai import types

from harness.agent import root_agent
from harness.lexical_tools.lexical_tools import MAX_DOCUMENTS_PER_KEYWORD_PER_CALL
from harness.controls import ToolBudget
from harness.lexical_tools import read_document, search_word_in_document
from test_lexical_tools import ScriptedModel, tool_call


class RetrievalControlTests(unittest.TestCase):
    def test_agent_search_returns_all_documents_and_full_paragraphs(self):
        with tempfile.TemporaryDirectory() as directory:
            corpus = Path(directory)
            (corpus / "a.md").write_text(
                "# A\n\nCat first line.\nCat second line.\n\nCat another paragraph.\n",
                encoding="utf-8",
            )
            (corpus / "b.md").write_text("# B\n\nCat and dog.\n", encoding="utf-8")
            with patch("harness.lexical_tools.lexical_tools.CORPUS_DIR", corpus):
                for index in range(35):
                    (corpus / f"extra-{index:02}.md").write_text("# Extra\n\nCat.\n", encoding="utf-8")
                result = search_word_in_document(["cat", "dog"])
                self.assertEqual(len(result["cat"]), 37)
                self.assertEqual(result["dog"], [{"path": "b.md", "lines": [3]}])
                document = read_document("a.md", {"cat": [3, 4, 6]})
        self.assertEqual(document["paragraphs"]["cat"], [
            "Cat first line.\nCat second line.", "Cat another paragraph.",
        ])

    def test_agent_search_ranks_batches_and_keeps_all_matches_accessible(self):
        search = next(tool for tool in root_agent.tools if tool.__name__ == "ranked_keyword_search")
        with tempfile.TemporaryDirectory() as directory:
            corpus = Path(directory)
            for name, title, body in (
                ("a.md", "Scott Derrickson", "Scott is mentioned."),
                ("b.md", "Other", "Scott is mentioned."),
                ("c.md", "Other", "Scott is mentioned."),
                ("z.md", "Other", "Scott Derrickson is mentioned."),
            ):
                (corpus / name).write_text(
                    f"# {title}\n\n{body}\n", encoding="utf-8"
                )
            with patch("harness.lexical_tools.lexical_tools.CORPUS_DIR", corpus):
                first = search(["Scott", "Derrickson"])
                self.assertEqual(first["total_matches"], {"Scott": 4, "Derrickson": 1})
                self.assertEqual(first["matches"]["Scott"][0]["path"], "z.md")
                self.assertEqual(first["matches"]["Scott"][0]["title"], "Other")
                self.assertEqual(first["matches"]["Scott"][1]["path"], "a.md")
                self.assertEqual(
                    len(first["matches"]["Scott"]),
                    min(MAX_DOCUMENTS_PER_KEYWORD_PER_CALL, 4),
                )
                all_paths = {m["path"] for m in first["matches"]["Scott"]}
                if first["next_offset"] is not None:
                    second = search(["Scott", "Derrickson"], offset=str(first["next_offset"]))
                    self.assertEqual(second["next_offset"], None)
                    self.assertEqual(
                        len(second["matches"]["Scott"]),
                        max(0, 4 - MAX_DOCUMENTS_PER_KEYWORD_PER_CALL),
                    )
                    all_paths |= {m["path"] for m in second["matches"]["Scott"]}
                self.assertEqual(all_paths, {"a.md", "b.md", "c.md", "z.md"})
                for invalid in (-1, True, "bad"):
                    with self.subTest(offset=invalid), self.assertRaises(ValueError):
                        search(["Scott"], offset=invalid)


class BudgetIntegrationTests(unittest.IsolatedAsyncioTestCase):
    async def test_budget_blocks_extra_calls_and_resets_next_question(self):
        calls = []

        def echo(text: str) -> str:
            """Record a tool call."""
            calls.append(text)
            return text

        model = ScriptedModel(model="test", responses=[
            tool_call("echo", {"text": "first"}),
            tool_call("echo", {"text": "blocked"}),
            types.Part(text="First answer"),
            tool_call("echo", {"text": "next question"}),
            types.Part(text="Second answer"),
        ])
        budget = ToolBudget(1)
        agent = Agent(
            name="budget_test", model=model, tools=[echo],
            before_tool_callback=budget.before_tool, after_agent_callback=budget.after_agent,
        )
        runner = InMemoryRunner(agent=agent)
        session = await runner.session_service.create_session(app_name=runner.app_name, user_id="test")
        for question in ("one", "two"):
            events = [
                event async for event in runner.run_async(
                    user_id="test", session_id=session.id,
                    new_message=types.Content(role="user", parts=[types.Part(text=question)]),
                )
            ]
            if question == "one":
                responses = [
                    part.function_response.response
                    for event in events if event.content and event.content.parts
                    for part in event.content.parts if part.function_response
                ]
                self.assertTrue(any("budget exhausted" in str(response) for response in responses))
        self.assertEqual(calls, ["first", "next question"])
        self.assertEqual(budget._counts, {})


if __name__ == "__main__":
    unittest.main()
