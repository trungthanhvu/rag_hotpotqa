"""Exercise hybrid agent tool dispatch with local, mocked evidence."""

import importlib
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from google.adk.runners import InMemoryRunner
from google.genai import types

from harness.config import PROJECT_ROOT
from test_lexical_tools import ScriptedModel, tool_call


class HybridAgentTests(unittest.IsolatedAsyncioTestCase):
    async def test_hybrid_calls_both_searches_and_reads_lexical_passage(self):
        import harness.agent as agent_module

        model = ScriptedModel(model="test", responses=[
            tool_call("semantic_search", {"query": "Where is the tower?", "top_k": "5"}),
            tool_call("key_word", {"prompt": "Where is the tower?"}),
            tool_call("ranked_keyword_search", {"keywords": ["tower"]}),
            tool_call("read_document", {"document": "tower.md", "keyword_lines": {"tower": [3]}}),
            types.Part(text="The tower is in Paris, supported by both passages."),
        ])
        with tempfile.TemporaryDirectory() as directory:
            corpus = Path(directory)
            (corpus / "tower.md").write_text("# Tower\n\nThe tower is in Paris.\n", encoding="utf-8")
            try:
                with patch.dict(os.environ, {
                    "AGENT_CONFIG": str(PROJECT_ROOT / "src/harness/configs/lexical_semantic.yaml"),
                }):
                    agent = importlib.reload(agent_module).root_agent.model_copy(update={"model": model})
                    runner = InMemoryRunner(agent=agent)
                    session = await runner.session_service.create_session(
                        app_name=runner.app_name, user_id="test"
                    )
                    with patch("harness.lexical_tools.lexical_tools.CORPUS_DIR", corpus), \
                            patch("harness.lexical_tools.lexical_tools._ollama_json",
                                  return_value={"keywords": ["tower"]}), \
                            patch("harness.semantic_tools.retrieve._read_manifest",
                                  return_value={"embedding_model": "bge-m3"}), \
                            patch("harness.semantic_tools.retrieve.embed_texts", return_value=[[1.0]]), \
                            patch("harness.semantic_tools.retrieve._rank_batches", return_value=[{
                                "text": "The tower is in Paris.",
                                "metadata": {"source": "tower.md", "title": "Tower"},
                                "score": 1.0, "chunk_id": "tower.md#p1-c1",
                            }]), \
                            patch("harness.citations._ollama_json", return_value={
                                "answer": "The tower is in Paris.",
                                "explanation": "The passage states the tower's location.",
                                "sufficient": True,
                                "sources": [{"id": 1, "quote": "The tower is in Paris."}],
                            }), \
                            patch.dict(os.environ, {"EMBEDDING_MODEL": "bge-m3"}):
                        events = [
                            event async for event in runner.run_async(
                                user_id="test", session_id=session.id,
                                new_message=types.Content(
                                    role="user", parts=[types.Part(text="Where is the tower?")]
                                ),
                            )
                        ]
            finally:
                importlib.reload(agent_module)

        calls = [
            part.function_call.name for event in events if event.content and event.content.parts
            for part in event.content.parts if part.function_call
        ]
        self.assertEqual(calls, ["semantic_search", "key_word", "ranked_keyword_search", "read_document"])
        responses = [
            part.function_response.response for event in events if event.content and event.content.parts
            for part in event.content.parts if part.function_response
        ]
        self.assertTrue(any("tower.md#p1-c1" in str(response) for response in responses))
        self.assertTrue(any("paragraphs" in str(response) for response in responses))
        self.assertIn("Paris", events[-1].content.parts[0].text)
        self.assertIn("Tower — tower.md", events[-1].content.parts[0].text)
        self.assertIn("Paragraph:\n    The tower is in Paris.", events[-1].content.parts[0].text)


if __name__ == "__main__":
    unittest.main()
