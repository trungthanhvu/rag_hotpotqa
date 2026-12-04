"""Verify campaign inputs, independent attempts, tracks, and document scores."""

import asyncio
import json
import shutil
import subprocess
import tempfile
import unittest
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, patch

import yaml
from google.adk.agents import Agent
from google.adk.models.base_llm import BaseLlm
from google.adk.models.llm_response import LlmResponse
from google.adk.runners import InMemoryRunner
from google.genai import types

from evaluation.campaign_metrics import document_recall, reranker_calls, usage_and_calls
from evaluation import launch_campaign
from evaluation.launch_campaign import DEFAULT_REFERENCE, load_questions, load_references, run_campaign
from harness.citations import CITATION_WARNINGS_KEY, CitationGuard
from helpers import ScriptedModel, tool_call


class CampaignTests(unittest.TestCase):
    def test_shell_launcher_forwards_arguments_and_loads_environment(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            script = root / "launch_campaign.sh"
            shutil.copyfile(launch_campaign.PROJECT_ROOT / "launch_campaign.sh", script)
            missing = subprocess.run(["sh", str(script)], cwd="/", capture_output=True, text=True)
            self.assertNotEqual(missing.returncode, 0)
            self.assertIn("Missing .env", missing.stderr)
            (root / ".env").write_text("CAMPAIGN_TEST_SETTING=loaded\n")
            python = root / ".venv_rag_hotpotqa/bin/python"
            python.parent.mkdir(parents=True)
            python.write_text('#!/bin/sh\nprintf "%s\\n" "$PWD" "$PYTHONPATH" "$CAMPAIGN_TEST_SETTING" "$@"\n')
            python.chmod(0o755)
            result = subprocess.run(
                ["sh", str(script), "semantic_only", "--questions", "inputs with spaces.yaml",
                 "--concurrency", "2"], cwd="/", capture_output=True, text=True, check=True,
            )
            lines = result.stdout.splitlines()
            self.assertEqual(Path(lines[0]).resolve(), root.resolve())
            self.assertEqual(Path(lines[1]).resolve(), (root / "src").resolve())
            self.assertEqual(lines[2:], [
                "loaded",
                "evaluation/launch_campaign.py", "semantic_only", "--questions",
                "inputs with spaces.yaml", "--concurrency", "2",
            ])

    def test_questions_only_and_invalid_inputs(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "questions.yaml"
            path.write_text("questions:\n- id: 1\n  question: Where?\n  answer: secret\n")
            self.assertEqual(load_questions(path), [{"id": 1, "question": "Where?"}])
            for content in (
                "questions: []", "questions: [bad]", "questions:\n- id: true\n  question: Q",
                "questions:\n- id: 1\n  question: ' '\n",
                "questions:\n- id: 1\n  question: Q\n- id: 1\n  question: R\n",
            ):
                with self.subTest(content=content):
                    path.write_text(content)
                    with self.assertRaises(ValueError):
                        load_questions(path)

    def test_metrics_use_semantic_text_and_exact_citations(self):
        events = [
            {"content": {"parts": [{"function_response": {
                "name": "ranked_keyword_search", "response": {
                    "matches": {"a": [{"path": "validation/a.md"}]}
                }}}]}},
            {"content": {"parts": [{"function_response": {
                "name": "semantic_search", "response": {"result": [
                    {"metadata": {"source": "validation/b.md"}, "text": "passage"}]}
            }}]}},
            {"content": {"parts": [{"function_response": {
                "name": "read_document", "response": {"path": "validation/a.md", "paragraphs": {"a": ["x"]}}
            }}]}},
        ]
        score = document_recall(
            ["data/corpus/prepared/validation/a.md", "data/corpus/prepared/validation/b.md"],
            events, "Answer.\n\nSources:\n- B — validation/b.md\n  \"quote\"\n- C — validation/c.md",
        )
        self.assertEqual(score["retrieved_recall"], 1.0)
        self.assertEqual(score["read_recall"], 1.0)
        self.assertEqual(score["cited_recall"], 0.5)
        self.assertEqual(score["cited_not_read"], ["validation/c.md"])
        self.assertEqual(score["missing_cited"], ["validation/a.md"])
        self.assertIsNone(document_recall([], [], None)["cited_recall"])
        citations = document_recall(
            ["data/corpus/prepared/validation/My document.md"], [],
            'Mention validation/not-a-citation.md.\n\nSources:\n'
            '- Title — validation/My document.md\n  "validation/not-a-citation.md"',
        )
        self.assertEqual(citations["cited"], ["validation/My document.md"])
        self.assertEqual(citations["cited_recall"], 1.0)
        inline = document_recall(["validation/My document.md"], [],
                                 "See (data/corpus/prepared/validation/My document.md, l. 29).")
        self.assertEqual(inline["cited_recall"], 1.0)

    def test_usage_preserves_missing_fields(self):
        events = [
            {"content": {"parts": [{"function_call": {"name": "a"}}]},
             "usage_metadata": {"prompt_token_count": 10, "total_token_count": 12}},
            {"content": {"parts": [{"text": "answer"}]},
             "usage_metadata": {"prompt_token_count": 5, "total_token_count": 7}},
            {"content": {"parts": [{"function_call": {"name": "cross_encoder_rerank"}}]},
             "usage_metadata": {"prompt_token_count": 0, "total_token_count": 0}},
        ]
        counts, calls = usage_and_calls(events)
        self.assertEqual((counts["prompt_token_count"], counts["total_token_count"], calls), (15, 19, 2))
        self.assertEqual(reranker_calls(events), 1)
        self.assertIsNone(counts["thoughts_token_count"])
        del events[1]["usage_metadata"]
        self.assertIsNone(usage_and_calls(events)[0]["total_token_count"])

    def test_reference_mismatch_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            reference = Path(directory) / "gold.yaml"
            reference.write_text("questions: []")
            with self.assertRaisesRegex(ValueError, "Missing references"):
                load_references(reference, [{"id": 1, "question": "Where?"}])
            gold = yaml.safe_load(DEFAULT_REFERENCE.read_text())
            item = gold["questions"][0]
            reference.write_text(yaml.safe_dump({"questions": [item]}))
            question = [{"id": item["id"], "question": item["question"]}]
            self.assertTrue(load_references(reference, question)[item["id"]])
            with self.assertRaisesRegex(ValueError, "does not match"):
                load_references(reference, [{"id": item["id"], "question": "Wrong?"}])
            item["supporting_facts"][0]["file"] = "../missing.md"
            reference.write_text(yaml.safe_dump({"questions": [item]}))
            with self.assertRaisesRegex(ValueError, "outside prepared corpus"):
                load_references(reference, question)

    def test_returned_does_not_imply_read_and_duplicates_are_deduplicated(self):
        events = [{"content": {"parts": [{"function_response": {
            "name": "ranked_keyword_search", "response": {
                "matches": {"a": [{"path": "validation/a.md"}]}
            }}}]}}]
        score = document_recall(["validation/a.md", "validation/a.md"], events, None)
        self.assertEqual(score["retrieved_recall"], 1.0)
        self.assertEqual(score["read_recall"], 0.0)
        self.assertEqual(score["expected"], ["validation/a.md"])

    def test_cli_passes_english_configuration_and_status(self):
        agent_module = SimpleNamespace(
            root_agent=object(),
            config=SimpleNamespace(description="Test", tools=["semantic_search"], max_tool_calls=5),
        )
        execute = AsyncMock(return_value={"status": "completed"})
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "campaign"
            args = ["launch_campaign.py", "semantic_only", "--output", str(output), "--concurrency", "2"]
            with patch.dict("sys.modules", {"harness.agent": agent_module}), \
                 patch.dict("os.environ", {"ADK_MODEL": "ollama_chat/llama3.1:8b"}, clear=False), \
                 patch("sys.argv", args), \
                 patch.object(launch_campaign, "InMemoryRunner"), \
                 patch.object(launch_campaign, "execute_campaign", execute):
                self.assertEqual(launch_campaign.main(), 0)
            self.assertEqual(execute.call_args.args[8], {
                "name": "semantic_only", "description": "Test", "tools": ["semantic_search"],
                "tool_call_budget": 5, "model": "ollama_chat/llama3.1:8b", "temperature": 0.0,
            })
            self.assertEqual(execute.call_args.args[-3], 2)
            self.assertEqual(execute.call_args.args[-2:], ("full", 1))

    def test_cli_rejects_nonpositive_concurrency(self):
        for value in ("0", "-1"):
            with self.subTest(value=value), patch("sys.argv", ["launch_campaign.py", "semantic_only",
                                                               "--concurrency", value]):
                with self.assertRaises(SystemExit) as error:
                    launch_campaign.main()
                self.assertEqual(error.exception.code, 2)

    def test_cli_rejects_nonpositive_sync_every(self):
        for value in ("0", "-1"):
            with self.subTest(value=value), patch("sys.argv", ["launch_campaign.py", "semantic_only",
                                                               "--sync-every", value]):
                with self.assertRaises(SystemExit) as error:
                    launch_campaign.main()
                self.assertEqual(error.exception.code, 2)

    def test_cli_default_folder_and_collision(self):
        agent_module = SimpleNamespace(
            root_agent=object(),
            config=SimpleNamespace(description="Test", tools=[], max_tool_calls=5),
        )
        execute = AsyncMock(return_value={"status": "completed"})
        with tempfile.TemporaryDirectory() as directory:
            campaign_dir = Path(directory) / "campaign"
            expected = campaign_dir / "campaign_20261126_lexical_only"
            with patch.dict("sys.modules", {"harness.agent": agent_module}), \
                 patch.dict("os.environ", {}, clear=False), \
                 patch("sys.argv", ["launch_campaign.py", "lexical_only"]), \
                 patch.object(launch_campaign, "CAMPAIGN_DIR", campaign_dir), \
                 patch.object(launch_campaign, "datetime") as clock, \
                 patch.object(launch_campaign, "InMemoryRunner"), \
                 patch.object(launch_campaign, "execute_campaign", execute):
                clock.now.return_value = datetime(2026, 11, 26, tzinfo=timezone.utc)
                self.assertEqual(launch_campaign.main(), 0)
                self.assertEqual(execute.call_args.args[2], expected.resolve())
                self.assertEqual(
                    execute.call_args.args[-3],
                    launch_campaign.LEXICAL_ONLY_DEFAULT_CONCURRENCY,
                )
                self.assertEqual(execute.call_args.args[-2:], ("full", 1))
                self.assertTrue(expected.is_dir())
                marker = expected / "existing.txt"
                marker.write_text("unchanged")
                with self.assertRaises(FileExistsError):
                    launch_campaign.main()
                self.assertEqual(marker.read_text(), "unchanged")
                self.assertEqual(execute.await_count, 1)


class CampaignIntegrationTests(unittest.IsolatedAsyncioTestCase):
    async def test_citation_warning_is_saved_in_response_and_track(self):
        def semantic_search(query: str) -> list:
            """Find a passage."""
            return [{"text": "The tower is in Paris.",
                     "metadata": {"source": "validation/tower.md", "title": "Tower"}}]

        model = ScriptedModel(model="test", responses=[
            tool_call("semantic_search", {"query": "tower"}), types.Part(text="Paris."),
        ])
        guard = CitationGuard()
        runner = InMemoryRunner(agent=Agent(
            name="test", model=model, tools=[semantic_search],
            after_tool_callback=guard.after_tool, after_model_callback=guard.after_model,
            after_agent_callback=guard.after_agent,
        ))
        generated = {"answer": "Paris", "explanation": "The passage states the tower's location.",
                     "sufficient": True, "sources": [{"id": 1, "quote": "The tower is located in Paris."}]}
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory)
            question_file, reference_file = folder / "q.yaml", folder / "r.yaml"
            question_file.write_text("questions: []")
            reference_file.write_text("questions: []")
            with patch("harness.citations._ollama_json", return_value=generated):
                result = await run_campaign(runner, [{"id": 1, "question": "Where is the tower?"}],
                                            folder, "semantic_only", question_file,
                                            {1: ["validation/tower.md"]}, reference_file, 1, {"model": "test"})
            response = json.loads((folder / "responses.jsonl").read_text())
            score = json.loads((folder / "scores.jsonl").read_text())
            track = json.loads((folder / response["track"]).read_text())
        await runner.close()
        self.assertEqual(result["status"], "completed")
        self.assertEqual(response["status"], "completed")
        self.assertIn('Tower — validation/tower.md\n  "The tower is located in Paris."', response["answer"])
        self.assertIn("Paragraph:\n    The tower is in Paris.", response["answer"])
        self.assertEqual(response["warnings"], [{
            "type": "non_verbatim_quote", "source_id": 1, "path": "validation/tower.md",
            "quote": "The tower is located in Paris.", "message": "Quote is not an exact substring of the cited passage",
        }])
        self.assertEqual(track["warnings"], response["warnings"])
        self.assertTrue(any(event.get("actions", {}).get("state_delta", {}).get(CITATION_WARNINGS_KEY)
                            for event in track["events"]))
        self.assertEqual(score["document_recall"]["cited_recall"], 1.0)

    async def test_campaign_creates_all_outputs_for_every_try(self):
        def find_location(query: str) -> str:
            """Look up a location."""
            return f"{query} is in Paris"

        model = ScriptedModel(model="test", responses=[
            tool_call("find_location", {"query": "tower"}), types.Part(text="Paris."),
            types.Part(text="Paris again."),
        ])
        runner = InMemoryRunner(agent=Agent(name="test", model=model, tools=[find_location]))
        questions = [{"id": 1, "question": "Where is the tower?"}]
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory)
            question_file = folder / "questions.yaml"
            reference_file = folder / "reference.yaml"
            question_file.write_text("questions: []")
            reference_file.write_text("questions: []")
            result = await run_campaign(runner, questions, folder, "lexical_only", question_file,
                                        {1: ["data/corpus/prepared/validation/a.md"]},
                                        reference_file, 2, {"model": "test"}, concurrency=1)
            responses = [json.loads(line) for line in (folder / "responses.jsonl").read_text().splitlines()]
            scores = [json.loads(line) for line in (folder / "scores.jsonl").read_text().splitlines()]
            tracks = [json.loads((folder / r["track"]).read_text()) for r in responses]
            metadata = yaml.safe_load((folder / "campaign.yaml").read_text())
        await runner.close()
        self.assertEqual(result["status"], "completed")
        self.assertEqual(set(metadata), {"status", "started_at", "completed_at", "corpus", "index",
                                         "dataset", "configuration", "number_of_tries", "concurrency",
                                         "track_level", "sync_every", "token_accounting"})
        self.assertEqual(metadata["number_of_tries"], 2)
        self.assertEqual(metadata["concurrency"], 1)
        self.assertEqual(metadata["track_level"], "full")
        self.assertEqual(metadata["sync_every"], 1)
        self.assertEqual(set(metadata["dataset"]), {"file", "sha256", "reference", "reference_sha256", "question_count"})
        self.assertEqual([r["answer"] for r in responses], ["Paris.", "Paris again."])
        self.assertEqual([r["try"] for r in scores], [1, 2])
        self.assertEqual(responses[0]["track"], "tracks/1-try-1.json")
        self.assertEqual(set(responses[0]), {"question_id", "question", "configuration", "model", "try",
                                              "status", "answer", "track", "tool_calls", "reranker_calls",
                                              "reranker_used", "tokens", "latency_s"})
        self.assertEqual(set(tracks[0]), {"question_id", "try", "session_id", "latency_s", "status", "events"})
        self.assertEqual(set(scores[0]), {"question_id", "try", "status", "document_recall", "cost", "effort"})
        self.assertEqual(set(scores[0]["document_recall"]),
                         {"expected", "retrieved", "read", "cited", "cited_not_read", "missing_retrieved",
                          "missing_read", "missing_cited", "retrieved_recall", "read_recall", "cited_recall"})
        self.assertEqual(set(scores[0]["cost"]), {"unit", "input", "output", "reasoning", "total", "scope"})
        self.assertEqual(set(scores[0]["effort"]), {"latency_s", "tool_calls", "reranker_calls",
                                                     "reranker_used", "total_tokens"})
        self.assertNotEqual(tracks[0]["session_id"], tracks[1]["session_id"])
        self.assertEqual(responses[0]["tool_calls"], 1)
        self.assertEqual(responses[0]["reranker_calls"], 0)
        self.assertFalse(responses[0]["reranker_used"])
        self.assertTrue(any("function_response" in str(event) for event in tracks[0]["events"]))
        self.assertNotIn("supporting_facts", json.dumps(tracks))
        self.assertEqual(scores[0]["document_recall"]["retrieved_recall"], 0)
        self.assertIsNone(scores[0]["cost"]["total"])

    async def test_parallel_attempts_are_bounded_and_recorded(self):
        active = 0
        peak = 0
        calls = 0
        overlap = asyncio.Event()

        class ConcurrentModel(BaseLlm):
            async def generate_content_async(self, llm_request, stream=False):
                nonlocal active, peak, calls
                calls += 1
                call_number = calls
                active += 1
                peak = max(peak, active)
                try:
                    if active == 2:
                        overlap.set()
                    await asyncio.wait_for(overlap.wait(), timeout=5)
                    await asyncio.sleep(0)
                    if call_number == 1:
                        raise ValueError("simulated concurrent failure")
                    yield LlmResponse(content=types.Content(role="model", parts=[types.Part(text="Answer")]))
                finally:
                    active -= 1

        runner = InMemoryRunner(agent=Agent(name="test", model=ConcurrentModel(model="test")))
        questions = [{"id": number, "question": f"Question {number}?"} for number in range(1, 4)]
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory)
            question_file, reference_file = folder / "q.yaml", folder / "r.yaml"
            question_file.write_text("questions: []")
            reference_file.write_text("questions: []")
            with self.assertLogs("evaluation.launch_campaign", level="ERROR"):
                result = await run_campaign(runner, questions, folder, "lexical_only", question_file,
                                            {q["id"]: ["a.md"] for q in questions},
                                            reference_file, 2, {"model": "test"}, concurrency=2)
            responses = [json.loads(line) for line in (folder / "responses.jsonl").read_text().splitlines()]
            scores = [json.loads(line) for line in (folder / "scores.jsonl").read_text().splitlines()]
            tracks = [json.loads((folder / response["track"]).read_text()) for response in responses]
        await runner.close()
        self.assertEqual(peak, 2)
        self.assertEqual(calls, 6)
        self.assertEqual(result["status"], "completed_with_errors")
        self.assertEqual(result["concurrency"], 2)
        expected = {(number, attempt) for number in range(1, 4) for attempt in range(1, 3)}
        self.assertEqual({(r["question_id"], r["try"]) for r in responses}, expected)
        self.assertEqual([(r["question_id"], r["try"]) for r in responses],
                         [(s["question_id"], s["try"]) for s in scores])
        self.assertEqual(len({track["session_id"] for track in tracks}), 6)
        self.assertEqual(sum(r["status"] == "error" for r in responses), 1)
        for response, track in zip(responses, tracks, strict=True):
            self.assertEqual((track["question_id"], track["try"], track["status"]),
                             (response["question_id"], response["try"], response["status"]))

    async def test_default_concurrency_runs_eight_attempts(self):
        active = 0
        peak = 0
        overlap = asyncio.Event()

        async def fake_question(runner, question):
            nonlocal active, peak
            active += 1
            peak = max(peak, active)
            if active == 8:
                overlap.set()
            try:
                await asyncio.wait_for(overlap.wait(), timeout=5)
                return {"status": "completed", "answer": "Answer", "track": [],
                        "session_id": str(question["id"]), "duration_seconds": 0}
            finally:
                active -= 1

        questions = [{"id": number, "question": f"Question {number}?"} for number in range(1, 10)]
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory)
            question_file, reference_file = folder / "q.yaml", folder / "r.yaml"
            question_file.write_text("questions: []")
            reference_file.write_text("questions: []")
            with patch.object(launch_campaign, "run_question", side_effect=fake_question):
                result = await run_campaign(Mock(spec=InMemoryRunner), questions, folder, "lexical_only", question_file,
                                            {q["id"]: ["a.md"] for q in questions},
                                            reference_file, 1, {"model": "test"})
            responses = [json.loads(line) for line in (folder / "responses.jsonl").read_text().splitlines()]
        self.assertEqual(peak, 8)
        self.assertEqual(result["concurrency"], 8)
        self.assertEqual(result["status"], "completed")
        self.assertEqual(len(responses), 9)

    async def test_failure_is_recorded_and_next_try_runs(self):
        class FailOnceModel(BaseLlm):
            calls: int = 0

            async def generate_content_async(self, llm_request, stream=False):
                self.calls += 1
                if self.calls == 1:
                    raise ValueError("simulated failure")
                yield LlmResponse(content=types.Content(role="model", parts=[types.Part(text="Answer")]))

        runner = InMemoryRunner(agent=Agent(name="test", model=FailOnceModel(model="test")))
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory)
            question_file, reference_file = folder / "q.yaml", folder / "r.yaml"
            question_file.write_text("questions: []")
            reference_file.write_text("questions: []")
            with self.assertLogs("evaluation.launch_campaign", level="ERROR"):
                result = await run_campaign(runner, [{"id": 1, "question": "Question?"}],
                                            folder, "semantic_only", question_file, {1: ["a.md"]},
                                            reference_file, 2, {"model": "test"}, concurrency=1)
            responses = [json.loads(line) for line in (folder / "responses.jsonl").read_text().splitlines()]
            track = json.loads((folder / responses[0]["track"]).read_text())
        await runner.close()
        self.assertEqual(result["status"], "completed_with_errors")
        self.assertEqual([r["status"] for r in responses], ["error", "completed"])
        self.assertIn("simulated failure", responses[0]["error"]["message"])
        self.assertEqual(track["error"], responses[0]["error"])

    async def test_minimal_track_level_writes_event_counts(self):
        def find_location(query: str) -> str:
            """Look up a location."""
            return f"{query} is in Paris"

        model = ScriptedModel(model="test", responses=[
            tool_call("find_location", {"query": "tower"}), types.Part(text="Paris."),
        ])
        runner = InMemoryRunner(agent=Agent(name="test", model=model, tools=[find_location]))
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory)
            question_file, reference_file = folder / "q.yaml", folder / "r.yaml"
            question_file.write_text("questions: []")
            reference_file.write_text("questions: []")
            result = await run_campaign(
                runner, [{"id": 1, "question": "Where is the tower?"}], folder, "semantic_only",
                question_file, {1: ["a.md"]}, reference_file, 1, {"model": "test"},
                concurrency=1, track_level="minimal", sync_every=2
            )
            response = json.loads((folder / "responses.jsonl").read_text())
            track = json.loads((folder / response["track"]).read_text())
            metadata = yaml.safe_load((folder / "campaign.yaml").read_text())
        await runner.close()
        self.assertEqual(result["status"], "completed")
        self.assertEqual(metadata["track_level"], "minimal")
        self.assertEqual(metadata["sync_every"], 2)
        self.assertIn("event_count", track)
        self.assertNotIn("events", track)


if __name__ == "__main__":
    unittest.main()
