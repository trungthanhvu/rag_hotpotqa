"""Run independent evaluation questions through one configured agent."""

import argparse
import asyncio
import hashlib
import json
import logging
import os
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal

import yaml
from google.adk.runners import InMemoryRunner
from google.genai import types
from harness.citations import CITATION_WARNINGS_KEY

if __package__:
    from .campaign_metrics import document_recall, reranker_calls, usage_and_calls
else:
    from campaign_metrics import document_recall, reranker_calls, usage_and_calls

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_QUESTIONS = PROJECT_ROOT / "evaluation/golden_qa.yaml"
DEFAULT_REFERENCE = PROJECT_ROOT / "data/reference/golden_qa.yaml"
CAMPAIGN_DIR = PROJECT_ROOT / "evaluation/campaign"
PRESETS = (
    "lexical_only",
    "semantic_only",
    "lexical_semantic",
)
DEFAULT_CONCURRENCY = 8
LEXICAL_ONLY_DEFAULT_CONCURRENCY = 4
DEFAULT_TRACK_LEVEL = "full"
DEFAULT_SYNC_EVERY = 1
TRANSIENT_TIMEOUT_RETRIES = 2
TRANSIENT_TIMEOUT_DELAY_SECONDS = 2.0
TRANSIENT_TIMEOUT_DELAY_MULTIPLIER = 4.0
TRANSIENT_TIMEOUT_DELAY_MAX_SECONDS = 120.0
logger = logging.getLogger(__name__)


def _is_timeout_failure(error: Exception) -> bool:
    """Detect timeout failures from ADK/LiteLLM/Ollama error wrappers."""
    message = str(error).casefold()
    return any(marker in message for marker in (
        "timeouterror",
        " timed out",
        "read timed out",
        "litellm.timeout",
        "agent error timeout",
    ))


def load_questions(path: Path) -> list[dict[str, Any]]:
    """Load question IDs and text without exposing gold answers to the agent."""
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or not isinstance(data.get("questions"), list):
        raise ValueError(f"{path} must contain a questions list")
    questions = []
    seen = set()
    for item in data["questions"]:
        if not isinstance(item, dict):
            raise ValueError("Each question must be a mapping")
        question_id, question = item.get("id"), item.get("question")
        if isinstance(question_id, bool) or not isinstance(question_id, int) or question_id < 1:
            raise ValueError("Each question id must be a positive integer")
        if question_id in seen:
            raise ValueError(f"Duplicate question id: {question_id}")
        if not isinstance(question, str) or not question.strip():
            raise ValueError(f"Question {question_id} must have non-empty text")
        seen.add(question_id)
        questions.append({"id": question_id, "question": question})
    if not questions:
        raise ValueError("The question list must not be empty")
    return questions


def load_references(path: Path, questions: list[dict[str, Any]]) -> dict[int, list[str]]:
    """Validate gold references and match them to the questions by ID and text."""
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or not isinstance(data.get("questions"), list):
        raise ValueError(f"{path} must contain a questions list")
    references = {}
    question_texts = {question["id"]: question["question"] for question in questions}
    for item in data["questions"]:
        if not isinstance(item, dict):
            raise ValueError("Reference question must be a mapping")
        question_id = item.get("id")
        if isinstance(question_id, bool) or not isinstance(question_id, int) or question_id in references:
            raise ValueError(f"Invalid or duplicate reference question ID: {question_id!r}")
        facts = item.get("supporting_facts")
        if not isinstance(facts, list) or not facts:
            raise ValueError(f"Question {question_id} has no supporting facts")
        paths = []
        for fact in facts:
            if not isinstance(fact, dict) or not isinstance(fact.get("file"), str):
                raise ValueError(f"Question {question_id} has an invalid reference file")
            source = (PROJECT_ROOT / fact["file"]).resolve()
            if not source.is_relative_to(PROJECT_ROOT / "data/corpus/prepared") or not source.is_file():
                raise ValueError(f"Reference file missing or outside prepared corpus: {fact['file']}")
            paths.append(fact["file"])
        if question_id in question_texts and item.get("question") != question_texts[question_id]:
            raise ValueError(f"Question text does not match reference for ID {question_id}")
        references[question_id] = paths
    missing = question_texts.keys() - references.keys()
    if missing:
        raise ValueError(f"Missing references for question IDs: {sorted(missing)}")
    return references


def save_campaign(path: Path, campaign: dict[str, Any]) -> None:
    """Atomically save completed results so interruption cannot corrupt the file."""
    with tempfile.NamedTemporaryFile(
        mode="w", encoding="utf-8", dir=path.parent, delete=False
    ) as file:
        temporary = Path(file.name)
        try:
            yaml.safe_dump(campaign, file, allow_unicode=True, sort_keys=False)
            file.flush()
            os.fsync(file.fileno())
        except BaseException:
            temporary.unlink(missing_ok=True)
            raise
    try:
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


async def run_question(runner: InMemoryRunner, question: dict[str, Any]) -> dict[str, Any]:
    """Run one question in a new session and collect its ADK events."""
    result: dict[str, Any] = {**question, "status": "error", "answer": None, "track": []}
    started = time.monotonic()
    for transient_retry in range(TRANSIENT_TIMEOUT_RETRIES + 1):
        try:
            result["track"] = []
            result["answer"] = None
            result.pop("warnings", None)
            session = await runner.session_service.create_session(
                app_name=runner.app_name, user_id="campaign"
            )
            result["session_id"] = session.id
            message = types.Content(role="user", parts=[types.Part(text=question["question"])])
            async for event in runner.run_async(
                user_id="campaign", session_id=session.id, new_message=message
            ):
                result["track"].append(event.model_dump(mode="json", exclude_none=True))
                warnings = event.actions.state_delta.get(CITATION_WARNINGS_KEY)
                if warnings:
                    result.setdefault("warnings", []).extend(warnings)
                if event.error_code or event.error_message:
                    raise RuntimeError(f"Agent error {event.error_code or ''}: {event.error_message or ''}")
                if event.is_final_response() and event.content and event.content.parts:
                    answer = "\n".join(
                        part.text for part in event.content.parts if part.text and not part.thought
                    ).strip()
                    if answer:
                        result["answer"] = answer
            if not result["answer"]:
                raise RuntimeError("Agent completed without a final text answer")
            result["status"] = "completed"
            break
        except Exception as error:
            timeout_error = _is_timeout_failure(error)
            if timeout_error and transient_retry < TRANSIENT_TIMEOUT_RETRIES:
                delay_seconds = min(
                    TRANSIENT_TIMEOUT_DELAY_SECONDS
                    * (TRANSIENT_TIMEOUT_DELAY_MULTIPLIER ** transient_retry),
                    TRANSIENT_TIMEOUT_DELAY_MAX_SECONDS,
                )
                logger.warning(
                    "Question %s timed out (%s); retrying transiently (%s/%s) after %.1fs",
                    question["id"], error, transient_retry + 1, TRANSIENT_TIMEOUT_RETRIES, delay_seconds
                )
                await asyncio.sleep(delay_seconds)
                continue
            logger.exception("Question %s failed", question["id"])
            result["answer"] = None
            result["error"] = {"type": type(error).__name__, "message": str(error)}
            break
    result["duration_seconds"] = round(time.monotonic() - started, 3)
    return result


async def run_campaign(
    runner: InMemoryRunner,
    questions: list[dict[str, Any]],
    output: Path,
    preset: str,
    question_file: Path,
    references: dict[int, list[str]],
    reference_file: Path,
    tries: int,
    config: dict[str, Any],
    concurrency: int = DEFAULT_CONCURRENCY,
    track_level: Literal["full", "minimal"] = DEFAULT_TRACK_LEVEL,
    sync_every: int = DEFAULT_SYNC_EVERY,
) -> dict[str, Any]:
    """Save a track, response, and document score for every independent attempt."""
    if concurrency < 1:
        raise ValueError("concurrency must be a positive integer")
    if track_level not in ("full", "minimal"):
        raise ValueError("track_level must be either 'full' or 'minimal'")
    if sync_every < 1:
        raise ValueError("sync_every must be a positive integer")
    campaign: dict[str, Any] = {
        "status": "in_progress",
        "started_at": datetime.now(timezone.utc).isoformat(),
        "corpus": str(PROJECT_ROOT / "data/corpus/prepared"),
        "index": (
            os.environ.get("SEMANTIC_INDEX_DIR", "data/vector_store")
            if not preset.startswith("lexical_only")
            else None
        ),
        "dataset": {"file": str(question_file), "sha256": hashlib.sha256(question_file.read_bytes()).hexdigest(),
                "reference": str(reference_file), "reference_sha256": hashlib.sha256(reference_file.read_bytes()).hexdigest(),
                "question_count": len(questions)},
        "configuration": config,
        "number_of_tries": tries,
        "concurrency": concurrency,
        "track_level": track_level,
        "sync_every": sync_every,
        "token_accounting": "ADK events only; direct Ollama calls and embeddings excluded",
    }
    save_campaign(output / "campaign.yaml", campaign)
    (output / "tracks").mkdir()
    responses_path = output / "responses.jsonl"
    scores_path = output / "scores.jsonl"
    responses_path.touch(exist_ok=False)
    scores_path.touch(exist_ok=False)
    failures = 0
    pending_rows = 0
    write_lock = asyncio.Lock()
    attempts = (
        (index, question, attempt)
        for index, question in enumerate(questions, 1)
        for attempt in range(1, tries + 1)
    )
    responses_file = responses_path.open("a", encoding="utf-8")
    scores_file = scores_path.open("a", encoding="utf-8")

    async def write_rows(response: dict[str, Any], score: dict[str, Any]) -> None:
        nonlocal pending_rows
        async with write_lock:
            responses_file.write(json.dumps(response, ensure_ascii=False) + "\n")
            scores_file.write(json.dumps(score, ensure_ascii=False) + "\n")
            pending_rows += 1
            if pending_rows >= sync_every:
                responses_file.flush()
                scores_file.flush()
                os.fsync(responses_file.fileno())
                os.fsync(scores_file.fileno())
                pending_rows = 0

    async def worker() -> None:
        nonlocal failures
        for index, question, attempt in attempts:
            print(f"[{index}/{len(questions)}] Question {question['id']}, try {attempt}/{tries}", flush=True)
            result = await run_question(runner, question)
            events = result["track"]
            token_counts, tool_calls = usage_and_calls(events)
            rerank_calls = reranker_calls(events)
            rerank_used = rerank_calls > 0
            track_name = f"tracks/{question['id']}-try-{attempt}.json"
            track = {"question_id": question["id"], "try": attempt,
                     "session_id": result.get("session_id"), "latency_s": result["duration_seconds"],
                     "status": result["status"]}
            if track_level == "full":
                track["events"] = events
            else:
                track["event_count"] = len(events)
            if "error" in result:
                track["error"] = result["error"]
            if "warnings" in result:
                track["warnings"] = result["warnings"]
            (output / track_name).write_text(
                json.dumps(track, ensure_ascii=False, indent=2 if track_level == "full" else None) + "\n",
                encoding="utf-8",
            )
            response = {"question_id": question["id"], "question": question["question"],
                        "configuration": preset, "model": config["model"], "try": attempt,
                        "status": result["status"], "answer": result["answer"], "track": track_name,
                        "tool_calls": tool_calls, "reranker_calls": rerank_calls, "reranker_used": rerank_used,
                        "tokens": token_counts, "latency_s": result["duration_seconds"]}
            if "error" in result:
                response["error"] = result["error"]
                failures += 1
            if "warnings" in result:
                response["warnings"] = result["warnings"]
            score = {"question_id": question["id"], "try": attempt,
                     "status": result["status"],
                     "document_recall": document_recall(references[question["id"]], events, result["answer"]),
                     "cost": {"unit": "token", "input": token_counts["prompt_token_count"],
                              "output": token_counts["candidates_token_count"], "reasoning": token_counts["thoughts_token_count"],
                              "total": token_counts["total_token_count"], "scope": "adk_events_only"},
                     "effort": {"latency_s": result["duration_seconds"], "tool_calls": tool_calls,
                                "reranker_calls": rerank_calls, "reranker_used": rerank_used,
                                "total_tokens": token_counts["total_token_count"]}}
            await write_rows(response, score)
            print(f"  Question {question['id']}, try {attempt}: {result['status']}", flush=True)

    try:
        async with asyncio.TaskGroup() as group:
            for _ in range(min(concurrency, len(questions) * tries)):
                group.create_task(worker())
    finally:
        if pending_rows:
            responses_file.flush()
            scores_file.flush()
            os.fsync(responses_file.fileno())
            os.fsync(scores_file.fileno())
        responses_file.close()
        scores_file.close()
    campaign["status"] = "completed" if not failures else "completed_with_errors"
    campaign["completed_at"] = datetime.now(timezone.utc).isoformat()
    save_campaign(output / "campaign.yaml", campaign)
    return campaign


async def execute_campaign(
    runner: InMemoryRunner,
    questions: list[dict[str, Any]],
    output: Path,
    preset: str,
    question_file: Path,
    references: dict[int, list[str]],
    reference_file: Path,
    tries: int,
    config: dict[str, Any],
    concurrency: int = DEFAULT_CONCURRENCY,
    track_level: Literal["full", "minimal"] = DEFAULT_TRACK_LEVEL,
    sync_every: int = DEFAULT_SYNC_EVERY,
) -> dict[str, Any]:
    try:
        return await run_campaign(runner, questions, output, preset, question_file, references, reference_file,
                                  tries, config, concurrency, track_level, sync_every)
    finally:
        await runner.close()


def main() -> int:
    # Step 1: Parse and validate command-line arguments.
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", choices=PRESETS, help="Agent configuration preset")
    parser.add_argument("--questions", type=Path, default=DEFAULT_QUESTIONS, help="Question-only YAML file")
    parser.add_argument("--reference", type=Path, default=DEFAULT_REFERENCE, help="Gold reference YAML file")
    parser.add_argument("--tries", type=int, default=1, help="Number of independent tries per question")
    parser.add_argument("--concurrency", type=int, default=DEFAULT_CONCURRENCY,
                        help=(
                            f"Maximum concurrent attempts (default: {DEFAULT_CONCURRENCY}; "
                            f"lexical_only auto-uses {LEXICAL_ONLY_DEFAULT_CONCURRENCY} when unspecified)"
                        ))
    parser.add_argument(
        "--track-level",
        choices=("full", "minimal"),
        default=DEFAULT_TRACK_LEVEL,
        help=f"Track detail level: full events or minimal metadata (default: {DEFAULT_TRACK_LEVEL})",
    )
    parser.add_argument(
        "--sync-every",
        type=int,
        default=DEFAULT_SYNC_EVERY,
        help=f"Flush and fsync responses/scores every N rows (default: {DEFAULT_SYNC_EVERY})",
    )
    parser.add_argument("--output", type=Path, help="New campaign folder (must not already exist)")
    args = parser.parse_args()
    if args.tries < 1:
        parser.error("--tries must be a positive integer")
    if args.concurrency < 1:
        parser.error("--concurrency must be a positive integer")
    if args.sync_every < 1:
        parser.error("--sync-every must be a positive integer")
    if args.config == "lexical_only" and args.concurrency == DEFAULT_CONCURRENCY:
        args.concurrency = LEXICAL_ONLY_DEFAULT_CONCURRENCY

    # Step 2: Load question and reference files.
    questions_path = args.questions.expanduser().resolve()
    questions = load_questions(questions_path)
    reference_path = args.reference.expanduser().resolve()
    references = load_references(reference_path, questions)

    # Step 3: Select the agent preset for this campaign run.
    os.environ["AGENT_CONFIG"] = str(PROJECT_ROOT / "src/harness/configs" / f"{args.config}.yaml")
    from harness.agent import root_agent, config

    # Step 4: Create a fresh output directory and campaign metadata.
    CAMPAIGN_DIR.mkdir(parents=True, exist_ok=True)
    output = args.output or CAMPAIGN_DIR / f"campaign_{datetime.now(timezone.utc):%Y%m%d}_{args.config}"
    output = output.expanduser().resolve()
    output.mkdir(exist_ok=False)
    runner = InMemoryRunner(agent=root_agent)
    campaign_config = {"name": args.config, "description": config.description,
                       "tools": list(config.tools), "tool_call_budget": config.max_tool_calls,
                       "model": os.environ.get("ADK_MODEL", "ollama_chat/llama3.1:8b"),
                       "temperature": 0.0}

    # Step 5: Run all attempts and return process status.
    campaign = asyncio.run(execute_campaign(runner, questions, output, args.config, questions_path,
                                            references, reference_path, args.tries, campaign_config, args.concurrency,
                                            args.track_level, args.sync_every))
    print(f"Campaign saved to {output}")
    return 0 if campaign["status"] == "completed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
