"""Compute document recall and reported ADK usage from campaign tracks."""

import re
from pathlib import PurePosixPath
from typing import Any

CORPUS_PREFIX = "data/corpus/prepared/"
_INLINE_CITATION = re.compile(r"\(([^()\n,]+\.md)(?:,\s*[^()\n]*)?\)")
TOKEN_FIELDS = ("prompt_token_count", "candidates_token_count", "thoughts_token_count", "total_token_count")


def canonical_path(path: str) -> str:
    """Make corpus-relative paths comparable with gold paths, preserving case."""
    path = path.replace("\\", "/").removeprefix("./")
    if path.startswith(CORPUS_PREFIX):
        path = path[len(CORPUS_PREFIX):]
    return str(PurePosixPath(path))


def _parts(event: dict[str, Any]) -> list[dict[str, Any]]:
    content = event.get("content") or {}
    return content.get("parts") or []


def _cited_paths(answer: str) -> set[str]:
    """Recognize source-list entries and parenthesized document citations."""
    paths = {match.strip() for match in _INLINE_CITATION.findall(answer)}
    in_sources = False
    for line in answer.splitlines():
        if line.strip() == "Sources:":
            in_sources = True
        elif in_sources and line.startswith("- ") and " — " in line:
            path = line.rsplit(" — ", 1)[1].strip()
            if path.endswith(".md"):
                paths.add(path)
    return {canonical_path(path) for path in paths}


def document_recall(expected: list[str], events: list[dict[str, Any]], answer: str | None) -> dict[str, Any]:
    """Compare gold paths with returned matches, passages read, and cited paths."""
    expected_set = {canonical_path(path) for path in expected}
    returned: set[str] = set()
    read: set[str] = set()
    for event in events:
        for part in _parts(event):
            tool = part.get("function_response")
            if not isinstance(tool, dict):
                continue
            name, response = tool.get("name"), tool.get("response") or {}
            if name == "ranked_keyword_search":
                matches = response.get("matches", [])
                if isinstance(matches, list):
                    for match in matches:
                        if isinstance(match, dict) and isinstance(match.get("path"), str):
                            returned.add(canonical_path(match["path"]))
            elif name == "semantic_search":
                for result in response.get("result", []):
                    metadata = result.get("metadata") or {}
                    if isinstance(metadata.get("source"), str) and result.get("text"):
                        path = canonical_path(metadata["source"])
                        returned.add(path)
                        read.add(path)
            elif name == "read_document":
                if isinstance(response.get("path"), str) and response.get("paragraphs"):
                    read.add(canonical_path(response["path"]))
    cited = _cited_paths(answer or "")
    def rate(found: set[str]) -> float | None:
        return len(expected_set & found) / len(expected_set) if expected_set else None
    return {
        "expected": sorted(expected_set), "retrieved": sorted(returned), "read": sorted(read),
        "cited": sorted(cited), "cited_not_read": sorted(cited - read),
        "missing_retrieved": sorted(expected_set - returned),
        "missing_read": sorted(expected_set - read),
        "missing_cited": sorted(expected_set - cited),
        "retrieved_recall": rate(returned), "read_recall": rate(read), "cited_recall": rate(cited),
    }


def usage_and_calls(events: list[dict[str, Any]]) -> tuple[dict[str, int | None], int]:
    """Sum reported counts per field; missing counts remain unknown, not zero."""
    counts: dict[str, int | None] = {field: None for field in TOKEN_FIELDS}
    calls = 0
    model_events = [event for event in events if not event.get("partial") and any(
        "function_call" in part or "text" in part for part in _parts(event)
    )]
    for field in TOKEN_FIELDS:
        values = [(event.get("usage_metadata") or {}).get(field) for event in model_events]
        if values and all(isinstance(value, int) and not isinstance(value, bool) and value >= 0 for value in values):
            counts[field] = sum(value for value in values if isinstance(value, int))
    for event in events:
        calls += sum(1 for part in _parts(event) if "function_call" in part)
    return counts, calls


def reranker_calls(events: list[dict[str, Any]]) -> int:
    """Count how many times the reranker tool was called."""
    calls = 0
    for event in events:
        for part in _parts(event):
            function_call = part.get("function_call")
            if isinstance(function_call, dict) and function_call.get("name") == "cross_encoder_rerank":
                calls += 1
    return calls
