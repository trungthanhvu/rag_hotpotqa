"""Cross-encoder style reranking for candidate passages."""

import ast
import math
from typing import Any

from ..ollama_client import _ollama_json

DEFAULT_RERANK_TOP_K = 10
RERANKER_STRUCTURED_RETRIES = 1


def _validate_query(query: object) -> str:
    """Require a non-empty query string."""
    if not isinstance(query, str) or not query.strip():
        raise ValueError("query must be a non-empty string")
    return query.strip()


def _validate_top_k(top_k: int | str) -> int:
    """Accept an integer or decimal-string top_k in the range [1, 50]."""
    if isinstance(top_k, str) and top_k.isascii() and top_k.isdecimal():
        top_k = int(top_k)
    if isinstance(top_k, bool) or not isinstance(top_k, int) or not 1 <= top_k <= 50:
        raise ValueError(f"top_k must be an integer between 1 and 50, got {top_k!r}")
    return top_k


def _validate_candidates(candidates: list[dict[str, Any]] | list[str] | str) -> list[dict[str, Any]]:
    """Normalize candidate inputs to a list of dict items with required text."""
    if isinstance(candidates, str):
        try:
            candidates = ast.literal_eval(candidates)
        except (ValueError, SyntaxError) as error:
            raise ValueError("candidates must be a non-empty list of strings or objects with text") from error
    if not isinstance(candidates, list) or not candidates:
        raise ValueError("candidates must be a non-empty list of strings or objects with text")
    normalized: list[dict[str, Any]] = []
    for item in candidates:
        if isinstance(item, str):
            text = item.strip()
            payload = {"text": text}
        elif isinstance(item, dict):
            text = item.get("text")
            if not isinstance(text, str):
                raise ValueError("each candidate object must include a string field named text")
            payload = dict(item)
            payload["text"] = text.strip()
        else:
            raise ValueError("candidates must contain only strings or objects with text")
        if not payload["text"]:
            raise ValueError("candidate text must be non-empty")
        normalized.append(payload)
    return normalized


def _request_scores(query: str, items: list[dict[str, Any]]) -> list[float]:
    """Request numeric reranker scores with a bounded retry for malformed JSON."""
    payload = {"query": query, "candidates": [item["text"] for item in items]}
    schema = {
        "type": "object",
        "properties": {"scores": {"type": "array", "items": {"type": "number"}}},
        "required": ["scores"],
    }
    instruction = (
        "You are a cross-encoder reranker. For each candidate text, judge how well it answers the query "
        "by considering the query and candidate together. Return one relevance score per candidate in [0,1], "
        "where 1 means highly relevant and 0 means irrelevant. Return only structured JSON."
    )
    strict_instruction = (
        "Return STRICT JSON only. No markdown, no prose. "
        "Output exactly one object with a 'scores' array of numbers in [0,1], "
        "with the same length and order as candidates."
    )
    last_error: Exception | None = None
    for attempt in range(RERANKER_STRUCTURED_RETRIES + 1):
        try:
            result = _ollama_json(
                strict_instruction if attempt else instruction,
                payload,
                schema,
            )
        except ValueError as error:
            if "invalid structured response" in str(error).casefold():
                last_error = error
                continue
            raise
        scores = result.get("scores")
        if not isinstance(scores, list) or len(scores) != len(items):
            raise ValueError("reranker must return one score per candidate")
        parsed: list[float] = []
        for score in scores:
            if isinstance(score, bool) or not isinstance(score, (int, float)):
                raise ValueError("reranker scores must be numeric")
            value = float(score)
            if not math.isfinite(value):
                raise ValueError("reranker scores must be finite")
            parsed.append(value)
        return parsed
    raise ValueError("reranker failed to return valid structured scores after retry") from last_error


def cross_encoder_rerank(
    query: str,
    candidates: list[dict[str, Any]] | list[str] | str,
    top_k: int | str = DEFAULT_RERANK_TOP_K,
) -> dict[str, Any]:
    """Rerank candidates by query relevance using a local LLM cross-encoder prompt.

    The tool scores each candidate by judging the query and candidate text jointly.
    It returns reranked candidates with a rerank_score in descending order.
    """
    query = _validate_query(query)
    top_k = _validate_top_k(top_k)
    items = _validate_candidates(candidates)
    parsed_scores = _request_scores(query, items)

    ranked = [
        {
            **item,
            "rerank_score": score,
        }
        for item, score in sorted(
            zip(items, parsed_scores, strict=True),
            key=lambda row: row[1],
            reverse=True,
        )
    ]
    return {
        "query": query,
        "total_candidates": len(items),
        "top_k": top_k,
        "result": ranked[:top_k],
    }
