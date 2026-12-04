"""Limit tool calls per user question."""

import ast
import logging
from pathlib import Path
from threading import Lock
from typing import Any

from google.adk.agents.callback_context import CallbackContext
from google.adk.tools import BaseTool, ToolContext

from .lexical_tools.lexical_tools import LexicalInputError

logger = logging.getLogger(__name__)
HYBRID_MAX_SEMANTIC_TOP_K = 3
HYBRID_MAX_KEYWORDS = 4


def _search_matches(tool_context: ToolContext) -> dict[str, list[dict[str, Any]]]:
    """Return lexical matches produced during this invocation."""
    matches: dict[str, list[dict[str, Any]]] = {}
    for event in tool_context.session.events:
        if event.invocation_id != tool_context.invocation_id or not event.content:
            continue
        for part in event.content.parts or []:
            response = part.function_response
            if not response or response.name != "ranked_keyword_search":
                continue
            groups = response.response.get("matches", {})
            if not isinstance(groups, dict):
                continue
            for keyword, group in groups.items():
                if not isinstance(keyword, str) or not isinstance(group, list):
                    continue
                valid_group = [match for match in group if isinstance(match, dict)]
                if valid_group:
                    matches[keyword] = valid_group
    return matches


def normalize_read_arguments(
    tool: BaseTool, args: dict[str, Any], tool_context: ToolContext
) -> None:
    """Resolve path/lines aliases only against this invocation's search results."""
    if tool.name != "read_document":
        return None

    def valid_keyword_lines(value: Any) -> bool:
        if not isinstance(value, dict) or not value:
            return False
        for keyword, lines in value.items():
            if not isinstance(keyword, str) or not isinstance(lines, list) or not lines:
                return False
            if any(isinstance(line, bool) or not isinstance(line, int) or line < 1 for line in lines):
                return False
        return True

    matches = _search_matches(tool_context)

    def resolve_match_path(raw_path: str) -> str | None:
        normalized = raw_path.strip()
        if not matches or not normalized:
            return None
        candidate_paths: set[str] = set()
        by_title: dict[str, set[str]] = {}
        by_basename: dict[str, set[str]] = {}
        for group in matches.values():
            for match in group:
                path = match.get("path")
                if not isinstance(path, str) or not path:
                    continue
                candidate_paths.add(path)
                title = match.get("title")
                if isinstance(title, str) and title.strip():
                    by_title.setdefault(title.strip(), set()).add(path)
                by_basename.setdefault(Path(path).name, set()).add(path)

        if normalized in candidate_paths:
            return normalized
        if " — " in normalized:
            right = normalized.rsplit(" — ", 1)[1].strip()
            if right in candidate_paths:
                return right
        if normalized in by_title and len(by_title[normalized]) == 1:
            return next(iter(by_title[normalized]))
        if normalized in by_basename and len(by_basename[normalized]) == 1:
            return next(iter(by_basename[normalized]))
        return None

    if "document" in args and valid_keyword_lines(args.get("keyword_lines")):
        if isinstance(args.get("document"), str):
            resolved = resolve_match_path(args["document"])
            if resolved:
                args["document"] = resolved
        return None
    if not matches:
        return None
    path, lines = args.get("path"), args.get("lines")
    has_lines_alias = "lines" in args
    if not isinstance(path, str):
        path = args.get("document")
    if not isinstance(path, str):
        paths = args.get("paths")
        if isinstance(paths, str):
            try:
                paths = ast.literal_eval(paths)
            except (ValueError, SyntaxError):
                paths = None
        if isinstance(paths, list):
            first = next((item for item in paths if isinstance(item, str) and item), None)
            if isinstance(first, str):
                path = first
    if not isinstance(path, str):
        return None
    resolved = resolve_match_path(path)
    if resolved:
        path = resolved
    if isinstance(lines, str):
        try:
            lines = ast.literal_eval(lines)
        except (ValueError, SyntaxError):
            return None
    selected: dict[str, set[int]] = {}

    if lines is not None and (
        not isinstance(lines, list)
        or not lines
        or any(isinstance(line, bool) or not isinstance(line, int) or line < 1 for line in lines)
    ):
        return None

    if isinstance(lines, list):
        requested = set(lines)
        for keyword, group in matches.items():
            for match in group:
                if match.get("path") != path or not isinstance(match.get("lines"), list):
                    continue
                valid_lines = {line for line in match["lines"] if isinstance(line, int) and not isinstance(line, bool)}
                matched = requested & valid_lines
                if matched:
                    selected.setdefault(keyword, set()).update(matched)
        if selected and set().union(*selected.values()) != requested:
            selected = {}
        if has_lines_alias and not selected:
            return None

    if not selected:
        for keyword, group in matches.items():
            for match in group:
                if match.get("path") != path or not isinstance(match.get("lines"), list):
                    continue
                valid_lines = {line for line in match["lines"] if isinstance(line, int) and not isinstance(line, bool)}
                if valid_lines:
                    selected.setdefault(keyword, set()).update(valid_lines)

    if selected:
        args["document"] = path
        args["keyword_lines"] = {keyword: sorted(found) for keyword, found in selected.items()}
        args.pop("path", None)
        args.pop("lines", None)
        args.pop("paths", None)
    return None


def normalize_hybrid_arguments(
    tool: BaseTool, args: dict[str, Any], tool_context: ToolContext
) -> None:
    """Reduce expensive hybrid tool payloads that often trigger long model stalls."""
    del tool_context
    if tool.name == "semantic_search":
        top_k = args.get("top_k")
        if isinstance(top_k, str) and top_k.isascii() and top_k.isdecimal():
            top_k = int(top_k)
        if isinstance(top_k, bool) or not isinstance(top_k, int):
            args["top_k"] = HYBRID_MAX_SEMANTIC_TOP_K
        elif top_k > HYBRID_MAX_SEMANTIC_TOP_K:
            args["top_k"] = HYBRID_MAX_SEMANTIC_TOP_K
        return None
    if tool.name != "ranked_keyword_search":
        return None
    for key in ("keywords", "q", "query"):
        value = args.get(key)
        if isinstance(value, str):
            try:
                parsed = ast.literal_eval(value)
            except (ValueError, SyntaxError):
                continue
            if isinstance(parsed, list):
                value = parsed
            else:
                continue
        if not isinstance(value, list):
            continue
        limited: list[str] = []
        seen: set[str] = set()
        for item in value:
            if not isinstance(item, str):
                continue
            normalized = item.casefold()
            if normalized in seen:
                continue
            limited.append(item)
            seen.add(normalized)
            if len(limited) >= HYBRID_MAX_KEYWORDS:
                break
        if limited:
            args[key] = limited
            break
    return None


def report_lexical_input_error(
    tool: BaseTool, args: dict[str, Any], tool_context: ToolContext, error: Exception
) -> dict[str, str] | None:
    """Return invalid lexical arguments to the agent without masking other errors."""
    if not isinstance(error, LexicalInputError):
        return None
    logger.warning("Invalid arguments for %s: %s", tool.name, error)
    return {"error": str(error)}


class ToolBudget:
    """Count tool calls separately for each ADK invocation."""

    def __init__(self, maximum: int):
        self.maximum = maximum
        self._counts: dict[str, int] = {}
        self._lock = Lock()

    def before_tool(
        self, tool: BaseTool, args: dict[str, Any], tool_context: ToolContext
    ) -> dict[str, Any] | None:
        """Allow the call or return an error when this question's budget is spent."""
        # Invocation IDs keep concurrent questions separate; the lock protects updates.
        with self._lock:
            count = self._counts.get(tool_context.invocation_id, 0)
            if count >= self.maximum:
                return {"error": "Tool-call budget exhausted. Answer from the available evidence."}
            self._counts[tool_context.invocation_id] = count + 1
        return None

    def after_agent(self, callback_context: CallbackContext) -> None:
        """Forget the question's counter when its agent invocation ends."""
        with self._lock:
            self._counts.pop(callback_context.invocation_id, None)
