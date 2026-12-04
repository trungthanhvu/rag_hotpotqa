"""Lexical retrieval tools powered by query-level BM25 ranking."""

from __future__ import annotations

import ast
import os
import re
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from rank_bm25 import BM25Okapi

from ..ollama_client import _ollama_json

PROJECT_ROOT = Path(__file__).resolve().parents[3]
CORPUS_DIR = Path(
    os.environ.get("PREPARED_CORPUS_DIR", PROJECT_ROOT / "data/corpus/prepared")
).expanduser()

MAX_DOCUMENTS_PER_QUERY_PER_CALL = 5
MAX_QUERY_KEYWORDS = 10
_MIN_KEYWORD_LENGTH = 3

_TOKEN_RE = re.compile(r"[^\W_]+(?:[-'][^\W_]+)*", re.UNICODE)
_STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "did", "do", "does", "for", "from",
    "had", "has", "have", "how", "in", "is", "it", "its", "of", "on", "or", "that", "the",
    "their", "there", "these", "this", "those", "to", "was", "were", "what", "when", "where",
    "which", "who", "whom", "why", "with",
}


class LexicalInputError(ValueError):
    """Raised when lexical tool arguments are invalid."""


@dataclass(frozen=True)
class _PreparedDocument:
    path: str
    title: str
    lines: tuple[str, ...]
    tokens: tuple[str, ...]


@dataclass(frozen=True)
class _CorpusIndex:
    docs: tuple[_PreparedDocument, ...]
    by_path: dict[str, _PreparedDocument]
    bm25: BM25Okapi


_CORPUS_INDEX_LOCK = threading.Lock()
_CORPUS_INDEX_SIGNATURE: tuple[tuple[str, int, int], ...] | None = None
_CORPUS_INDEX: _CorpusIndex | None = None


def _tokenize(text: str) -> list[str]:
    return [match.group(0).casefold() for match in _TOKEN_RE.finditer(text)]


def _query_keywords(query: str) -> list[str]:
    words = _tokenize(query)
    keywords: list[str] = []
    seen: set[str] = set()
    for word in words:
        if word in _STOPWORDS:
            continue
        if len(word) < _MIN_KEYWORD_LENGTH and not word.isdecimal():
            continue
        if word in seen:
            continue
        keywords.append(word)
        seen.add(word)
        if len(keywords) >= MAX_QUERY_KEYWORDS:
            break
    if keywords:
        return keywords
    return words[:MAX_QUERY_KEYWORDS]


def _markdown_files() -> list[Path]:
    corpus = CORPUS_DIR.resolve()
    if not corpus.is_dir():
        raise NotADirectoryError(f"Prepared corpus directory not found: {corpus}")
    files = sorted(path for path in corpus.rglob("*.md") if path.is_file())
    if not files:
        raise FileNotFoundError(f"No Markdown files found in {corpus}")
    return files


def _parse_markdown(path: Path, corpus_root: Path) -> _PreparedDocument:
    content = path.read_text(encoding="utf-8")
    heading, separator, body = content.partition("\n\n")
    if not separator or not heading.startswith("# ") or not heading[2:].strip():
        raise ValueError(f"Invalid prepared context document: {path}")
    rel_path = path.resolve().relative_to(corpus_root).as_posix()
    title = heading[2:].strip()
    lines = tuple(content.splitlines())
    tokens = tuple(_tokenize(f"{title}\n{body}"))
    return _PreparedDocument(path=rel_path, title=title, lines=lines, tokens=tokens)


def _corpus_signature(files: list[Path]) -> tuple[tuple[str, int, int], ...]:
    return tuple((str(path.resolve()), path.stat().st_mtime_ns, path.stat().st_size) for path in files)


def _load_corpus_index() -> _CorpusIndex:
    global _CORPUS_INDEX_SIGNATURE, _CORPUS_INDEX
    files = _markdown_files()
    signature = _corpus_signature(files)
    with _CORPUS_INDEX_LOCK:
        if _CORPUS_INDEX is not None and _CORPUS_INDEX_SIGNATURE == signature:
            return _CORPUS_INDEX
        corpus_root = CORPUS_DIR.resolve()
        docs = tuple(_parse_markdown(path, corpus_root) for path in files)
        _CORPUS_INDEX = _CorpusIndex(
            docs=docs,
            by_path={doc.path: doc for doc in docs},
            bm25=BM25Okapi([list(doc.tokens) for doc in docs]),
        )
        _CORPUS_INDEX_SIGNATURE = signature
        return _CORPUS_INDEX


def _parse_serialized(value: str) -> Any:
    try:
        return ast.literal_eval(value)
    except (ValueError, SyntaxError) as error:
        raise LexicalInputError("Expected a valid Python-literal string representation") from error


def _normalize_query(
    query: str | list[str] | None,
    q: str | None = None,
    keywords: list[str] | str | None = None,
) -> str:
    raw: str | list[str] | None = query if query is not None else (q if q is not None else keywords)
    if raw is None:
        raise LexicalInputError("Provide query (or q) as non-empty text")
    if isinstance(raw, list):
        if not raw or any(not isinstance(item, str) or not item.strip() for item in raw):
            raise LexicalInputError("query list must contain non-empty strings")
        query_text = " ".join(item.strip() for item in raw)
        if not query_text:
            raise LexicalInputError("query list must contain non-empty strings")
        return query_text
    if not isinstance(raw, str):
        raise LexicalInputError("query must be a non-empty string")
    if raw.startswith("[") and raw.endswith("]"):
        try:
            parsed = ast.literal_eval(raw)
        except (ValueError, SyntaxError):
            parsed = None
        if isinstance(parsed, list):
            return _normalize_query(parsed, q=None, keywords=None)
    normalized = " ".join(raw.split())
    if not normalized:
        raise LexicalInputError("query must be a non-empty string")
    return normalized


def _normalize_offset(offset: int | float | str | None) -> int:
    if offset is None:
        return 0
    if isinstance(offset, str):
        text = offset.strip()
        if not text or text.casefold() in {"none", "null"}:
            return 0
        if text.isascii() and text.isdecimal():
            return int(text)
        try:
            parsed = ast.literal_eval(text)
        except (ValueError, SyntaxError):
            raise LexicalInputError("offset must be a non-negative integer") from None
        offset = parsed
    if isinstance(offset, bool):
        raise LexicalInputError("offset must be a non-negative integer")
    if isinstance(offset, float):
        if not offset.is_integer():
            raise LexicalInputError("offset must be a non-negative integer")
        offset = int(offset)
    if not isinstance(offset, int) or offset < 0:
        raise LexicalInputError("offset must be a non-negative integer")
    return offset


def _find_keyword_lines(doc: _PreparedDocument, keyword: str) -> list[int]:
    matches: list[int] = []
    needle = keyword.casefold()
    for line_number, line in enumerate(doc.lines, start=1):
        if needle in line.casefold():
            matches.append(line_number)
    return matches


def _keyword_lines_for_query(doc: _PreparedDocument, query_keywords: list[str]) -> dict[str, list[int]]:
    grouped: dict[str, list[int]] = {}
    for keyword in query_keywords:
        lines = _find_keyword_lines(doc, keyword)
        if lines:
            grouped[keyword] = lines
    return grouped


def _snippets_from_keyword_lines(lines: tuple[str, ...], keyword_lines: dict[str, list[int]]) -> list[str]:
    ordered_lines: list[int] = sorted({line for values in keyword_lines.values() for line in values})
    snippets: list[str] = []
    seen: set[str] = set()
    for line_number in ordered_lines:
        if 1 <= line_number <= len(lines):
            text = lines[line_number - 1].strip()
            if text and text not in seen:
                snippets.append(text)
                seen.add(text)
    return snippets


def _extract_document_candidates(value: str) -> list[str]:
    candidates: list[str] = []
    stripped = value.strip()
    if stripped:
        candidates.append(stripped)
    if " — " in stripped:
        candidates.append(stripped.rsplit(" — ", maxsplit=1)[1].strip())
    for match in re.finditer(r"[\w./-]+\.md", value):
        candidates.append(match.group(0))
    return [item for item in candidates if item]


def _resolve_document_path(index: _CorpusIndex, document: str) -> str:
    for candidate in _extract_document_candidates(document):
        normalized = candidate.lstrip("./")
        if normalized.startswith("data/corpus/prepared/"):
            normalized = normalized.removeprefix("data/corpus/prepared/")
        if normalized in index.by_path:
            return normalized
    raise LexicalInputError(f"Document not found in prepared corpus: {document}")


def _parse_keyword_lines(keyword_lines: dict[str, list[int]] | str) -> dict[str, list[int]]:
    data: Any = keyword_lines
    if isinstance(keyword_lines, str):
        data = _parse_serialized(keyword_lines)
    if not isinstance(data, dict) or not data:
        raise LexicalInputError("keyword_lines must be a non-empty mapping of keyword to line numbers")
    parsed: dict[str, list[int]] = {}
    for keyword, lines in data.items():
        if not isinstance(keyword, str) or not keyword.strip():
            raise LexicalInputError("keyword_lines keys must be non-empty strings")
        if not isinstance(lines, list) or not lines:
            raise LexicalInputError("Each keyword must map to a non-empty list of line numbers")
        cleaned: list[int] = []
        seen: set[int] = set()
        for line in lines:
            if isinstance(line, bool) or not isinstance(line, int) or line < 1:
                raise LexicalInputError("Line numbers must be positive integers")
            if line not in seen:
                cleaned.append(line)
                seen.add(line)
        parsed[keyword] = sorted(cleaned)
    return parsed


def _paragraphs_with_line_ranges(lines: tuple[str, ...]) -> list[tuple[int, int, str]]:
    paragraphs: list[tuple[int, int, str]] = []
    start: int | None = None
    buffer: list[str] = []
    for line_number, line in enumerate(lines, start=1):
        if not line.strip():
            if start is not None and buffer:
                paragraphs.append((start, line_number - 1, "\n".join(buffer)))
                start = None
                buffer = []
            continue
        if start is None:
            start = line_number
        buffer.append(line)
    if start is not None and buffer:
        paragraphs.append((start, len(lines), "\n".join(buffer)))
    return paragraphs


def ranked_keyword_search(
    query: str | list[str] | None = None,
    offset: int | str = 0,
    q: str | None = None,
    keywords: list[str] | str | None = None,
    **_: Any,
) -> dict[str, Any]:
    """Rank documents by BM25 score on the full query, then expose keyword lines."""
    query_text = _normalize_query(query, q=q, keywords=keywords)
    query_tokens = _tokenize(query_text)
    if not query_tokens:
        raise LexicalInputError("query must contain at least one token")
    page_offset = _normalize_offset(offset)
    query_keywords = _query_keywords(query_text)
    index = _load_corpus_index()

    scores = index.bm25.get_scores(query_tokens)
    ranked: list[tuple[float, _PreparedDocument, dict[str, list[int]]]] = []
    for doc_number, doc in enumerate(index.docs):
        keyword_lines = _keyword_lines_for_query(doc, query_keywords)
        if not keyword_lines:
            continue
        ranked.append((float(scores[doc_number]), doc, keyword_lines))
    ranked.sort(key=lambda item: (-item[0], item[1].path))

    page = ranked[page_offset: page_offset + MAX_DOCUMENTS_PER_QUERY_PER_CALL]
    matches = [
        {
            "path": doc.path,
            "title": doc.title,
            "score": score,
            "keyword_lines": keyword_lines,
            "snippets": _snippets_from_keyword_lines(doc.lines, keyword_lines),
        }
        for score, doc, keyword_lines in page
    ]
    next_offset = (
        page_offset + MAX_DOCUMENTS_PER_QUERY_PER_CALL
        if len(ranked) > page_offset + MAX_DOCUMENTS_PER_QUERY_PER_CALL
        else None
    )
    return {
        "query": query_text,
        "keywords": query_keywords,
        "matches": matches,
        "total_matches": len(ranked),
        "next_offset": next_offset,
    }


def read_document(document: str, keyword_lines: dict[str, list[int]] | str) -> dict[str, Any]:
    """Read paragraphs containing requested keyword line hits from one document."""
    if not isinstance(document, str) or not document.strip():
        raise LexicalInputError("document must be a non-empty path string")
    index = _load_corpus_index()
    path = _resolve_document_path(index, document)
    doc = index.by_path[path]
    parsed_keyword_lines = _parse_keyword_lines(keyword_lines)
    paragraphs_with_ranges = _paragraphs_with_line_ranges(doc.lines)

    paragraphs: dict[str, list[str]] = {}
    for keyword, requested_lines in parsed_keyword_lines.items():
        selected: list[str] = []
        seen: set[str] = set()
        keyword_lower = keyword.casefold()
        for line_number in requested_lines:
            if line_number < 1 or line_number > len(doc.lines):
                raise LexicalInputError(f"Line {line_number} is outside document {path}")
            line_text = doc.lines[line_number - 1]
            if keyword_lower not in line_text.casefold():
                raise LexicalInputError(f"Line {line_number} in {path} does not contain keyword {keyword!r}")
            paragraph_text = next(
                (text for start, end, text in paragraphs_with_ranges if start <= line_number <= end),
                None,
            )
            if paragraph_text is None:
                raise LexicalInputError(f"Line {line_number} in {path} is not inside a readable paragraph")
            if keyword_lower not in paragraph_text.casefold():
                raise LexicalInputError(f"Paragraph for line {line_number} does not contain keyword {keyword!r}")
            if paragraph_text not in seen:
                selected.append(paragraph_text)
                seen.add(paragraph_text)
        if not selected:
            raise LexicalInputError(f"No paragraphs found for keyword {keyword!r} in {path}")
        paragraphs[keyword] = selected
    return {"path": path, "title": doc.title, "paragraphs": paragraphs}


def rephrase_prompt(prompt: str) -> str:
    """Rephrase a query for a second BM25 retrieval pass."""
    if not isinstance(prompt, str) or not prompt.strip():
        raise LexicalInputError("prompt must be a non-empty string")
    schema = {
        "type": "object",
        "properties": {"prompt": {"type": "string"}},
        "required": ["prompt"],
    }
    instruction = (
        "Rewrite the question using equivalent wording that may improve lexical retrieval. "
        "Preserve entities and intent. Return JSON with field prompt."
    )
    result = _ollama_json(instruction, {"prompt": prompt}, schema)
    rephrased = result.get("prompt")
    if not isinstance(rephrased, str) or not rephrased.strip():
        raise ValueError("Model did not return a non-empty rephrased prompt")
    return " ".join(rephrased.split())