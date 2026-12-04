"""Keyword extraction, exact corpus search, and paragraph retrieval."""

import ast
import math
import os
import re
from bisect import bisect_right
from pathlib import Path
from typing import Any, TypedDict

from ..ollama_client import _ollama_json

PROJECT_ROOT = Path(__file__).resolve().parents[3]
CORPUS_DIR = PROJECT_ROOT / "data/corpus/prepared"
_WORD = re.compile(r"\w+", re.UNICODE)
_SEARCH_TERM = re.compile(r"\w+(?:[ \t]+\w+)*", re.UNICODE)
_PLACEHOLDER_DOCUMENT = re.compile(r"^/path/to/document([1-9]\d*)$")
MAX_DOCUMENTS_PER_KEYWORD_PER_CALL = 10
MAX_SNIPPETS_PER_MATCH = 1
MAX_SNIPPET_CHARS = 320
BM25_K1 = 1.5
BM25_B = 0.75


class LexicalInputError(ValueError):
    """Report invalid model-generated lexical tool arguments."""


class DocumentMatch(TypedDict):
    """A corpus-relative path and its matching one-based file line numbers."""

    path: str
    lines: list[int]


def _nonempty_text(value: object, name: str) -> str:
    """Require non-empty text at a tool boundary."""
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a non-empty string")
    return value.strip()


def _terms(words: list[str] | str, *, phrases: bool) -> list[str]:
    """Validate search terms and remove case-insensitive duplicates."""
    # Some models serialize the list as a string when calling a tool.
    if isinstance(words, str):
        try:
            words = ast.literal_eval(words)
        except (ValueError, SyntaxError) as error:
            raise LexicalInputError("keywords must be a non-empty list of words") from error
    if not isinstance(words, list) or not words:
        raise LexicalInputError("keywords must be a non-empty list of words")
    result = []
    seen = set()
    for word in words:
        pattern = _SEARCH_TERM if phrases else _WORD
        if not isinstance(word, str) or not pattern.fullmatch(word):
            requirement = "a word or space-separated phrase" if phrases else "a single non-empty word"
            raise LexicalInputError(f"each keyword must be {requirement}")
        normalized = word.casefold()
        if normalized not in seen:
            result.append(word)
            seen.add(normalized)
    return result


def _coerce_keywords(value: list[str] | str | None) -> list[str]:
    """Accept common model argument variants and normalize to keyword list."""
    if value is None:
        raise LexicalInputError("keywords must be a non-empty list of words")
    if isinstance(value, str):
        stripped = value.strip()
        if stripped.startswith("["):
            try:
                parsed = ast.literal_eval(stripped)
            except (ValueError, SyntaxError) as error:
                raise LexicalInputError("keywords must be a non-empty list of words") from error
            return _terms(parsed, phrases=True)
        extracted = _WORD.findall(value)
        if not extracted:
            raise LexicalInputError("keywords must be a non-empty list of words")
        return _terms(extracted, phrases=True)
    return _terms(value, phrases=True)


def _words(words: list[str] | str) -> list[str]:
    """Validate single-word keywords for extraction and expansion."""
    return _terms(words, phrases=False)


def _model_words(result: dict[str, Any], field: str) -> list[str]:
    """Read and validate a list of words returned by Ollama."""
    value = result.get(field)
    if not isinstance(value, list):
        raise ValueError(f"Ollama response must contain a list named {field}")
    return _words(value) if value else []


def _is_single_edit_apart(left: str, right: str) -> bool:
    """Return True when two strings differ by exactly one insertion/deletion/substitution."""
    if left == right:
        return False
    if abs(len(left) - len(right)) > 1:
        return False
    if len(left) > len(right):
        left, right = right, left
    index_left = 0
    index_right = 0
    edits = 0
    while index_left < len(left) and index_right < len(right):
        if left[index_left] == right[index_right]:
            index_left += 1
            index_right += 1
            continue
        edits += 1
        if edits > 1:
            return False
        if len(left) == len(right):
            index_left += 1
            index_right += 1
        else:
            index_right += 1
    if index_left < len(left) or index_right < len(right):
        edits += 1
    return edits == 1


def _matches_prompt_word(keyword: str, prompt_words: list[str]) -> bool:
    """Allow exact prompt words and safe single-edit typo normalization."""
    normalized = keyword.casefold()
    candidates = [word.casefold() for word in prompt_words]
    if normalized in candidates:
        return True
    if len(normalized) < 5:
        return False
    for candidate in candidates:
        if (
            len(candidate) >= 5
            and normalized[0] == candidate[0]
            and normalized[-1] == candidate[-1]
            and _is_single_edit_apart(normalized, candidate)
        ):
            return True
    return False


def _document(path: Path) -> tuple[str, str]:
    """Separate the prepared Markdown heading from its searchable body."""
    content = path.read_text(encoding="utf-8")
    heading, separator, body = content.partition("\n\n")
    if not separator or not heading.startswith("# ") or not heading[2:].strip():
        raise ValueError(f"Invalid prepared context document: {path}")
    return heading[2:], body


def _patterns(keywords: list[str] | str) -> dict[str, re.Pattern[str]]:
    """Compile literal whole-word patterns; case is ignored during matching."""
    return {
        word: re.compile(r"(?<!\w)" + re.escape(word) + r"(?!\w)", re.IGNORECASE)
        for word in _terms(keywords, phrases=True)
    }


def _walk_error(error: OSError) -> None:
    """Raise directory traversal failures instead of silently skipping files."""
    raise error


def _token_count(text: str) -> int:
    """Count word-like tokens for BM25 document length normalization."""
    return max(1, len(_WORD.findall(text)))


def _search_index(
    keywords: list[str] | str,
) -> tuple[dict[str, list[DocumentMatch]], dict[str, dict[str, int]], dict[str, int], int]:
    """Search matches plus BM25 metadata in one corpus walk."""
    patterns = _patterns(keywords)
    corpus_directory = CORPUS_DIR.resolve()
    if not corpus_directory.is_dir():
        raise NotADirectoryError(f"Prepared corpus directory does not exist: {corpus_directory}")

    matches: dict[str, list[DocumentMatch]] = {word: [] for word in patterns}
    term_frequencies: dict[str, dict[str, int]] = {word: {} for word in patterns}
    document_lengths: dict[str, int] = {}
    document_count = 0

    for directory, subdirectories, filenames in os.walk(corpus_directory, onerror=_walk_error):
        subdirectories.sort()
        for filename in sorted(filenames):
            if not filename.endswith(".md"):
                continue
            path = Path(directory) / filename
            if not path.resolve().is_relative_to(corpus_directory):
                raise ValueError(f"Document is outside the prepared corpus: {path}")
            document_count += 1

            title, body = _document(path)
            relative = path.relative_to(corpus_directory).as_posix()
            document_lengths[relative] = _token_count(body)
            first_body_line = title.count("\n") + 3
            line_matches: dict[str, list[int]] = {word: [] for word in patterns}
            file_counts: dict[str, int] = {word: 0 for word in patterns}

            for number, line in enumerate(body.split("\n"), start=first_body_line):
                for word, pattern in patterns.items():
                    hits = pattern.findall(line)
                    if hits:
                        line_matches[word].append(number)
                        file_counts[word] += len(hits)

            for word, lines in line_matches.items():
                if lines:
                    matches[word].append({"path": relative, "lines": lines})
                    term_frequencies[word][relative] = file_counts[word]

    if not document_count:
        raise FileNotFoundError(f"No Markdown files found in {corpus_directory}")
    return matches, term_frequencies, document_lengths, document_count


def _bm25_scores(
    term_frequencies: dict[str, dict[str, int]],
    document_lengths: dict[str, int],
    document_count: int,
) -> dict[str, float]:
    """Compute a combined BM25 score per document across all query terms."""
    if not document_lengths:
        return {}
    average_length = sum(document_lengths.values()) / len(document_lengths)
    scores = {path: 0.0 for path in document_lengths}
    for frequencies in term_frequencies.values():
        document_frequency = len(frequencies)
        if not document_frequency:
            continue
        idf = math.log1p((document_count - document_frequency + 0.5) / (document_frequency + 0.5))
        for path, tf in frequencies.items():
            length = document_lengths[path]
            numerator = tf * (BM25_K1 + 1.0)
            denominator = tf + BM25_K1 * (1.0 - BM25_B + BM25_B * length / average_length)
            scores[path] += idf * numerator / denominator
    return scores


def _resolve_document_path(document: str, root: Path) -> Path:
    """Resolve model-supplied paths and keep reads scoped to the prepared corpus."""
    raw = document.strip()
    candidate_texts: list[str] = [raw]
    if " — " in raw:
        candidate_texts.append(raw.rsplit(" — ", 1)[1].strip())
    if " - " in raw:
        candidate_texts.append(raw.rsplit(" - ", 1)[1].strip())
    for match in re.findall(r'((?:[A-Za-z0-9_.-]+/)+[A-Za-z0-9_. -]+\.md)', raw):
        candidate_texts.append(match.strip(" -–—,.;:"))
    for match in re.findall(r'(/[^ \n\r\t"\'()]+\.md)', raw):
        candidate_texts.append(match.strip(" -–—,.;:"))
    seen: set[str] = set()
    for text in candidate_texts:
        normalized = text.replace("\\", "/").removeprefix("./")
        if normalized.startswith("data/corpus/prepared/"):
            normalized = normalized.removeprefix("data/corpus/prepared/")
        if not normalized.endswith(".md") or normalized in seen:
            continue
        seen.add(normalized)
        candidate = Path(normalized)
        candidates = [(root / candidate).resolve()]
        if candidate.is_absolute():
            candidates.insert(0, candidate.resolve())
        else:
            candidates.append((PROJECT_ROOT / candidate).resolve())
        for path in candidates:
            if path.is_relative_to(root) and path.is_file():
                return path
    raise LexicalInputError("document must be a Markdown file inside the prepared corpus")


def key_word(prompt: str) -> list[str]:
    """Extract significant single-word keywords that occur in the prompt."""
    prompt = _nonempty_text(prompt, "prompt")
    result = _ollama_json(
        "Extract significant single-word keywords from the prompt. "
        "Preserve names, important entities and subject terms. Omit stop words. "
        "Return exact words from the prompt, not synonyms.",
        {"prompt": prompt},
        {
            "type": "object",
            "properties": {"keywords": {"type": "array", "items": {"type": "string"}}},
            "required": ["keywords"],
        },
    )

    # Keep the first search literal; related words belong to query expansion.
    # Some models still return phrase entries here; split them into words so
    # lexical_semantic flows can continue without an avoidable tool failure.
    raw_keywords = result.get("keywords")
    if not isinstance(raw_keywords, list):
        raise ValueError("Ollama response must contain a list named keywords")
    split_words: list[str] = []
    for keyword in raw_keywords:
        if not isinstance(keyword, str):
            continue
        split_words.extend(_WORD.findall(keyword))
    words: list[str] = []
    seen_words: set[str] = set()
    for keyword in split_words:
        normalized = keyword.casefold()
        if normalized not in seen_words:
            words.append(keyword)
            seen_words.add(normalized)
    prompt_words = _WORD.findall(prompt)
    if not words:
        raise ValueError("Ollama did not return any keywords from the prompt")
    valid_words = [word for word in words if _matches_prompt_word(word, prompt_words)]
    if not valid_words:
        raise ValueError(f"Ollama did not return valid keywords from the prompt: {words!r}")
    return valid_words


def rephrase_prompt(prompt: str) -> str:
    """Ask Ollama for a retrieval-friendly rephrasing without new facts."""
    prompt = _nonempty_text(prompt, "prompt")
    result = _ollama_json(
        "Rephrase the prompt for document retrieval without changing its meaning "
        "or inventing facts. Return only the rephrased prompt.",
        {"prompt": prompt},
        {
            "type": "object",
            "properties": {"prompt": {"type": "string"}},
            "required": ["prompt"],
        },
    )
    return _nonempty_text(result.get("prompt"), "rephrased prompt")


def similar_word(word: str) -> list[str]:
    """Return single-word alternatives for a keyword using the local model."""
    word = _words([word])[0]
    result = _ollama_json(
        "Return single-word synonyms or closely related search terms for the word. "
        "Do not invent terms. Return an empty list if no suitable alternatives exist.",
        {"word": word},
        {
            "type": "object",
            "properties": {"words": {"type": "array", "items": {"type": "string"}}},
            "required": ["words"],
        },
    )
    return [
        item
        for item in _model_words(result, "words")
        if item.casefold() != word.casefold()
    ]


def search_word_in_document(keywords: list[str] | str) -> dict[str, list[DocumentMatch]]:
    """Return matching document paths and one-based line numbers per keyword."""
    matches, _, _, _ = _search_index(keywords)
    return matches


def ranked_keyword_search(
    keywords: list[str] | str | None = None,
    offset: int | str = 0,
    q: list[str] | str | None = None,
    query: list[str] | str | None = None,
) -> dict[str, Any]:
    """Return up to MAX_DOCUMENTS_PER_KEYWORD_PER_CALL documents per keyword.

    Documents are ranked by combined BM25 score across the input keywords,
    then by path. Results contain document paths, titles, and matching line
    numbers, not paragraph text. Pass a path and its matching lines to
    read_document to retrieve paragraphs.

    The offset is the number of ranked documents to skip for each keyword.
    To retrieve the next batch, call again with the same keywords and the
    returned next_offset. total_matches gives the total per keyword;
    next_offset is None when no further matches remain.
    """
    keywords = keywords if keywords is not None else q
    keywords = keywords if keywords is not None else query
    keywords = _coerce_keywords(keywords)
    if isinstance(offset, str) and offset.isascii() and offset.isdecimal():
        offset = int(offset)
    if isinstance(offset, bool) or not isinstance(offset, int) or offset < 0:
        raise LexicalInputError("offset must be a non-negative integer")

    matches, frequencies, lengths, document_count = _search_index(keywords)
    bm25 = _bm25_scores(frequencies, lengths, document_count)
    paths = {match["path"] for group in matches.values() for match in group}
    root = CORPUS_DIR.resolve()
    titles = {path: _document(root / path)[0] for path in paths}
    paragraph_index_cache: dict[str, tuple[int, int, list[tuple[int, int, str]], list[int]]] = {}

    def snippets_for(path: str, line_numbers: list[int]) -> list[str]:
        index = paragraph_index_cache.get(path)
        if index is None:
            title, body = _document(root / path)
            lines = body.split("\n")
            paragraphs: list[tuple[int, int, str]] = []
            start = None
            for line_index, line in enumerate(lines + [""]):
                if line.strip():
                    if start is None:
                        start = line_index
                elif start is not None:
                    paragraphs.append((start, line_index, "\n".join(lines[start:line_index]).strip()))
                    start = None
            starts = [paragraph[0] for paragraph in paragraphs]
            index = (title.count("\n") + 3, len(lines), paragraphs, starts)
            paragraph_index_cache[path] = index
        first_body_line, line_count, paragraphs, starts = index
        snippets: list[str] = []
        for number in line_numbers:
            if isinstance(number, bool) or not isinstance(number, int):
                continue
            line_index = number - first_body_line
            if not 0 <= line_index < line_count:
                continue
            paragraph_index = bisect_right(starts, line_index) - 1
            if paragraph_index < 0:
                continue
            start, end, text = paragraphs[paragraph_index]
            if start <= line_index < end and text and text not in snippets:
                normalized = " ".join(text.split())
                if len(normalized) > MAX_SNIPPET_CHARS:
                    normalized = normalized[:MAX_SNIPPET_CHARS].rstrip() + "…"
                snippets.append(normalized)
                if len(snippets) >= MAX_SNIPPETS_PER_MATCH:
                    break
        return snippets

    def rank(path: str) -> tuple[float, str]:
        return (-bm25.get(path, 0.0), path)

    matches_for_call = {}
    totals = {}
    for word, group in matches.items():
        ordered = sorted(group, key=lambda match: rank(match["path"]))
        totals[word] = len(ordered)
        matches_for_call[word] = [
            {**match, "title": titles[match["path"]], "snippets": snippets_for(match["path"], match["lines"])}
            for match in ordered[offset:offset + MAX_DOCUMENTS_PER_KEYWORD_PER_CALL]
        ]
    next_offset = offset + MAX_DOCUMENTS_PER_KEYWORD_PER_CALL
    return {
        "matches": matches_for_call,
        "total_matches": totals,
        "next_offset": next_offset if any(total > next_offset for total in totals.values()) else None,
    }


def read_document(
    document: str | None = None,
    keyword_lines: dict[str, list[int]] | str | None = None,
    path: str | None = None,
    lines: list[int] | str | None = None,
) -> dict[str, Any]:
    """Return complete paragraphs containing the supplied matching lines."""
    if document is None and keyword_lines is None and isinstance(path, str):
        document = path
    if document is None or keyword_lines is None:
        raise LexicalInputError("document and keyword_lines are required")
    if isinstance(keyword_lines, str):
        try:
            keyword_lines = ast.literal_eval(keyword_lines)
        except (ValueError, SyntaxError) as error:
            raise LexicalInputError("keyword_lines must map keywords to matching line numbers") from error
    if not isinstance(keyword_lines, dict) or not keyword_lines:
        raise LexicalInputError("keyword_lines must map keywords to matching line numbers")
    patterns = _patterns(list(keyword_lines))
    document = _nonempty_text(document, "document")
    placeholder = _PLACEHOLDER_DOCUMENT.fullmatch(document)
    if placeholder:
        ranked = ranked_keyword_search(list(keyword_lines))
        ordered_paths: list[str] = []
        for group in ranked["matches"].values():
            for match in group:
                path = match.get("path")
                if isinstance(path, str) and path and path not in ordered_paths:
                    ordered_paths.append(path)
        if not ordered_paths:
            raise LexicalInputError("document must be a Markdown file inside the prepared corpus")
        target = ordered_paths[min(int(placeholder.group(1)) - 1, len(ordered_paths) - 1)]
        selected_keywords: dict[str, list[int]] = {}
        for keyword, group in ranked["matches"].items():
            if keyword not in keyword_lines:
                continue
            for match in group:
                if match.get("path") == target and isinstance(match.get("lines"), list):
                    selected = [line for line in match["lines"]
                                if isinstance(line, int) and not isinstance(line, bool)]
                    if selected:
                        selected_keywords[keyword] = selected
        if not selected_keywords:
            raise LexicalInputError("document must be a Markdown file inside the prepared corpus")
        document = target
        keyword_lines = selected_keywords
        patterns = _patterns(list(keyword_lines))
    root = CORPUS_DIR.resolve()
    path = _resolve_document_path(document, root)

    title, body = _document(path)
    first_body_line = title.count("\n") + 3
    lines = body.split("\n")

    # Index paragraph ranges once so multiple matching lines reuse the same text.
    paragraphs: list[tuple[int, int, str]] = []
    start = None
    for index, line in enumerate(lines + [""]):
        if line.strip():
            if start is None:
                start = index
        elif start is not None:
            paragraphs.append((start, index, "\n".join(lines[start:index]).strip()))
            start = None
    paragraph_starts = [paragraph[0] for paragraph in paragraphs]

    # Re-check each reported match; files may have changed since they were searched.
    matches: dict[str, list[str]] = {}
    for word, pattern in patterns.items():
        line_numbers = keyword_lines[word]
        if not isinstance(line_numbers, list) or not line_numbers:
            raise LexicalInputError(f"matching lines for {word!r} must be a non-empty list")
        selected: set[int] = set()
        for number in line_numbers:
            if isinstance(number, bool) or not isinstance(number, int):
                raise LexicalInputError("line numbers must be integers")
            index = number - first_body_line
            if not 0 <= index < len(lines) or not pattern.search(lines[index]):
                raise LexicalInputError(f"line {number} no longer matches keyword {word!r} in {document}")
            paragraph_index = bisect_right(paragraph_starts, index) - 1
            if paragraph_index < 0 or index >= paragraphs[paragraph_index][1]:
                raise LexicalInputError(f"line {number} is not inside a document paragraph")
            selected.add(paragraph_index)
        matches[word] = [paragraphs[index][2] for index in sorted(selected)]

    return {
        "path": path.relative_to(root).as_posix(),
        "title": title,
        "paragraphs": matches,
    }
