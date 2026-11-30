"""Catalog lookup tool for prepared corpus metadata."""

import json
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[3]
CATALOG_DIR = PROJECT_ROOT / "data/corpus/prepared/corpus_catalog"
CATALOG_INDEX = CATALOG_DIR / "corpus_catalog_index.json"


def _normalize_file_path(path: str) -> str:
    normalized = path.replace("\\", "/").strip().removeprefix("./")
    prefix = "data/corpus/prepared/"
    if normalized.startswith(prefix):
        normalized = normalized[len(prefix):]
    return normalized


def _parse_positive_int(value: int | str, name: str, maximum: int = 50) -> int:
    if isinstance(value, str) and value.isascii() and value.isdecimal():
        value = int(value)
    if isinstance(value, bool) or not isinstance(value, int) or not 1 <= value <= maximum:
        raise ValueError(f"{name} must be an integer between 1 and {maximum}")
    return value


def _part_files(selected_part: int | None) -> list[Path]:
    if not CATALOG_INDEX.is_file():
        raise FileNotFoundError(f"Catalog index not found: {CATALOG_INDEX}")
    index = json.loads(CATALOG_INDEX.read_text(encoding="utf-8"))
    split = index.get("catalog_split_index")
    if not isinstance(split, dict):
        raise ValueError("Catalog index is invalid: missing catalog_split_index")
    parts = split.get("parts")
    if not isinstance(parts, list) or not all(isinstance(item, str) for item in parts):
        raise ValueError("Catalog index is invalid: parts must be a list of file names")
    if selected_part is not None:
        if not 1 <= selected_part <= len(parts):
            raise ValueError(f"part must be between 1 and {len(parts)}")
        parts = [parts[selected_part - 1]]
    files = [CATALOG_DIR / name for name in parts]
    missing = [path for path in files if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"Catalog part not found: {missing[0]}")
    return files


def catalog_is_available() -> bool:
    """Return True when the catalog index exists and all listed part files are present."""
    if not CATALOG_INDEX.is_file():
        return False
    try:
        index = json.loads(CATALOG_INDEX.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return False
    split = index.get("catalog_split_index")
    if not isinstance(split, dict):
        return False
    parts = split.get("parts")
    if not isinstance(parts, list) or not parts or not all(isinstance(item, str) for item in parts):
        return False
    return all((CATALOG_DIR / name).is_file() for name in parts)


def read_catalog(
    file_path: str | None = None,
    query: str | None = None,
    top_k: int | str = 5,
    part: int | str | None = None,
) -> dict[str, Any]:
    """Search or resolve entries from corpus_catalog_part files.

    - file_path: exact document path lookup (recommended when known)
    - query: case-insensitive text search across title/summary/topics/keywords/path
    - top_k: maximum number of entries to return (1..50)
    - part: optional catalog part number to restrict the search
    """
    top_k = _parse_positive_int(top_k, "top_k")
    selected_part = _parse_positive_int(part, "part", maximum=10_000) if part is not None else None
    resolved_file = _normalize_file_path(file_path) if isinstance(file_path, str) and file_path.strip() else None
    query_text = query.strip() if isinstance(query, str) else ""
    if not resolved_file and not query_text:
        raise ValueError("file_path or query is required")

    part_paths = _part_files(selected_part)
    matches: list[dict[str, Any]] = []
    query_norm = query_text.casefold()
    for path in part_paths:
        data = json.loads(path.read_text(encoding="utf-8"))
        docs = data.get("documents")
        if not isinstance(docs, list):
            continue
        for doc in docs:
            if not isinstance(doc, dict):
                continue
            doc_path = doc.get("file_path")
            if not isinstance(doc_path, str):
                continue
            if resolved_file and _normalize_file_path(doc_path) == resolved_file:
                matches.append(doc)
                return {
                    "mode": "file_path",
                    "file_path": resolved_file,
                    "part_count_scanned": len(part_paths),
                    "result_count": 1,
                    "results": matches,
                }
            if query_norm:
                haystack = " ".join(
                    [
                        doc_path,
                        str(doc.get("title", "")),
                        str(doc.get("summary", "")),
                        " ".join(item for item in doc.get("topics", []) if isinstance(item, str)),
                        " ".join(item for item in doc.get("keywords", []) if isinstance(item, str)),
                    ]
                ).casefold()
                if query_norm in haystack:
                    matches.append(doc)
                    if len(matches) >= top_k:
                        return {
                            "mode": "query",
                            "query": query_text,
                            "part_count_scanned": len(part_paths),
                            "result_count": len(matches),
                            "results": matches,
                        }
    return {
        "mode": "file_path" if resolved_file else "query",
        "file_path": resolved_file,
        "query": query_text or None,
        "part_count_scanned": len(part_paths),
        "result_count": len(matches),
        "results": matches,
    }
