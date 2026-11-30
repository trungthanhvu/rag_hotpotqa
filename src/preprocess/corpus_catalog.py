"""Generate split corpus catalog JSON files from prepared Markdown documents."""

from __future__ import annotations

import argparse
import json
import os
import re
import tempfile
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_PREPARED_DIR = PROJECT_ROOT / "data/corpus/prepared"
DEFAULT_OUTPUT_DIR = DEFAULT_PREPARED_DIR / "corpus_catalog"
DEFAULT_CHUNK_SIZE = 25_000
MAX_SUMMARY_CHARS = 240
MAX_TOPICS = 4
MAX_KEYWORDS = 8

_SENTENCE_SPLIT = re.compile(r"(?<=[.!?])\s+")
_WORD = re.compile(r"[A-Za-z][A-Za-z\-']+")
_PART_FILE = re.compile(r"^corpus_catalog_part_(\d+)\.json$")
_STOP_WORDS = {
    "the", "and", "for", "with", "from", "that", "this", "into", "about", "over", "under", "between", "among",
    "after", "before", "during", "while", "where", "when", "which", "who", "whom", "whose", "what", "why", "how",
    "are", "was", "were", "is", "be", "been", "being", "to", "of", "in", "on", "at", "by", "as", "it", "its",
    "their", "his", "her", "or", "an", "a", "also", "than", "then", "such", "may", "can", "could", "would",
    "should", "will", "shall", "do", "does", "did", "done", "have", "has", "had", "having", "not", "no", "but",
    "if", "they", "them", "he", "she", "you", "we", "i", "our", "your", "these", "those", "there", "here",
}


def _normalize_whitespace(text: str) -> str:
    return " ".join(text.strip().split())


def _trim_to_limit(text: str, limit: int = MAX_SUMMARY_CHARS) -> str:
    text = _normalize_whitespace(text)
    if len(text) <= limit:
        return text
    clipped = text[:limit]
    if " " in clipped:
        clipped = clipped.rsplit(" ", 1)[0]
    return clipped.rstrip(" ,;:")


def _body_sentences(body_text: str) -> list[str]:
    normalized = _normalize_whitespace(body_text)
    if not normalized:
        return []
    return [sentence for sentence in (_normalize_whitespace(part) for part in _SENTENCE_SPLIT.split(normalized)) if sentence]


def _extractive_summary(body_text: str) -> str:
    """Return a <=240-char extractive summary using only body words."""
    sentences = _body_sentences(body_text)
    if not sentences:
        return ""

    tokens = [word.lower() for word in _WORD.findall(_normalize_whitespace(body_text))]
    content_tokens = [word for word in tokens if word not in _STOP_WORDS and len(word) > 2]
    frequencies = Counter(content_tokens)

    scored: list[tuple[float, int, int, str]] = []
    for index, sentence in enumerate(sentences):
        sentence_tokens = [word.lower() for word in _WORD.findall(sentence)]
        if not sentence_tokens:
            continue
        score = sum(frequencies.get(word, 0) for word in sentence_tokens if word not in _STOP_WORDS)
        density = score / max(1, len(sentence_tokens))
        length_bonus = 0.2 if 8 <= len(sentence_tokens) <= 40 else 0.0
        scored.append((density + length_bonus, score, -index, sentence))

    if scored:
        scored.sort(reverse=True)
        return _trim_to_limit(scored[0][3], MAX_SUMMARY_CHARS)
    return _trim_to_limit(sentences[0], MAX_SUMMARY_CHARS)


def _top_terms(text: str, top_k: int) -> list[str]:
    words = [word.lower() for word in _WORD.findall(_normalize_whitespace(text))]
    words = [word for word in words if word not in _STOP_WORDS and len(word) >= 4]
    return [word for word, _ in Counter(words).most_common(top_k)]


def _read_markdown(path: Path) -> tuple[str, str]:
    content = path.read_text(encoding="utf-8", errors="replace")
    heading, separator, body = content.partition("\n\n")
    title = heading[2:].strip() if heading.startswith("# ") else path.stem.replace("_", " ").strip()
    body_text = body if separator else content
    return title, body_text


def _write_part_file(path: Path, metadata: dict[str, Any], documents: list[dict[str, Any]]) -> None:
    with tempfile.NamedTemporaryFile("w", encoding="utf-8", dir=path.parent, delete=False) as handle:
        temporary = Path(handle.name)
        handle.write("{\n")
        metadata_text = json.dumps(metadata, ensure_ascii=False, indent=2)
        metadata_lines = metadata_text.splitlines()
        handle.write('  "catalog_metadata": ' + metadata_lines[0] + "\n")
        for line in metadata_lines[1:]:
            handle.write("  " + line + "\n")
        handle.write("  ,\n")
        handle.write('  "documents": [\n')
        for index, document in enumerate(documents):
            handle.write("    {\n")
            handle.write(f'      "document_id": {json.dumps(document["document_id"], ensure_ascii=False)},\n')
            handle.write(f'      "file_path": {json.dumps(document["file_path"], ensure_ascii=False)},\n')
            handle.write(f'      "title": {json.dumps(document["title"], ensure_ascii=False)},\n')
            handle.write(f'      "summary": {json.dumps(document["summary"], ensure_ascii=False)},\n')
            handle.write(f'      "topics": {json.dumps(document["topics"], ensure_ascii=False)},\n')
            handle.write(f'      "keywords": {json.dumps(document["keywords"], ensure_ascii=False)}\n')
            handle.write("    }" + (",\n" if index < len(documents) - 1 else "\n"))
        handle.write("  ]\n")
        handle.write("}\n")
    os.replace(temporary, path)


def _existing_part_files(output_dir: Path) -> list[tuple[int, Path]]:
    """Return existing part files ordered by part number."""
    parts: list[tuple[int, Path]] = []
    for path in output_dir.glob("corpus_catalog_part_*.json"):
        match = _PART_FILE.fullmatch(path.name)
        if not match:
            continue
        parts.append((int(match.group(1)), path))
    return sorted(parts, key=lambda item: item[0])


def _load_existing_catalog_state(output_dir: Path) -> tuple[list[str], int, int, list[str]]:
    """Collect existing file paths, largest document ID, and part names."""
    existing_paths: set[str] = set()
    max_document_id = 0
    max_part_number = 0
    part_names: list[str] = []
    for part_number, path in _existing_part_files(output_dir):
        max_part_number = max(max_part_number, part_number)
        part_names.append(path.name)
        data = json.loads(path.read_text(encoding="utf-8"))
        documents = data.get("documents")
        if not isinstance(documents, list):
            continue
        for document in documents:
            if not isinstance(document, dict):
                continue
            file_path = document.get("file_path")
            if isinstance(file_path, str) and file_path:
                existing_paths.add(file_path)
            document_id = document.get("document_id")
            if isinstance(document_id, int) and not isinstance(document_id, bool):
                max_document_id = max(max_document_id, document_id)
    return sorted(existing_paths), max_document_id, max_part_number, part_names


def build_corpus_catalog(
    prepared_dir: Path = DEFAULT_PREPARED_DIR,
    output_dir: Path = DEFAULT_OUTPUT_DIR,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    force: bool = False,
) -> int:
    """Create corpus catalog part files, resuming from existing parts by default."""
    if chunk_size < 1:
        raise ValueError("chunk_size must be a positive integer")
    prepared_dir = prepared_dir.expanduser().resolve()
    output_dir = output_dir.expanduser().resolve()
    if not prepared_dir.is_dir():
        raise NotADirectoryError(f"Prepared corpus directory does not exist: {prepared_dir}")

    files = sorted(path for path in prepared_dir.rglob("*.md") if "corpus_catalog" not in path.parts)
    total_documents = len(files)
    if not files:
        raise FileNotFoundError(f"No Markdown files found in {prepared_dir}")

    output_dir.mkdir(parents=True, exist_ok=True)
    if force:
        for _, path in _existing_part_files(output_dir):
            path.unlink()
    existing_file_paths, max_document_id, max_part_number, existing_part_names = _load_existing_catalog_state(output_dir)
    existing_set = set(existing_file_paths)
    created_at = datetime.now(timezone.utc).isoformat()
    model_name = os.environ.get("ADK_MODEL", "none")
    remaining = [path for path in files if path.relative_to(prepared_dir).as_posix() not in existing_set]
    remaining_count = len(remaining)
    new_part_count = (remaining_count + chunk_size - 1) // chunk_size if remaining_count else 0
    final_part_count = max_part_number + new_part_count
    part_names: list[str] = list(existing_part_names)

    if not remaining:
        print("No new documents to catalog; existing parts are up to date.")

    for start in range(0, remaining_count, chunk_size):
        end = min(start + chunk_size, remaining_count)
        part_number = max_part_number + (start // chunk_size) + 1
        documents: list[dict[str, Any]] = []

        for index, file_path in enumerate(remaining[start:end], start=max_document_id + start + 1):
            title, body_text = _read_markdown(file_path)
            summary = _extractive_summary(body_text)
            documents.append({
                "document_id": index,
                "file_path": file_path.relative_to(prepared_dir).as_posix(),
                "title": title,
                "summary": summary,
                "topics": _top_terms(body_text, MAX_TOPICS),
                "keywords": _top_terms(body_text, MAX_KEYWORDS),
            })

        part_name = f"corpus_catalog_part_{part_number}.json"
        metadata = {
            "created_at_utc": created_at,
            "created_by": "AI assistant using Copilot SDK in VS Code",
            "model": model_name,
            "model_used_for_catalog_extraction": "none (deterministic extractive summarization; no LLM call)",
            "source_folder": str(prepared_dir),
            "schema_version": "1.0",
            "generation_method": {
                "title": "First Markdown heading (# ...), fallback to filename stem",
                "summary": (
                    "Extractive summary from body text only (best in-document sentence by token salience), "
                    "trimmed to <=240 chars with only original body words."
                ),
                "topics": "Top 4 frequent non-stopword tokens from body text",
                "keywords": "Top 8 frequent non-stopword tokens from body text",
            },
            "part_number": part_number,
            "part_count": final_part_count,
            "part_start_index": max_document_id + start,
            "part_end_index_exclusive": max_document_id + end,
            "part_document_count": len(documents),
            "split_chunk_size": chunk_size,
            "total_documents": total_documents,
            "file_name": part_name,
            "layout": "flat part files",
            "resume_mode": not force,
        }
        _write_part_file(output_dir / part_name, metadata, documents)
        part_names.append(part_name)
        print(f"Wrote {output_dir / part_name} ({len(documents)} documents)")

    index = {
        "catalog_split_index": {
            "layout": "flat part files",
            "root": str(output_dir),
            "chunk_size": chunk_size,
            "part_count": len(part_names),
            "total_documents": total_documents,
            "parts": part_names,
            "resume_mode": not force,
        }
    }
    (output_dir / "corpus_catalog_index.json").write_text(
        json.dumps(index, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return len(existing_set) + remaining_count


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--prepared-dir",
        type=Path,
        default=DEFAULT_PREPARED_DIR,
        help="Folder containing prepared Markdown corpus documents",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="Folder where corpus_catalog_part_X.json files are written",
    )
    parser.add_argument(
        "--chunk-size",
        type=int,
        default=DEFAULT_CHUNK_SIZE,
        help="Maximum number of documents per catalog part file",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Overwrite existing catalog parts instead of resuming from the next documents",
    )
    args = parser.parse_args()
    count = build_corpus_catalog(args.prepared_dir, args.output_dir, args.chunk_size, args.force)
    print(f"Cataloged {count} documents into {args.output_dir}")


if __name__ == "__main__":
    main()
