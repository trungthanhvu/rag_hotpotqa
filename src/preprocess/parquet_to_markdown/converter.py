"""Validate HotpotQA Parquet records and render them as Markdown documents."""

from pathlib import Path
from typing import Any

import pyarrow.parquet as pq

from preprocess.paths import resolve_folder

REQUIRED_FIELDS = ("id", "question", "answer", "type", "level", "supporting_facts", "context")


def _strings(value: Any, field: str) -> list[str]:
    """Validate a list from a parquet record before using it as text."""
    if not isinstance(value, list) or not all(isinstance(item, str) for item in value):
        raise ValueError(f"{field} must be a list of strings")
    return value


def record_to_markdown(record: dict[str, Any]) -> str:
    """Render one HotpotQA record, retaining its metadata and context passages.

    The original sentence strings are joined as provided; this preserves the
    spacing and order encoded by the Parquet dataset.
    """
    # Step 1: Check required columns and scalar values, including unlabeled test rows.
    for field in REQUIRED_FIELDS:
        if field not in record:
            raise ValueError(f"Missing required field: {field}")
    for field in ("id", "question"):
        if not isinstance(record[field], str):
            raise ValueError(f"{field} must be a string")
    for field in ("answer", "type", "level"):
        if record[field] is not None and not isinstance(record[field], str):
            raise ValueError(f"{field} must be a string or null")

    # Step 2: Match each supporting-fact title to its original sentence ID.
    facts = record["supporting_facts"]
    if not isinstance(facts, dict):
        raise ValueError("supporting_facts must be a struct")
    fact_titles = _strings(facts.get("title"), "supporting_facts.title")
    sentence_ids = facts.get("sent_id")
    if not isinstance(sentence_ids, list) or not all(
        isinstance(item, int) and not isinstance(item, bool) for item in sentence_ids
    ):
        raise ValueError("supporting_facts.sent_id must be a list of integers")
    if len(fact_titles) != len(sentence_ids):
        raise ValueError("supporting_facts titles and sentence IDs must have equal lengths")

    # Step 3: Match each context title to its list of sentences.
    context = record["context"]
    if not isinstance(context, dict):
        raise ValueError("context must be a struct")
    titles = _strings(context.get("title"), "context.title")
    sentences = context.get("sentences")
    if not isinstance(sentences, list) or len(titles) != len(sentences):
        raise ValueError("context titles and sentence lists must have equal lengths")

    # Step 4: Write the question, metadata, answer, and supporting facts.
    lines = [
        f"# {record['question']}",
        "",
        f"**ID:** {record['id']}",
        f"**Type:** {record['type'] if record['type'] is not None else '*Not provided*'}",
        f"**Level:** {record['level'] if record['level'] is not None else '*Not provided*'}",
        "",
        "## Answer",
        "",
        record["answer"] if record["answer"] is not None else "*Not provided*",
        "",
        "## Supporting facts",
        "",
    ]
    lines.extend(
        f"- {title} (sentence {sentence_id})"
        for title, sentence_id in zip(fact_titles, sentence_ids)
    )
    if not fact_titles:
        lines.append("*None provided*")
    # Step 5: Join the original sentences without adding spaces and append contexts.
    lines.extend(["", "## Context", ""])
    for title, article_sentences in zip(titles, sentences):
        article_sentences = _strings(article_sentences, "context.sentences")
        lines.extend([f"### {title}", "", "".join(article_sentences), ""])
    return "\n".join(lines) + "\n"


def convert_parquet(parquet_path: Path, output_dir: Path, batch_size: int = 1024) -> int:
    """Stream one Parquet shard into numbered Markdown files.

    Returns the number of records written. The row number is local to this
    shard, so separate shards are written to separate output directories.
    """
    # Step 1: Check the batch size and the columns in the parquet file.
    if batch_size <= 0:
        raise ValueError("batch_size must be positive")
    parquet_path = Path(parquet_path)
    output_dir = Path(output_dir)
    parquet = pq.ParquetFile(parquet_path)
    missing = set(REQUIRED_FIELDS) - set(parquet.schema_arrow.names)
    if missing:
        raise ValueError(f"{parquet_path}: missing required columns: {', '.join(sorted(missing))}")

    # Step 2: Read small batches so the full parquet file does not need to fit in memory.
    output_dir.mkdir(parents=True, exist_ok=True)
    count = 0
    for batch in parquet.iter_batches(batch_size=batch_size, columns=list(REQUIRED_FIELDS)):
        for record in batch.to_pylist():
            try:
                markdown = record_to_markdown(record)
            except ValueError as exc:
                raise ValueError(f"{parquet_path}: row {count}: {exc}") from exc
            # Step 3: Use the row number as a stable filename within this shard.
            (output_dir / f"{count:06d}.md").write_text(markdown, encoding="utf-8")
            count += 1
    return count


def convert_corpus(
    input_dir: Path, output_dir: Path, batch_size: int = 1024, folder: str | None = None
) -> int:
    """Convert Parquet shards, preserving their folder and shard path.

    When folder is given, only input_dir/folder is converted, into
    output_dir/folder. Returns the total number of question documents written.
    """
    # Step 1: Locate parquet shards under the input folder (or the chosen sub-folder).
    input_dir = Path(input_dir)
    output_dir = Path(output_dir)
    if not input_dir.is_dir():
        raise NotADirectoryError(f"Parquet input directory does not exist: {input_dir}")
    search_dir = resolve_folder(input_dir, folder)
    files = sorted(search_dir.rglob("*.parquet"))
    if not files:
        raise FileNotFoundError(f"No parquet files found in {search_dir}")
    # Step 2: Convert each shard into its own folder and add its row count.
    total = 0
    for parquet_path in files:
        relative = parquet_path.relative_to(input_dir).with_suffix("")
        total += convert_parquet(parquet_path, output_dir / relative, batch_size)
    return total
