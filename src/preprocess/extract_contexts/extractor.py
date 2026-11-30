"""Parse generated question Markdown and write unique context documents."""

import hashlib
import re
from pathlib import Path

from preprocess.paths import resolve_folder

# These delimiters are produced by record_to_markdown in the first pipeline step.
CONTEXT_MARKER = "\n## Context\n\n"
DOCUMENT_HEADING = re.compile(r"(?m)^### (.*)\n\n")


def parse_contexts(markdown: str) -> list[tuple[str, str]]:
    """Return each context title and body from one generated question record.

    This parser intentionally accepts the exact Markdown format emitted by the
    Parquet converter rather than attempting to handle arbitrary Markdown.
    """
    # Step 1: Ignore the question and locate the context section.
    _, marker, context = markdown.partition(CONTEXT_MARKER)
    if not marker:
        raise ValueError("Missing context section")
    if not context.strip():
        return []

    # Step 2: Find context titles and reject input that does not match our format.
    headings = list(DOCUMENT_HEADING.finditer(context))
    if not headings or headings[0].start() != 0:
        raise ValueError("Invalid context document heading")
    # Step 3: Keep the exact text between successive headings.
    documents = []
    for index, heading in enumerate(headings):
        end = headings[index + 1].start() if index + 1 < len(headings) else len(context)
        body = context[heading.end():end]
        if not body.endswith("\n\n"):
            raise ValueError(f"Invalid separator after context document {heading.group(1)!r}")
        documents.append((heading.group(1), body[:-2]))
    return documents


def _extract_files(sources: list[Path], output_dir: Path) -> int:
    """Write the unique context documents of the given files into output_dir."""
    seen: set[str] = set()
    for source in sources:
        with source.open(encoding="utf-8", newline="") as file:
            markdown = file.read()
        try:
            documents = parse_contexts(markdown)
        except ValueError as exc:
            raise ValueError(f"{source}: {exc}") from exc
        # Hash each complete output so identical title-and-text pairs match.
        for title, body in documents:
            content = f"# {title}\n\n{body}\n"
            digest = hashlib.sha256(content.encode("utf-8")).hexdigest()
            if digest in seen:
                continue
            # Spread files across folders and never overwrite conflicting content.
            destination = output_dir / digest[:2] / f"{digest}.md"
            destination.parent.mkdir(parents=True, exist_ok=True)
            try:
                with destination.open("x", encoding="utf-8", newline="") as file:
                    file.write(content)
            except FileExistsError:
                with destination.open(encoding="utf-8", newline="") as file:
                    if file.read() != content:
                        raise ValueError(f"Existing output differs from expected content: {destination}")
            seen.add(digest)
    return len(seen)


def extract_corpus(input_dir: Path, output_dir: Path, folder: str | None = None) -> int:
    """Write each unique title-and-text pair once per folder and return the total.

    Files are keyed by the SHA-256 digest of their complete UTF-8 Markdown
    content. Each input sub-folder (for example validation) gets a matching
    sub-folder in output_dir; when folder is given, only that one is processed.
    Existing identical files are reused; conflicting files are errors.
    """
    # Step 1: Check the folders; overlapping them could mix inputs with outputs.
    input_dir = Path(input_dir).resolve()
    output_dir = Path(output_dir).resolve()
    if not input_dir.is_dir():
        raise NotADirectoryError(f"Markdown input directory does not exist: {input_dir}")
    if input_dir == output_dir or input_dir in output_dir.parents or output_dir in input_dir.parents:
        raise ValueError("Input and output directories must not overlap")

    # Step 2: Group the question files by top-level folder; loose files stay at the root.
    resolve_folder(input_dir, folder)
    if folder is not None:
        groups = {folder: sorted((input_dir / folder).rglob("*.md"))}
    else:
        groups = {
            child.name: sorted(child.rglob("*.md"))
            for child in sorted(input_dir.iterdir()) if child.is_dir()
        }
        groups[""] = sorted(input_dir.glob("*.md"))
    # Step 3: An empty input is likely a wrong path, so report it explicitly.
    if not any(groups.values()):
        raise FileNotFoundError(f"No Markdown files found in {input_dir / (folder or '')}")
    return sum(
        _extract_files(sources, output_dir / name) for name, sources in groups.items() if sources
    )
