"""Build a local semantic-search index from prepared Markdown documents.

Run from the project root with:
``./build_index.sh``.

Each JSON file stores one passage alongside its vector. A manifest records
the model, vector dimensions, and passage count needed to search the index.
"""

import argparse
import json
import shutil
import tempfile
import time
from collections import deque
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from itertools import batched
from pathlib import Path

import numpy as np

from .chunk import MAX_CHUNK_CHARACTERS, _split_long_paragraph
from .settings import EmbeddingResult, Settings, embed_texts_with_usage

MANIFEST_NAME = "manifest.json"


@dataclass(frozen=True)
class Chunk:
    """One searchable passage and the source information needed for citations."""

    chunk_id: str
    text: str
    metadata: dict[str, str | int]


def find_markdown_files(corpus_directory: Path) -> list[Path]:
    """Find Markdown documents in a stable order and reject a missing corpus."""
    corpus_directory = corpus_directory.resolve()
    if not corpus_directory.is_dir():
        raise NotADirectoryError(f"Prepared corpus directory not found: {corpus_directory}")

    files = sorted(path for path in corpus_directory.rglob("*.md") if path.is_file())
    if not files:
        raise FileNotFoundError(f"No Markdown files found in {corpus_directory}")
    return files


def chunks_from_markdown(path: Path, corpus_directory: Path) -> list[Chunk]:
    """Turn one prepared context file into title-aware paragraph chunks."""
    # Step 1: Resolve the source and verify it is inside the chosen corpus.
    path = path.resolve()
    corpus_directory = corpus_directory.resolve()
    if not path.is_relative_to(corpus_directory):
        raise ValueError(f"Document is outside the prepared corpus: {path}")

    # Step 2: Read the title and body produced by the context-extraction step.
    content = path.read_text(encoding="utf-8")
    heading, separator, body = content.partition("\n\n")
    if not separator or not heading.startswith("# ") or not heading[2:].strip():
        raise ValueError(f"Invalid prepared context document: {path}")

    title = heading[2:].strip()
    document_id = path.relative_to(corpus_directory).as_posix()
    paragraphs = [paragraph.strip() for paragraph in body.split("\n\n") if paragraph.strip()]
    chunks: list[Chunk] = []

    # Step 3: Split long paragraphs and keep source information for citations.
    for paragraph_number, paragraph in enumerate(paragraphs, start=1):
        for piece_number, piece in enumerate(_split_long_paragraph(paragraph), start=1):
            chunk_id = f"{document_id}#p{paragraph_number}-c{piece_number}"
            chunks.append(
                Chunk(
                    chunk_id=chunk_id,
                    text=f"{title}\n\n{piece}",
                    metadata={
                        "source": document_id,
                        "title": title,
                        "paragraph": paragraph_number,
                        "piece": piece_number,
                    },
                )
            )
    return chunks


def _all_chunks(files: list[Path], corpus_directory: Path):
    """Yield chunks in file order without holding the whole corpus in memory."""
    for path in files:
        yield from chunks_from_markdown(path, corpus_directory)


def _validate_existing_index(index_directory: Path) -> None:
    """Do not replace a directory that is not exclusively a generated index."""
    if not index_directory.exists():
        return
    if not index_directory.is_dir():
        raise NotADirectoryError(f"Semantic index path is not a directory: {index_directory}")
    manifest_path = index_directory / MANIFEST_NAME
    if not manifest_path.is_file():
        raise ValueError(f"Refusing to replace a directory without an index manifest: {index_directory}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if not isinstance(manifest, dict) or manifest.get("format_version") not in (2, 3):
        raise ValueError(f"Refusing to replace an unrecognized index: {index_directory}")
    version = manifest["format_version"]
    count_key = "batch_count" if version == 2 else "chunk_count"
    count = manifest.get(count_key)
    if isinstance(count, bool) or not isinstance(count, int) or count < 1:
        raise ValueError(f"Refusing to replace an unrecognized index: {index_directory}")
    prefix = "batch" if version == 2 else "vector"
    expected = {MANIFEST_NAME} | {
        f"{prefix}-{number:08d}.json" for number in range(1, count + 1)
    }
    if {entry.name for entry in index_directory.iterdir()} != expected:
        raise ValueError(f"Refusing to replace an index with missing or extra files: {index_directory}")


def _write_index(
    files: list[Path],
    corpus_directory: Path,
    index_directory: Path,
    settings: Settings,
    started_at: float,
) -> int:
    """Write directly to the destination, restoring the old index on failure."""
    index_directory = index_directory.resolve()
    _validate_existing_index(index_directory)
    index_directory.parent.mkdir(parents=True, exist_ok=True)
    backup_directory: Path | None = None
    backup: Path | None = None
    created_index = False
    complete = False
    chunk_count = 0
    number_tokens_embedded: int | None = 0
    dimensions: int | None = None

    try:
        # Move the old index aside before writing, so it can be restored on failure.
        if index_directory.exists():
            backup_directory = Path(tempfile.mkdtemp(prefix=".index-backup-", dir=index_directory.parent))
            backup = backup_directory / index_directory.name
            index_directory.rename(backup)
        index_directory.mkdir()
        created_index = True

        # Run bounded requests; write individual vectors in source order.
        pending: deque[tuple[list[Chunk], Future[EmbeddingResult]]] = deque()
        with ThreadPoolExecutor(max_workers=settings.embedding_workers) as executor:
            for chunks in batched(_all_chunks(files, corpus_directory), settings.embedding_batch_size):
                batch = list(chunks)
                future = executor.submit(embed_texts_with_usage, [chunk.text for chunk in batch], settings)
                pending.append((batch, future))
                if len(pending) < settings.embedding_workers:
                    continue
                batch, future = pending.popleft()
                result = future.result()
                chunk_count, dimensions = _index_batch(batch, result.vectors, index_directory, chunk_count, dimensions)
                number_tokens_embedded = _sum_tokens(number_tokens_embedded, result.number_tokens_embedded)

            while pending:
                batch, future = pending.popleft()
                result = future.result()
                chunk_count, dimensions = _index_batch(batch, result.vectors, index_directory, chunk_count, dimensions)
                number_tokens_embedded = _sum_tokens(number_tokens_embedded, result.number_tokens_embedded)

        if not chunk_count or dimensions is None:
            raise ValueError(f"No non-empty paragraphs found in {corpus_directory}")

        # Publish the manifest only after every vector has been written.
        manifest = {
            "format_version": 3,
            "embedding_model": settings.embedding_model,
            "document_count": len(files),
            "chunk_count": chunk_count,
            "embedding_dimensions": dimensions,
            "number_tokens_embedded": number_tokens_embedded,
            "indexing_latency_seconds": time.perf_counter() - started_at,
        }
        (index_directory / MANIFEST_NAME).write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )

        complete = True
        return chunk_count
    finally:
        if not complete:
            # Discard partial output and restore the old index after a failed build.
            if created_index:
                shutil.rmtree(index_directory)
            if backup is not None and backup.exists():
                backup.rename(index_directory)
        if backup_directory is not None:
            shutil.rmtree(backup_directory)


def _sum_tokens(total: int | None, count: int | None) -> int | None:
    if total is None or count is None:
        return None
    return total + count


def _index_batch(
    batch: list[Chunk],
    embeddings: list[list[float]],
    index_directory: Path,
    current_count: int,
    dimensions: int | None,
) -> tuple[int, int]:
    """Validate a batch and save each vector and passage in its own JSON file."""
    # Step 1: Validate one comparable vector per passage.
    matrix = np.asarray(embeddings, dtype=np.float32)
    if matrix.ndim != 2 or matrix.shape[0] != len(batch):
        raise ValueError("Ollama returned embeddings with an invalid shape")
    if not np.isfinite(matrix).all():
        raise ValueError("Ollama returned an embedding containing a non-finite value")
    if dimensions is not None and matrix.shape[1] != dimensions:
        raise ValueError("Ollama returned embeddings with inconsistent dimensions")
    if np.any(np.linalg.norm(matrix, axis=1) == 0):
        raise ValueError("Ollama returned a zero-length embedding")

    # Step 2: Store each vector with the text and source needed for retrieval.
    for number, (chunk, embedding) in enumerate(zip(batch, embeddings, strict=True), start=current_count + 1):
        record = {
            "chunk_id": chunk.chunk_id,
            "text": chunk.text,
            "metadata": chunk.metadata,
            "embedding": embedding,
        }
        (index_directory / f"vector-{number:08d}.json").write_text(
            json.dumps(record, ensure_ascii=False, allow_nan=False, separators=(",", ":")) + "\n",
            encoding="utf-8",
        )
    return current_count + len(batch), int(matrix.shape[1])


def build_semantic_index(
    corpus_directory: Path | None = None,
    index_directory: Path | None = None,
    settings: Settings | None = None,
    folder: str | None = None,
) -> int:
    """Build an index of all documents or one named subfolder of the corpus."""
    started_at = time.perf_counter()
    settings = settings or Settings.from_environment()
    corpus_directory = Path(corpus_directory or settings.corpus_directory).resolve()
    index_directory = Path(index_directory or settings.index_directory).resolve()
    if (
        corpus_directory == index_directory
        or corpus_directory in index_directory.parents
        or index_directory in corpus_directory.parents
    ):
        raise ValueError("The semantic index and source corpus must not overlap")

    # Find documents, then build the index without modifying the source corpus.
    if folder is not None:
        if not folder or folder in (".", "..") or "/" in folder or "\\" in folder:
            raise ValueError(f"folder must be a single folder name, not {folder!r}")
        search_directory = corpus_directory / folder
        if not search_directory.resolve().is_relative_to(corpus_directory):
            raise ValueError(f"Folder is outside the prepared corpus: {search_directory}")
    else:
        search_directory = corpus_directory
    files = find_markdown_files(search_directory)
    count = _write_index(files, corpus_directory, index_directory, settings, started_at)
    print(f"Indexed {len(files)} documents into {count} passages: {index_directory}")
    return count


def main() -> None:
    """Read optional paths and build an index from the prepared corpus."""
    settings = Settings.from_environment()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "positional_folder", nargs="?", metavar="folder",
        help="Subfolder to index (positional alternative to --folder)",
    )
    parser.add_argument("--folder", help="Index only this subfolder of the prepared corpus (default: all)")
    parser.add_argument("--corpus-dir", type=Path, default=settings.corpus_directory)
    parser.add_argument("--index-dir", type=Path, default=settings.index_directory)
    args = parser.parse_args()
    if args.folder is not None and args.positional_folder is not None:
        parser.error("specify the folder either positionally or with --folder, not both")
    folder = args.folder if args.folder is not None else args.positional_folder
    build_semantic_index(args.corpus_dir, args.index_dir, settings, folder=folder)


if __name__ == "__main__":
    main()
