"""Retrieve the most relevant passages from the JSON semantic index."""

import heapq
import json
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from .index_markdown import MANIFEST_NAME
from .settings import DEFAULT_TOP_K, Settings, embed_texts

_INDEX_CACHE_LOCK = threading.Lock()


@dataclass(frozen=True)
class _SemanticIndexCache:
    """In-memory normalized vectors and records for repeated retrieval."""

    signature: tuple[Any, ...]
    matrix: np.ndarray
    records: tuple[dict[str, Any], ...]


_INDEX_CACHE: dict[str, _SemanticIndexCache] = {}


def _read_manifest(index_directory: Path) -> dict[str, Any]:
    """Validate metadata for the JSON index before opening its files."""
    manifest_path = index_directory / MANIFEST_NAME
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Semantic index manifest not found: {manifest_path}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if not isinstance(manifest, dict) or manifest.get("format_version") not in (2, 3):
        raise ValueError(f"Unsupported semantic index format in {manifest_path}; rebuild the index")
    if not isinstance(manifest.get("embedding_model"), str) or not manifest["embedding_model"]:
        raise ValueError("Embedding model is missing from semantic index manifest")
    keys = ("chunk_count", "embedding_dimensions")
    if manifest["format_version"] == 2:
        keys += ("batch_count",)
    for key in keys:
        value = manifest.get(key)
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            raise ValueError(f"Invalid {key} in semantic index manifest")
    return manifest


def _manifest_signature(index_directory: Path, manifest: dict[str, Any]) -> tuple[Any, ...]:
    """Build a signature that changes when the index is rebuilt."""
    manifest_path = index_directory / MANIFEST_NAME
    manifest_stat = manifest_path.stat()
    return (
        str(index_directory),
        manifest.get("format_version"),
        manifest.get("embedding_model"),
        manifest.get("embedding_dimensions"),
        manifest.get("chunk_count"),
        manifest.get("batch_count"),
        manifest_stat.st_mtime_ns,
        manifest_stat.st_size,
    )


def _load_records(index_directory: Path, manifest: dict[str, Any]) -> list[dict[str, Any]]:
    """Read and validate all vector records before caching."""
    dimensions = manifest["embedding_dimensions"]
    records: list[dict[str, Any]] = []
    legacy = manifest["format_version"] == 2
    prefix = "batch" if legacy else "vector"
    file_count = manifest["batch_count"] if legacy else manifest["chunk_count"]
    for number in range(1, file_count + 1):
        batch_path = index_directory / f"{prefix}-{number:08d}.json"
        data = json.loads(batch_path.read_text(encoding="utf-8"))
        batch_records = data if legacy else [data]
        if not isinstance(batch_records, list) or not batch_records:
            raise ValueError(f"Invalid or empty index batch: {batch_path}")
        for record in batch_records:
            if (
                not isinstance(record, dict)
                or not isinstance(record.get("chunk_id"), str)
                or not isinstance(record.get("text"), str)
                or not isinstance(record.get("metadata"), dict)
            ):
                raise ValueError(f"Invalid passage in index batch: {batch_path}")
            vector = record.get("embedding")
            if (
                not isinstance(vector, list)
                or len(vector) != dimensions
                or any(isinstance(v, bool) or not isinstance(v, (int, float)) for v in vector)
            ):
                raise ValueError(f"Invalid embedding in index batch: {batch_path}")
            records.append(record)
    if len(records) != manifest["chunk_count"]:
        raise ValueError("Passage count does not match the semantic index manifest")
    return records


def _build_index_cache(index_directory: Path, manifest: dict[str, Any]) -> _SemanticIndexCache:
    """Build a normalized matrix once so queries avoid repeated disk scans."""
    records = _load_records(index_directory, manifest)
    vectors = [record["embedding"] for record in records]
    matrix = np.asarray(vectors, dtype=np.float32)
    norms = np.linalg.norm(matrix, axis=1)
    if not np.isfinite(matrix).all() or not np.isfinite(norms).all() or np.any(norms == 0):
        raise ValueError("Invalid or zero-length embedding in semantic index")
    matrix = matrix / norms[:, None]
    compact_records = tuple({
        "chunk_id": record["chunk_id"],
        "text": record["text"],
        "metadata": record["metadata"],
    } for record in records)
    return _SemanticIndexCache(
        signature=_manifest_signature(index_directory, manifest),
        matrix=matrix,
        records=compact_records,
    )


def _index_cache(index_directory: Path, manifest: dict[str, Any]) -> _SemanticIndexCache:
    """Load or reuse cached index vectors for this index directory."""
    key = str(index_directory)
    signature = _manifest_signature(index_directory, manifest)
    with _INDEX_CACHE_LOCK:
        cached = _INDEX_CACHE.get(key)
        if cached and cached.signature == signature:
            return cached
        cache = _build_index_cache(index_directory, manifest)
        _INDEX_CACHE[key] = cache
    return cache


def _rank_batches(
    index_directory: Path,
    manifest: dict[str, Any],
    query_vector: list[float],
    top_k: int,
) -> list[dict[str, Any]]:
    """Rank cached normalized vectors and keep only the best passages."""
    dimensions = manifest["embedding_dimensions"]
    query = np.asarray(query_vector, dtype=np.float32)
    if query.ndim != 1 or query.size != dimensions or not np.isfinite(query).all():
        raise ValueError("Query and document embeddings have different or invalid dimensions")
    query_norm = np.linalg.norm(query)
    if not np.isfinite(query_norm) or query_norm == 0:
        raise ValueError("Cannot compare an invalid or zero-length query embedding")
    query /= query_norm

    cache = _index_cache(index_directory, manifest)
    scores = cache.matrix @ query
    candidates: list[tuple[float, int, dict[str, Any]]] = []
    # A heap bounds memory to top_k and preserves input order on tied scores.
    for number, (record, score) in enumerate(zip(cache.records, scores, strict=True), start=1):
        result = {
            "chunk_id": record["chunk_id"],
            "text": record["text"],
            "metadata": dict(record["metadata"]),
            "score": float(score),
        }
        candidate = (float(score), -number, result)
        if len(candidates) < top_k:
            heapq.heappush(candidates, candidate)
        elif candidate[:2] > candidates[0][:2]:
            heapq.heapreplace(candidates, candidate)
    return [result for _, _, result in sorted(candidates, key=lambda item: item[:2], reverse=True)]


def semantic_search(query: str, top_k: int | str = DEFAULT_TOP_K) -> list[dict[str, Any]]:
    """Find relevant passages by multilingual embedding similarity.

    Each result includes passage text, a similarity score, and metadata with
    the source path and title. Indexing and querying use the same Ollama model.
    top_k accepts an integer or decimal string between 1 and 50.
    """
    if not isinstance(query, str) or not query.strip():
        raise ValueError("Query must be a non-empty string")
    # Some models send an integer tool argument as a JSON string.
    if isinstance(top_k, str) and top_k.isascii() and top_k.isdecimal():
        top_k = int(top_k)
    if isinstance(top_k, bool) or not isinstance(top_k, int) or not 1 <= top_k <= 50:
        raise ValueError(f"top_k must be an integer between 1 and 50, got {top_k!r}")

    # Step 1: Validate the index and ensure the query uses its embedding model.
    settings = Settings.from_environment()
    index_directory = settings.index_directory.resolve()
    manifest = _read_manifest(index_directory)
    if manifest["embedding_model"] != settings.embedding_model:
        raise ValueError(
            f"Index uses {manifest['embedding_model']!r}, but settings specify "
            f"{settings.embedding_model!r}. Rebuild the index or use the matching "
            "EMBEDDING_MODEL."
        )

    # Step 2: Embed the question, then rank passages by cosine similarity.
    query_vector = embed_texts([query.strip()], settings)[0]
    return _rank_batches(index_directory, manifest, query_vector, top_k)
