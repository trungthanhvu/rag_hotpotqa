"""Settings and HTTP helpers shared by the semantic search tools."""

import json
import math
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

PROJECT_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_TOP_K = 5


def _cpu_worker_count() -> int:
    """Use one request worker per logical CPU, or ask for an explicit value."""
    count = os.cpu_count()
    if count is None or count < 1:
        raise ValueError("Cannot detect CPU count; set EMBEDDING_WORKERS to a positive integer")
    return count


@dataclass(frozen=True)
class Settings:
    """Configuration for local Ollama embeddings and the on-disk search index."""

    ollama_host: str
    embedding_model: str
    corpus_directory: Path
    index_directory: Path
    embedding_batch_size: int
    embedding_workers: int = field(default_factory=_cpu_worker_count)

    @classmethod
    def from_environment(cls) -> "Settings":
        """Create settings from environment variables, using project defaults."""
        # Resolve the Ollama address and model before reading index settings.
        host = os.environ.get("OLLAMA_HOST", "http://127.0.0.1:11434").rstrip("/")
        if not host.startswith(("http://", "https://")):
            host = f"http://{host}"
        if not host.split("://", maxsplit=1)[1]:
            raise ValueError("OLLAMA_HOST must include a host name")

        model = os.environ.get("EMBEDDING_MODEL", "bge-m3").strip()
        if not model:
            raise ValueError("EMBEDDING_MODEL must not be empty")

        # Batches control how many passages are sent to Ollama per request.
        batch_size_text = os.environ.get("EMBEDDING_BATCH_SIZE", "16")
        try:
            batch_size = int(batch_size_text)
        except ValueError as error:
            raise ValueError("EMBEDDING_BATCH_SIZE must be a positive integer") from error
        if batch_size < 1:
            raise ValueError("EMBEDDING_BATCH_SIZE must be a positive integer")

        # Auto selects one concurrent request per logical CPU; a number overrides it.
        worker_setting = os.environ.get("EMBEDDING_WORKERS", "auto")
        if worker_setting == "auto":
            workers = _cpu_worker_count()
        else:
            try:
                workers = int(worker_setting)
            except ValueError as error:
                raise ValueError("EMBEDDING_WORKERS must be 'auto' or a positive integer") from error
            if workers < 1:
                raise ValueError("EMBEDDING_WORKERS must be 'auto' or a positive integer")

        return cls(
            ollama_host=host,
            embedding_model=model,
            corpus_directory=Path(
                os.environ.get(
                    "PREPARED_CORPUS_DIR",
                    PROJECT_ROOT / "data/corpus/prepared",
                )
            ).expanduser(),
            index_directory=Path(
                os.environ.get(
                    "SEMANTIC_INDEX_DIR",
                    PROJECT_ROOT / "data/vector_store",
                )
            ).expanduser(),
            embedding_batch_size=batch_size,
            embedding_workers=workers,
        )


@dataclass(frozen=True)
class EmbeddingResult:
    vectors: list[list[float]]
    number_tokens_embedded: int | None


def embed_texts_with_usage(texts: list[str], settings: Settings) -> EmbeddingResult:
    """Generate vectors and report Ollama's input-token count when available."""
    if not texts:
        raise ValueError("texts must contain at least one string")

    # Ask Ollama to reject oversized inputs rather than silently truncating them.
    request = Request(
        f"{settings.ollama_host}/api/embed",
        data=json.dumps({
            "model": settings.embedding_model,
            "input": texts,
            "truncate": False,
        }).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )

    try:
        with urlopen(request, timeout=300) as response:
            result: Any = json.load(response)
    except HTTPError as error:
        detail = error.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"Ollama embedding request failed ({error.code}): {detail}") from error
    except URLError as error:
        raise RuntimeError(f"Unable to contact Ollama at {settings.ollama_host}: {error}") from error

    # Check the model returned one non-empty numerical vector per input.
    vectors = result.get("embeddings") if isinstance(result, dict) else None
    if not isinstance(vectors, list) or len(vectors) != len(texts):
        raise ValueError("Ollama returned an unexpected number of embeddings")
    parsed: list[list[float]] = []
    for vector in vectors:
        if not isinstance(vector, list) or not vector:
            raise ValueError("Ollama returned an empty or invalid embedding")
        if any(
            isinstance(value, bool) or not isinstance(value, (int, float))
            for value in vector
        ):
            raise ValueError("Ollama returned a non-numeric embedding")
        if any(not math.isfinite(value) for value in vector):
            raise ValueError("Ollama returned a non-finite embedding value")
        parsed.append([float(value) for value in vector])
    tokens = result.get("prompt_eval_count")
    if tokens is not None and (isinstance(tokens, bool) or not isinstance(tokens, int) or tokens < 0):
        raise ValueError("Ollama returned an invalid prompt_eval_count")
    return EmbeddingResult(vectors=parsed, number_tokens_embedded=tokens)


def embed_texts(texts: list[str], settings: Settings) -> list[list[float]]:
    """Generate vectors for a batch of strings using Ollama's local API."""
    return embed_texts_with_usage(texts, settings).vectors
