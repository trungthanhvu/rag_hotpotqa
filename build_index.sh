#!/bin/sh

set -eu

# Use project-relative paths even when the script is called from elsewhere.
PROJECT_ROOT=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
cd "$PROJECT_ROOT"

if [ ! -f .env ]; then
    printf 'Missing .env. Create it from .env_example before building the index.\n' >&2
    exit 1
fi
command -v uv >/dev/null 2>&1 || {
    printf 'uv is required but was not found on PATH.\n' >&2
    exit 1
}

# Use the project environment, then pass index settings and path options to uv.
export UV_PROJECT_ENVIRONMENT="$PROJECT_ROOT/.venv_rag_hotpotqa"
export UV_ISOLATED=0 UV_NO_PROJECT=0
export PYTHONPATH=src
exec uv run --env-file .env python -m harness.semantic_tools.index_markdown "$@"
