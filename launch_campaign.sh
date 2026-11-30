#!/bin/sh

set -eu

PROJECT_ROOT=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
cd "$PROJECT_ROOT"

if [ ! -f .env ]; then
    printf 'Missing .env. Create it from .env_example before running a campaign.\n' >&2
    exit 1
fi

PYTHON="$PROJECT_ROOT/.venv_rag_hotpotqa/bin/python"
if [ ! -x "$PYTHON" ]; then
    printf 'Python environment not found at %s. Run uv sync first.\n' "$PYTHON" >&2
    exit 1
fi

set -a
. ./.env
set +a
export PYTHONPATH="$PROJECT_ROOT/src"
exec "$PYTHON" evaluation/launch_campaign.py "$@"
