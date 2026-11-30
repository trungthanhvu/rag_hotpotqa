#!/bin/sh

set -eu

# Always use project-relative paths, even when called from another directory.
PROJECT_ROOT=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
cd "$PROJECT_ROOT"

# Select a preset when provided; otherwise AGENT_CONFIG or the default applies.
if [ "$#" -gt 1 ]; then
    printf 'Usage: %s [lexical_only|semantic_only|lexical_semantic]\n' "$0" >&2
    exit 2
fi
case "${1:-}" in
    ""|lexical_only|semantic_only|lexical_semantic) ;;
    -h|--help)
        printf 'Usage: %s [lexical_only|semantic_only|lexical_semantic]\n' "$0"
        exit 0
        ;;
    *)
        printf 'Unknown mode: %s. Use lexical_only, semantic_only or lexical_semantic.\n' "$1" >&2
        exit 2
        ;;
esac

if [ ! -f .env ]; then
    printf 'Missing .env. Create it from .env_example and configure OLLAMA_MODELS.\n' >&2
    exit 1
fi

# Step 1: Load settings for Ollama and the agent from the local configuration.
set -a
. ./.env
set +a

# A command-line preset takes precedence over AGENT_CONFIG in .env.
if [ "$#" -eq 1 ]; then
    export AGENT_CONFIG="$PROJECT_ROOT/src/harness/configs/$1.yaml"
fi

# Step 2: Check required command-line tools before starting any services.
command -v ollama >/dev/null 2>&1 || {
    printf 'Ollama is required but was not found on PATH.\n' >&2
    exit 1
}
command -v uv >/dev/null 2>&1 || {
    printf 'uv is required but was not found on PATH.\n' >&2
    exit 1
}

OLLAMA_PID=
cleanup() {
    # Stop only the server started by this script; preserve a pre-existing server.
    if [ -n "$OLLAMA_PID" ]; then
        kill "$OLLAMA_PID" 2>/dev/null || :
        wait "$OLLAMA_PID" 2>/dev/null || :
    fi
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

if ! ollama list >/dev/null 2>&1; then
    # Step 3: Start Ollama only when no responsive server is already available.
    printf 'Starting Ollama with model store: %s\n' "${OLLAMA_MODELS:-default}"
    ollama serve &
    OLLAMA_PID=$!

    # Wait until Ollama is responsive before starting the agent.
    attempt=0
    while [ "$attempt" -lt 30 ]; do
        if ollama list >/dev/null 2>&1; then
            break
        fi
        if ! kill -0 "$OLLAMA_PID" 2>/dev/null; then
            printf 'Ollama server stopped before becoming ready.\n' >&2
            exit 1
        fi
        sleep 1
        attempt=$((attempt + 1))
    done

    if ! ollama list >/dev/null 2>&1; then
        printf 'Ollama server did not become ready within 30 seconds.\n' >&2
        exit 1
    fi
fi

# Step 4: Always run ADK in this project's virtual environment.
export UV_PROJECT_ENVIRONMENT="$PROJECT_ROOT/.venv_rag_hotpotqa"
export UV_ISOLATED=0 UV_NO_PROJECT=0
export PYTHONPATH=src
uv run adk run --in_memory src/harness
