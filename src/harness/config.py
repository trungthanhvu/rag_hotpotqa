"""Load the retrieval mode from an agent YAML configuration file."""

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = PROJECT_ROOT / "src/harness/configs/lexical_only.yaml"
SearchMode = Literal["lexical", "semantic", "lexical_semantic"]
LEXICAL_TOOLS = {
    "key_word",
    "ranked_keyword_search",
    "read_catalog",
    "read_document",
    "rephrase_prompt",
    "similar_word",
    "cross_encoder_rerank",
}
SEMANTIC_TOOLS = {"semantic_search", "read_catalog", "cross_encoder_rerank"}

# A mode's prompt and tool list must always describe the same capabilities.
TOOLS_BY_MODE = {
    "lexical": LEXICAL_TOOLS,
    "semantic": SEMANTIC_TOOLS,
    "lexical_semantic": LEXICAL_TOOLS | SEMANTIC_TOOLS,
}


@dataclass(frozen=True)
class AgentConfig:
    """Settings shared by agent construction and retrieval controls."""

    description: str
    search_mode: SearchMode
    max_tool_calls: int
    tools: tuple[str, ...]


def load_config(config_path: str | Path | None = None) -> AgentConfig:
    """Read and validate a config path, resolving relative paths from the project."""
    # Step 1: Resolve the selected YAML file independently of the working directory.
    selected_path = config_path if config_path is not None else os.environ.get(
        "AGENT_CONFIG", str(DEFAULT_CONFIG)
    )
    path = Path(selected_path).expanduser()
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    try:
        with path.open(encoding="utf-8") as file:
            config = yaml.safe_load(file)
    except yaml.YAMLError as error:
        raise ValueError(f"Invalid YAML in agent config {path}: {error}") from error

    # Step 2: Check the fields before using their values.
    required = {"description", "search_mode", "max_tool_calls", "tools"}
    if not isinstance(config, dict):
        raise ValueError(f"Agent config {path} must be a mapping")
    missing = required - set(config)
    unknown = set(config) - required
    if missing or unknown:
        raise ValueError(f"Invalid agent config {path}: missing {missing}, unknown {unknown}")
    mode = config["search_mode"]
    if mode not in ("lexical", "semantic", "lexical_semantic"):
        raise ValueError(f"Invalid search_mode in {path}: expected lexical, semantic or lexical_semantic")
    if not isinstance(config["description"], str) or not config["description"].strip():
        raise ValueError(f"Invalid description in {path}: expected non-empty text")
    tool_names = config["tools"]
    if (not isinstance(tool_names, list)
            or not all(isinstance(name, str) for name in tool_names)
            or len(tool_names) != len(set(tool_names))):
        raise ValueError(f"Invalid tools in {path}: expected a list of unique tool names")
    # Step 3: Keep each mode's prompt and registered tools in agreement.
    selected = set(tool_names)
    expected_tools = TOOLS_BY_MODE[mode]
    if selected != expected_tools:
        raise ValueError(f"Invalid tools in {path}: {mode} mode requires {sorted(expected_tools)}")

    max_tool_calls = config["max_tool_calls"]
    if isinstance(max_tool_calls, bool) or not isinstance(max_tool_calls, int) or max_tool_calls < 1:
        raise ValueError(f"Invalid max_tool_calls in {path}: expected a positive integer")
    return AgentConfig(
        description=config["description"], search_mode=mode,
        max_tool_calls=max_tool_calls, tools=tuple(tool_names),
    )


def load_search_mode(config_path: str | Path | None = None) -> SearchMode:
    """Return the selected retrieval mode."""
    return load_config(config_path).search_mode
