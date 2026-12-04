"""Configure the ADK agent that answers questions from the local corpus."""

import os

from google.adk.agents import Agent
from google.adk.agents.llm_agent import ToolUnion
from google.adk.models.lite_llm import LiteLlm

from .citations import CitationGuard
from .config import load_config
from .controls import (
    ToolBudget,
    normalize_hybrid_arguments,
    normalize_read_arguments,
    report_lexical_input_error,
)
from .lexical_tools import (
    key_word,
    ranked_keyword_search,
    read_document,
    rephrase_prompt,
    similar_word,
)
from .reranker import DEFAULT_RERANK_TOP_K, cross_encoder_rerank
from .prompt import (
    LEXICAL_SEMANTIC_INSTRUCTIONS,
    LEXICAL_SEARCH_ONLY_INSTRUCTIONS,
    SEMANTIC_SEARCH_ONLY_INSTRUCTIONS,
)
from .semantic_tools.retrieve import semantic_search

# Step 1: Load the selected mode and expose only its prompt and tools.
config = load_config()
search_mode = config.search_mode
instructions = {
    "lexical": LEXICAL_SEARCH_ONLY_INSTRUCTIONS,
    "semantic": SEMANTIC_SEARCH_ONLY_INSTRUCTIONS,
    "lexical_semantic": LEXICAL_SEMANTIC_INSTRUCTIONS,
}
tool_registry: dict[str, ToolUnion] = {
    "key_word": key_word,
    "ranked_keyword_search": ranked_keyword_search,
    "read_document": read_document,
    "rephrase_prompt": rephrase_prompt,
    "similar_word": similar_word,
    "semantic_search": semantic_search,
    "cross_encoder_rerank": cross_encoder_rerank,
}
SYSTEM_INSTRUCTION = instructions[search_mode]
enabled_tool_names = tuple(config.tools)
tools: list[ToolUnion] = [tool_registry[name] for name in enabled_tool_names]
if "cross_encoder_rerank" in enabled_tool_names:
    SYSTEM_INSTRUCTION += (
        "\nYou may call cross_encoder_rerank to disambiguate multiple "
        f"plausible passages. Keep at most {DEFAULT_RERANK_TOP_K} top-ranked passages "
        "as context before final answering."
    )

# The prompt explains the budget; the callbacks enforce it for tool calls.
SYSTEM_INSTRUCTION += (
    f"\nYou have at most {config.max_tool_calls} tool calls per question. "
    "When the budget is exhausted, answer using the available evidence or say it is insufficient."
)
budget = ToolBudget(config.max_tool_calls)
citation_guard = CitationGuard()
before_tool_callbacks = [budget.before_tool]
if search_mode in ("lexical", "lexical_semantic"):
    before_tool_callbacks.append(normalize_hybrid_arguments)
before_tool_callbacks.append(normalize_read_arguments)

# Step 2: Select and validate the model using the LiteLLM Ollama adapter format.
model_name = os.environ.get("ADK_MODEL", "ollama_chat/llama3.1:8b")
if not model_name.startswith("ollama_chat/") or not model_name.removeprefix("ollama_chat/"):
    raise ValueError("ADK_MODEL must be an Ollama model in the form ollama_chat/<model>")

# Step 3: Normalize the host so both bare host names and full URLs are accepted.
ollama_host = os.environ.get("OLLAMA_HOST", "http://127.0.0.1:11434").rstrip("/")
if not ollama_host.startswith(("http://", "https://")):
    ollama_host = "http://" + ollama_host

# Step 4: Register only the selected retrieval tools with ADK.
root_agent = Agent(
    name=f"{search_mode}_search_agent",
    model=LiteLlm(model=model_name, api_base=ollama_host, temperature=0),
    description=config.description,
    instruction=SYSTEM_INSTRUCTION,
    tools=tools,
    before_tool_callback=before_tool_callbacks,
    on_tool_error_callback=report_lexical_input_error,
    after_tool_callback=citation_guard.after_tool,
    after_model_callback=citation_guard.after_model,
    after_agent_callback=[budget.after_agent, citation_guard.after_agent],
)
