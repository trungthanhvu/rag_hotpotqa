"""Send validated, structured chat requests to the local Ollama HTTP API."""

import json
import os
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

STRUCTURED_RESPONSE_RETRIES = 2
_STRICT_JSON_SUFFIX = (
    "\nReturn STRICT JSON only. No markdown, no prose, no surrounding text, and no code fences."
)


def _extract_first_json_object(text: str) -> dict[str, Any] | None:
    """Extract and parse the first balanced JSON object in text."""
    start = text.find("{")
    while start != -1:
        depth = 0
        in_string = False
        escape = False
        for index, char in enumerate(text[start:], start=start):
            if in_string:
                if escape:
                    escape = False
                elif char == "\\":
                    escape = True
                elif char == '"':
                    in_string = False
                continue
            if char == '"':
                in_string = True
            elif char == "{":
                depth += 1
            elif char == "}":
                depth -= 1
                if depth == 0:
                    candidate = text[start:index + 1]
                    try:
                        parsed = json.loads(candidate)
                    except json.JSONDecodeError:
                        break
                    return parsed if isinstance(parsed, dict) else None
        start = text.find("{", start + 1)
    return None


def _parse_structured_content(result: Any) -> dict[str, Any]:
    """Parse Ollama content as strict JSON object, with object-extraction fallback."""
    try:
        content = result["message"]["content"]
    except (KeyError, TypeError) as error:
        raise ValueError("Ollama returned an invalid structured response") from error
    if not isinstance(content, str):
        raise ValueError("Ollama returned an invalid structured response")
    try:
        parsed = json.loads(content)
    except json.JSONDecodeError:
        parsed = _extract_first_json_object(content)
        if parsed is None:
            raise ValueError("Ollama returned an invalid structured response") from None
    if not isinstance(parsed, dict):
        raise ValueError("Ollama returned a non-object structured response")
    return parsed


def _ollama_json(instruction: str, data: dict[str, Any], schema: dict[str, Any]) -> dict[str, Any]:
    """Ask the configured model for a JSON object and report API failures.

    The schema describes the expected response shape. Errors from the HTTP
    service and malformed model output are raised to the calling tool.
    """
    # Step 1: Resolve model and host settings from the user's environment.
    model = os.environ.get("ADK_MODEL", "ollama_chat/llama3.1:8b")
    if not model.startswith("ollama_chat/") or not model.removeprefix("ollama_chat/"):
        raise ValueError("ADK_MODEL must be an Ollama model in the form ollama_chat/<model>")
    host = os.environ.get("OLLAMA_HOST", "http://127.0.0.1:11434").rstrip("/")
    if not host.startswith(("http://", "https://")):
        host = "http://" + host

    # Step 2: Build a non-streaming request and preserve all evidence verbatim.
    # Disabling truncation makes oversized evidence fail rather than silently
    # removing context that the agent needs to assess.
    user_message = json.dumps(data, ensure_ascii=False)
    for attempt in range(STRUCTURED_RESPONSE_RETRIES + 1):
        system_instruction = instruction if attempt == 0 else instruction + _STRICT_JSON_SUFFIX
        payload = {
            "model": model.removeprefix("ollama_chat/"),
            "stream": False,
            "truncate": False,
            "shift": False,
            "options": {"temperature": 0},
            "format": schema,
            "messages": [
                {"role": "system", "content": system_instruction},
                {"role": "user", "content": user_message},
            ],
        }
        request = Request(
            host + "/api/chat",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )

        # Step 3: Send the request and make transport/server failures actionable.
        try:
            with urlopen(request, timeout=300) as response:
                result = json.load(response)
        except HTTPError as error:
            detail = error.read().decode("utf-8", errors="replace")
            raise RuntimeError(f"Ollama request failed ({error.code}): {detail}") from error
        except URLError as error:
            raise RuntimeError(f"Unable to contact Ollama at {host}: {error}") from error
        except json.JSONDecodeError:
            if attempt < STRUCTURED_RESPONSE_RETRIES:
                continue
            raise ValueError("Ollama returned an invalid structured response") from None

        # Step 4: Parse and validate the response; a requested schema is not a guarantee.
        try:
            return _parse_structured_content(result)
        except ValueError as error:
            if "invalid structured response" in str(error).casefold() and attempt < STRUCTURED_RESPONSE_RETRIES:
                continue
            raise
    raise ValueError("Ollama returned an invalid structured response")
