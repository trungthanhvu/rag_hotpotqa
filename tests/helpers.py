"""Shared testing helpers for scripted ADK model responses."""

from google.adk.models.base_llm import BaseLlm
from google.adk.models.llm_response import LlmResponse
from google.genai import types


class ScriptedModel(BaseLlm):
    """Supply model-chosen tool calls to exercise ADK's actual tool dispatch."""

    responses: list[types.Part]
    requests: list = []

    async def generate_content_async(self, llm_request, stream=False):
        self.requests.append(llm_request)
        if not self.responses:
            raise AssertionError("The agent requested more model responses than expected")
        yield LlmResponse(content=types.Content(role="model", parts=[self.responses.pop(0)]))


def tool_call(name, args):
    return types.Part(function_call=types.FunctionCall(name=name, args=args))
