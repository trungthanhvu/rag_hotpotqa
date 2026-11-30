"""Google ADK application for searching prepared HotpotQA contexts."""

from importlib import import_module
from types import ModuleType

__all__ = ["agent"]


def __getattr__(name: str) -> ModuleType:
    """Load the ADK agent only when requested, not for preprocessing commands."""
    if name == "agent":
        return import_module(".agent", __name__)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
