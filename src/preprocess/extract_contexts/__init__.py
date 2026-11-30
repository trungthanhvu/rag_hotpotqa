"""Extract unique context documents from HotpotQA Markdown records."""

from .extractor import extract_corpus, parse_contexts

__all__ = ["extract_corpus", "parse_contexts"]
