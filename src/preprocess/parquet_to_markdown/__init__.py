"""Convert HotpotQA parquet records to Markdown."""

from .converter import convert_corpus, convert_parquet, record_to_markdown

__all__ = ["convert_corpus", "convert_parquet", "record_to_markdown"]
