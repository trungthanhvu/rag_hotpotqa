"""Command-line entry point for context extraction."""

import argparse
from pathlib import Path

from .extractor import extract_corpus

PROJECT_ROOT = Path(__file__).resolve().parents[3]


def main() -> None:
    # Step 1: Read paths, defaulting to step 1's output and the agent's corpus.
    parser = argparse.ArgumentParser(
        description="Extract unique HotpotQA context documents.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--input-dir", type=Path, default=PROJECT_ROOT / "data/corpus/raw/markdown",
        help="Folder containing question Markdown files",
    )
    parser.add_argument(
        "--output-dir", type=Path, default=PROJECT_ROOT / "data/corpus/prepared",
        help="Folder for unique context documents",
    )
    parser.add_argument(
        "--folder", default=None,
        help="Sub-folder of the input folder to process (for example: validation); default: all",
    )
    args = parser.parse_args()

    # Step 2: Extract unique documents, then report the resulting corpus size.
    count = extract_corpus(args.input_dir, args.output_dir, args.folder)
    print(f"Extracted {count} unique context documents to {args.output_dir}")


if __name__ == "__main__":
    main()
