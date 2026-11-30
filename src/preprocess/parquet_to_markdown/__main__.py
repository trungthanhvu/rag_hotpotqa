"""Command-line entry point for the corpus converter."""

import argparse
from pathlib import Path

from .converter import convert_corpus

PROJECT_ROOT = Path(__file__).resolve().parents[3]


def main() -> None:
    # Step 1: Read paths and batch size, defaulting to this project's pipeline folders.
    parser = argparse.ArgumentParser(
        description="Convert HotpotQA parquet records to Markdown.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--input-dir", type=Path, default=PROJECT_ROOT / "data/corpus/raw/parquet",
        help="Folder containing parquet files",
    )
    parser.add_argument(
        "--output-dir", type=Path, default=PROJECT_ROOT / "data/corpus/raw/markdown",
        help="Folder for question Markdown files",
    )
    parser.add_argument("--batch-size", type=int, default=1024, help="Rows read at a time")
    parser.add_argument(
        "--folder", default=None,
        help="Sub-folder of the input folder to convert (for example: validation); default: all",
    )
    args = parser.parse_args()

    # Step 2: Convert all shards, then report the number of question documents.
    count = convert_corpus(args.input_dir, args.output_dir, args.batch_size, args.folder)
    print(f"Wrote {count} Markdown files to {args.output_dir}")


if __name__ == "__main__":
    main()
