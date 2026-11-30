"""Path validation shared by the corpus preparation steps."""

from pathlib import Path


def resolve_folder(base: Path, folder: str | None) -> Path:
    """Return base, or an existing direct subfolder selected by name."""
    if folder is None:
        return base
    if not folder or folder in (".", "..") or "/" in folder or "\\" in folder:
        raise ValueError(f"folder must be a single folder name, not {folder!r}")
    selected = base / folder
    if not selected.is_dir():
        raise NotADirectoryError(f"Folder does not exist: {selected}")
    return selected
