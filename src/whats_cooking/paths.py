"""Where the project's folders are, whatever directory the code is run from."""

import os
from pathlib import Path


def repo_root() -> Path:
    """The top of the repo: the folder that holds pyproject.toml.

    Found from this file's location (src/whats_cooking/paths.py), so it is the
    same from the repo root, from notebooks/ or from any deeper folder. If the
    package was installed as a copy rather than in place, fall back to the
    nearest folder above the current directory that has a pyproject.toml.
    """
    here = Path(__file__).resolve()
    candidates = [here.parents[2], Path.cwd(), *Path.cwd().parents]
    for candidate in candidates:
        if (candidate / "pyproject.toml").is_file():
            return candidate
    raise FileNotFoundError(
        "Couldn't find the top of the whats-cooking repo (the folder with "
        "pyproject.toml). Run from inside the repo, or pass the folder explicitly."
    )


def from_here(path: Path) -> Path:
    """`path` written relative to the current directory, to keep printed paths short."""
    try:
        return Path(os.path.relpath(path))
    except ValueError:  # e.g. a different drive on Windows
        return path
