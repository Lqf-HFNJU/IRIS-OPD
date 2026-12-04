"""Paths to the bundled model implementations."""

from pathlib import Path

REPOSITORY = Path(__file__).resolve().parents[1]


def source_directory(name: str) -> Path:
    if name not in {"bagel", "unirl"}:
        raise ValueError(f"Unknown source dependency: {name}")
    path = REPOSITORY / "third_party" / name
    if not path.is_dir():
        raise FileNotFoundError(f"Missing bundled dependency: {path}")
    return path
