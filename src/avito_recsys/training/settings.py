"""Frozen training recipe. Days are relative to the final prediction time."""

from pathlib import Path

DAYS = tuple(range(-10, -2))
VALID = (-2, -1)
CACHE = Path("work/snapshots")
MODELS = Path("work/models")
