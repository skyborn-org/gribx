"""Lightweight stdlib-only definitions path helper for gribx."""

from __future__ import annotations

import os
import sys
from collections.abc import Sequence

sys.dont_write_bytecode = True


def defs_list_or_none(
    definitions_path: Sequence[str | os.PathLike[str]] | None,
) -> list[str] | None:
    """Convert an optional definitions path sequence to a list or ``None``."""
    return [os.fspath(p) for p in definitions_path] if definitions_path is not None else None


__all__ = ["defs_list_or_none"]
