"""Lightweight stdlib-only definitions path helper for gribx."""

from __future__ import annotations

import sys
from collections.abc import Sequence

sys.dont_write_bytecode = True


def defs_list_or_none(definitions_path: Sequence[str] | None) -> list[str] | None:
    """Convert an optional definitions path sequence to a list or ``None``."""
    return list(definitions_path) if definitions_path is not None else None


__all__ = ["defs_list_or_none"]
