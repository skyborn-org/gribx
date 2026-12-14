"""Pure-stdlib query parsing helpers shared across catalog, info, and CLI modules."""

from __future__ import annotations

import sys

sys.dont_write_bytecode = True


def split_top_level_commas(raw: str) -> list[str]:
    """Split ``raw`` on commas outside single- or double-quoted strings."""
    parts: list[str] = []
    buf: list[str] = []
    quote: str | None = None
    escape = False
    for ch in raw:
        if escape:
            buf.append(ch)
            escape = False
            continue
        if ch == "\\" and quote is not None:
            buf.append(ch)
            escape = True
            continue
        if ch in ('"', "'"):
            if quote is None:
                quote = ch
            elif quote == ch:
                quote = None
            buf.append(ch)
            continue
        if ch == "," and quote is None:
            piece = "".join(buf).strip()
            if piece:
                parts.append(piece)
            buf.clear()
            continue
        buf.append(ch)
    tail = "".join(buf).strip()
    if tail:
        parts.append(tail)
    return parts
