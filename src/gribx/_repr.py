"""Shared plain-text and escaped HTML inspection helpers for gribx containers."""

from __future__ import annotations

import html
import os
from collections.abc import Iterable, Sequence
from typing import Any

MAX_PREVIEW_ROWS = 12
MAX_SUMMARY_VALUES = 10

_STYLE = """<style>
.gx-card {
  font-family: var(--jp-ui-font-family, system-ui, -apple-system, sans-serif);
  font-size: 13px;
  line-height: 1.45;
  color: var(--jp-ui-font-color1, inherit);
  background: var(--jp-layout-color1, transparent);
  border: 1px solid var(--jp-border-color2, rgba(128, 128, 128, 0.32));
  border-left: 3px solid var(--jp-brand-color1, #2b6cb0);
  border-radius: 6px;
  margin: 6px 0;
  max-width: 880px;
  overflow: hidden;
}
.gx-header {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  gap: 6px 10px;
  padding: 8px 12px;
  background: var(--jp-layout-color2, rgba(128, 128, 128, 0.08));
  border-bottom: 1px solid var(--jp-border-color2, rgba(128, 128, 128, 0.24));
}
.gx-title {
  font-weight: 600;
  font-family: var(--jp-code-font-family, ui-monospace, SFMono-Regular, monospace);
}
.gx-subtitle {
  font-family: var(--jp-code-font-family, ui-monospace, SFMono-Regular, monospace);
  opacity: 0.92;
}
.gx-badge {
  display: inline-block;
  padding: 1px 7px;
  border-radius: 10px;
  font-size: 11px;
  font-family: var(--jp-code-font-family, ui-monospace, SFMono-Regular, monospace);
  background: var(--jp-layout-color3, rgba(128, 128, 128, 0.16));
  color: var(--jp-ui-font-color1, inherit);
}
.gx-badge-closed {
  background: rgba(200, 60, 60, 0.18);
  color: var(--jp-error-color1, #c53030);
}
.gx-body {
  padding: 8px 12px;
}
.gx-kv {
  display: grid;
  grid-template-columns: max-content 1fr;
  gap: 3px 14px;
  margin: 0 0 6px 0;
}
.gx-kv dt {
  font-weight: 600;
  color: var(--jp-ui-font-color2, rgba(128, 128, 128, 0.9));
}
.gx-kv dd {
  margin: 0;
  font-family: var(--jp-code-font-family, ui-monospace, SFMono-Regular, monospace);
  word-break: break-word;
}
.gx-section {
  margin-top: 6px;
}
.gx-section summary {
  cursor: pointer;
  font-weight: 600;
  color: var(--jp-ui-font-color2, rgba(128, 128, 128, 0.9));
  user-select: none;
}
.gx-table {
  width: 100%;
  border-collapse: collapse;
  margin-top: 4px;
  font-size: 12px;
}
.gx-table th,
.gx-table td {
  text-align: left;
  padding: 3px 8px;
  border-bottom: 1px solid var(--jp-border-color3, rgba(128, 128, 128, 0.18));
  font-family: var(--jp-code-font-family, ui-monospace, SFMono-Regular, monospace);
  word-break: break-word;
}
.gx-table th {
  font-weight: 600;
  color: var(--jp-ui-font-color2, rgba(128, 128, 128, 0.9));
}
.gx-muted {
  color: var(--jp-ui-font-color2, rgba(128, 128, 128, 0.85));
  font-style: italic;
}
</style>"""


def esc(value: Any) -> str:
    """HTML-escape any value with quotes escaped."""
    return html.escape(str(value), quote=True)


def format_bytes(n_bytes: int) -> str:
    """Format a byte count into a human-readable string."""
    size = float(max(0, int(n_bytes)))
    for unit in ("B", "KiB", "MiB", "GiB", "TiB"):
        if size < 1024.0 or unit == "TiB":
            return f"{int(size)} B" if unit == "B" else f"{size:.2f} {unit}"
        size /= 1024.0
    return f"{n_bytes} B"


def format_value_list(values: Sequence[Any], *, max_items: int = MAX_SUMMARY_VALUES) -> str:
    """Format a bounded comma-separated summary of unique metadata values."""
    if not values:
        return "(none)"
    shown = [str(v) for v in values[:max_items]]
    if len(values) > max_items:
        shown.append(f"... (+{len(values) - max_items} more)")
    return ", ".join(shown)


def format_range_or_list(values: Sequence[Any], *, max_items: int = 6) -> str:
    """Format sorted dates/levels concisely as a range or bounded list."""
    if not values:
        return "(none)"
    if len(values) <= max_items:
        return ", ".join(str(v) for v in values)
    return f"{values[0]} .. {values[-1]} ({len(values)} unique)"


def display_path(path: str | None) -> str | None:
    """Return a concise display label for a database or file path."""
    if not path:
        return None
    if path == ":memory:":
        return ":memory:"
    base = os.path.basename(path.rstrip("/"))
    return base or path


def render_text_card(
    title: str,
    *,
    subtitle: str | None = None,
    badges: Sequence[str] = (),
    fields: Sequence[tuple[str, str]] = (),
    table: tuple[str, Sequence[str], Sequence[Sequence[Any]], int] | None = None,
    empty_note: str | None = None,
) -> str:
    """Render a multi-line plain-text inspection summary."""
    sub = f" {subtitle!r}" if subtitle else ""
    badge_str = f" ({', '.join(badges)})" if badges else ""
    lines = [f"<{title}{sub}{badge_str}>"]
    if fields:
        width = max(len(k) for k, _ in fields)
        for key, val in fields:
            lines.append(f"  {key:<{width}} : {val}")
    if table is not None:
        heading, _cols, rows, total = table
        lines.append(f"  {heading}:")
        if not rows:
            lines.append(f"    {empty_note or '(empty)'}")
        else:
            for row in rows:
                lines.append("    " + "  ".join(str(c) for c in row))
            if total > len(rows):
                lines.append(f"    ... ({total - len(rows)} more)")
    elif empty_note:
        lines.append(f"  {empty_note}")
    return "\n".join(lines)


def render_html_card(
    title: str,
    *,
    subtitle: str | None = None,
    badges: Iterable[tuple[str, bool]] = (),
    fields: Sequence[tuple[str, str]] = (),
    table: tuple[str, Sequence[str], Sequence[Sequence[Any]], int] | None = None,
    empty_note: str | None = None,
) -> str:
    """Render a scoped, theme-aware, HTML-escaped inspection card."""
    badge_parts = []
    for text, is_closed in badges:
        cls = "gx-badge gx-badge-closed" if is_closed else "gx-badge"
        badge_parts.append(f"<span class='{cls}'>{esc(text)}</span>")
    sub_html = f"<span class='gx-subtitle'>{esc(subtitle)}</span>" if subtitle else ""
    parts = [
        _STYLE,
        "<div class='gx-card'>",
        f"<div class='gx-header'><span class='gx-title'>{esc(title)}</span>"
        f"{sub_html}{''.join(badge_parts)}</div>",
        "<div class='gx-body'>",
    ]
    if fields:
        kv_items = "".join(f"<dt>{esc(k)}</dt><dd>{esc(v)}</dd>" for k, v in fields)
        parts.append(f"<dl class='gx-kv'>{kv_items}</dl>")
    if table is not None:
        heading, cols, rows, total = table
        parts.append(f"<details class='gx-section' open><summary>{esc(heading)}</summary>")
        if not rows:
            parts.append(f"<div class='gx-muted'>{esc(empty_note or '(empty)')}</div>")
        else:
            head_cells = "".join(f"<th>{esc(c)}</th>" for c in cols)
            body_rows = []
            for row in rows:
                cells = "".join(f"<td>{esc(c)}</td>" for c in row)
                body_rows.append(f"<tr>{cells}</tr>")
            if total > len(rows):
                body_rows.append(
                    f"<tr><td colspan='{len(cols)}' class='gx-muted'>"
                    f"... ({total - len(rows)} more)</td></tr>"
                )
            parts.append(
                f"<table class='gx-table'><thead><tr>{head_cells}</tr></thead>"
                f"<tbody>{''.join(body_rows)}</tbody></table>"
            )
        parts.append("</details>")
    elif empty_note:
        parts.append(f"<div class='gx-muted'>{esc(empty_note)}</div>")
    parts.append("</div></div>")
    return "".join(parts)
