"""Shared plain-text and escaped HTML inspection helpers for gribx containers."""

from __future__ import annotations

import html
import os
from collections.abc import Iterable, Iterator, Sequence
from typing import Any, overload

MAX_PREVIEW_ROWS = 12
MAX_SUMMARY_VALUES = 10

_STYLE = """<style>
.gx-card {
  color-scheme: light dark;
  --gx-muted: #525252;
  --gx-closed-bg: #fde8e8;
  --gx-closed-fg: #9b1c1c;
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
@media (prefers-color-scheme: dark) {
  .gx-card {
    --gx-muted: #b8b8b8;
    --gx-closed-bg: #5c1212;
    --gx-closed-fg: #fecaca;
  }
}
@supports (color: light-dark(#000, #fff)) {
  .gx-card {
    --gx-muted: light-dark(#525252, #b8b8b8);
    --gx-closed-bg: light-dark(#fde8e8, #5c1212);
    --gx-closed-fg: light-dark(#9b1c1c, #fecaca);
  }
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
  background: var(--gx-closed-bg);
  color: var(--gx-closed-fg);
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
  color: var(--jp-ui-font-color2, var(--gx-muted));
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
  color: var(--jp-ui-font-color2, var(--gx-muted));
  user-select: none;
}
.gx-table-wrap {
  overflow-x: auto;
  max-width: 100%;
  margin-top: 4px;
}
.gx-table-wrap:focus-visible {
  outline: 2px solid var(--jp-brand-color1, #2b6cb0);
  outline-offset: 2px;
  border-radius: 4px;
}
.gx-table {
  width: 100%;
  border-collapse: collapse;
  margin-top: 0;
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
  color: var(--jp-ui-font-color2, var(--gx-muted));
}
.gx-muted {
  color: var(--jp-ui-font-color2, var(--gx-muted));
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
            head_cells = "".join(f"<th scope='col'>{esc(c)}</th>" for c in cols)
            body_rows = []
            for row in rows:
                cells = "".join(f"<td>{esc(c)}</td>" for c in row)
                body_rows.append(f"<tr>{cells}</tr>")
            if total > len(rows):
                body_rows.append(
                    f"<tr><td colspan='{len(cols)}' class='gx-muted'>... ({total - len(rows)} more)</td></tr>"
                )
            parts.append(
                f"<div class='gx-table-wrap' tabindex='0' role='region' aria-label='{esc(heading)}'>"
                f"<table class='gx-table'><thead><tr>{head_cells}</tr></thead>"
                f"<tbody>{''.join(body_rows)}</tbody></table></div>"
            )
        parts.append("</details>")
    elif empty_note:
        parts.append(f"<div class='gx-muted'>{esc(empty_note)}</div>")
    parts.append("</div></div>")
    return "".join(parts)


class FieldTable:
    """Lightweight metadata table container returned by ``FieldList.ls()`` and ``FieldList.describe()``."""

    __slots__ = ("_columns", "_rows", "_title", "_heading", "_badges", "_total", "_empty_note")

    def __init__(
        self,
        columns: Sequence[str],
        rows: Sequence[Sequence[Any]],
        *,
        title: str = "gribx.FieldTable",
        heading: str | None = None,
        badges: Sequence[str] = (),
        total: int | None = None,
        empty_note: str = "(empty)",
    ) -> None:
        self._columns: tuple[str, ...] = tuple(str(c) for c in columns)
        self._rows: tuple[tuple[Any, ...], ...] = tuple(tuple(r) for r in rows)
        self._title = title
        self._heading = heading if heading is not None else f"Rows ({len(self._rows)})"
        self._badges: tuple[str, ...] = tuple(badges)
        self._total = len(self._rows) if total is None else int(total)
        self._empty_note = empty_note

    @property
    def columns(self) -> tuple[str, ...]:
        """Return column header names."""
        return self._columns

    @property
    def rows(self) -> tuple[tuple[Any, ...], ...]:
        """Return table rows as a tuple of value tuples."""
        return self._rows

    def __len__(self) -> int:
        return len(self._rows)

    def __bool__(self) -> bool:
        return bool(self._rows)

    def __iter__(self) -> Iterator[tuple[Any, ...]]:
        return iter(self._rows)

    @overload
    def __getitem__(self, item: int, /) -> tuple[Any, ...]: ...

    @overload
    def __getitem__(self, item: slice, /) -> FieldTable: ...

    @overload
    def __getitem__(self, item: str, /) -> list[Any]: ...

    def __getitem__(self, item: int | slice | str, /) -> tuple[Any, ...] | FieldTable | list[Any]:
        if isinstance(item, str):
            try:
                col_idx = self._columns.index(item)
            except ValueError as exc:
                raise KeyError(item) from exc
            return [row[col_idx] for row in self._rows]
        if isinstance(item, slice):
            sliced = self._rows[item]
            return FieldTable(
                self._columns,
                sliced,
                title=self._title,
                heading=f"Rows ({len(sliced)})",
                badges=(f"{len(sliced)} rows",),
                total=len(sliced),
                empty_note=self._empty_note,
            )
        if isinstance(item, bool):
            raise TypeError("FieldTable indices must be integers, slices, or column names, not bool")
        if isinstance(item, int):
            return self._rows[item]
        if hasattr(item, "__index__"):
            return self._rows[item.__index__()]
        raise TypeError(
            f"FieldTable indices must be integers, slices, or column names, not {type(item).__name__}"
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, FieldTable):
            return NotImplemented
        return self._columns == other._columns and self._rows == other._rows

    def to_dict(self) -> dict[str, list[Any]]:
        """Return a column-oriented dictionary mapping each column name to its list of values."""
        return {col: [row[idx] for row in self._rows] for idx, col in enumerate(self._columns)}

    def __repr__(self) -> str:
        fields = (("columns", ", ".join(self._columns)),) if self._columns else ()
        return render_text_card(
            self._title,
            badges=self._badges,
            fields=fields,
            table=(self._heading, self._columns, self._rows, self._total),
            empty_note=self._empty_note if not self._rows else None,
        )

    def _repr_html_(self) -> str:
        return render_html_card(
            self._title,
            badges=[(b, False) for b in self._badges],
            table=(self._heading, self._columns, self._rows, self._total),
            empty_note=self._empty_note if not self._rows else None,
        )
