"""Build the gribx static landing portal and MkDocs Material /reference/ subsite.

Pure-Python build script: extracts Python APIs statically from source modules
and PEP 561 ``.pyi`` stubs (via Griffe / mkdocstrings with ``allow_inspection:
false``) and introspects the ``argparse`` CLI without compiling Rust.
"""

from __future__ import annotations

import argparse
import importlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from html.parser import HTMLParser
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
DOCS_DIR = REPO_ROOT / "docs"
SRC_DIR = REPO_ROOT / "src"
REPO_URL = "https://github.com/skyborn-org/gribx"

STATIC_ROOT_FILES = ("index.html", "atlas.html", "tokens.css", "styles.css", "app.js", ".nojekyll")

API_MODULES: list[tuple[str, str, str]] = [
    ("overview", "Top-Level Package (gribx)", "gribx"),
    ("xarray-plugin", "xarray Backend & Openers", "gribx.xarray_plugin"),
    ("mfdataset", "Multi-File Datasets", "gribx.mfdataset"),
    ("writer", "Streaming GRIB1/GRIB2 Writer", "gribx.writer"),
    ("filter", "Filtering, Repacking & Validation", "gribx.filter"),
    ("remote", "Remote HTTP/S3/GCS & Virtual Refs", "gribx.remote"),
    ("catalog", "SQLite Catalog & STAC", "gribx.catalog"),
    ("polytope", "Polytope Spatial Extraction", "gribx.polytope"),
    ("nearest", "Nearest-Point Extraction", "gribx.nearest"),
    ("planner", "Dynamic Resource Planner & Leases", "gribx.planner"),
    ("fieldlist", "FieldList & Message Iteration", "gribx.fieldlist"),
    ("hypercube", "Hypercube Builder", "gribx.hypercube"),
    ("compact", "Compact & Masked Decoding", "gribx.compact"),
    ("info", "Metadata & Grid Inspection", "gribx.info"),
    ("cf-crs", "CF-1.8 CRS & Grid Mappings", "gribx.cf_crs"),
    ("zarr-codec", "Zarr v3 Codecs", "gribx.zarr_codec"),
    ("fallback", "Optional ecCodes Fallback", "gribx.fallback"),
    ("native-rust-core", "Native Rust Core Stubs (_gribx_rs)", "gribx._gribx_rs"),
]


def _read_version() -> str:
    cargo = (REPO_ROOT / "Cargo.toml").read_text(encoding="utf-8")
    match = re.search(r'^version\s*=\s*"([^"]+)"', cargo, flags=re.MULTILINE)
    return match.group(1) if match else "0.0.0"


_VISIBLE_WORD_RE = re.compile(r"[A-Za-z0-9\u4e00-\u9fff]+")
_I18N_ENTRY_RE = re.compile(r"""(['"])([^'"]+)\1\s*:\s*(['"])((?:\\.|(?!\3).)*)\3""")


def _extract_js_brace_block(source: str, open_brace_idx: int) -> str:
    depth = 0
    quote: str | None = None
    escaped = False
    for idx in range(open_brace_idx, len(source)):
        ch = source[idx]
        if quote is not None:
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == quote:
                quote = None
            continue
        if ch in ("'", '"'):
            quote = ch
        elif ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return source[open_brace_idx + 1 : idx]
    raise ValueError("Unclosed JavaScript object literal while parsing I18N dictionary.")


def _extract_i18n_dicts(source: str) -> dict[str, dict[str, str]]:
    match = re.search(r"\bI18N\s*=\s*\{", source)
    if match is None:
        return {}
    outer = _extract_js_brace_block(source, match.end() - 1)
    result: dict[str, dict[str, str]] = {}
    for locale in ("en", "zh"):
        loc_match = re.search(
            rf"(?:^|[\s,{{])(?:'{locale}'|\"{locale}\"|\b{locale})\s*:\s*\{{",
            outer,
        )
        if loc_match is None:
            result[locale] = {}
            continue
        block = _extract_js_brace_block(outer, loc_match.end() - 1)
        result[locale] = {m.group(2): m.group(4) for m in _I18N_ENTRY_RE.finditer(block)}
    return result


class _ToolButtonA11yParser(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.buttons: list[dict[str, Any]] = []
        self._stack: list[dict[str, Any]] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        attr_map = {k.lower(): (v or "") for k, v in attrs}
        for active in self._stack:
            active["depth"] += 1
            if tag.lower() == "svg":
                active["svg_depth"] += 1
                active["svgs"].append(attr_map)
        classes = attr_map.get("class", "").split()
        if "tool-btn" in classes:
            self._stack.append(
                {
                    "attrs": attr_map,
                    "depth": 1,
                    "svg_depth": 0,
                    "text_parts": [],
                    "svgs": [],
                }
            )

    def handle_startendtag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        attr_map = {k.lower(): (v or "") for k, v in attrs}
        if tag.lower() == "svg":
            for active in self._stack:
                active["svgs"].append(attr_map)

    def handle_data(self, data: str) -> None:
        for active in self._stack:
            if active["svg_depth"] == 0:
                active["text_parts"].append(data)

    def handle_endtag(self, tag: str) -> None:
        remaining: list[dict[str, Any]] = []
        for active in self._stack:
            if tag.lower() == "svg" and active["svg_depth"] > 0:
                active["svg_depth"] -= 1
            active["depth"] -= 1
            if active["depth"] <= 0:
                self.buttons.append(active)
            else:
                remaining.append(active)
        self._stack = remaining


def _validate_static_docs_a11y(docs_dir: Path = DOCS_DIR) -> None:
    """Verify .tool-btn controls have bilingual ARIA labels and no Label-in-Name mismatches."""
    errors: list[str] = []
    targets = (
        (docs_dir / "index.html", docs_dir / "app.js"),
        (docs_dir / "atlas.html", docs_dir / "atlas.html"),
    )
    for html_path, i18n_path in targets:
        if not html_path.exists():
            continue
        i18n = _extract_i18n_dicts(i18n_path.read_text(encoding="utf-8"))
        parser = _ToolButtonA11yParser()
        parser.feed(html_path.read_text(encoding="utf-8"))
        for btn in parser.buttons:
            attrs: dict[str, str] = btn["attrs"]
            if "aria-label" not in attrs:
                continue
            btn_id = attrs.get("id") or "<unnamed>"
            aria_key = attrs.get("data-i18n-aria", "").strip()
            if not aria_key:
                errors.append(
                    f"{html_path.name} #{btn_id}: .tool-btn with aria-label must define data-i18n-aria"
                )
            else:
                for locale in ("en", "zh"):
                    if not i18n.get(locale, {}).get(aria_key, "").strip():
                        errors.append(
                            f"{html_path.name} #{btn_id}: missing I18N.{locale}['{aria_key}'] in {i18n_path.name}"
                        )
            title_key = attrs.get("data-i18n-title", "").strip()
            if title_key:
                for locale in ("en", "zh"):
                    if not i18n.get(locale, {}).get(title_key, "").strip():
                        errors.append(
                            f"{html_path.name} #{btn_id}: missing I18N.{locale}['{title_key}'] in {i18n_path.name}"
                        )
            raw_text = " ".join("".join(btn["text_parts"]).split())
            visible_words = " ".join(_VISIBLE_WORD_RE.findall(raw_text))
            aria_label = " ".join(attrs.get("aria-label", "").split())
            if visible_words and visible_words.lower() not in aria_label.lower():
                errors.append(
                    f"{html_path.name} #{btn_id}: visible text {visible_words!r} is not contained in "
                    f"aria-label {aria_label!r} (WCAG 2.5.3 Label in Name)"
                )
            for svg_attrs in btn["svgs"]:
                if svg_attrs.get("aria-hidden") != "true" or svg_attrs.get("focusable") != "false":
                    errors.append(
                        f"{html_path.name} #{btn_id}: decorative <svg> inside .tool-btn must set "
                        f"aria-hidden='true' and focusable='false'"
                    )
    if errors:
        raise ValueError("Static docs accessibility check failed:\n- " + "\n- ".join(errors))


def _copy_static_root(output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    for name in STATIC_ROOT_FILES:
        src = DOCS_DIR / name
        if src.exists():
            shutil.copy2(src, output_dir / name)
    assets_src = DOCS_DIR / "assets"
    assets_dst = output_dir / "assets"
    if assets_src.exists():
        if assets_dst.exists():
            shutil.rmtree(assets_dst)
        shutil.copytree(assets_src, assets_dst)


def _rewrite_repo_links(text: str) -> str:
    """Rewrite relative repository file links to GitHub blob URLs for strict builds."""

    def _replace(match: re.Match[str]) -> str:
        label, target = match.group(1), match.group(2)
        if target.startswith(("http://", "https://", "#", "mailto:", "assets/")):
            return match.group(0)
        clean = target.lstrip("./")
        if clean.startswith("docs/assets/"):
            return f"[{label}](assets/{clean.removeprefix('docs/assets/')})"
        return f"[{label}]({REPO_URL}/blob/main/{clean})"

    return re.sub(r"\[([^\]]+)\]\(([^)]+)\)", _replace, text)


def _escape_md_cell(value: str) -> str:
    return value.replace("|", "\\|").replace("\n", " ").strip()


def _format_option_default(action: argparse.Action) -> str:
    default = action.default
    if default is None or default is argparse.SUPPRESS:
        return "—"
    if isinstance(default, bool):
        return f"`{default}`"
    return f"`{default}`"


def _render_parser_section(parser: argparse.ArgumentParser, heading_level: int = 2) -> str:
    lines: list[str] = []
    usage = parser.format_usage().strip()
    if usage.startswith("usage: "):
        usage = usage[len("usage: ") :]
    lines.append("```bash")
    lines.append(usage)
    lines.append("```")
    lines.append("")
    if parser.description:
        lines.append(parser.description.strip())
        lines.append("")

    positionals: list[argparse.Action] = []
    optionals: list[argparse.Action] = []
    nested_sub: argparse._SubParsersAction[Any] | None = None

    for action in parser._actions:
        if isinstance(action, argparse._HelpAction):
            continue
        if isinstance(action, argparse._SubParsersAction):
            nested_sub = action
            continue
        if action.option_strings:
            optionals.append(action)
        else:
            positionals.append(action)

    hashes = "#" * heading_level
    if positionals:
        lines.append(f"{hashes} Positional Arguments")
        lines.append("")
        lines.append("| Argument | Description |")
        lines.append("| :--- | :--- |")
        for act in positionals:
            name = str(act.metavar or act.dest)
            help_text = _escape_md_cell(act.help or "")
            lines.append(f"| `{name}` | {help_text} |")
        lines.append("")

    if optionals:
        lines.append(f"{hashes} Options")
        lines.append("")
        lines.append("| Flag | Default | Description |")
        lines.append("| :--- | :--- | :--- |")
        for act in optionals:
            flags = ", ".join(f"`{opt}`" for opt in act.option_strings)
            if act.choices:
                choices_str = ", ".join(str(c) for c in act.choices)
                help_raw = f"{act.help or ''} (choices: {choices_str})".strip()
            else:
                help_raw = act.help or ""
            lines.append(f"| {flags} | {_format_option_default(act)} | {_escape_md_cell(help_raw)} |")
        lines.append("")

    if nested_sub is not None:
        lines.append(f"{hashes} Subcommands")
        lines.append("")
        for sub_name, sub_parser in nested_sub.choices.items():
            lines.append(f"{'#' * (heading_level + 1)} `{sub_name}`")
            lines.append("")
            lines.append(_render_parser_section(sub_parser, heading_level=heading_level + 2))

    return "\n".join(lines).strip() + "\n"


def _generate_cli_docs(docs_root: Path) -> tuple[list[tuple[str, str]], list[dict[str, Any]]]:
    sys.path.insert(0, str(SRC_DIR))
    cli_mod = importlib.import_module("gribx.cli")
    parser: argparse.ArgumentParser = cli_mod.build_parser()
    sub_action = next(a for a in parser._actions if isinstance(a, argparse._SubParsersAction))
    help_map: dict[str, str] = {}
    for choice_action in sub_action._choices_actions:
        help_map[choice_action.dest] = choice_action.help or ""

    cli_dir = docs_root / "cli"
    cli_dir.mkdir(parents=True, exist_ok=True)

    index_lines = [
        "# CLI Reference (`gribx`)",
        "",
        "Pure-Rust command-line interface installed with the `gribx` package (zero `eccodes` or `wgrib2` binaries required).",
        "",
        "```bash",
        "gribx <command> [options]",
        "```",
        "",
        "## Subcommands",
        "",
        "| Command | Description |",
        "| :--- | :--- |",
    ]

    nav_entries: list[tuple[str, str]] = [("Overview", "cli/index.md")]
    cli_entries: list[dict[str, Any]] = []
    for cmd_name, cmd_parser in sub_action.choices.items():
        summary = _escape_md_cell(help_map.get(cmd_name, cmd_parser.description or ""))
        index_lines.append(f"| [`gribx {cmd_name}`]({cmd_name}.md) | {summary} |")
        page_lines = [
            f"# `gribx {cmd_name}`",
            "",
            summary,
            "",
            _render_parser_section(cmd_parser, heading_level=2),
        ]
        (cli_dir / f"{cmd_name}.md").write_text("\n".join(page_lines), encoding="utf-8")
        nav_entries.append((cmd_name, f"cli/{cmd_name}.md"))
        cli_entries.append(
            {
                "name": cmd_name,
                "summary": summary,
                "url": f"reference/cli/{cmd_name}/",
                "aliases": [],
            }
        )

    (cli_dir / "index.md").write_text("\n".join(index_lines) + "\n", encoding="utf-8")
    return nav_entries, cli_entries


def _generate_api_docs(docs_root: Path) -> list[tuple[str, str]]:
    api_dir = docs_root / "api"
    api_dir.mkdir(parents=True, exist_ok=True)

    index_lines = [
        "# Python API Reference",
        "",
        "API signatures and docstrings below are statically extracted from `src/gribx/` and the PEP 561 stub `src/gribx/_gribx_rs.pyi`.",
        "",
        "## Modules",
        "",
        "| Module | Description |",
        "| :--- | :--- |",
    ]

    nav_entries: list[tuple[str, str]] = [("API Index", "api/index.md")]
    for slug, title, module_path in API_MODULES:
        index_lines.append(f"| [`{module_path}`]({slug}.md) | {title} |")
        page = "\n".join(
            [
                f"# {title}",
                "",
                f"::: {module_path}",
                "    options:",
                "      show_root_heading: true",
                "      show_root_full_path: true",
                "      show_source: false",
                "      members_order: source",
                "      merge_init_into_class: true",
                "      separate_signature: true",
                "      show_signature_annotations: true",
                "",
            ]
        )
        (api_dir / f"{slug}.md").write_text(page, encoding="utf-8")
        nav_entries.append((title, f"api/{slug}.md"))

    (api_dir / "index.md").write_text("\n".join(index_lines) + "\n", encoding="utf-8")
    return nav_entries


def _generate_guides(docs_root: Path, version: str) -> list[tuple[str, str]]:
    guides_dir = docs_root / "guides"
    guides_dir.mkdir(parents=True, exist_ok=True)

    assets_dst = guides_dir / "assets"
    assets_dst.mkdir(parents=True, exist_ok=True)
    for svg_name in ("architecture-pipeline.svg", "benchmarks.svg", "gribx-logo.svg"):
        src_svg = DOCS_DIR / "assets" / svg_name
        if src_svg.exists():
            shutil.copy2(src_svg, assets_dst / svg_name)

    quickstart = f"""# Quickstart & Usage Guide

`gribx` (`v{version}`) is a pure-Rust WMO GRIB1/GRIB2 decoder, encoder, streaming filter/writer, and zero-lock `xarray` backend for Python (`>= 3.10`).

## Installation

```bash
pip install gribx
```

Prebuilt wheels include the embedded ecCodes WMO & MARS registry with zero C library installs (`libeccodes`, `libopenjp2`, `libaec`, `libpng`) and zero `.idx` sidecar files.

## Reading GRIB Files with `xarray`

```python
import xarray as xr
import gribx

# Drop-in xarray engine
ds = xr.open_dataset("era5_surface.grib", engine="gribx")

# Multi-grid archives split into hypercubes
datasets = gribx.open_datasets("multi_grid.grib2")

# Filter by metadata keys with Rust predicate pushdown
t2m = gribx.open_dataset(
    "forecast.grib2",
    filter_by_keys={{"shortName": "2t", "typeOfLevel": "heightAboveGround"}},
)
```

## Low-Level Indexing & Batch Decoding

```python
import gribx

idx = gribx.GribIndex.open("forecast.grib2")
print(len(idx), idx.short_names())
values = idx.decode_batch([0, 1, 2], dtype="float32")
```

## Streaming GRIB1/GRIB2 Writing

```python
import gribx

gribx.to_grib(ds, "output.grib2", packing="ccsds")
```

See the [Python API Reference](../api/index.md) and [CLI Reference](../cli/index.md) for complete signatures and flags.
"""
    (guides_dir / "quickstart.md").write_text(quickstart, encoding="utf-8")

    arch_raw = (REPO_ROOT / "ARCHITECTURE.md").read_text(encoding="utf-8")
    arch_md = _rewrite_repo_links(arch_raw)
    (guides_dir / "architecture.md").write_text(arch_md, encoding="utf-8")

    planner_guide = """# Resource Planner, Streaming Writer & Lakehouse

## Dynamic Resource Budgets

`gribx` probes OS, cgroup, and HPC scheduler memory limits and coordinates intra-process Rayon threads and wavefront buffers via `resource_budget`:

```python
import gribx

mem = gribx.probe_system_memory()
with gribx.resource_budget(max_mem_bytes=2 * 1024**3, max_threads=4):
    ds = gribx.open_dataset("era5.grib2", chunks="plan")
    gribx.to_grib(ds, "out.grib2", packing="ccsds")
```

## Streaming `GribWriter` & `EncodePool`

Use `GribWriter` to stream large datasets or `DataTree` objects with bounded memory wavefronts and optional `.gz`/`.zst` output compression:

```python
import gribx

with gribx.GribWriter("streamed.grib2") as writer:
    est = writer.estimate_buffer_bytes(message_count=24, points_per_message=721 * 1440)
    writer.write_dataset(ds, packing="ccsds")
```

## Persistent SQLite `GribCatalog` & Virtual References

Build persistent SQLite catalogs for large GRIB archives and query them via SQL pushdown, or export Zarr v3 / Kerchunk virtual references without copying payloads.

- See [`gribx.planner`](../api/planner.md)
- See [`gribx.writer`](../api/writer.md)
- See [`gribx.catalog`](../api/catalog.md)
- See [`gribx.remote`](../api/remote.md)
"""
    (guides_dir / "planner-and-writing.md").write_text(planner_guide, encoding="utf-8")

    return [
        ("Quickstart & Usage", "guides/quickstart.md"),
        ("Architecture", "guides/architecture.md"),
        ("Planner, Writer & Lakehouse", "guides/planner-and-writing.md"),
    ]


def _write_home_page(docs_root: Path, version: str, cli_count: int) -> None:
    home = f"""# gribx Reference Documentation

Welcome to the searchable reference documentation for **gribx** (`v{version}`), the pure-Rust GRIB1/GRIB2 reader, writer, CLI, and `xarray` backend.

<div class="grid cards" markdown>

-   **Quickstart & Guides**

    Install prebuilt wheels, open multi-grid GRIB datasets in `xarray`, configure dynamic `resource_budget` limits, and inspect the 4-crate Rust architecture.

    [Read Guides](guides/quickstart.md)

-   **Python API Reference**

    Full signatures, type annotations, and docstrings for every public module and the native `_gribx_rs` Rust extension stub.

    [Browse Python API](api/index.md)

-   **CLI Reference ({cli_count} Commands)**

    Complete usage synopses, positional arguments, and option tables for every `gribx` subcommand (`ls`, `dump`, `filter`, `repack`, `catalog`, `doctor`, and more).

    [Browse CLI Commands](cli/index.md)

-   **Landing Page & Architecture Atlas**

    Return to the interactive launch overview or explore the zoomable crate & codec blueprint canvas.

    <a href="../">Landing Page</a> · <a href="../atlas.html">Architecture Atlas</a>

</div>
"""
    (docs_root / "index.md").write_text(home, encoding="utf-8")


def _stage_a11y_assets(docs_root: Path) -> None:
    assets = (
        (DOCS_DIR / "reference-a11y.css", docs_root / "stylesheets/reference-a11y.css"),
        (DOCS_DIR / "stylesheets/a11y.css", docs_root / "stylesheets/a11y.css"),
        (DOCS_DIR / "javascripts/a11y.js", docs_root / "javascripts/a11y.js"),
    )
    for src, dst in assets:
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)


def _stage_theme_overrides(stage_dir: Path) -> Path:
    overrides_dir = stage_dir / "overrides"
    partials_dir = overrides_dir / "partials"
    partials_dir.mkdir(parents=True, exist_ok=True)

    main_html = """{% extends "base.html" %}
{% block extrahead %}
  {{ super() }}
  <meta name="skyborn-portal-prefix" content="{{ config.extra.portal_prefix }}">
  <link rel="preconnect" href="https://fonts.googleapis.com" />
  <link rel="preconnect" href="https://fonts.gstatic.com" crossorigin />
  <link href="https://fonts.googleapis.com/css2?family=Archivo:wdth,wght@100..125,500..800&family=Geist+Mono:wght@400;500;600;700&family=Inter:wght@400;500;600&display=swap" rel="stylesheet" />
  <script>
    (function () {
      try {
        var prefix = "{{ config.extra.portal_prefix }}";
        var savedTheme = localStorage.getItem(prefix + "-theme") || localStorage.getItem(prefix + "-atlas-theme");
        var prefersDark = window.matchMedia && window.matchMedia("(prefers-color-scheme: dark)").matches;
        var theme = (savedTheme === "dark" || savedTheme === "light") ? savedTheme : (prefersDark ? "dark" : "light");
        document.documentElement.setAttribute("data-theme", theme);
        var scope = new URL("{{ config.extra.scope | d(base_url) }}", location);
        if (savedTheme === "dark" || savedTheme === "light") {
          var isDark = savedTheme === "dark";
          localStorage.setItem(
            scope.pathname + ".__palette",
            JSON.stringify({
              index: isDark ? 1 : 0,
              color: {
                media: isDark ? "(prefers-color-scheme: dark)" : "(prefers-color-scheme: light)",
                scheme: isDark ? "slate" : "default",
                primary: "custom",
                accent: "custom"
              }
            })
          );
        }
        var savedContrast = localStorage.getItem(prefix + "-contrast");
        var prefersMore = window.matchMedia && window.matchMedia("(prefers-contrast: more)").matches;
        if (savedContrast === "high" || savedContrast === "standard") {
          document.documentElement.setAttribute("data-contrast", savedContrast);
        } else if (prefersMore) {
          document.documentElement.setAttribute("data-contrast", "high");
        }
      } catch (e) {}
    })();
  </script>
{% endblock %}
"""
    (overrides_dir / "main.html").write_text(main_html, encoding="utf-8")

    tabs_html = """{% import "partials/tabs-item.html" as item with context %}
<nav class="md-tabs" aria-label="{{ lang.t('tabs') }}" data-md-component="tabs">
  <div class="md-grid">
    <ul class="md-tabs__list">
      {% for nav_item in nav.items %}
        {{ item.render(nav_item) }}
      {% endfor %}
      <li class="md-tabs__item md-tabs__item--portal-start">
        <a href="{{ base_url }}/../" class="md-tabs__link md-tabs__link--portal">Landing Page</a>
      </li>
      <li class="md-tabs__item">
        <a href="{{ base_url }}/../atlas.html" class="md-tabs__link md-tabs__link--portal">Architecture Atlas</a>
      </li>
    </ul>
  </div>
</nav>
"""
    (partials_dir / "tabs.html").write_text(tabs_html, encoding="utf-8")

    nav_html = """{% import "partials/nav-item.html" as item with context %}
{% set class = "md-nav md-nav--primary" %}
{% if "navigation.tabs" in features %}
  {% set class = class ~ " md-nav--lifted" %}
{% endif %}
{% if "toc.integrate" in features %}
  {% set class = class ~ " md-nav--integrated" %}
{% endif %}
<nav class="{{ class }}" aria-label="{{ lang.t('nav') }}" data-md-level="0">
  <label class="md-nav__title" for="__drawer">
    <a href="{{ config.extra.homepage | d(nav.homepage.url, true) | url }}" title="{{ config.site_name | e }}" class="md-nav__button md-logo" aria-label="{{ config.site_name }}" data-md-component="logo">
      {% include "partials/logo.html" %}
    </a>
    {{ config.site_name }}
  </label>
  {% if config.repo_url %}
    <div class="md-nav__source">
      {% include "partials/source.html" %}
    </div>
  {% endif %}
  <ul class="md-nav__list" data-md-scrollfix>
    {% for nav_item in nav.items %}
      {% set path = "__nav_" ~ loop.index %}
      {{ item.render(nav_item, path, 1) }}
    {% endfor %}
    <li class="md-nav__item">
      <a href="{{ base_url }}/../" class="md-nav__link">Landing Page</a>
    </li>
    <li class="md-nav__item">
      <a href="{{ base_url }}/../atlas.html" class="md-nav__link">Architecture Atlas</a>
    </li>
  </ul>
</nav>
"""
    (partials_dir / "nav.html").write_text(nav_html, encoding="utf-8")
    return overrides_dir


def _build_docs_manifest(
    version: str,
    guide_nav: list[tuple[str, str]],
    cli_entries: list[dict[str, Any]],
) -> dict[str, Any]:
    guides = [
        {
            "slug": Path(path).stem,
            "title": label,
            "url": f"reference/guides/{Path(path).stem}/",
        }
        for label, path in guide_nav
    ]
    api_modules = [
        {
            "slug": slug,
            "title": title,
            "module": module_path,
            "url": f"reference/api/{slug}/",
        }
        for slug, title, module_path in API_MODULES
    ]
    return {
        "package": "gribx",
        "version": version,
        "guides": guides,
        "api_modules": api_modules,
        "cli_commands": cli_entries,
        "cli_aliases": [],
        "counts": {
            "guides": len(guides),
            "api_modules": len(api_modules),
            "cli_canonical": len(cli_entries),
            "cli_aliases": 0,
            "cli_total": len(cli_entries),
        },
    }


def _validate_docs_manifest_parity(manifest: dict[str, Any], docs_dir: Path = DOCS_DIR) -> None:
    """Fail fast if landing-page links or Atlas refUrls drift from generated reference pages."""
    errors: list[str] = []
    valid_urls = {
        "reference/",
        "reference/guides/",
        "reference/api/",
        "reference/cli/",
    }
    for entry in manifest["guides"]:
        valid_urls.add(entry["url"])
    for entry in manifest["api_modules"]:
        valid_urls.add(entry["url"])
    for entry in manifest["cli_commands"]:
        valid_urls.add(entry["url"])

    index_path = docs_dir / "index.html"
    if index_path.exists():
        index_html = index_path.read_text(encoding="utf-8")
        for guide in manifest["guides"]:
            if f'href="{guide["url"]}"' not in index_html:
                errors.append(f"docs/index.html missing guide link {guide['url']!r}")
        for cmd in manifest["cli_commands"]:
            if f'href="{cmd["url"]}"' not in index_html:
                errors.append(f"docs/index.html missing CLI link {cmd['url']!r}")

    atlas_path = docs_dir / "atlas.html"
    if atlas_path.exists():
        atlas_html = atlas_path.read_text(encoding="utf-8")
        if 'href="reference/"' not in atlas_html:
            errors.append("docs/atlas.html missing topbar Reference link ('reference/')")
        for match in re.finditer(r"refUrl:\s*['\"]([^'\"]+)['\"]", atlas_html):
            ref_url = match.group(1)
            if ref_url not in valid_urls:
                errors.append(f"docs/atlas.html refUrl {ref_url!r} does not match any generated page")

    if errors:
        raise ValueError("Docs manifest parity check failed:\n- " + "\n- ".join(errors))


def _write_mkdocs_config(
    stage_dir: Path,
    guide_nav: list[tuple[str, str]],
    api_nav: list[tuple[str, str]],
    cli_nav: list[tuple[str, str]],
) -> Path:
    def _yaml_nav(items: list[tuple[str, str]], indent: int = 4) -> str:
        pad = " " * indent
        return "\n".join(f'{pad}- "{label}": {path}' for label, path in items)

    config = f"""site_name: gribx Documentation
site_description: Pure-Rust GRIB1/GRIB2 reader, writer, CLI, and zero-lock xarray backend
repo_name: skyborn-org/gribx
repo_url: {REPO_URL}
docs_dir: docs
use_directory_urls: true

theme:
  name: material
  custom_dir: overrides
  font: false
  palette:
    - media: "(prefers-color-scheme: light)"
      scheme: default
      primary: custom
      accent: custom
      toggle:
        icon: material/brightness-7
        name: Switch to dark mode
    - media: "(prefers-color-scheme: dark)"
      scheme: slate
      primary: custom
      accent: custom
      toggle:
        icon: material/brightness-4
        name: Switch to light mode
  features:
    - navigation.tabs
    - navigation.sections
    - navigation.top
    - navigation.indexes
    - search.suggest
    - search.highlight
    - content.code.copy

extra:
  portal_prefix: gribx

plugins:
  - search
  - mkdocstrings:
      default_handler: python
      handlers:
        python:
          paths:
            - "{SRC_DIR.as_posix()}"
          options:
            allow_inspection: false
            docstring_style: numpy
            show_source: false
            show_root_heading: true
            merge_init_into_class: true
            separate_signature: true
            show_signature_annotations: true

markdown_extensions:
  - admonition
  - attr_list
  - md_in_html
  - tables
  - toc:
      permalink: true
  - pymdownx.details
  - pymdownx.highlight:
      anchor_linenums: true
  - pymdownx.superfences

extra_css:
  - stylesheets/reference-a11y.css
  - stylesheets/a11y.css

extra_javascript:
  - javascripts/a11y.js

nav:
  - Home: index.md
  - Guides:
{_yaml_nav(guide_nav)}
  - Python API:
{_yaml_nav(api_nav)}
  - CLI Reference:
{_yaml_nav(cli_nav)}
"""
    cfg_path = stage_dir / "mkdocs.yml"
    cfg_path.write_text(config, encoding="utf-8")
    return cfg_path


def build_docs(output_dir: Path) -> None:
    _validate_static_docs_a11y(DOCS_DIR)
    version = _read_version()
    _copy_static_root(output_dir)

    with tempfile.TemporaryDirectory(prefix="gribx-docs-") as tmp:
        stage_dir = Path(tmp)
        docs_root = stage_dir / "docs"
        docs_root.mkdir(parents=True, exist_ok=True)

        guide_nav = _generate_guides(docs_root, version)
        api_nav = _generate_api_docs(docs_root)
        cli_nav, cli_entries = _generate_cli_docs(docs_root)
        manifest = _build_docs_manifest(version, guide_nav, cli_entries)
        _validate_docs_manifest_parity(manifest, DOCS_DIR)
        (output_dir / "docs-manifest.json").write_text(
            json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
        )
        _write_home_page(docs_root, version, cli_count=len(cli_entries))
        _stage_a11y_assets(docs_root)
        _stage_theme_overrides(stage_dir)
        cfg_path = _write_mkdocs_config(stage_dir, guide_nav, api_nav, cli_nav)

        site_dir = output_dir / "reference"
        env = os.environ.copy()
        env["PYTHONDONTWRITEBYTECODE"] = "1"
        subprocess.run(
            [
                sys.executable,
                "-B",
                "-m",
                "mkdocs",
                "build",
                "--strict",
                "-f",
                str(cfg_path),
                "-d",
                str(site_dir),
            ],
            check=True,
            env=env,
        )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build gribx landing page and MkDocs reference subsite.")
    parser.add_argument(
        "--output",
        type=Path,
        required=True,
        help="Destination HTML directory (e.g. $READTHEDOCS_OUTPUT/html).",
    )
    args = parser.parse_args(argv)
    build_docs(args.output.resolve())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
