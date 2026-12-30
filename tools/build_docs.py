"""Build the gribx static landing portal and MkDocs Material /reference/ subsite.

Pure-Python build script: extracts Python APIs statically from source modules
and PEP 561 ``.pyi`` stubs (via Griffe / mkdocstrings with ``allow_inspection:
false``) and introspects the ``argparse`` CLI without compiling Rust.
"""

from __future__ import annotations

import argparse
import importlib
import os
import re
import shutil
import subprocess
import sys
import tempfile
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


def _generate_cli_docs(docs_root: Path) -> list[tuple[str, str]]:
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

    (cli_dir / "index.md").write_text("\n".join(index_lines) + "\n", encoding="utf-8")
    return nav_entries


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
    for rel_path in (Path("stylesheets/a11y.css"), Path("javascripts/a11y.js")):
        src = DOCS_DIR / rel_path
        dst = docs_root / rel_path
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)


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
  palette:
    - media: "(prefers-color-scheme: light)"
      scheme: default
      primary: teal
      accent: deep orange
      toggle:
        icon: material/brightness-7
        name: Switch to dark mode
    - media: "(prefers-color-scheme: dark)"
      scheme: slate
      primary: teal
      accent: deep orange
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
    version = _read_version()
    _copy_static_root(output_dir)

    with tempfile.TemporaryDirectory(prefix="gribx-docs-") as tmp:
        stage_dir = Path(tmp)
        docs_root = stage_dir / "docs"
        docs_root.mkdir(parents=True, exist_ok=True)

        guide_nav = _generate_guides(docs_root, version)
        api_nav = _generate_api_docs(docs_root)
        cli_nav = _generate_cli_docs(docs_root)
        _write_home_page(docs_root, version, cli_count=len(cli_nav) - 1)
        _stage_a11y_assets(docs_root)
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
