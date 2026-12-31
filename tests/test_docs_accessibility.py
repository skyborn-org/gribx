"""Static accessibility checks for documentation topbar controls."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent


def _load_build_docs():
    spec = importlib.util.spec_from_file_location("build_docs", REPO_ROOT / "tools" / "build_docs.py")
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_static_docs_accessibility_passes_on_repo_docs() -> None:
    build_docs = _load_build_docs()
    build_docs._validate_static_docs_a11y(REPO_ROOT / "docs")


def test_static_docs_accessibility_rejects_missing_i18n_aria(tmp_path: Path) -> None:
    build_docs = _load_build_docs()
    (tmp_path / "index.html").write_text(
        '<button type="button" id="contrast-toggle" class="tool-btn" aria-label="Toggle high contrast mode">'
        '<span aria-hidden="true">◐</span></button>',
        encoding="utf-8",
    )
    (tmp_path / "app.js").write_text("var I18N = { en: {}, zh: {} };", encoding="utf-8")
    with pytest.raises(ValueError, match="must define data-i18n-aria"):
        build_docs._validate_static_docs_a11y(tmp_path)


def test_static_docs_accessibility_rejects_label_in_name_mismatch(tmp_path: Path) -> None:
    build_docs = _load_build_docs()
    (tmp_path / "index.html").write_text(
        '<button type="button" id="contrast-toggle" class="tool-btn" '
        'aria-label="Toggle high contrast mode" data-i18n-aria="aria.contrastToggle">'
        '<span aria-hidden="true">HC</span></button>',
        encoding="utf-8",
    )
    (tmp_path / "app.js").write_text(
        "var I18N = { en: { 'aria.contrastToggle': 'Toggle high contrast mode' }, "
        "zh: { 'aria.contrastToggle': '切换高对比度模式' } };",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Label in Name"):
        build_docs._validate_static_docs_a11y(tmp_path)


def test_static_docs_accessibility_rejects_missing_zh_translation(tmp_path: Path) -> None:
    build_docs = _load_build_docs()
    (tmp_path / "index.html").write_text(
        '<button type="button" id="contrast-toggle" class="tool-btn" '
        'aria-label="Toggle high contrast mode" data-i18n-aria="aria.contrastToggle">'
        '<svg aria-hidden="true" focusable="false"></svg></button>',
        encoding="utf-8",
    )
    (tmp_path / "app.js").write_text(
        "var I18N = { en: { 'aria.contrastToggle': 'Toggle high contrast mode' }, zh: {} };",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match=r"missing I18N\.zh\['aria\.contrastToggle'\]"):
        build_docs._validate_static_docs_a11y(tmp_path)


def test_docs_manifest_parity_passes_on_repo_docs(tmp_path: Path) -> None:
    build_docs = _load_build_docs()
    guide_nav = build_docs._generate_guides(tmp_path, "0.9.0")
    _, cli_entries = build_docs._generate_cli_docs(tmp_path)
    manifest = build_docs._build_docs_manifest("0.9.0", guide_nav, cli_entries)
    assert manifest["counts"]["guides"] == 3
    assert manifest["counts"]["cli_canonical"] == 18
    build_docs._validate_docs_manifest_parity(manifest, REPO_ROOT / "docs")


def test_docs_manifest_parity_rejects_broken_atlas_ref_url(tmp_path: Path) -> None:
    build_docs = _load_build_docs()
    manifest = {
        "guides": [{"slug": "quickstart", "title": "Quickstart", "url": "reference/guides/quickstart/"}],
        "api_modules": [],
        "cli_commands": [{"name": "info", "summary": "Info", "url": "reference/cli/info/", "aliases": []}],
    }
    (tmp_path / "index.html").write_text(
        '<a href="reference/guides/quickstart/">Q</a><a href="reference/cli/info/">info</a>',
        encoding="utf-8",
    )
    (tmp_path / "atlas.html").write_text(
        '<a href="reference/">Ref</a> { id: "x", refUrl: "reference/api/does-not-exist/" }',
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="does not match any generated page"):
        build_docs._validate_docs_manifest_parity(manifest, tmp_path)


def test_theme_overrides_include_portal_return_links(tmp_path: Path) -> None:
    build_docs = _load_build_docs()
    overrides = build_docs._stage_theme_overrides(tmp_path)
    tabs_html = (overrides / "partials" / "tabs.html").read_text(encoding="utf-8")
    assert "{{ base_url }}/../" in tabs_html
    assert "{{ base_url }}/../atlas.html" in tabs_html
    main_html = (overrides / "main.html").read_text(encoding="utf-8")
    assert "skyborn-portal-prefix" in main_html
    assert ".__palette" in main_html
