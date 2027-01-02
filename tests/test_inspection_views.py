"""Tests for unified plain-text __repr__() and escaped _repr_html_() views in gribx."""

from __future__ import annotations

from pathlib import Path

import numpy as np

import gribx
from gribx._gribx_rs import GribIndex
from gribx._repr import render_html_card


def _write_sample_grib2(path: Path, *, count: int = 2) -> None:
    vals = np.linspace(270.0, 300.0, 12, dtype=np.float32).reshape(3, 4)
    chunks: list[bytes] = []
    for i in range(count):
        msg = gribx.encode_grib2_message(
            vals,
            {
                "shortName": "t" if i % 2 == 0 else "u",
                "typeOfLevel": "isobaricInhPa",
                "level": 500 + i * 50,
                "dataDate": 20250101 + (i % 3),
                "dataTime": 0,
                "forecastTime": i * 6,
                "Ni": 4,
                "Nj": 3,
                "latitudeOfFirstGridPointInDegrees": 10.0,
                "latitudeOfLastGridPointInDegrees": 0.0,
                "longitudeOfFirstGridPointInDegrees": 0.0,
                "longitudeOfLastGridPointInDegrees": 15.0,
            },
        )
        chunks.append(bytes(msg))
    path.write_bytes(b"".join(chunks))


def test_grib_index_repr_and_html_and_truncation(tmp_path: Path) -> None:
    grib_path = tmp_path / "many.grib2"
    _write_sample_grib2(grib_path, count=15)

    idx = GribIndex.open(str(grib_path))
    text = repr(idx)
    html_out = idx._repr_html_()

    assert "gribx.GribIndex" in text
    assert "15 messages" in text
    assert "GRIB2" in text
    assert "t, u" in text
    assert "... (3 more)" in text

    assert "gx-card" in html_out
    assert "gribx.GribIndex" in html_out
    assert "15 messages" in html_out
    assert "... (3 more)" in html_out
    assert "color-scheme:light dark" in html_out
    assert "rgba(128,128,128,0.9)" not in html_out
    assert "rgba(128,128,128,0.85)" not in html_out
    assert "light-dark(#525252,#b8b8b8)" in html_out
    assert "light-dark(#fde8e8,#5c1212)" in html_out
    assert "light-dark(#9b1c1c,#fecaca)" in html_out
    assert (
        "<div class='gx-table-wrap' tabindex='0' role='region' aria-label='Messages (showing 12 of 15)'>"
    ) in html_out
    assert "<th scope='col'>shortName</th>" in html_out

    empty_idx = GribIndex.from_bytes(b"")
    assert "0 messages" in repr(empty_idx)
    assert "(empty GribIndex)" in empty_idx._repr_html_()


def test_fieldlist_repr_and_html_metadata_only(tmp_path: Path, monkeypatch: object) -> None:
    grib_path = tmp_path / "fields.grib2"
    _write_sample_grib2(grib_path, count=14)

    fl = gribx.open_fieldlist(str(grib_path))

    # Ensure inspection never triggers Section 7 payload decoding.
    def _fail_decode(*_args: object, **_kwargs: object) -> None:
        raise AssertionError("Inspection must not decode GRIB payloads")

    monkeypatch.setattr(gribx.Field, "to_numpy", _fail_decode)  # type: ignore[attr-defined]

    text = repr(fl)
    html_out = fl._repr_html_()

    assert "gribx.FieldList" in text
    assert "14 fields" in text
    assert "GRIB2" in text
    assert "t, u" in text
    assert "... (2 more)" in text

    assert "gx-card" in html_out
    assert "14 fields" in html_out
    assert "... (2 more)" in html_out

    empty = gribx.FieldList()
    assert "0 fields" in repr(empty)
    assert "(empty FieldList)" in empty._repr_html_()


def test_grib_catalog_repr_html_escaping_and_closed(tmp_path: Path) -> None:
    grib_path = tmp_path / "cat.grib2"
    _write_sample_grib2(grib_path, count=3)
    db_path = tmp_path / "cat_<script>alert(1)</script>.sqlite"

    cat = gribx.GribCatalog.build([str(grib_path)], str(db_path))
    text = repr(cat)
    html_out = cat._repr_html_()

    assert "gribx.GribCatalog" in text
    assert "1 files" in text
    assert "3 messages" in text
    assert "shortNames" in text
    assert "dates" in text

    assert "gx-card" in html_out
    assert "<script>" not in html_out
    assert "&lt;script&gt;alert(1)&lt;/script&gt;" in html_out

    cat.close()
    assert "CLOSED" in repr(cat)
    closed_html = cat._repr_html_()
    assert "CLOSED" in closed_html
    assert "gx-badge-closed" in closed_html


def test_repr_html_helper_escapes_all_fields() -> None:
    xss = "<img src=x onerror=\"alert('x')\">"
    html_out = render_html_card(
        "gribx.Test",
        subtitle=xss,
        badges=[(xss, False)],
        fields=[("k<1>", xss)],
        table=("T<b>1</b>", ("col<1>",), [[xss]], 1),
    )
    assert "<img src=x" not in html_out
    assert "<b>1</b>" not in html_out
    assert "&lt;img src=x onerror=&quot;alert(&#x27;x&#x27;)&quot;&gt;" in html_out


def test_repr_html_contrast_tokens_and_scroll_wrapper() -> None:
    html_out = render_html_card(
        "gribx.GribCatalog",
        badges=[("CLOSED", True)],
        fields=[("path", "sample.sqlite")],
        table=("Messages (2)", ("shortName", "level"), [["t", 500]], 1),
    )
    assert "color-scheme: light dark;" in html_out
    assert "rgba(128, 128, 128, 0.9)" not in html_out
    assert "rgba(128, 128, 128, 0.85)" not in html_out
    assert "--jp-error-color1" not in html_out
    assert "rgba(200, 60, 60, 0.18)" not in html_out
    assert "light-dark(#525252, #b8b8b8)" in html_out
    assert "light-dark(#fde8e8, #5c1212)" in html_out
    assert "light-dark(#9b1c1c, #fecaca)" in html_out
    assert "@media (prefers-color-scheme: dark)" in html_out
    assert ".gx-table-wrap:focus-visible" in html_out
    assert (
        "<div class='gx-table-wrap' tabindex='0' role='region' aria-label='Messages (2)'>"
        "<table class='gx-table'><thead><tr><th scope='col'>shortName</th><th scope='col'>level</th></tr></thead>"
    ) in html_out


def _assert_columns_aligned(table_lines: list[str], expected_headers: tuple[str, ...]) -> None:
    """Assert that header, dash separator, and all data rows start every column at the same offsets."""
    assert len(table_lines) >= 3
    header_line = table_lines[0]
    sep_line = table_lines[1]
    offsets = [header_line.index(h) for h in expected_headers]
    assert offsets == sorted(offsets)
    # Separator line has dashes starting at every column offset
    for col_start in offsets:
        assert sep_line[col_start] == "-"
    # Every data row has non-space content starting at each column offset
    for data_line in table_lines[2:]:
        for col_start in offsets:
            assert col_start < len(data_line), f"Line too short for column offset {col_start}: {data_line!r}"
            assert data_line[col_start] != " ", (
                f"Misaligned column at offset {col_start} in line: {data_line!r}"
            )


def test_plain_text_table_headers_and_column_alignment(tmp_path: Path) -> None:
    from gribx._repr import FieldTable

    # 3-row FieldTable
    tbl = FieldTable(
        ("shortName", "typeOfLevel", "level"),
        [
            ("2t", "surface", 0),
            ("t", "isobaricInhPa", 500),
            ("gh", "isobaricInhPa", 1000),
        ],
        title="gribx.FieldTable",
    )
    tbl_lines = repr(tbl).splitlines()
    hdr_idx = next(
        i
        for i, line in enumerate(tbl_lines)
        if line.startswith("    ") and "shortName" in line and "level" in line
    )
    _assert_columns_aligned(tbl_lines[hdr_idx : hdr_idx + 5], ("shortName", "typeOfLevel", "level"))

    # FieldList repr
    grib_path = tmp_path / "aligned.grib2"
    _write_sample_grib2(grib_path, count=3)
    fl = gribx.open_fieldlist(str(grib_path))
    fl_lines = repr(fl).splitlines()
    fl_hdr_idx = next(
        i
        for i, line in enumerate(fl_lines)
        if line.startswith("    ") and "shortName" in line and "gridType" in line
    )
    _assert_columns_aligned(
        fl_lines[fl_hdr_idx : fl_hdr_idx + 5],
        ("#", "shortName", "typeOfLevel", "level", "dataDate", "endStep", "gridType"),
    )

    # GribCatalog repr key-value alignment
    db_path = tmp_path / "aligned.sqlite"
    cat = gribx.GribCatalog.build([str(grib_path)], str(db_path))
    try:
        cat_lines = [line for line in repr(cat).splitlines() if " : " in line]
        colon_positions = {line.index(" : ") for line in cat_lines}
        assert len(colon_positions) == 1
    finally:
        cat.close()


def test_field_repr_html_metadata_only_and_escaping(tmp_path: Path, monkeypatch: object) -> None:
    grib_path = tmp_path / "single_field.grib2"
    _write_sample_grib2(grib_path, count=1)

    fl = gribx.open_fieldlist(str(grib_path))
    field = fl[0]

    def _fail_decode(*_args: object, **_kwargs: object) -> None:
        raise AssertionError("Field inspection must not decode Section 7 payloads")

    monkeypatch.setattr(gribx.Field, "to_numpy", _fail_decode)  # type: ignore[attr-defined]

    text = repr(field)
    assert text.startswith("Field(shortName='t'")

    html_out = field._repr_html_()
    assert "gx-card" in html_out
    assert "gribx.Field" in html_out
    assert "GRIB2" in html_out
    assert "(3, 4)" in html_out
    assert "isobaricInhPa" in html_out
    assert "500" in html_out

    # Verify HTML escaping on dynamic metadata
    field._meta_cache = {**field._raw_meta(), "shortName": "<img src=x onerror=1>", "name": "<b>Temp</b>"}
    xss_html = field._repr_html_()
    assert "<img src=x" not in xss_html
    assert "<b>Temp</b>" not in xss_html
    assert "&lt;img src=x onerror=1&gt;" in xss_html
    assert "&lt;b&gt;Temp&lt;/b&gt;" in xss_html


def test_remote_grib_index_repr_html_closed_and_zero_io() -> None:
    from gribx.remote import RemoteGribIndex

    class _NoIoSource:
        def read_range(self, offset: int, length: int) -> bytes:
            raise AssertionError("RemoteGribIndex inspection must not perform network I/O")

        def read_ranges(self, ranges: list[tuple[int, int]]) -> list[bytes]:
            raise AssertionError("RemoteGribIndex inspection must not perform network I/O")

        def close(self) -> None:
            pass

    entries = [(i * 100, 100, 0) for i in range(15)]
    metas = [
        {
            "shortName": "<t>" if i == 0 else "u",
            "typeOfLevel": "isobaricInhPa",
            "level": 500 + i * 10,
            "dataDate": 20250101,
            "endStep": i * 6,
            "edition": 2,
        }
        for i in range(15)
    ]
    ridx = RemoteGribIndex(
        _NoIoSource(),  # type: ignore[arg-type]
        entries,
        metas,
        url="https://example.test/data_<script>x</script>.grib2?token=secret",
    )
    text = repr(ridx)
    html_out = ridx._repr_html_()
    assert "gribx.RemoteGribIndex" in text
    assert "secret" not in text
    assert "secret" not in html_out
    assert "15 messages" in text
    assert "GRIB2" in text
    assert "... (3 more)" in text
    assert "gx-card" in html_out
    assert "<script>" not in html_out
    assert "&lt;script&gt;x&lt;/script&gt;" in html_out
    assert "&lt;t&gt;" in html_out
    assert "... (3 more)" in html_out

    # Lazy (uncached) metadata mode performs zero I/O
    lazy_idx = RemoteGribIndex(_NoIoSource(), entries[:2], None, url="https://example.test/lazy.grib2")  # type: ignore[arg-type]
    assert "lazy (not cached)" in repr(lazy_idx)
    assert "lazy metadata" in lazy_idx._repr_html_()

    # Empty remote index
    empty_idx = RemoteGribIndex(_NoIoSource(), [], [], url="https://example.test/empty.grib2")  # type: ignore[arg-type]
    assert "0 messages" in repr(empty_idx)
    assert "(empty RemoteGribIndex)" in empty_idx._repr_html_()

    # Closed remote index renders CLOSED badge without stale metadata
    ridx.close()
    closed_text = repr(ridx)
    closed_html = ridx._repr_html_()
    assert "CLOSED" in closed_text
    assert "15 messages" not in closed_text
    assert "CLOSED" in closed_html
    assert "gx-badge-closed" in closed_html


def test_grib_manifest_store_repr_html_closed_and_zero_io() -> None:
    import json

    from gribx.remote import GribManifestStore

    def _no_io_fetcher(*_args: object, **_kwargs: object) -> bytes:
        raise AssertionError("GribManifestStore inspection must not perform network I/O")

    arrays: dict[str, dict[str, object]] = {}
    v2_meta: dict[str, dict[str, object]] = {}
    v2_attrs: dict[str, dict[str, object]] = {}
    manifest: dict[str, dict[str, dict[str, object]]] = {}
    for i in range(14):
        name = "temp<xss>" if i == 0 else f"var_{i}"
        arrays[name] = {
            "zarr_format": 3,
            "node_type": "array",
            "shape": [2, 3, 4],
            "data_type": "float32",
            "chunk_grid": {"name": "regular", "configuration": {"chunk_shape": [1, 3, 4]}},
            "codecs": [],
            "dimension_names": ["step", "lat", "lon"],
            "attributes": {},
        }
        v2_meta[name] = {"zarr_format": 2, "shape": [2, 3, 4], "chunks": [1, 3, 4], "dtype": "<f4"}
        v2_attrs[name] = {}
        manifest[name] = {"0.0.0": {"path": "a.grib2", "offset": 0, "length": 100}}

    store = GribManifestStore(
        arrays=arrays,
        array_v2_meta=v2_meta,
        array_v2_attrs=v2_attrs,
        manifest=manifest,
        missing_chunks={"temp<xss>": ["1.0.0"]},
        codec_descriptors={},
        inline_chunks={},
        virtual_references_json=json.dumps({"version": 1, "refs": {}}),
        dtype="float32",
        zarr_format=3,
        fetcher=_no_io_fetcher,
    )
    text = repr(store)
    html_out = store._repr_html_()
    assert "gribx.GribManifestStore" in text
    assert "zarr v3" in text
    assert "float32" in text
    assert "manifest_chunks" in text
    assert "missing_chunks" in text
    assert "... (2 more)" in text
    assert "gx-card" in html_out
    assert "<xss>" not in html_out
    assert "temp&lt;xss&gt;" in html_out
    assert "1 missing" in html_out
    assert "... (2 more)" in html_out

    # Empty store
    empty_store = GribManifestStore(
        arrays={},
        array_v2_meta={},
        array_v2_attrs={},
        manifest={},
        missing_chunks={},
        codec_descriptors={},
        inline_chunks={},
        virtual_references_json=json.dumps({"version": 1, "refs": {}}),
        dtype="float64",
        zarr_format=2,
        fetcher=_no_io_fetcher,
    )
    assert "0 arrays" in repr(empty_store)
    assert "(empty GribManifestStore)" in empty_store._repr_html_()

    # Closed store
    store.close()
    closed_text = repr(store)
    closed_html = store._repr_html_()
    assert "CLOSED" in closed_text
    assert "CLOSED" in closed_html
    assert "gx-badge-closed" in closed_html


def test_repr_sanitizes_url_credentials_query_and_fragment() -> None:
    from gribx._repr import display_path, sanitize_display_url
    from gribx.fieldlist import Field, _SourceRef
    from gribx.remote import RemoteGribIndex

    raw_url = "https://alice:TOPSECRET@example.com:8443/data/run.grib2?X-Amz-Signature=SIGVAL#fragval"
    clean = sanitize_display_url(raw_url)
    assert clean == "https://example.com:8443/data/run.grib2"
    assert display_path(raw_url) == "run.grib2"
    assert display_path("https://alice:TOPSECRET@example.com/?token=SIGVAL") == "example.com"

    idx = RemoteGribIndex(
        object(),  # type: ignore[arg-type]
        [(0, 100, 0)],
        None,
        url=raw_url,
    )
    for rendered in (repr(idx), idx._repr_html_()):
        assert "https://example.com:8443/data/run.grib2" in rendered
        for secret in ("alice", "TOPSECRET", "SIGVAL", "fragval"):
            assert secret not in rendered

    class _DummyIndex:
        def metadata(self, i: int) -> dict[str, object]:
            return {"shortName": "t", "typeOfLevel": "surface", "level": 0, "gridType": "regular_ll"}

        def sub_index(self, i: int) -> int:
            return i

    src = _SourceRef(_DummyIndex(), raw_url)
    field = Field(
        src,
        0,
        _meta_cache={"shortName": "t", "typeOfLevel": "surface", "level": 0, "Ni": 2, "Nj": 2},
    )
    html_out = field._repr_html_()
    assert "run.grib2" in html_out
    for secret in ("alice", "TOPSECRET", "SIGVAL", "fragval"):
        assert secret not in html_out
