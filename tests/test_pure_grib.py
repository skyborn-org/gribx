"""Self-contained pure-Rust GRIB1/GRIB2 & xarray tests requiring zero external ecCodes/cfgrib."""

from __future__ import annotations

import io
import struct
import sys

import numpy as np
import pytest
import xarray as xr

import gribx

sys.dont_write_bytecode = True


def _build_grib1_regular_ll(
    values_u8: bytes = b"\x00\x01\x02\x03",
    hour: int = 12,
    level: int = 850,
) -> bytes:
    sec1 = bytearray(28)
    sec1[0:3] = (28).to_bytes(3, "big")
    sec1[3] = 128  # table2Version
    sec1[4] = 98  # centre (ecmf)
    sec1[5] = 1  # generatingProcessIdentifier
    sec1[6] = 255
    sec1[7] = 0x80  # Section 2 present
    sec1[8] = 130  # param t
    sec1[9] = 100  # isobaricInhPa
    sec1[10:12] = struct.pack(">H", level)
    sec1[12] = 24  # yearOfCentury
    sec1[13] = 1  # month
    sec1[14] = 15  # day
    sec1[15] = hour
    sec1[16] = 0  # minute
    sec1[17] = 1  # hour unit
    sec1[24] = 21  # century

    sec2 = bytearray(32)
    sec2[0:3] = (32).to_bytes(3, "big")
    sec2[4] = 255  # pv_loc none
    sec2[5] = 0  # regular_ll
    sec2[6:10] = struct.pack(">HH", 2, 2)
    sec2[10:13] = (10_000).to_bytes(3, "big")  # +10.0 lat1
    sec2[13:16] = (20_000).to_bytes(3, "big")  # +20.0 lon1
    sec2[16] = 0x80
    sec2[17:20] = (20_000).to_bytes(3, "big")  # +20.0 lat2
    sec2[20:23] = (30_000).to_bytes(3, "big")  # +30.0 lon2
    sec2[23:27] = struct.pack(">HH", 10_000, 10_000)
    sec2[27] = 0x40  # jScansPositively

    sec4_len = 11 + len(values_u8)
    sec4 = bytearray(sec4_len)
    sec4[0:3] = sec4_len.to_bytes(3, "big")
    sec4[3] = 0x00  # grid_simple
    sec4[4:6] = struct.pack(">H", 0)
    sec4[6:10] = bytes.fromhex("42640000")  # IBM float 100.0
    sec4[10] = 8  # bpv
    sec4[11:] = values_u8

    total_len = 8 + len(sec1) + len(sec2) + len(sec4) + 4
    hdr = b"GRIB" + total_len.to_bytes(3, "big") + bytes([1])
    return hdr + bytes(sec1) + bytes(sec2) + bytes(sec4) + b"7777"


def _build_grib2_message(
    drt: int,
    sec5_tail: bytes,
    sec7_payload: bytes,
    hour: int = 0,
    level_pa: int = 50000,
) -> bytes:
    sec1 = bytearray(21)
    sec1[0:4] = struct.pack(">IB", 21, 1)[:4]
    sec1[4] = 1
    sec1[5:7] = struct.pack(">H", 98)
    sec1[9] = 35
    sec1[10] = 1
    sec1[11] = 1
    sec1[12:14] = struct.pack(">H", 2024)
    sec1[14] = 6
    sec1[15] = 1
    sec1[16] = hour
    sec1[20] = 1

    sec3 = bytearray(72)
    sec3[0:4] = struct.pack(">I", 72)
    sec3[4] = 3
    sec3[6:10] = struct.pack(">I", 4)
    sec3[30:34] = struct.pack(">I", 2)
    sec3[34:38] = struct.pack(">I", 2)
    sec3[46:50] = struct.pack(">i", 0)
    sec3[50:54] = struct.pack(">i", 0)
    sec3[54] = 0x30
    sec3[55:59] = struct.pack(">i", 1_000_000)
    sec3[59:63] = struct.pack(">i", 1_000_000)
    sec3[63:67] = struct.pack(">I", 1_000_000)
    sec3[67:71] = struct.pack(">I", 1_000_000)
    sec3[71] = 0x40

    sec4 = bytearray(34)
    sec4[0:4] = struct.pack(">I", 34)
    sec4[4] = 4
    sec4[9] = 0  # Temperature category
    sec4[10] = 0  # Parameter number 0 (t)
    sec4[11] = 2
    sec4[18] = 1
    sec4[22] = 100  # isobaricInPa -> scaled to hPa in ecCodes
    sec4[23] = 0
    sec4[24:28] = struct.pack(">I", level_pa)
    sec4[28] = 255

    sec5_len = 11 + len(sec5_tail)
    sec5 = struct.pack(">IBIH", sec5_len, 5, 4, drt) + sec5_tail
    sec6 = struct.pack(">IBB", 6, 6, 255)
    sec7 = struct.pack(">IB", 5 + len(sec7_payload), 7) + sec7_payload

    total_len = 16 + len(sec1) + len(sec3) + len(sec4) + len(sec5) + len(sec6) + len(sec7) + 4
    hdr = b"GRIB\x00\x00\x00\x02" + struct.pack(">Q", total_len)
    return hdr + bytes(sec1) + bytes(sec3) + bytes(sec4) + sec5 + sec6 + sec7 + b"7777"


def test_pure_grib1_and_grib2_decode_and_xarray(tmp_path):
    fallback_loaded_before = "gribx.fallback" in sys.modules
    eccodes_loaded_before = "eccodes" in sys.modules
    msg1_a = _build_grib1_regular_ll(b"\x00\x01\x02\x03", hour=0, level=850)
    msg1_b = _build_grib1_regular_ll(b"\x04\x05\x06\x07", hour=0, level=500)
    g1_path = tmp_path / "pure_g1.grib"
    g1_path.write_bytes(msg1_a + msg1_b)

    idx = gribx.GribIndex.open(str(g1_path))
    assert len(idx) == 2
    metas = idx.metadata()
    assert metas[0]["shortName"] == "t"
    assert metas[0]["edition"] == 1
    assert metas[0]["typeOfLevel"] == "isobaricInhPa"
    assert metas[0]["level"] == 850
    assert metas[1]["level"] == 500

    batch = idx.decode_batch([0, 1], dtype="float64")
    np.testing.assert_allclose(
        batch,
        [[100.0, 101.0, 102.0, 103.0], [104.0, 105.0, 106.0, 107.0]],
        atol=0.0,
        rtol=0.0,
    )

    ds = xr.open_dataset(g1_path, engine="gribx").load()
    assert ds["t"].shape == (2, 2, 2)
    np.testing.assert_allclose(ds["latitude"].to_numpy(), [10.0, 20.0], atol=1e-12)
    np.testing.assert_allclose(ds["longitude"].to_numpy(), [20.0, 30.0], atol=1e-12)
    # hypercube levels sorted ascending for default isobaric order when squeeze/index builds
    assert set(ds["isobaricInhPa"].to_numpy().tolist()) == {500.0, 850.0}
    dss = gribx.open_datasets(str(g1_path))
    assert len(dss) == 1
    if not fallback_loaded_before:
        assert "gribx.fallback" not in sys.modules
    if not eccodes_loaded_before and "cfgrib" not in sys.modules:
        assert "eccodes" not in sys.modules

    # GRIB2 simple packing (5.0) + IEEE-64 (5.4)
    sec5_simple = struct.pack(">fhhBB", 250.0, 0, 0, 8, 0)
    msg2_simple = _build_grib2_message(0, sec5_simple, bytes([1, 2, 3, 4]))
    msg2_ieee = _build_grib2_message(
        4,
        bytes([2]),  # 64-bit IEEE float
        struct.pack(">dddd", 1.5, -2.25, 3.75, 0.0),
    )
    idx2 = gribx.GribIndex.from_bytes(msg2_simple + msg2_ieee)
    np.testing.assert_allclose(
        idx2.decode_one(0, dtype="float64"), [251.0, 252.0, 253.0, 254.0], atol=0.0, rtol=0.0
    )
    np.testing.assert_allclose(
        idx2.decode_one(1, dtype="float64"), [1.5, -2.25, 3.75, 0.0], atol=0.0, rtol=0.0
    )


def test_pure_error_guards_and_corrupted_recovery(tmp_path):
    valid_msg = _build_grib1_regular_ll(b"\x01\x02\x03\x04", hour=6, level=700)
    bad_prefix = b"GRIB\x00\x00\x50\x01" + b"\x00" * 32
    corrupt_path = tmp_path / "corrupted.grib"
    corrupt_path.write_bytes(bad_prefix + valid_msg)

    idx_strict = gribx.GribIndex.open(str(corrupt_path), skip_corrupted=False)
    assert len(idx_strict) == 0

    idx_recovered = gribx.GribIndex.open(str(corrupt_path), skip_corrupted=True)
    assert len(idx_recovered) == 1
    assert idx_recovered.skipped_offsets == [0]
    np.testing.assert_allclose(
        idx_recovered.decode_one(0, dtype="float64"),
        [101.0, 102.0, 103.0, 104.0],
        atol=0.0,
        rtol=0.0,
    )

    # Precision guard: JPEG2000 bpv=33 (>32) must raise PrecisionLimitError
    sec5_j2k_33 = struct.pack(">fhhBBB", 0.0, 0, 0, 33, 0, 0)
    msg_j2k_33 = _build_grib2_message(40, sec5_j2k_33, b"\xff\x4f\xff\x51")
    idx_j2k = gribx.GribIndex.from_bytes(msg_j2k_33)
    with pytest.raises(gribx.PrecisionLimitError) as exc_info:
        idx_j2k.decode_one(0)
    assert exc_info.value.bits_per_value == 33
    assert exc_info.value.max_supported == 32
    assert exc_info.value.msg_offset == 0
    assert exc_info.value.msg_len == len(msg_j2k_33)
    assert exc_info.value.sub_index == 0
    prec_msg = str(exc_info.value)
    assert 'fallback="eccodes"' in prec_msg
    assert "pip install gribx[eccodes]" in prec_msg
    assert "bitsPerValue=33" in prec_msg

    # Unsupported DRT 65534 must raise UnsupportedPackingError
    msg_unsupported = _build_grib2_message(65534, b"\x00" * 4, b"\x00" * 8)
    idx_unsupported = gribx.GribIndex.from_bytes(msg_unsupported)
    with pytest.raises(gribx.UnsupportedPackingError) as pack_exc_info:
        idx_unsupported.decode_one(0)
    assert pack_exc_info.value.edition == 2
    assert pack_exc_info.value.template == 65534
    assert pack_exc_info.value.msg_offset == 0
    assert pack_exc_info.value.msg_len == len(msg_unsupported)
    assert pack_exc_info.value.sub_index == 0
    pack_msg = str(pack_exc_info.value)
    assert 'fallback="eccodes"' in pack_msg
    assert "pip install gribx[eccodes]" in pack_msg
    assert "65534" in pack_msg


def test_meta_one_sub_index_and_build_field_index(tmp_path):
    msg_a = _build_grib1_regular_ll(b"\x00\x01\x02\x03", hour=0, level=850)
    msg_b = _build_grib1_regular_ll(b"\x04\x05\x06\x07", hour=6, level=500)
    msg_c = _build_grib1_regular_ll(b"\x08\x09\x0a\x0b", hour=12, level=850)
    path = tmp_path / "field_index_test.grib"
    path.write_bytes(msg_a + msg_b + msg_c)

    idx = gribx.GribIndex.open(str(path))
    all_metas = idx.metadata()
    assert len(all_metas) == 3

    for i, expected_meta in enumerate(all_metas):
        assert idx.meta_one(i) == expected_meta
        assert idx.sub_index(i) == expected_meta["subIndex"]

    with pytest.raises(IndexError):
        idx.meta_one(3)
    with pytest.raises(IndexError):
        idx.sub_index(3)

    from gribx.hypercube import GribFieldIndex, INDEX_KEYS, compute_index_keys

    keys = sorted(set(INDEX_KEYS) | {"time", "step", "valid_time"})

    # 1. Empty / None filter matches Python reference 1:1
    rust_all = idx.build_field_index(keys, None)
    assert rust_all is not None
    rust_empty = idx.build_field_index(keys, {})
    assert rust_empty == rust_all

    py_ref = GribFieldIndex.from_grib_index(idx, str(path), keys, metas=all_metas)
    assert rust_all == py_ref.field_ids_index

    # 2. Scalar filter (including int vs float cross-type equality on level:float / level)
    rust_850 = idx.build_field_index(keys, {"level": 850})
    assert rust_850 is not None
    assert [ids for _, ids in rust_850] == [[0], [2]]
    assert rust_850 == py_ref.subindex({"level:float": 850}).field_ids_index

    keys_with_level = compute_index_keys(("time", "step"), filter_by_keys={"level": 850})
    py_ref_level = GribFieldIndex.from_grib_index(idx, str(path), keys_with_level, metas=all_metas)
    assert (
        idx.build_field_index(keys_with_level, {"level": 850})
        == py_ref_level.subindex({"level": 850}).field_ids_index
    )

    rust_hour6 = idx.build_field_index(keys, {"dataTime": 600, "shortName": "t"})
    assert rust_hour6 is not None
    assert [ids for _, ids in rust_hour6] == [[1]]

    # 3. Multi-choice list & tuple filter
    rust_list = idx.build_field_index(keys, {"level": [500, 850]})
    assert rust_list == rust_all
    rust_tuple = idx.build_field_index(keys, {"dataTime": (0, 1200)})
    assert rust_tuple is not None
    assert [ids for _, ids in rust_tuple] == [[0], [2]]
    assert idx.build_field_index(keys, {"level": [1000]}) == []

    # 4. Exotic / unsupported keys cleanly return None for Python fallback
    assert idx.build_field_index(["shortName", "verifying_time"], None) is None
    assert idx.build_field_index(["shortName", "indexing_time"], None) is None
    assert idx.build_field_index(["shortName", "valid_month"], None) is None
    assert idx.build_field_index(["shortName", "customUnknownKey"], None) is None
    assert idx.build_field_index(["shortName"], {"verifying_time": 123}) is None
    assert idx.build_field_index(["shortName"], {"customUnknownKey": "x"}) is None

    # 5. GribFieldIndex.from_grib_index skips metadata() on Rust fast path
    fi_fast = GribFieldIndex.from_grib_index(idx, str(path), keys, filter_by_keys={"level": 850})
    assert fi_fast.metas is None
    assert fi_fast.filter_by_keys == {"level": 850}
    assert fi_fast.first().sub_index == 0
    assert fi_fast.first()["level"] == 850.0


def test_grib_index_lru_cache_and_invalidation(tmp_path, monkeypatch):
    import os
    import gribx.hypercube as hypercube

    gribx.clear_index_cache()
    msg_a = _build_grib1_regular_ll(b"\x00\x01\x02\x03", hour=0, level=850)
    msg_b = _build_grib1_regular_ll(b"\x04\x05\x06\x07", hour=0, level=500)
    path = tmp_path / "cached_multi.grib"
    path.write_bytes(msg_a + msg_b)

    open_calls = 0
    real_open = hypercube.GribIndex.open

    class _CountingGribIndex:
        @staticmethod
        def open(*args, **kwargs):
            nonlocal open_calls
            open_calls += 1
            return real_open(*args, **kwargs)

    monkeypatch.setattr(hypercube, "GribIndex", _CountingGribIndex)

    try:
        # Unfiltered open populates the LRU cache, then filtered opens reuse it.
        with xr.open_dataset(path, engine="gribx") as ds_all:
            assert ds_all["t"].shape == (2, 2, 2)
        assert open_calls == 1

        with xr.open_dataset(
            path, engine="gribx", backend_kwargs={"filter_by_keys": {"level": 850}}
        ) as ds_850:
            assert float(ds_850["isobaricInhPa"].values) == 850.0
            assert ds_850["t"].values.tolist() == [[100.0, 101.0], [102.0, 103.0]]
        assert open_calls == 1

        with xr.open_dataset(
            path, engine="gribx", backend_kwargs={"filter_by_keys": {"level": 500}}
        ) as ds_500:
            assert float(ds_500["isobaricInhPa"].values) == 500.0
            assert ds_500["t"].values.tolist() == [[104.0, 105.0], [106.0, 107.0]]
        assert open_calls == 1

        # cache_index=False bypasses the LRU cache
        with xr.open_dataset(
            path, engine="gribx", backend_kwargs={"filter_by_keys": {"level": 850}, "cache_index": False}
        ) as ds_bypass:
            assert float(ds_bypass["isobaricInhPa"].values) == 850.0
        assert open_calls == 2

        with xr.open_dataset(path, engine="gribx", cache_index=False) as ds_bypass_top:
            assert ds_bypass_top["t"].shape == (2, 2, 2)
        assert open_calls == 3

        # clear_index_cache() forces next cached call to re-open
        gribx.clear_index_cache()
        with xr.open_dataset(path, engine="gribx") as ds_reopen:
            assert ds_reopen["t"].shape == (2, 2, 2)
        assert open_calls == 4

        # Cache invalidation on mtime / content change (on Windows, active Mmap locks file against overwrite)
        msg_c = _build_grib1_regular_ll(b"\x0a\x0b\x0c\x0d", hour=0, level=200)
        if sys.platform != "win32":
            st_before = path.stat()
            path.write_bytes(msg_a + msg_b + msg_c)
            os.utime(path, ns=(st_before.st_atime_ns, st_before.st_mtime_ns + 1_000_000_000))

            with xr.open_dataset(path, engine="gribx") as ds_updated:
                assert sorted(ds_updated["isobaricInhPa"].to_numpy().tolist()) == [200.0, 500.0, 850.0]
            assert open_calls == 5
        else:
            # Verify LRU eviction (max=8) releases the Windows file mapping so re-opening works
            for k in range(8):
                extra = tmp_path / f"extra_{k}.grib"
                extra.write_bytes(msg_a)
                with xr.open_dataset(extra, engine="gribx") as ds_extra:
                    assert float(ds_extra["isobaricInhPa"].values) == 850.0
            assert open_calls == 12
            with xr.open_dataset(path, engine="gribx") as ds_reopened:
                assert ds_reopened["t"].shape == (2, 2, 2)
            assert open_calls == 13

        # Zero .idx sidecar files created
        assert not any(p.name.endswith(".idx") for p in tmp_path.iterdir())
    finally:
        gribx.clear_index_cache()


def test_in_memory_bytes_bytesio_stream_and_open_fieldset():
    msg_a = _build_grib1_regular_ll(b"\x00\x01\x02\x03", hour=0, level=850)
    msg_b = _build_grib1_regular_ll(b"\x04\x05\x06\x07", hour=0, level=500)
    raw = msg_a + msg_b

    ep = gribx.GribxBackendEntrypoint()
    assert ep.guess_can_open(raw)
    assert ep.guess_can_open(bytearray(raw))
    assert ep.guess_can_open(memoryview(raw))
    bio_probe = io.BytesIO(raw)
    assert ep.guess_can_open(bio_probe)
    assert bio_probe.tell() == 0
    assert not ep.guess_can_open(b"NOT_GRIB")

    class _Stream:
        def __init__(self, data: bytes) -> None:
            self._data = data

        def read(self) -> bytes:
            return self._data

    for source in (raw, bytearray(raw), memoryview(raw), io.BytesIO(raw), _Stream(raw)):
        ds = xr.open_dataset(source, engine="gribx").load()
        assert ds["t"].shape == (2, 2, 2)
        assert set(ds["isobaricInhPa"].to_numpy().tolist()) == {500.0, 850.0}

    dss = gribx.open_datasets(io.BytesIO(raw))
    assert len(dss) == 1
    assert dss[0]["t"].shape == (2, 2, 2)

    ds_top = gribx.open_dataset(raw)
    assert ds_top["t"].shape == (2, 2, 2)

    hc = gribx.open_file(io.BytesIO(raw))
    assert "t" in hc.variables
    assert hc.sizes == hc.dimensions
    sizes_copy = hc.sizes
    sizes_copy["bogus"] = 99
    assert "bogus" not in hc.dimensions
    try:
        hc.sizes = {}  # type: ignore[misc]
    except AttributeError:
        pass
    else:
        raise AssertionError("hypercube.Dataset.sizes must be read-only")
    np.testing.assert_allclose(
        hc.variables["t"].data[:, :, :],
        [[[100.0, 101.0], [102.0, 103.0]], [[104.0, 105.0], [106.0, 107.0]]],
        atol=0.0,
    )

    # open_fieldset with mapping of bytes, iterable of bytes, and field dicts
    hc_map = gribx.open_fieldset({"m850": msg_a, "m500": msg_b})
    assert hc_map.variables["t"].data.shape == (2, 2, 2)

    hc_iter = gribx.open_fieldset([msg_a, msg_b], filter_by_keys={"level": 500})
    assert hc_iter.variables["t"].data.shape == (2, 2)
    np.testing.assert_allclose(
        hc_iter.variables["t"].data[:, :],
        [[104.0, 105.0], [106.0, 107.0]],
        atol=0.0,
    )

    arr0 = np.array([[270.0, 271.0], [272.0, 273.0]], dtype=np.float64)
    arr1 = np.array([[280.0, 281.0], [282.0, 283.0]], dtype=np.float64)
    base_keys = dict(
        shortName="t",
        typeOfLevel="isobaricInhPa",
        gridType="regular_ll",
        latitudeOfFirstGridPointInDegrees=20.0,
        latitudeOfLastGridPointInDegrees=10.0,
        longitudeOfFirstGridPointInDegrees=0.0,
        longitudeOfLastGridPointInDegrees=10.0,
        iDirectionIncrementInDegrees=10.0,
        jDirectionIncrementInDegrees=10.0,
        packing="ieee",
        precision=2,
    )
    hc_dicts = gribx.open_fieldset(
        [
            {"values": arr0, "level": 850, **base_keys},
            {"values": arr1, "level": 500, **base_keys},
        ]
    )
    assert hc_dicts.variables["t"].data.shape == (2, 2, 2)
    np.testing.assert_allclose(hc_dicts.variables["t"].data[0, :, :], arr0, atol=0.0)
    np.testing.assert_allclose(hc_dicts.variables["t"].data[1, :, :], arr1, atol=0.0)


def test_open_grib_index_propagates_type_error_without_fallback(tmp_path, monkeypatch):
    """TypeError from GribIndex.open/from_bytes/from_chunks must propagate without retry."""
    import gribx
    from gribx import hypercube

    gribx.clear_index_cache()
    msg = _build_grib1_regular_ll(b"\x00\x01\x02\x03", hour=0, level=850)
    path = tmp_path / "type_err.grib"
    path.write_bytes(msg)

    calls: list[str] = []

    class _BoomGribIndex:
        @staticmethod
        def open(*args, **kwargs):
            calls.append("open")
            raise TypeError("boom open")

        @staticmethod
        def from_bytes(*args, **kwargs):
            calls.append("from_bytes")
            raise TypeError("boom from_bytes")

        @staticmethod
        def from_chunks(*args, **kwargs):
            calls.append("from_chunks")
            raise TypeError("boom from_chunks")

    monkeypatch.setattr(hypercube, "GribIndex", _BoomGribIndex)

    with pytest.raises(TypeError, match="boom open"):
        hypercube._open_grib_index_with_status(path, filter_by_keys={"level": 850}, cache_index=False)
    assert calls == ["open"]

    calls.clear()
    with pytest.raises(TypeError, match="boom from_bytes"):
        hypercube._open_grib_index_with_status(msg, filter_by_keys={"level": 850})
    assert calls == ["from_bytes"]

    calls.clear()
    with pytest.raises(TypeError, match="boom from_chunks"):
        hypercube._open_grib_index_with_status([msg], filter_by_keys={"level": 850})
    assert calls == ["from_chunks"]

    # GribxOnDiskArray.index lazy reopen for memory bytes and chunks also propagates TypeError
    arr_bytes = hypercube.GribxOnDiskArray(
        index=None,  # type: ignore[arg-type]
        metas=None,
        shape=(2, 2),
        field_id_index={},
        source_spec=("memory", False, False, (), True),
    )
    arr_bytes._raw_payload = msg
    calls.clear()
    with pytest.raises(TypeError, match="boom from_bytes"):
        _ = arr_bytes.index
    assert calls == ["from_bytes"]

    arr_chunks = hypercube.GribxOnDiskArray(
        index=None,  # type: ignore[arg-type]
        metas=None,
        shape=(2, 2),
        field_id_index={},
        source_spec=("memory", False, False, (), True),
    )
    arr_chunks._raw_payload = [msg]
    calls.clear()
    with pytest.raises(TypeError, match="boom from_chunks"):
        _ = arr_chunks.index
    assert calls == ["from_chunks"]


def test_open_grib_index_is_partial_filtered_and_cache_hit(tmp_path):
    """_open_grib_index_with_status sets is_partial_filtered=bool(fbk) on open and False on cache hit."""
    import gribx
    from gribx import hypercube

    gribx.clear_index_cache()
    msg_a = _build_grib1_regular_ll(b"\x00\x01\x02\x03", hour=0, level=850)
    msg_b = _build_grib1_regular_ll(b"\x04\x05\x06\x07", hour=0, level=500)
    raw = msg_a + msg_b
    path = tmp_path / "partial_flag.grib"
    path.write_bytes(raw)

    try:
        idx_file_filt, partial_file_filt = hypercube._open_grib_index_with_status(
            path, filter_by_keys={"level": 850}, cache_index=False
        )
        assert partial_file_filt is True
        assert len(idx_file_filt) == 1

        idx_bytes_filt, partial_bytes_filt = hypercube._open_grib_index_with_status(
            raw, filter_by_keys={"level": 850}
        )
        assert partial_bytes_filt is True
        assert len(idx_bytes_filt) == 1

        idx_chunks_filt, partial_chunks_filt = hypercube._open_grib_index_with_status(
            [msg_a, msg_b], filter_by_keys={"level": 500}
        )
        assert partial_chunks_filt is True
        assert len(idx_chunks_filt) == 1

        idx_unfilt, partial_unfilt = hypercube._open_grib_index_with_status(path, cache_index=True)
        assert partial_unfilt is False
        assert len(idx_unfilt) == 2

        # Cache hit must return is_partial_filtered=False even when filter_by_keys is supplied
        idx_cached, partial_cached = hypercube._open_grib_index_with_status(
            path, filter_by_keys={"level": 850}, cache_index=True
        )
        assert idx_cached is idx_unfilt
        assert partial_cached is False
    finally:
        gribx.clear_index_cache()
