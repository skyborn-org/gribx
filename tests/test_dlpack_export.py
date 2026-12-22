"""Tests for zero-copy DLPack v1.0 and legacy DLPack tensor export."""

from __future__ import annotations

import concurrent.futures
import ctypes
import gc
import subprocess
import sys

import numpy as np
import pytest

import gribx

DLPACK_FLAG_READ_ONLY = 1 << 0
DLPACK_FLAG_IS_COPIED = 1 << 1
K_DL_CPU = 1
K_DL_FLOAT = 2


class _DLPackVersion(ctypes.Structure):
    _fields_ = [("major", ctypes.c_int32), ("minor", ctypes.c_int32)]


class _DLDevice(ctypes.Structure):
    _fields_ = [("device_type", ctypes.c_int32), ("device_id", ctypes.c_int32)]


class _DLDataType(ctypes.Structure):
    _fields_ = [
        ("code", ctypes.c_uint8),
        ("bits", ctypes.c_uint8),
        ("lanes", ctypes.c_uint16),
    ]


class _DLTensor(ctypes.Structure):
    _fields_ = [
        ("data", ctypes.c_void_p),
        ("device", _DLDevice),
        ("ndim", ctypes.c_int32),
        ("dtype", _DLDataType),
        ("shape", ctypes.POINTER(ctypes.c_int64)),
        ("strides", ctypes.POINTER(ctypes.c_int64)),
        ("byte_offset", ctypes.c_uint64),
    ]


class _DLManagedTensor(ctypes.Structure):
    pass


_LEGACY_DELETER = ctypes.CFUNCTYPE(None, ctypes.POINTER(_DLManagedTensor))
_DLManagedTensor._fields_ = [
    ("dl_tensor", _DLTensor),
    ("manager_ctx", ctypes.c_void_p),
    ("deleter", _LEGACY_DELETER),
]


class _DLManagedTensorVersioned(ctypes.Structure):
    pass


_VERSIONED_DELETER = ctypes.CFUNCTYPE(None, ctypes.POINTER(_DLManagedTensorVersioned))
_DLManagedTensorVersioned._fields_ = [
    ("version", _DLPackVersion),
    ("manager_ctx", ctypes.c_void_p),
    ("deleter", _VERSIONED_DELETER),
    ("flags", ctypes.c_uint64),
    ("dl_tensor", _DLTensor),
]

_PY = ctypes.pythonapi
_PY.PyCapsule_GetPointer.argtypes = [ctypes.py_object, ctypes.c_char_p]
_PY.PyCapsule_GetPointer.restype = ctypes.c_void_p
_PY.PyCapsule_SetName.argtypes = [ctypes.py_object, ctypes.c_char_p]
_PY.PyCapsule_SetName.restype = ctypes.c_int
_PY.PyCapsule_GetName.argtypes = [ctypes.py_object]
_PY.PyCapsule_GetName.restype = ctypes.c_char_p


def _grid_meta(ni: int = 4, nj: int = 3, *, short_name: str = "t") -> dict[str, object]:
    return {
        "shortName": short_name,
        "gridType": "regular_ll",
        "Ni": ni,
        "Nj": nj,
        "latitudeOfFirstGridPointInDegrees": 10.0,
        "longitudeOfFirstGridPointInDegrees": 20.0,
        "latitudeOfLastGridPointInDegrees": 10.0 + (nj - 1) * 1.0,
        "longitudeOfLastGridPointInDegrees": 20.0 + (ni - 1) * 1.0,
        "iDirectionIncrementInDegrees": 1.0,
        "jDirectionIncrementInDegrees": 1.0,
        "jScansPositively": 1,
    }


def _make_sample_grib_stream() -> tuple[bytes, np.ndarray]:
    ni, nj = 4, 3
    msgs: list[bytes] = []
    planes: list[np.ndarray] = []
    for k in range(3):
        arr = (np.arange(ni * nj, dtype=np.float64) * 0.25 + 270.0 + k * 5.0).reshape(nj, ni)
        if k == 1:
            arr[0, 2] = np.nan
            arr[2, 1] = np.nan
        raw = gribx.encode_grib2_message(
            arr.ravel(),
            _grid_meta(ni, nj, short_name="t"),
            packing="simple",
            bits_per_value=16,
        )
        msgs.append(raw)
        planes.append(arr)
    return b"".join(msgs), np.stack(planes, axis=0)


def test_dlpack_single_and_batch_zero_copy_numpy_parity() -> None:
    stream, expected = _make_sample_grib_stream()
    assert gribx.dlpack_abi_version() == (1, 0)
    baseline = gribx.dlpack_live_buffer_count()

    # Single message float32 export: 2D shape (ny, nx) and element strides [nx, 1].
    buf32 = gribx.decode_dlpack(stream, 0, dtype="float32")
    assert isinstance(buf32, gribx.GribDlpackBuffer)
    assert buf32.__dlpack_device__() == (K_DL_CPU, 0)
    assert buf32.shape == [3, 4]
    assert buf32.strides == [4, 1]
    assert buf32.byte_strides == [16, 4]
    assert buf32.ndim == 2
    assert buf32.size == 12
    assert buf32.itemsize == 4
    assert buf32.dtype == "float32"

    np32 = np.from_dlpack(buf32)
    assert np32.dtype == np.float32
    assert np32.shape == (3, 4)
    assert np32.ctypes.data == buf32.data_ptr
    np.testing.assert_allclose(np32, expected[0].astype(np.float32), rtol=0.0, atol=1e-4)

    # PEP 3118 memoryview + np.asarray share the same zero-copy buffer.
    mv = memoryview(buf32)
    assert mv.readonly is True
    assert mv.shape == (3, 4)
    assert mv.strides == (16, 4)
    assert mv.format == "f"
    assert np.asarray(buf32).ctypes.data == buf32.data_ptr
    mv.release()

    # Batch float64 export: 3D shape (n_msg, ny, nx) and element strides [ny*nx, nx, 1].
    buf64 = gribx.decode_dlpack(stream, [0, 1, 2], dtype="float64")
    assert buf64.shape == [3, 3, 4]
    assert buf64.strides == [12, 4, 1]
    assert buf64.byte_strides == [96, 32, 8]
    assert buf64.dtype == "float64"

    np64 = np.from_dlpack(buf64)
    assert np64.dtype == np.float64
    assert np64.shape == (3, 3, 4)
    assert np64.ctypes.data == buf64.data_ptr

    # Missing / NaN positions preserved identically to GribIndex.decode_batch.
    idx = gribx.GribIndex.from_bytes(stream)
    ref_batch = idx.decode_batch([0, 1, 2], dtype="float64").reshape(3, 3, 4)
    np.testing.assert_array_equal(np.isnan(np64), np.isnan(ref_batch))
    np.testing.assert_allclose(np64, ref_batch, equal_nan=True)

    # Slice and None selections.
    buf_slice = gribx.decode_dlpack(idx, slice(0, 2), dtype=np.float32)
    assert buf_slice.shape == [2, 3, 4]
    buf_all = gribx.decode_dlpack(idx, None, dtype=np.float64)
    assert buf_all.shape == [3, 3, 4]
    buf_flat = gribx.decode_dlpack(idx, [0, 2], dtype="float32", reshape=False)
    assert buf_flat.shape == [2, 12]
    assert buf_flat.strides == [12, 1]

    # Custom missing_value is honored.
    buf_fill = gribx.decode_dlpack(idx, 1, dtype="float64", missing_value=-9999.0)
    np_fill = np.from_dlpack(buf_fill)
    assert float(np_fill[0, 2]) == -9999.0
    assert float(np_fill[2, 1]) == -9999.0

    del np32, np64, np_fill, buf32, buf64, buf_slice, buf_all, buf_flat, buf_fill
    gc.collect()
    assert gribx.dlpack_live_buffer_count() == baseline


def test_dlpack_precision_and_scanning_mode_preservation() -> None:
    # 64-bit IEEE packing must auto-select float64 (no hidden truncation to float32).
    ni, nj = 3, 2
    hi_prec = np.array(
        [1.0 + 1e-12, 2.0 + 2e-12, 3.0 - 3e-12, 4.0 + 4e-12, 5.0 - 5e-12, 6.0 + 6e-12],
        dtype=np.float64,
    )
    ieee_msg = gribx.encode_grib2_message(
        hi_prec,
        _grid_meta(ni, nj),
        packing="ieee",
        precision=2,
    )
    buf_auto = gribx.decode_dlpack(ieee_msg, 0)
    assert buf_auto.dtype == "float64"
    np.testing.assert_array_equal(np.from_dlpack(buf_auto), hi_prec.reshape(nj, ni))

    # jPointsAreConsecutive=1 transposes grid shape to (nx, ny) matching fieldlist convention.
    meta_j = _grid_meta(ni, nj)
    meta_j["jPointsAreConsecutive"] = 1
    msg_j = gribx.encode_grib2_message(
        np.arange(ni * nj, dtype=np.float64),
        meta_j,
        packing="simple",
        bits_per_value=16,
    )
    buf_j = gribx.decode_dlpack(msg_j, 0, dtype="float32")
    assert buf_j.shape == [ni, nj]
    assert buf_j.strides == [nj, 1]


def test_dlpack_versioned_and_legacy_capsule_abi_and_copy() -> None:
    stream, _ = _make_sample_grib_stream()
    baseline = gribx.dlpack_live_buffer_count()
    buf = gribx.decode_dlpack(stream, 0, dtype="float64")

    # DLPack v1.0 versioned capsule layout via ctypes consumer.
    cap_v = buf.__dlpack__(max_version=(1, 0), copy=False)
    assert _PY.PyCapsule_GetName(cap_v) == b"dltensor_versioned"
    raw_v = _PY.PyCapsule_GetPointer(cap_v, b"dltensor_versioned")
    m_v = ctypes.cast(raw_v, ctypes.POINTER(_DLManagedTensorVersioned))
    assert m_v.contents.version.major == 1
    assert m_v.contents.version.minor == 0
    assert (m_v.contents.flags & DLPACK_FLAG_READ_ONLY) != 0
    assert (m_v.contents.flags & DLPACK_FLAG_IS_COPIED) == 0
    assert m_v.contents.dl_tensor.data == buf.data_ptr
    assert m_v.contents.dl_tensor.device.device_type == K_DL_CPU
    assert m_v.contents.dl_tensor.device.device_id == 0
    assert m_v.contents.dl_tensor.ndim == 2
    assert (
        m_v.contents.dl_tensor.dtype.code,
        m_v.contents.dl_tensor.dtype.bits,
        m_v.contents.dl_tensor.dtype.lanes,
    ) == (K_DL_FLOAT, 64, 1)
    assert [m_v.contents.dl_tensor.shape[i] for i in range(2)] == [3, 4]
    assert [m_v.contents.dl_tensor.strides[i] for i in range(2)] == [4, 1]
    assert m_v.contents.dl_tensor.byte_offset == 0
    assert _PY.PyCapsule_SetName(cap_v, b"used_dltensor_versioned") == 0
    m_v.contents.deleter(m_v)
    del cap_v

    # Legacy DLPack capsule when max_version is None or < (1, 0).
    for mv in (None, (0, 8)):
        cap_l = buf.__dlpack__(max_version=mv)
        assert _PY.PyCapsule_GetName(cap_l) == b"dltensor"
        raw_l = _PY.PyCapsule_GetPointer(cap_l, b"dltensor")
        m_l = ctypes.cast(raw_l, ctypes.POINTER(_DLManagedTensor))
        assert m_l.contents.dl_tensor.data == buf.data_ptr
        assert [m_l.contents.dl_tensor.shape[i] for i in range(2)] == [3, 4]
        assert [m_l.contents.dl_tensor.strides[i] for i in range(2)] == [4, 1]
        assert _PY.PyCapsule_SetName(cap_l, b"used_dltensor") == 0
        m_l.contents.deleter(m_l)
        del cap_l

    # copy=True allocates a distinct backing buffer and marks IS_COPIED.
    cap_copy = buf.__dlpack__(max_version=(1, 0), copy=True)
    raw_copy = _PY.PyCapsule_GetPointer(cap_copy, b"dltensor_versioned")
    m_copy = ctypes.cast(raw_copy, ctypes.POINTER(_DLManagedTensorVersioned))
    assert (m_copy.contents.flags & DLPACK_FLAG_IS_COPIED) != 0
    assert m_copy.contents.dl_tensor.data != buf.data_ptr
    assert _PY.PyCapsule_SetName(cap_copy, b"used_dltensor_versioned") == 0
    m_copy.contents.deleter(m_copy)
    del cap_copy

    # Direct as_capsule=True with read_only=False omits READ_ONLY flag (unique owner).
    cap_direct = gribx.decode_dlpack(
        stream, [0, 1], dtype="float32", as_capsule=True, max_version=(1, 0), read_only=False
    )
    assert _PY.PyCapsule_GetName(cap_direct) == b"dltensor_versioned"
    raw_d = _PY.PyCapsule_GetPointer(cap_direct, b"dltensor_versioned")
    m_d = ctypes.cast(raw_d, ctypes.POINTER(_DLManagedTensorVersioned))
    assert m_d.contents.flags == 0
    assert [m_d.contents.dl_tensor.shape[i] for i in range(3)] == [2, 3, 4]
    assert [m_d.contents.dl_tensor.strides[i] for i in range(3)] == [12, 4, 1]
    assert _PY.PyCapsule_SetName(cap_direct, b"used_dltensor_versioned") == 0
    m_d.contents.deleter(m_d)
    del cap_direct, buf

    gc.collect()
    assert gribx.dlpack_live_buffer_count() == baseline


def test_dlpack_lifecycle_unconsumed_gc_and_lifetime_safety() -> None:
    stream, expected = _make_sample_grib_stream()
    baseline = gribx.dlpack_live_buffer_count()

    buf = gribx.decode_dlpack(stream, [0, 2], dtype="float64")
    for idx in range(200):
        # Unconsumed capsules (versioned and legacy) must release cleanly on GC.
        u_ver = buf.__dlpack__(max_version=(1, 0), copy=(idx % 3 == 0))
        u_leg = buf.__dlpack__(max_version=None, copy=(idx % 5 == 0))
        del u_ver, u_leg

        arr = np.from_dlpack(buf)
        assert arr.ctypes.data == buf.data_ptr
        del arr

    # Consumer retains ownership even after GribDlpackBuffer is deleted.
    live_arr = np.from_dlpack(buf)
    del buf
    gc.collect()
    assert gribx.dlpack_live_buffer_count() == baseline + 1
    np.testing.assert_allclose(live_arr[0], expected[0], rtol=0.0, atol=1e-4)
    np.testing.assert_allclose(live_arr[1], expected[2], rtol=0.0, atol=1e-4)
    del live_arr
    gc.collect()

    # Ensure no dangling CPython error was left by unconsumed capsule destructors.
    assert int("42") == 42
    assert gribx.dlpack_live_buffer_count() == baseline


def test_dlpack_multithreaded_concurrent_export() -> None:
    stream, _ = _make_sample_grib_stream()
    baseline = gribx.dlpack_live_buffer_count()
    idx = gribx.GribIndex.from_bytes(stream)

    def _worker(i: int) -> float:
        buf = idx.decode_dlpack([0, 2], dtype="float64")
        arr = np.from_dlpack(buf)
        cap = buf.__dlpack__(max_version=(1, 0), copy=(i % 2 == 0))
        del cap
        val = float(arr[0, 0, 0])
        del arr, buf
        return val

    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(_worker, range(32)))

    assert len(results) == 32
    assert all(abs(v - 270.0) < 1e-4 for v in results)
    gc.collect()
    assert gribx.dlpack_live_buffer_count() == baseline


def test_dlpack_error_contracts_and_empty_batch() -> None:
    stream, _ = _make_sample_grib_stream()
    idx = gribx.GribIndex.from_bytes(stream)

    empty = idx.decode_dlpack([], dtype="float32")
    assert empty.shape == [0, 0]
    assert empty.size == 0
    assert np.from_dlpack(empty).shape == (0, 0)

    buf = idx.decode_dlpack(0, dtype="float32")
    with pytest.raises(ValueError, match="stream=None"):
        buf.__dlpack__(stream=1)
    with pytest.raises(BufferError, match="device"):
        buf.__dlpack__(dl_device=(2, 0), copy=False)
    with pytest.raises(ValueError, match="device"):
        buf.__dlpack__(dl_device=(2, 0), copy=True)
    with pytest.raises(ValueError, match="max_version"):
        buf.__dlpack__(max_version=(-1, 0))

    with pytest.raises(ValueError, match="stream=None"):
        gribx.decode_dlpack(idx, 0, stream=1)
    with pytest.raises(BufferError, match="device"):
        gribx.decode_dlpack(idx, 0, dl_device=(2, 0), copy=False)
    with pytest.raises(IndexError):
        idx.decode_dlpack(99)
    with pytest.raises(IndexError):
        idx.decode_dlpack(-1)
    with pytest.raises(TypeError):
        idx.decode_dlpack(True)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        idx.decode_dlpack("0")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="unsupported dtype"):
        idx.decode_dlpack(0, dtype="int32")

    # Mixed numberOfPoints across messages raises ValueError.
    msg_a = gribx.encode_grib2_message(
        np.arange(6, dtype=np.float64), _grid_meta(3, 2), packing="simple", bits_per_value=16
    )
    msg_b = gribx.encode_grib2_message(
        np.arange(12, dtype=np.float64), _grid_meta(4, 3), packing="simple", bits_per_value=16
    )
    mixed_idx = gribx.GribIndex.from_bytes(msg_a + msg_b)
    with pytest.raises(ValueError, match="uniform numberOfPoints"):
        mixed_idx.decode_dlpack([0, 1])


def test_dlpack_lazy_imports() -> None:
    code = (
        "import sys; import gribx; "
        "assert 'numpy' not in sys.modules; "
        "assert 'torch' not in sys.modules; "
        "assert 'gribx.compact' not in sys.modules; "
        "assert hasattr(gribx, 'GribDlpackBuffer'); "
        "assert 'decode_dlpack' in gribx.__all__; "
        "assert 'GribDlpackBuffer' in gribx.__all__; "
        "assert gribx.dlpack_abi_version() == (1, 0)"
    )
    proc = subprocess.run(
        [sys.executable, "-B", "-c", code],
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr


def test_dlpack_torch_interop_if_available() -> None:
    torch = pytest.importorskip("torch")
    stream, expected = _make_sample_grib_stream()
    baseline = gribx.dlpack_live_buffer_count()

    buf = gribx.decode_dlpack(stream, 0, dtype="float32")
    tensor = torch.from_dlpack(buf)
    assert tensor.data_ptr() == buf.data_ptr
    assert tuple(tensor.shape) == (3, 4)
    np.testing.assert_allclose(tensor.numpy(), expected[0].astype(np.float32), rtol=0.0, atol=1e-4)

    batch_buf = gribx.decode_dlpack(stream, [0, 1, 2], dtype="float64")
    batch_tensor = torch.from_dlpack(batch_buf)
    assert batch_tensor.data_ptr() == batch_buf.data_ptr
    assert tuple(batch_tensor.shape) == (3, 3, 4)
    np.testing.assert_allclose(batch_tensor.numpy(), expected, rtol=0.0, atol=1e-4, equal_nan=True)

    del tensor, batch_tensor, buf, batch_buf
    gc.collect()
    assert gribx.dlpack_live_buffer_count() == baseline


def test_dlpack_auto_dtype_preserves_64bit_ieee_grib1_and_spectral() -> None:
    # 1. GRIB1 grid_ieee: 64-bit (precision=2) -> float64, 32-bit (precision=1) -> float32
    vals64 = np.array([1.0 + 1e-12, 2.0 + 2e-12, 3.0 + 3e-12, 4.0 + 4e-12], dtype=np.float64)
    g1_meta = {
        "centre": "ecmf",
        "shortName": "t",
        "typeOfLevel": "surface",
        "level": 0,
        "dataDate": 20240601,
        "dataTime": 1200,
        "gridType": "regular_ll",
        "Ni": 2,
        "Nj": 2,
        "latitudeOfFirstGridPointInDegrees": 10.0,
        "latitudeOfLastGridPointInDegrees": 0.0,
        "longitudeOfFirstGridPointInDegrees": 0.0,
        "longitudeOfLastGridPointInDegrees": 10.0,
        "iDirectionIncrementInDegrees": 10.0,
        "jDirectionIncrementInDegrees": 10.0,
    }
    msg_g1_64 = gribx.encode_grib1_message(vals64, g1_meta, packing="grid_ieee", bits_per_value=64)
    msg_g1_32 = gribx.encode_grib1_message(vals64, g1_meta, packing="grid_ieee", bits_per_value=32)

    arr_g1_64 = np.from_dlpack(gribx.decode_dlpack(msg_g1_64, 0))
    assert arr_g1_64.dtype == np.float64
    np.testing.assert_array_equal(arr_g1_64.ravel(), vals64)
    assert np.from_dlpack(gribx.decode_dlpack(msg_g1_32, 0)).dtype == np.float32

    # 2. GRIB2 spectral_ieee (DRT 50000): 64-bit -> float64, 32-bit -> float32
    j = 4
    n_vals = (j + 1) * (j + 2)
    sh_vals = np.linspace(1.0 + 1e-12, 2.0 + 2e-12, n_vals, dtype=np.float64)
    msg_sh_64 = gribx.encode_grib2(
        sh_vals,
        packing="spectral_ieee",
        bits_per_value=64,
        centre="ecmf",
        shortName="t",
        typeOfLevel="isobaricInhPa",
        level=500,
        dataDate=20240601,
        dataTime=0,
        gridType="sh",
        J=j,
        K=j,
        M=j,
    )
    msg_sh_32 = gribx.encode_grib2(
        sh_vals,
        packing="spectral_ieee",
        bits_per_value=32,
        centre="ecmf",
        shortName="t",
        typeOfLevel="isobaricInhPa",
        level=500,
        dataDate=20240601,
        dataTime=0,
        gridType="sh",
        J=j,
        K=j,
        M=j,
    )
    arr_sh_64 = np.from_dlpack(gribx.decode_dlpack(msg_sh_64, 0))
    assert arr_sh_64.dtype == np.float64
    np.testing.assert_array_equal(arr_sh_64.ravel(), sh_vals)
    assert np.from_dlpack(gribx.decode_dlpack(msg_sh_32, 0)).dtype == np.float32
