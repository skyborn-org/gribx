"""Optional Zarr v3 ``BytesBytesCodec`` adapters for GRIB1 and GRIB2 byte chunks."""

from __future__ import annotations

import asyncio
from collections.abc import Iterable
from dataclasses import dataclass
import math
import os
import sys
from typing import Any, ClassVar

sys.dont_write_bytecode = True

_ZARR_INSTALL_HINT = (
    "Optional dependency 'zarr>=3.0' is required for gribx Zarr v3 codecs. "
    "Install it with: pip install 'zarr>=3'"
)

_ZarrBytesBytesCodec: Any = None
_parse_named_configuration: Any = None
try:
    from zarr.abc.codec import BytesBytesCodec as _ImportedBytesBytesCodec
    from zarr.core.common import parse_named_configuration as _ImportedParseNamedConfig

    _ZarrBytesBytesCodec = _ImportedBytesBytesCodec
    _parse_named_configuration = _ImportedParseNamedConfig
    _HAS_ZARR_V3 = True
except ImportError:
    _HAS_ZARR_V3 = False

    class _FallbackBytesBytesCodec:
        """Placeholder base when optional ``zarr>=3`` is not installed."""

        is_fixed_size: ClassVar[bool] = False

        def __new__(cls, *args: Any, **kwargs: Any) -> Any:
            raise ImportError(_ZARR_INSTALL_HINT)

    _ZarrBytesBytesCodec = _FallbackBytesBytesCodec


def _to_native_dtype(dtype: Any) -> Any:
    import numpy as np

    return dtype.to_native_dtype() if hasattr(dtype, "to_native_dtype") else np.dtype(dtype)


def _require_zarr_v3() -> None:
    if not _HAS_ZARR_V3:
        raise ImportError(_ZARR_INSTALL_HINT)


def _normalize_definitions_path(
    definitions_path: Iterable[str | os.PathLike[str]] | str | os.PathLike[str] | None,
) -> tuple[str, ...] | None:
    if definitions_path is None:
        return None
    if isinstance(definitions_path, (str, os.PathLike)):
        return (os.fspath(definitions_path),)
    return tuple(os.fspath(p) for p in definitions_path)


def _extract_codec_config(
    data: dict[str, Any],
    expected_name: str,
) -> dict[str, Any]:
    _require_zarr_v3()
    _, configuration_parsed = _parse_named_configuration(
        data,
        expected_name,
        require_configuration=False,
    )
    if configuration_parsed is None:
        return {}
    if not isinstance(configuration_parsed, dict):
        raise TypeError(
            f"Expected dict configuration for {expected_name!r}, got {type(configuration_parsed).__name__}"
        )
    allowed = {
        "sub_index",
        "apply_alternative_row_scan",
        "packing_type",
        "bits_per_value",
        "prefer_local",
        "definitions_path",
    }
    unknown = sorted(k for k in configuration_parsed if k not in allowed)
    if unknown:
        raise ValueError(
            f"Unsupported configuration keys for {expected_name!r}: {unknown!r}"
        )
    return dict(configuration_parsed)


@dataclass(frozen=True)
class _BaseGribCodec(_ZarrBytesBytesCodec):
    """Shared Zarr v3 ``BytesBytesCodec`` decoding raw GRIB1/GRIB2 message bytes."""

    is_fixed_size: ClassVar[bool] = False
    _codec_name: ClassVar[str] = ""
    _expected_edition: ClassVar[int | None] = None

    sub_index: int = 0
    apply_alternative_row_scan: bool = False
    packing_type: str | None = None
    bits_per_value: int | None = None
    prefer_local: bool = False
    definitions_path: tuple[str, ...] | None = None

    def __post_init__(self) -> None:
        _require_zarr_v3()
        sub = int(self.sub_index)
        if sub < 0:
            raise ValueError(f"sub_index must be non-negative, got {sub}")
        object.__setattr__(self, "sub_index", sub)
        object.__setattr__(
            self, "apply_alternative_row_scan", bool(self.apply_alternative_row_scan)
        )
        object.__setattr__(
            self,
            "packing_type",
            str(self.packing_type) if self.packing_type is not None else None,
        )
        object.__setattr__(
            self,
            "bits_per_value",
            int(self.bits_per_value) if self.bits_per_value is not None else None,
        )
        object.__setattr__(self, "prefer_local", bool(self.prefer_local))
        object.__setattr__(
            self,
            "definitions_path",
            _normalize_definitions_path(self.definitions_path),
        )

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> _BaseGribCodec:
        cfg = _extract_codec_config(data, cls._codec_name)
        return cls(**cfg)

    def to_dict(self) -> dict[str, Any]:
        cfg: dict[str, Any] = {
            "apply_alternative_row_scan": self.apply_alternative_row_scan,
        }
        if self.sub_index != 0:
            cfg["sub_index"] = self.sub_index
        if self.packing_type is not None:
            cfg["packing_type"] = self.packing_type
        if self.bits_per_value is not None:
            cfg["bits_per_value"] = self.bits_per_value
        if self.prefer_local:
            cfg["prefer_local"] = True
        if self.definitions_path is not None:
            cfg["definitions_path"] = list(self.definitions_path)
        return {"name": self._codec_name, "configuration": cfg}

    def validate(
        self,
        *,
        shape: tuple[int, ...],
        dtype: Any,
        chunk_grid: Any,
    ) -> None:
        del shape, chunk_grid
        np_dt = _to_native_dtype(dtype)
        if np_dt.kind != "f" or np_dt.itemsize not in (4, 8):
            raise ValueError(
                f"{self._codec_name} codec only supports float32 and float64 dtypes, got {np_dt!r}"
            )

    def compute_encoded_size(self, input_byte_length: int, chunk_spec: Any) -> int:
        del input_byte_length, chunk_spec
        raise NotImplementedError(f"{self._codec_name} has variable-size GRIB encoding")

    def _decode_sync(self, chunk_bytes: Any, chunk_spec: Any) -> Any:
        import numpy as np

        from . import _gribx_rs

        raw = chunk_bytes.to_bytes()
        if len(raw) < 12 or raw[:4] != b"GRIB":
            raise ValueError(
                f"{self._codec_name} chunk payload does not start with 'GRIB' magic bytes"
            )
        if self._expected_edition is not None and raw[7] != self._expected_edition:
            raise ValueError(
                f"{self._codec_name} expected GRIB edition {self._expected_edition}, "
                f"got edition {raw[7]}"
            )

        np_dt = _to_native_dtype(chunk_spec.dtype)
        if np_dt == np.dtype("float32"):
            rust_dt = "float32"
        elif np_dt == np.dtype("float64"):
            rust_dt = "float64"
        else:
            raise ValueError(
                f"{self._codec_name} codec only supports float32 and float64 dtypes, got {np_dt!r}"
            )

        defs = list(self.definitions_path) if self.definitions_path is not None else None
        idx = _gribx_rs.GribIndex.from_bytes(
            raw,
            prefer_local=self.prefer_local,
            definitions_path=defs,
        )
        if self.sub_index < 0 or self.sub_index >= len(idx):
            raise ValueError(
                f"{self._codec_name} sub_index={self.sub_index} out of range (len={len(idx)})"
            )

        decoded = idx.decode_one(
            self.sub_index,
            dtype=rust_dt,
            missing_value=float("nan"),
            apply_alternative_row_scan=self.apply_alternative_row_scan,
        )
        target_dt = np_dt.newbyteorder("<")
        arr = np.asarray(decoded, dtype=target_dt)
        expected_elems = math.prod(int(dim) for dim in chunk_spec.shape)
        if arr.size != expected_elems:
            raise ValueError(
                f"{self._codec_name} decoded {arr.size} elements, expected {expected_elems} "
                f"for chunk shape {chunk_spec.shape}"
            )
        byte_view = np.ascontiguousarray(arr).ravel().view(dtype="B")
        return chunk_spec.prototype.buffer.from_array_like(byte_view)

    async def _decode_single(self, chunk_bytes: Any, chunk_spec: Any) -> Any:
        return await asyncio.to_thread(self._decode_sync, chunk_bytes, chunk_spec)

    async def _encode_single(self, chunk_data: Any, chunk_spec: Any) -> Any:
        del chunk_data, chunk_spec
        raise NotImplementedError(
            f"{self._codec_name} Zarr codec is decode-only; write GRIB data using "
            "gribx.to_grib or gribx.encode_grib2_message"
        )


@dataclass(frozen=True)
class Grib1Codec(_BaseGribCodec):
    """Zarr v3 ``BytesBytesCodec`` adapter for GRIB1 message chunks (``gribx.grib1``)."""

    _codec_name: ClassVar[str] = "gribx.grib1"
    _expected_edition: ClassVar[int | None] = 1


@dataclass(frozen=True)
class Grib2Codec(_BaseGribCodec):
    """Zarr v3 ``BytesBytesCodec`` adapter for GRIB2 message chunks (``gribx.grib2``)."""

    _codec_name: ClassVar[str] = "gribx.grib2"
    _expected_edition: ClassVar[int | None] = 2


__all__ = ["Grib1Codec", "Grib2Codec"]
