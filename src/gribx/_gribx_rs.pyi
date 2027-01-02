from __future__ import annotations

import os
from collections.abc import Callable, Iterable, Mapping, Sequence
from contextlib import AbstractContextManager
from typing import Any, Literal, overload

import numpy as np
from numpy.typing import NDArray

from .planner import IoBudgetPlan

__version__: str

class UnsupportedPackingError(NotImplementedError):
    edition: int
    packing_type: str
    template: int | None
    msg_offset: int
    msg_len: int
    sub_index: int

class PrecisionLimitError(ValueError):
    bits_per_value: int
    max_supported: int
    msg_offset: int
    msg_len: int
    sub_index: int

class JumpStats:
    bytes_read: int
    message_bytes: int
    ranges_before: int
    ranges_after: int
    strategy: str
    def __init__(
        self,
        bytes_read: int,
        message_bytes: int,
        ranges_before: int,
        ranges_after: int,
        strategy: str,
    ) -> None: ...
    @property
    def bytes_saved(self) -> int: ...
    @property
    def savings_ratio(self) -> float: ...
    def to_dict(self) -> dict[str, Any]: ...
    def __repr__(self) -> str: ...

class JumpInfo:
    @property
    def msg_index(self) -> int: ...
    @property
    def msg_offset(self) -> int: ...
    @property
    def msg_len(self) -> int: ...
    @property
    def packing(self) -> str: ...
    @property
    def sec6_offset(self) -> int | None: ...
    @property
    def sec6_len(self) -> int | None: ...
    @property
    def sec7_payload_offset(self) -> int: ...
    @property
    def sec7_payload_len(self) -> int: ...
    @property
    def n_vals(self) -> int: ...
    @property
    def rsi_bit_offsets(self) -> list[int | None] | None: ...
    @property
    def group_starts(self) -> list[int] | None: ...
    @property
    def group_bit_offsets(self) -> list[int] | None: ...
    def to_json(self) -> str: ...
    @staticmethod
    def from_json(text: str) -> JumpInfo: ...
    @staticmethod
    def sidecar_to_json(entries: Any) -> str: ...
    @staticmethod
    def sidecar_from_json(text: str) -> list[tuple[str | None, JumpInfo]]: ...
    def save(self, path: str | os.PathLike[str]) -> None: ...
    @staticmethod
    def load(path: str | os.PathLike[str]) -> list[JumpInfo]: ...
    def to_dict(self) -> dict[str, Any]: ...
    def __repr__(self) -> str: ...

class GribArrowArray:
    @staticmethod
    def from_compact(
        values: Any,
        validity_bitmap: NDArray[np.uint8] | None = None,
        n_total: int | None = None,
        fill_value: float = float("nan"),
    ) -> GribArrowArray: ...
    def __len__(self) -> int: ...
    @property
    def null_count(self) -> int: ...
    @property
    def dtype(self) -> str: ...
    @property
    def arrow_format(self) -> str: ...
    @property
    def data_ptr(self) -> int: ...
    @property
    def validity_ptr(self) -> int | None: ...
    def __arrow_c_schema__(self) -> Any: ...
    def __arrow_c_array__(self, requested_schema: Any = None) -> tuple[Any, Any]: ...
    def validity_bitmap(self) -> NDArray[np.uint8] | None: ...
    def to_numpy(self, missing_value: float = float("nan")) -> NDArray[np.float32] | NDArray[np.float64]: ...
    def to_masked(self, fill_value: float = float("nan")) -> np.ma.MaskedArray: ...

class GribArrowStream:
    @property
    def schema_names(self) -> list[str]: ...
    @property
    def column_formats(self) -> list[str]: ...
    @property
    def num_batches(self) -> int: ...
    @property
    def dtype(self) -> str: ...
    def __arrow_c_schema__(self) -> Any: ...
    def __arrow_c_stream__(self, requested_schema: Any = None) -> Any: ...
    def __repr__(self) -> str: ...

class GribDlpackBuffer:
    @property
    def shape(self) -> list[int]: ...
    @property
    def strides(self) -> list[int]: ...
    @property
    def byte_strides(self) -> list[int]: ...
    @property
    def ndim(self) -> int: ...
    @property
    def size(self) -> int: ...
    @property
    def itemsize(self) -> int: ...
    @property
    def dtype(self) -> str: ...
    @property
    def read_only(self) -> bool: ...
    @property
    def data_ptr(self) -> int: ...
    def __dlpack_device__(self) -> tuple[int, int]: ...
    def __dlpack__(
        self,
        *,
        stream: Any = None,
        max_version: tuple[int, int] | None = None,
        dl_device: tuple[int, int] | None = None,
        copy: bool | None = None,
    ) -> Any: ...
    def to_capsule(
        self,
        *,
        stream: Any = None,
        max_version: tuple[int, int] | None = None,
        dl_device: tuple[int, int] | None = None,
        copy: bool | None = None,
    ) -> Any: ...
    def __repr__(self) -> str: ...

class GribIndex:
    @staticmethod
    def open(
        path: str,
        prefer_local: bool = False,
        definitions_path: list[str] | None = None,
        read_pv: bool = False,
        skip_corrupted: bool = False,
        filter_by_keys: dict[str, Any] | None = None,
    ) -> GribIndex: ...
    @staticmethod
    def open_parallel(
        paths: Sequence[str | os.PathLike[str]],
        prefer_local: bool = False,
        definitions_path: list[str] | None = None,
        read_pv: bool = False,
        skip_corrupted: bool = False,
    ) -> list[GribIndex]: ...
    @staticmethod
    def from_bytes(
        data: bytes | bytearray | memoryview,
        prefer_local: bool = False,
        definitions_path: list[str] | None = None,
        read_pv: bool = False,
        skip_corrupted: bool = False,
        filter_by_keys: dict[str, Any] | None = None,
    ) -> GribIndex: ...
    @staticmethod
    def from_chunks(
        chunks: Any,
        prefer_local: bool = False,
        definitions_path: list[str] | None = None,
        read_pv: bool = False,
        skip_corrupted: bool = False,
        filter_by_keys: dict[str, Any] | None = None,
    ) -> GribIndex: ...
    @property
    def skipped_offsets(self) -> list[int]: ...
    def __len__(self) -> int: ...
    def __repr__(self) -> str: ...
    def _repr_html_(self) -> str: ...
    def has_unstructured_grids(self) -> bool: ...
    def inject_unstructured_coords_from(self, coord_idx: GribIndex) -> tuple[bool, bool]: ...
    def extract_unstructured_coords(
        self,
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]] | None: ...
    def metadata(self) -> list[dict[str, Any]]: ...
    def meta_one(self, index: int) -> dict[str, Any]: ...
    def sub_index(self, index: int) -> int: ...
    def needs_float64(self, indices: Sequence[int]) -> bool: ...
    def build_field_index(
        self,
        index_keys: list[str],
        filter_by_keys: dict[str, Any] | None = None,
    ) -> list[tuple[tuple[Any, ...], list[int]]] | None: ...
    def decode_one(
        self,
        index: int,
        dtype: str = "float32",
        missing_value: float = float("nan"),
        apply_alternative_row_scan: bool = False,
    ) -> NDArray[np.float32] | NDArray[np.float64]: ...
    def decode_one_compact(
        self,
        index: int,
        dtype: str = "float32",
        apply_alternative_row_scan: bool = False,
    ) -> tuple[NDArray[np.float32] | NDArray[np.float64], NDArray[np.uint8] | None]: ...
    def decode_arrow(
        self,
        index: int,
        dtype: str = "float32",
        apply_alternative_row_scan: bool = False,
    ) -> GribArrowArray: ...
    def decode_ranges_compact(
        self,
        msg_idx: int,
        ranges: Any,
        dtype: str = "float64",
        apply_alternative_row_scan: bool = False,
    ) -> tuple[NDArray[np.float32] | NDArray[np.float64], NDArray[np.uint8] | None]: ...
    def decode_ranges_arrow(
        self,
        msg_idx: int,
        ranges: Any,
        dtype: str = "float64",
        apply_alternative_row_scan: bool = False,
    ) -> GribArrowArray: ...
    def decode_arrow_stream(
        self,
        indices: Sequence[int] | None = None,
        *,
        dtype: str = "float32",
        apply_alternative_row_scan: bool = False,
        include_coords: bool = False,
        metadata_keys: Sequence[str] | None = None,
        batch_size: int = 1,
    ) -> GribArrowStream: ...
    def extract_points_arrow_stream(
        self,
        msg_indices: Sequence[int] | None,
        flat_indices: Any,
        *,
        dtype: str = "float64",
        apply_alternative_row_scan: bool = False,
        latitudes: Any = None,
        longitudes: Any = None,
        metadata_keys: Sequence[str] | None = None,
        batch_size: int = 64,
    ) -> GribArrowStream: ...
    def decode_batch(
        self,
        indices: list[int],
        dtype: str = "float32",
        missing_value: float = float("nan"),
        apply_alternative_row_scan: bool = False,
    ) -> NDArray[np.float32] | NDArray[np.float64]: ...
    def decode_dlpack(
        self,
        msg_or_indices: int | Sequence[int] | None = None,
        *,
        dtype: str | None = None,
        missing_value: float = float("nan"),
        apply_alternative_row_scan: bool = False,
        reshape: bool = True,
        read_only: bool = False,
        max_version: tuple[int, int] | None = None,
        stream: Any = None,
        dl_device: tuple[int, int] | None = None,
        copy: bool | None = None,
        as_capsule: bool = False,
    ) -> GribDlpackBuffer | Any: ...
    def decode_ranges(
        self,
        msg_idx: int,
        ranges: Any,
        dtype: str = "float64",
        missing_value: float = float("nan"),
        apply_alternative_row_scan: bool = False,
    ) -> NDArray[np.float32] | NDArray[np.float64]: ...
    def decode_ranges_batch(
        self,
        msg_indices: list[int],
        ranges: Any,
        dtype: str = "float64",
        missing_value: float = float("nan"),
        apply_alternative_row_scan: bool = False,
    ) -> NDArray[np.float32] | NDArray[np.float64]: ...
    def extract_points(
        self,
        msg_indices: list[int],
        flat_indices: Any,
        dtype: str = "float64",
        missing_value: float = float("nan"),
        apply_alternative_row_scan: bool = False,
    ) -> NDArray[np.float32] | NDArray[np.float64]: ...
    def plan_submessage_byte_ranges(
        self,
        msg_idx: int,
        ranges: Any,
        apply_alternative_row_scan: bool = False,
    ) -> list[dict[str, Any]] | None: ...
    def grid_hash(self, index: int) -> str: ...
    def msg_offset(self, index: int) -> int: ...
    def set_unstructured_coords(
        self,
        clat: Any,
        clon: Any,
        uuid: str | None = None,
        grid_hash: str | None = None,
        number_of_grid_in_reference: int | None = None,
    ) -> None: ...
    def plan_polygon_ranges(
        self,
        msg_idx: int,
        polygon: list[tuple[float, float]],
        include_coords: bool = True,
        clat: Any = None,
        clon: Any = None,
    ) -> dict[str, Any]: ...
    def plan_bbox_ranges(
        self,
        msg_idx: int,
        lat_min: float,
        lat_max: float,
        lon_min: float,
        lon_max: float,
        include_coords: bool = True,
        clat: Any = None,
        clon: Any = None,
    ) -> dict[str, Any]: ...
    def nearest_point(
        self,
        msg_idx: int,
        lat: float,
        lon: float,
        clat: Any = None,
        clon: Any = None,
    ) -> tuple[int, float, float]: ...
    def decode_moving_windows(
        self,
        msg_indices: list[int],
        per_msg_ranges: list[Any],
        dtype: str = "float64",
        missing_value: float = float("nan"),
        apply_alternative_row_scan: bool = False,
        expected_grid_hash: str | None = None,
    ) -> tuple[NDArray[np.float32] | NDArray[np.float64], NDArray[np.int64]]: ...
    def extract_polygon_values(
        self,
        msg_indices: list[int],
        polygon: list[tuple[float, float]],
        dtype: str = "float64",
        missing_value: float = float("nan"),
        apply_alternative_row_scan: bool | None = None,
        expected_grid_hash: str | None = None,
        clat: Any = None,
        clon: Any = None,
    ) -> dict[str, Any]: ...
    def grid_coordinates(
        self,
        index: int,
        clat: Any = None,
        clon: Any = None,
    ) -> dict[str, Any]: ...
    def nearest_points(
        self,
        lat: float,
        lon: float,
        k: int = 1,
        index: int = 0,
        lsm: Any = None,
        clat: Any = None,
        clon: Any = None,
    ) -> list[dict[str, Any]]: ...
    def nearest_points_with_stats(
        self,
        lat: float,
        lon: float,
        k: int = 1,
        index: int = 0,
        lsm: Any = None,
        clat: Any = None,
        clon: Any = None,
    ) -> tuple[list[dict[str, Any]], dict[str, Any]]: ...
    def grid_spec(self, index: int = 0, include_coords: bool = False) -> dict[str, Any]: ...
    def vertical_coords(
        self,
        index: int | None = None,
        filter_by_keys: dict[str, Any] | None = None,
    ) -> dict[str, Any]: ...
    def raw_message_bytes(self, index: int) -> bytes: ...
    def raw_message(self, index: int) -> bytes: ...
    def jump_info(self, msg_idx: int) -> JumpInfo | None: ...
    def build_jump_infos(self) -> list[JumpInfo]: ...
    def decode_ranges_with_stats(
        self,
        msg_idx: int,
        ranges: Any,
        dtype: str = "float64",
        missing_value: float = float("nan"),
        apply_alternative_row_scan: bool = False,
        jump_info: JumpInfo | str | dict[str, Any] | None = None,
    ) -> tuple[NDArray[np.float32] | NDArray[np.float64], JumpStats]: ...
    def estimate_working_set_bytes(
        self,
        indices: Sequence[int] | None = None,
        dtype: str = "float32",
    ) -> dict[str, int]: ...

class HostLease(AbstractContextManager[HostLease]):  # type: ignore[misc]
    @property
    def bytes(self) -> int: ...
    @property
    def path(self) -> str: ...
    @property
    def released(self) -> bool: ...
    def release(self) -> None: ...

class _RustGribWriter:
    def __init__(
        self,
        path: str | os.PathLike[str],
        append: bool = False,
        atomic: bool = True,
        template_path: str | os.PathLike[str] | None = None,
        template_bytes: bytes | bytearray | memoryview | None = None,
        definitions_path: list[str] | None = None,
        collect_jump_info: bool = False,
        compression: Literal["auto", "none", "gzip", "zstd"] | str | None = "auto",
        compression_level: int | None = None,
        progress: bool
        | Literal["auto", "tty", "line", "off"]
        | Callable[[dict[str, Any]], None]
        | None = None,
    ) -> None: ...
    @property
    def compression(self) -> str: ...
    @property
    def path(self) -> str: ...
    @property
    def append(self) -> bool: ...
    @property
    def atomic(self) -> bool: ...
    @property
    def closed(self) -> bool: ...
    @property
    def bytes_written(self) -> int: ...
    @property
    def raw_bytes_written(self) -> int: ...
    @property
    def compressed_bytes_written(self) -> int: ...
    @property
    def message_count(self) -> int: ...
    @property
    def jump_infos(self) -> list[JumpInfo]: ...
    @property
    def has_template_file(self) -> bool: ...
    @property
    def template_len(self) -> int | None: ...
    def match_template_entries(
        self,
        short_name: str | None = None,
        cf_var_name: str | None = None,
        param_id: int | None = None,
    ) -> list[int]: ...
    def write_one(
        self,
        values: Any,
        meta: dict[str, Any] | None = None,
        packing: str | None = None,
        bits_per_value: int | None = None,
        decimal_scale_factor: int | None = None,
        precision: int = 1,
        template: bytes | bytearray | memoryview | None = None,
        definitions_path: list[str] | None = None,
        edition: int | None = None,
        sub_index: int | None = None,
        key_overrides: dict[str, Any] | None = None,
    ) -> int: ...
    def write_batch(
        self,
        items: Iterable[Any],
        definitions_path: list[str] | None = None,
        edition: int | None = None,
        key_overrides: dict[str, Any] | None = None,
        bundle_submessages: bool = False,
        template_path: str | os.PathLike[str] | None = None,
    ) -> int: ...
    def write_batch_contiguous(
        self,
        values_2d: Any,
        metas: Sequence[dict[str, Any] | None],
        packing: str | None = None,
        bits_per_value: int | None = None,
        decimal_scale_factor: int | None = None,
        precision: int = 1,
        definitions_path: list[str] | None = None,
        edition: int | None = None,
        template_bytes: bytes | bytearray | memoryview | None = None,
        template_path: str | os.PathLike[str] | None = None,
        sub_indices: list[int] | None = None,
        tpl_entry_indices: list[int] | None = None,
        match_spec: tuple[str, str | None, str | None, int | None, str | None, int | None, bool]
        | None = None,
        key_overrides: dict[str, Any] | None = None,
        bundle_submessages: bool = False,
    ) -> int: ...
    def write_message(self, raw_bytes: bytes | bytearray | memoryview) -> int: ...
    def flush(self) -> None: ...
    def close(self) -> None: ...
    def abort(self) -> None: ...

def registry_info() -> dict[str, Any]: ...
def probe_file_metadata(
    path: str,
    prefer_local: bool = False,
    definitions_path: list[str] | None = None,
) -> list[dict[str, Any]]: ...
def resolve_metadata(
    edition: int,
    fields: dict[str, int],
    prefer_local: bool = False,
    definitions_path: list[str] | None = None,
) -> dict[str, Any]: ...
def lookup_grib2_param(
    short_name: str | None = None,
    param_id: int | None = None,
    type_of_level: str | None = None,
    definitions_path: list[str] | None = None,
) -> dict[str, int] | None: ...
@overload
def encode_grib2_message(
    values: Any,
    meta: dict[str, Any] | None = None,
    packing: str | None = None,
    bits_per_value: int | None = None,
    decimal_scale_factor: int | None = None,
    precision: int = 1,
    template: bytes | None = None,
    definitions_path: list[str] | None = None,
    edition: int = 2,
    sub_index: int = 0,
    key_overrides: dict[str, Any] | None = None,
    capture_jump_info: Literal[False] = False,
) -> bytes: ...
@overload
def encode_grib2_message(
    values: Any,
    meta: dict[str, Any] | None = None,
    packing: str | None = None,
    bits_per_value: int | None = None,
    decimal_scale_factor: int | None = None,
    precision: int = 1,
    template: bytes | None = None,
    definitions_path: list[str] | None = None,
    edition: int = 2,
    sub_index: int = 0,
    key_overrides: dict[str, Any] | None = None,
    *,
    capture_jump_info: Literal[True],
) -> tuple[bytes, JumpInfo | None]: ...
@overload
def encode_grib2_message(
    values: Any,
    meta: dict[str, Any] | None = None,
    packing: str | None = None,
    bits_per_value: int | None = None,
    decimal_scale_factor: int | None = None,
    precision: int = 1,
    template: bytes | None = None,
    definitions_path: list[str] | None = None,
    edition: int = 2,
    sub_index: int = 0,
    key_overrides: dict[str, Any] | None = None,
    capture_jump_info: bool = False,
) -> bytes | tuple[bytes, JumpInfo | None]: ...
def encode_grib1_message(
    values: Any,
    meta: dict[str, Any] | None = None,
    bits_per_value: int | None = None,
    decimal_scale_factor: int | None = None,
    definitions_path: list[str] | None = None,
    *,
    packing: str | None = None,
    template: bytes | None = None,
    key_overrides: dict[str, Any] | None = None,
    precision: int = 1,
) -> bytes: ...
def bundle_grib2_messages(messages: Iterable[bytes | bytearray | memoryview]) -> bytes: ...
@overload
def write_grib2_messages(
    path: str | os.PathLike[str],
    messages: Sequence[
        tuple[Any, dict[str, Any] | None, str | None, int | None, int | None, int, bytes | None]
        | tuple[
            Any,
            dict[str, Any] | None,
            str | None,
            int | None,
            int | None,
            int,
            bytes | None,
            int,
        ]
        | tuple[
            Any,
            dict[str, Any] | None,
            str | None,
            int | None,
            int | None,
            bytes | None,
            int | None,
            int,
        ]
        | tuple[
            Any,
            dict[str, Any] | None,
            str | None,
            int | None,
            int | None,
            int,
            bytes | None,
            int,
            dict[str, Any] | None,
        ]
        | tuple[
            Any,
            dict[str, Any] | None,
            str | None,
            int | None,
            int | None,
            bytes | None,
            int | None,
            int,
            dict[str, Any] | None,
        ]
    ],
    mode: str = "wb",
    definitions_path: list[str] | None = None,
    bundle_submessages: bool = False,
    edition: int = 2,
    key_overrides: dict[str, Any] | None = None,
    return_jump_info: Literal[False] = False,
    compression: Literal["auto", "none", "gzip", "zstd"] | str | None = "auto",
    compression_level: int | None = None,
    progress: bool | Literal["auto", "tty", "line", "off"] | Callable[[dict[str, Any]], None] | None = None,
) -> int: ...
@overload
def write_grib2_messages(
    path: str | os.PathLike[str],
    messages: Sequence[
        tuple[Any, dict[str, Any] | None, str | None, int | None, int | None, int, bytes | None]
        | tuple[
            Any,
            dict[str, Any] | None,
            str | None,
            int | None,
            int | None,
            int,
            bytes | None,
            int,
        ]
        | tuple[
            Any,
            dict[str, Any] | None,
            str | None,
            int | None,
            int | None,
            bytes | None,
            int | None,
            int,
        ]
        | tuple[
            Any,
            dict[str, Any] | None,
            str | None,
            int | None,
            int | None,
            int,
            bytes | None,
            int,
            dict[str, Any] | None,
        ]
        | tuple[
            Any,
            dict[str, Any] | None,
            str | None,
            int | None,
            int | None,
            bytes | None,
            int | None,
            int,
            dict[str, Any] | None,
        ]
    ],
    mode: str = "wb",
    definitions_path: list[str] | None = None,
    bundle_submessages: bool = False,
    edition: int = 2,
    key_overrides: dict[str, Any] | None = None,
    *,
    return_jump_info: Literal[True],
    compression: Literal["auto", "none", "gzip", "zstd"] | str | None = "auto",
    compression_level: int | None = None,
    progress: bool | Literal["auto", "tty", "line", "off"] | Callable[[dict[str, Any]], None] | None = None,
) -> tuple[int, list[JumpInfo]]: ...
@overload
def write_grib2_messages(
    path: str | os.PathLike[str],
    messages: Sequence[
        tuple[Any, dict[str, Any] | None, str | None, int | None, int | None, int, bytes | None]
        | tuple[
            Any,
            dict[str, Any] | None,
            str | None,
            int | None,
            int | None,
            int,
            bytes | None,
            int,
        ]
        | tuple[
            Any,
            dict[str, Any] | None,
            str | None,
            int | None,
            int | None,
            bytes | None,
            int | None,
            int,
        ]
        | tuple[
            Any,
            dict[str, Any] | None,
            str | None,
            int | None,
            int | None,
            int,
            bytes | None,
            int,
            dict[str, Any] | None,
        ]
        | tuple[
            Any,
            dict[str, Any] | None,
            str | None,
            int | None,
            int | None,
            bytes | None,
            int | None,
            int,
            dict[str, Any] | None,
        ]
    ],
    mode: str = "wb",
    definitions_path: list[str] | None = None,
    bundle_submessages: bool = False,
    edition: int = 2,
    key_overrides: dict[str, Any] | None = None,
    return_jump_info: bool = False,
    compression: Literal["auto", "none", "gzip", "zstd"] | str | None = "auto",
    compression_level: int | None = None,
    progress: bool | Literal["auto", "tty", "line", "off"] | Callable[[dict[str, Any]], None] | None = None,
) -> int | tuple[int, list[JumpInfo]]: ...
@overload
def write_grib_from_template_file(
    path: str | os.PathLike[str],
    template_path: str | os.PathLike[str],
    var_entries: Iterable[Any],
    mode: str = "wb",
    strict: bool = True,
    definitions_path: list[str] | None = None,
    bundle_submessages: bool = False,
    edition: int | None = None,
    key_overrides: dict[str, Any] | None = None,
    return_jump_info: Literal[False] = False,
    compression: Literal["auto", "none", "gzip", "zstd"] | str | None = "auto",
    compression_level: int | None = None,
    progress: bool | Literal["auto", "tty", "line", "off"] | Callable[[dict[str, Any]], None] | None = None,
) -> int: ...
@overload
def write_grib_from_template_file(
    path: str | os.PathLike[str],
    template_path: str | os.PathLike[str],
    var_entries: Iterable[Any],
    mode: str = "wb",
    strict: bool = True,
    definitions_path: list[str] | None = None,
    bundle_submessages: bool = False,
    edition: int | None = None,
    key_overrides: dict[str, Any] | None = None,
    *,
    return_jump_info: Literal[True],
    compression: Literal["auto", "none", "gzip", "zstd"] | str | None = "auto",
    compression_level: int | None = None,
    progress: bool | Literal["auto", "tty", "line", "off"] | Callable[[dict[str, Any]], None] | None = None,
) -> tuple[int, list[JumpInfo]]: ...
@overload
def write_grib_from_template_file(
    path: str | os.PathLike[str],
    template_path: str | os.PathLike[str],
    var_entries: Iterable[Any],
    mode: str = "wb",
    strict: bool = True,
    definitions_path: list[str] | None = None,
    bundle_submessages: bool = False,
    edition: int | None = None,
    key_overrides: dict[str, Any] | None = None,
    return_jump_info: bool = False,
    compression: Literal["auto", "none", "gzip", "zstd"] | str | None = "auto",
    compression_level: int | None = None,
    progress: bool | Literal["auto", "tty", "line", "off"] | Callable[[dict[str, Any]], None] | None = None,
) -> int | tuple[int, list[JumpInfo]]: ...
def decompress_zstd_prefix(
    source: str | bytes | bytearray | memoryview,
    max_bytes: int = 65536,
    allow_truncated: bool = False,
) -> bytes: ...
def probe_prefix_needed_bytes(
    prefix_bytes: bytes | bytearray | memoryview,
    sub_index: int = 0,
) -> int | None: ...
def inspect_grib_prefix(
    prefix_bytes: bytes | bytearray | memoryview,
    prefer_local: bool = False,
    definitions_path: list[str] | None = None,
    include_coords: bool = True,
    has_jump_info: bool = False,
    sub_index: int = 0,
    include_grid_spec: bool = False,
) -> dict[str, Any]: ...
def plan_prefix_byte_ranges(
    prefix_bytes: bytes | bytearray | memoryview,
    ranges: Any,
    apply_alternative_row_scan: bool = False,
    jump_info: JumpInfo | str | dict[str, Any] | None = None,
    max_gap_bytes: int = 65536,
    max_chunk_bytes: int = 8388608,
    sub_index: int = 0,
) -> list[dict[str, Any]] | None: ...
def decode_sliced_payload(
    prefix_bytes: bytes | bytearray | memoryview,
    slices: Any,
    ranges: Any,
    dtype: str = "float64",
    missing_value: float = float("nan"),
    apply_alternative_row_scan: bool = False,
    jump_info: JumpInfo | str | dict[str, Any] | None = None,
    sub_index: int = 0,
) -> NDArray[np.float32] | NDArray[np.float64]: ...
def jump_decode_file(
    path: str,
    ranges: Any,
    msg_index: int = 0,
    msg_offset: int | None = None,
    sub_index: int = 0,
    dtype: str = "float64",
    missing_value: float = float("nan"),
    apply_alternative_row_scan: bool = False,
    jump_info: JumpInfo | str | dict[str, Any] | None = None,
) -> tuple[NDArray[np.float32] | NDArray[np.float64], JumpStats]: ...
def parse_remote_index(
    text: str,
    total_file_bytes: int | None = None,
) -> list[dict[str, Any]]: ...
def coalesce_byte_ranges(
    spans: Any,
    max_gap_bytes: int = 65536,
    max_chunk_bytes: int = 8388608,
) -> list[dict[str, Any]]: ...
def build_virtual_references_json(
    entries: Any,
    specs: Any = None,
    default_url: str | None = None,
    jump_info: Any = None,
) -> str: ...
def scan_files_parallel(
    paths: Sequence[str | os.PathLike[str]],
    skip_corrupted: bool = False,
    strict_meta: bool = False,
    definitions_path: list[str] | None = None,
) -> list[tuple[str, list[dict[str, Any]]]]: ...
def filter_grib_files(
    inputs: Any,
    rule_text: str | None = None,
    rule_path: str | os.PathLike[str] | None = None,
    where_clauses: Any = None,
    set_keys: Any = None,
    output_template: str | None = None,
    packing: str | None = None,
    bits_per_value: int | None = None,
    decimal_scale_factor: int | None = None,
    edition: int | None = None,
    append: bool = False,
    atomic: bool = True,
    workers: int | None = None,
    definitions_path: list[str] | None = None,
    compression: Literal["auto", "none", "gzip", "zstd"] | str | None = "auto",
    compression_level: int | None = None,
    progress: bool | Literal["auto", "tty", "line", "off"] | Callable[[dict[str, Any]], None] | None = None,
) -> dict[str, Any]: ...
def repack_grib_file(
    input_path: str | os.PathLike[str],
    output_path: str | os.PathLike[str],
    packing: str | None = None,
    bits_per_value: int | None = None,
    decimal_scale_factor: int | None = None,
    edition: int | None = None,
    set_keys: Any = None,
    atomic: bool = True,
    workers: int | None = None,
    definitions_path: list[str] | None = None,
    compression: Literal["auto", "none", "gzip", "zstd"] | str | None = "auto",
    compression_level: int | None = None,
    progress: bool | Literal["auto", "tty", "line", "off"] | Callable[[dict[str, Any]], None] | None = None,
) -> dict[str, Any]: ...
def compare_grib_files(
    path_a: str | os.PathLike[str],
    path_b: str | os.PathLike[str],
    atol: float = 0.0,
    rtol: float = 0.0,
    header_only: bool = False,
    limit: int | None = None,
    check_metadata: bool = True,
    check_packing: bool = False,
    workers: int | None = None,
    prefer_local: bool = False,
    definitions_path: list[str] | None = None,
    progress: bool | Literal["auto", "tty", "line", "off"] | Callable[[dict[str, Any]], None] | None = None,
) -> dict[str, Any]: ...
def inspect_grib_headers(
    path: str | os.PathLike[str],
    where_clauses: Any = None,
    limit: int | None = None,
    include_keys: list[str] | None = None,
    skip_corrupted: bool = False,
    prefer_local: bool = False,
    definitions_path: list[str] | None = None,
) -> list[dict[str, Any]]: ...
def validate_grib_files(
    inputs: Any,
    strict: bool = False,
    workers: int | None = None,
    progress: bool | Literal["auto", "tty", "line", "off"] | Callable[[dict[str, Any]], None] | None = None,
) -> list[dict[str, Any]]: ...
def validate_grib_bytes(
    data: bytes | bytearray | memoryview,
    label: str = "<bytes>",
    strict: bool = False,
) -> dict[str, Any]: ...
def scan_catalog_files(
    paths: Sequence[str | os.PathLike[str]],
    include_jump_info: bool = False,
    prefer_local: bool = False,
    skip_corrupted: bool = False,
    definitions_path: list[str] | None = None,
    progress: bool | Literal["auto", "tty", "line", "off"] | Callable[[dict[str, Any]], None] | None = None,
) -> list[tuple[str, int, int, tuple[int, ...], list[tuple[Any, ...]]]]: ...
def open_catalog_sources(
    file_requests: Sequence[tuple[str | os.PathLike[str], Sequence[tuple[int, int, int]]]],
    prefer_local: bool = False,
    definitions_path: list[str] | None = None,
    read_pv: bool = False,
    skip_corrupted: bool = False,
) -> list[tuple[GribIndex, list[int]]]: ...
def decode_catalog_ranges(
    path: str | os.PathLike[str],
    msg_offset: int,
    sub_index: int,
    ranges: Any,
    jump_info_json: str | None = None,
    dtype: str = "float32",
    missing_value: float = float("nan"),
    apply_alternative_row_scan: bool = False,
) -> tuple[NDArray[np.float32] | NDArray[np.float64], JumpStats]: ...
def probe_system_memory() -> dict[str, Any]: ...
def plan_io_budget(
    message_count: int = 1,
    points_per_message: int = 0,
    itemsize: int = 4,
    compressed_bytes_per_message: int = 0,
    *,
    num_workers: int | None = None,
    max_threads: int | None = None,
    shared_mmap_bytes: int = 0,
    extra_private_bytes: int = 0,
    explicit_max_mem_bytes: int | None = None,
    max_chunk_bytes: int = 8388608,
    prefer_physical_cores: bool = False,
    use_cooperative_leases: bool | None = None,
    low_ram_ceiling_bytes: int | None = None,
    ultra_low_ram_ceiling_bytes: int | None = None,
    max_wavefront_bytes: int | None = None,
    mem_info_override: Mapping[str, Any] | None = None,
    path: str | os.PathLike[str] | None = None,
) -> IoBudgetPlan: ...
def plan_worker_pool(
    task_count: int | None = None,
    per_worker_base_bytes: int = 0,
    extra_private_bytes: int = 0,
    per_task_bytes: int = 0,
    min_worker_budget_bytes: int | None = None,
    max_workers: int | None = None,
    threads_per_worker: int | None = None,
    shared_mmap_bytes: int = 0,
    explicit_max_mem_bytes: int | None = None,
    prefer_physical_cores: bool = False,
    use_cooperative_leases: bool | None = None,
    mem_info_override: Mapping[str, Any] | None = None,
    low_ram_ceiling_bytes: int | None = None,
) -> dict[str, Any]: ...
def adjust_io_wavefront(
    current_wave_rows: int,
    current_wavefront_bytes: int,
    per_message_bytes: int,
    baseline_rss_bytes: int,
    current_rss_bytes: int,
    available_bytes: int,
    budget_bytes: int,
    estimated_working_set_bytes: int,
    *,
    allow_coalesce: bool = True,
    max_wave_rows: int | None = None,
    num_workers: int | None = None,
    shared_mmap_bytes: int = 0,
    extra_private_bytes: int = 0,
    max_wavefront_bytes: int | None = None,
) -> dict[str, Any]: ...
def _push_resource_budget(
    max_mem_bytes: int | None = None,
    num_workers: int | None = None,
    max_threads: int | None = None,
    wavefront_bytes: int | None = None,
    shared_mmap_bytes: int = 0,
    extra_private_bytes: int = 0,
    low_ram_ceiling_bytes: int | None = None,
    max_wavefront_bytes: int | None = None,
) -> int: ...
def _pop_resource_budget(token: int | None = None) -> None: ...
def _inc_py_budget_depth() -> None: ...
def _dec_py_budget_depth() -> None: ...
def _current_resource_budget() -> dict[str, Any] | None: ...
def acquire_host_lease(
    bytes_reserved: int,
    label: str = "gribx",
    lease_dir: str | os.PathLike[str] | None = None,
) -> HostLease: ...
def active_host_leased_bytes(
    lease_dir: str | os.PathLike[str] | None = None,
) -> int: ...
def arrow_live_stream_count() -> int: ...
def dlpack_abi_version() -> tuple[int, int]: ...
def dlpack_live_buffer_count() -> int: ...
def probe_zip_entries_from_source(
    total_len: int,
    read_range: Callable[[int, int], bytes | bytearray | memoryview],
    label: str = "<remote.zip>",
    max_members: int = 4096,
    max_cd_bytes: int = 67108864,
    initial_tail_bytes: int = 4096,
) -> list[dict[str, Any]]: ...
def resolve_zip_entry_offset_from_source(
    total_len: int,
    read_range: Callable[[int, int], bytes | bytearray | memoryview],
    entry: Mapping[str, Any],
    label: str = "<remote.zip>",
) -> int: ...
def read_zip_entry_from_source(
    total_len: int,
    read_range: Callable[[int, int], bytes | bytearray | memoryview],
    entry: Mapping[str, Any],
    label: str = "<remote.zip>",
    max_bytes: int | None = None,
) -> bytes: ...
def decode_batch_multi(
    targets: Sequence[tuple[GribIndex, int]],
    dtype: str = "float32",
    missing_value: float = float("nan"),
    apply_alternative_row_scan: bool = False,
) -> NDArray[np.float32] | NDArray[np.float64]: ...
def probe_storage_medium(
    path: str | os.PathLike[str] | None = None,
    policy: str | None = None,
) -> dict[str, Any]: ...
