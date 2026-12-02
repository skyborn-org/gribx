from __future__ import annotations

from typing import Any
import numpy as np
from numpy.typing import NDArray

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

class GribIndex:
    @staticmethod
    def open(
        path: str,
        prefer_local: bool = False,
        definitions_path: list[str] | None = None,
        read_pv: bool = False,
        skip_corrupted: bool = False,
    ) -> GribIndex: ...
    @staticmethod
    def from_bytes(
        data: bytes,
        prefer_local: bool = False,
        definitions_path: list[str] | None = None,
        read_pv: bool = False,
        skip_corrupted: bool = False,
    ) -> GribIndex: ...
    @property
    def skipped_offsets(self) -> list[int]: ...
    def __len__(self) -> int: ...
    def metadata(self) -> list[dict[str, Any]]: ...
    def meta_one(self, index: int) -> dict[str, Any]: ...
    def sub_index(self, index: int) -> int: ...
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
    def decode_batch(
        self,
        indices: list[int],
        dtype: str = "float32",
        missing_value: float = float("nan"),
        apply_alternative_row_scan: bool = False,
    ) -> NDArray[np.float32] | NDArray[np.float64]: ...
    def grid_coordinates(self, index: int) -> dict[str, Any]: ...
    def raw_message_bytes(self, index: int) -> bytes: ...
    def raw_message(self, index: int) -> bytes: ...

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
) -> dict[str, int] | None: ...
def encode_grib2_message(
    values: Any,
    meta: dict[str, Any] | None = None,
    packing: str = "simple",
    bits_per_value: int = 16,
    decimal_scale_factor: int = 0,
    precision: int = 1,
    template: bytes | None = None,
) -> bytes: ...
def write_grib2_messages(
    path: str,
    messages: list[tuple[Any, dict[str, Any] | None, str, int, int, int, bytes | None]],
    mode: str = "wb",
) -> int: ...
