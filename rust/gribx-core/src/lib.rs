//! Pure-Rust zero-copy GRIB1/GRIB2 scanner, 73-key metadata extractor,
//! Gaussian/latlon grid coordinate generators, and bit-exact data decoders.

pub mod bitstream;
pub mod decode;
pub mod encode;
pub mod error;
pub mod grid;
pub mod header;

pub use bitstream::OutputSlice;
pub use decode::{
    decode_batch_f32, decode_batch_f32_managed, decode_batch_f64, decode_batch_f64_managed,
    decode_submessage, DecodeOptions,
};
pub use encode::{
    encode_and_write_grib2_wavefront, encode_from_template, encode_grib2_batch,
    encode_grib2_message, encode_signed1, encode_signed2, encode_signed4, encode_surface_level,
    step_type_to_stat_proc, BitWriter, EncodeJob, EnsembleSpec, Grib2EncodeSpec, GridSpec,
    InputValues, PackingSpec, StatisticalSpec, DEFAULT_WRITE_WAVEFRONT_BYTES,
};
pub use error::{DecodeError, EncodeError, HeaderError};
pub use grid::{build_grid_coordinates, gaussian_latitudes, GridCoordinates, GridInfo};
pub use header::{
    extract_submessage_meta, probe_bytes, probe_file, scan_bytes, scan_bytes_with_mode, GribFile,
    SectionSpan, SubmessageMeta, SubmessageRef,
};
