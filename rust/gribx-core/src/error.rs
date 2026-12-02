//! Error types shared across `gribx-core` scanning, coordinate generation, and decoding.

use thiserror::Error;

#[derive(Debug, Error)]
pub enum HeaderError {
    #[error("I/O error reading {path}: {source}")]
    Io {
        path: String,
        #[source]
        source: std::io::Error,
    },
    #[error("invalid or truncated GRIB message at byte offset {offset}: {msg}")]
    Truncated { offset: usize, msg: &'static str },
    #[error("unsupported GRIB edition {edition} at byte offset {offset}")]
    UnsupportedEdition { offset: usize, edition: u8 },
}

#[derive(Debug, Error)]
pub enum DecodeError {
    #[error("truncated GRIB payload at offset {offset}: {msg}")]
    Truncated { offset: usize, msg: &'static str },
    #[error("invalid GRIB data: {msg}")]
    InvalidData { msg: String },
    #[error("output buffer length {actual} is smaller than expected {expected}")]
    BufferTooSmall { expected: usize, actual: usize },
    #[error("unsupported GRIB{edition} packing '{packing_type}' (template {template:?}) at msg offset {msg_offset}")]
    UnsupportedTemplate {
        edition: u8,
        packing_type: String,
        template: Option<u16>,
        msg_offset: usize,
        msg_len: usize,
        sub_index: u32,
    },
    #[error("bitsPerValue={bits_per_value} exceeds pure-Rust precision limit {max_supported} at msg offset {msg_offset}")]
    PrecisionLimitExceeded {
        bits_per_value: u8,
        max_supported: u8,
        msg_offset: usize,
        msg_len: usize,
        sub_index: u32,
    },
}
