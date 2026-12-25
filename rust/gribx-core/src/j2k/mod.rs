//! Pure-Rust ISO/IEC 15444-1 JPEG2000 codestream encoder and decoder (`1..=32`-bit).

#![cfg_attr(
    not(test),
    deny(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        clippy::cast_possible_wrap,
    )
)]

pub mod decoder;
pub mod dwt;
pub mod encoder;
pub mod jump;
pub mod mq;
pub mod tier1;
pub mod tier2;

pub(crate) use decoder::MAX_J2K_SAMPLES;
pub use decoder::{decode_j2k_u32, decode_j2k_u32_with_expected, DecodedJ2k};
pub use encoder::encode_j2k_u32;
pub use jump::J2kJumpIndex;
