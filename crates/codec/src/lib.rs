//! Pure, safe, sans-IO Rust implementation of the `misa77` 0.9.0 compression format.
//!
//! By default the `std` feature is enabled (adding thin [`io`] helpers). Disable
//! default features for a `#![no_std]` build:
//! - `--no-default-features`: zero-allocation header inspection, `MSA7` container
//!   framing, slice-to-slice [`light`] / [`heavy`] decoding, and zero-allocation
//!   incremental [`heavy::BlockState`] decoding.
//! - `--no-default-features --features alloc`: adds heap-backed helpers (`decode_vec`,
//!   reusable [`Decoder`], [`heavy::StreamDecoder`], and entropy/encoder workspaces)
//!   without `std`.

#![forbid(unsafe_code)]
#![no_std]

#[cfg(feature = "alloc")]
extern crate alloc;
#[cfg(feature = "std")]
extern crate std;

/// Emit a static-label Tracy zone when the `tracy` feature is enabled.
///
/// Compiles away completely when `tracy` is disabled. Only use at coarse
/// phase boundaries (stream, block, pass), never per token or per symbol.
#[macro_export]
macro_rules! zone {
    ($name:literal) => {
        #[cfg(feature = "tracy")]
        let _zone = tracy_client::span!($name);
    };
}

pub mod codebook;
mod codec;
mod copy;
#[cfg(feature = "alloc")]
pub mod entropy;
mod error;
#[cfg(any(test, feature = "test-fixtures"))]
#[doc(hidden)]
pub mod fixtures;
pub mod heavy;
#[cfg(feature = "std")]
pub mod io;
pub mod light;
#[cfg(feature = "simd")]
pub mod simd;
pub mod stream;
#[cfg(feature = "alloc")]
pub mod suffix;
pub mod wire;

#[cfg(feature = "alloc")]
pub use codec::{
    Decoder, Encoder, decode_container_vec, decode_vec, encode_container_into,
    encode_container_vec, encode_into, encode_vec,
};
pub use codec::{decode_container_into, decode_into};
pub use error::{CorruptKind, Error};
pub use stream::{Step, StepProgress, StreamConfig};
pub use wire::{
    CONTAINER_HEADER_SIZE, CONTAINER_MAGIC, ContainerHeader, ContainerVersion, DecodeConfig,
    EncodeConfig, Format, HEADER_SIZE, Header, HeavyCodebook, Level, MAX_SRC_SIZE,
    compress_bound, decompressed_buffer_bound, inspect_header, unwrap_container,
    unwrap_container_checked,
};
