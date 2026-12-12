//! Pure, safe, sans-IO Rust implementation of the `misa77` 0.9.0 compression format.
//!
//! Covers all three wire formats (**Light** levels `1–5`, **Heavy** level `6` with
//! Codebooks A & S, and **Entropy** levels `11–13`), `.misa77` (`MSA7`) container
//! framing, and incremental Heavy and Entropy streaming.
//!
//! # Upstream Compatibility
//!
//! Pinned upstream reference: C++ `welcome-to-the-sunny-side/misa77` `0.9.0` at commit
//! `8abad1d7ef6ba3a2ebac0277654f512f3334e017`.
//!
//! **Parity:**
//! - **Wire & container compatibility:** Full bidirectional compatibility across Light
//!   (`flags = 0x00`), Heavy (`flags = 0x01` Codebook A and `0x05` Codebook S), Entropy
//!   (`flags = 0x02`, modes `0..=4`), and `.misa77` (`MSA7`) containers (versions `1`,
//!   `3`, `4`; retired version `2` rejected).
//! - **Byte-identical encoding:** Levels `L1`–`L5`, `L11`–`L13`, and all multi-kilobyte
//!   `L6` inputs produce byte-for-byte identical streams to upstream `8abad1d`. On the
//!   256-byte `ramp256` fixture, `L6` emits a valid stream 2 bytes smaller (`117` B vs
//!   upstream's `119` B) because Rust avoids an offset-`0` sentinel collision in upstream's
//!   Codebook-S match-finder deduplication (see `heavy::encode`).
//!
//! **Intentional divergences:**
//! - **Memory safety & `#![no_std]`:** Enforces `#![forbid(unsafe_code)]` and `#![no_std]`
//!   across the entire crate (replacing upstream's raw-pointer over-reads, `.S` assembly
//!   decode kernels, C++ multi-TU intrinsics, and `libm` `std::log2`).
//! - **Typed errors & strict validation:** Returns `Result<_, Error>` with typed [`Error`]
//!   and [`CorruptKind`] variants instead of upstream's `0`-return error sentinel (which
//!   overlaps valid 0-byte streams). Strictly rejects trailing bytes past a valid stream
//!   ([`Error::TrailingInput`]), unread Heavy block offset bytes, out-of-range Light match
//!   codes (`0`, `30`, `31`), non-canonical header flag bits, and caller-capped
//!   `DecodeConfig::max_output_size` before allocation.
//! - **Sans-IO streaming & reusable workspaces:** Heavy and Entropy each offer a
//!   caller-owned `BlockState` and an owning `StreamDecoder`. Normal Entropy
//!   requires its 80-byte EOF trailer up front. Reusable `Decoder` / `Encoder`
//!   workspaces support whole-buffer callers.
//!
//! # Feature Tiers
//!
//! By default the `std` feature is enabled (adding thin `io` helpers). Disable
//! default features for a `#![no_std]` build:
//! - `--no-default-features`: zero external dependencies and zero heap allocation for
//!   header/container inspection ([`wire`]), [`compress_bound`], slice-to-slice
//!   [`light`] / [`heavy`] decoding ([`decode_into`]), and zero-allocation incremental
//!   [`heavy::BlockState`] decoding.
//! - `--no-default-features --features alloc`: adds heap-backed helpers (`decode_vec`,
//!   `encode_vec`), reusable `Decoder` / `Encoder` workspaces across all nine levels,
//!   `heavy::StreamDecoder`, `entropy::BlockState`, `entropy::StreamDecoder`
//!   and Entropy decoding/encoding without `std`.
//! - `std` (default): adds `io` (`Read`/`Write`, with bounded-RAM Heavy streaming
//!   and seekable Entropy streaming),
//!   `From<Error> for std::io::Error`, and runtime CPU feature detection for `simd`.
//! - `simd`: enables safe runtime-dispatched AVX2/SSE2/NEON kernels via `fearless_simd`.
//! - `tracy`: enables coarse static localhost Tracy 0.15.0 profiling zones.
//!
//! # Quick Start (Sans-IO Slice & Reusable Handles)
//!
//! ```
//! # #[cfg(feature = "alloc")] {
//! use misa77::{
//!     DecodeConfig, Decoder, EncodeConfig, Encoder, Level, compress_bound, decode_into,
//!     encode_container_vec, decode_container_vec,
//! };
//!
//! let plain = b"misa77 sans-io compression example ".repeat(64);
//!
//! // Reuse an Encoder across calls to avoid reallocating hash tables and scratch.
//! let mut encoder = Encoder::new(EncodeConfig { level: Level::L3 });
//! let bound = compress_bound(plain.len() as u64, Level::L3)? as usize;
//! let mut raw = vec![0u8; bound];
//! let raw_len = encoder.encode_into(&plain, &mut raw)?;
//! raw.truncate(raw_len);
//!
//! // Zero-allocation slice-to-slice decode (works without `alloc` for Light & Heavy).
//! let mut restored = vec![0u8; plain.len()];
//! let n = decode_into(&raw, &mut restored)?;
//! assert_eq!(&restored[..n], plain.as_slice());
//!
//! // Reusable Decoder workspace (avoids per-call scratch allocation on Entropy streams).
//! let mut decoder = Decoder::new();
//! let mut out = Vec::new();
//! decoder.decode_into_vec(&raw, &mut out, DecodeConfig::default())?;
//! assert_eq!(out, plain);
//!
//! // `.misa77` (`MSA7`) container round-trip.
//! let container = encode_container_vec(&plain, EncodeConfig { level: Level::L6 })?;
//! let unpacked = decode_container_vec(&container, DecodeConfig::default())?;
//! assert_eq!(unpacked, plain);
//! # }
//! # Ok::<(), misa77::Error>(())
//! ```

#![forbid(unsafe_code)]
#![deny(missing_docs)]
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
