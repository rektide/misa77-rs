//! Light wire format (`flags = 0x00`, produced by encoder levels 1–5).
//!
//! # Upstream Compatibility
//!
//! Pinned upstream reference: `welcome-to-the-sunny-side/misa77` `0.9.0` (`8abad1d`,
//! `src/format.h`, `src/decompressor_zoo/light_safe_dimpl.h`, and
//! `src/compressor_zoo/light_*_cimpl.h`).
//!
//! - **Exact wire & encoder parity:** Identical Light stream layout (small mode
//!   `n <= 32`; non-small forward control tokens, reverse-order literal runs,
//!   `>= 32`-byte raw suffix, distances `33..=65_568`, match lengths `4..=32`)
//!   and **100% byte-for-byte identical** encoder output across all five levels:
//!   `L1` (`blitz`), `L2` (`swift`), `L3` (`loose`), `L4` (`keen`), and `L5`
//!   (`optimal`).
//! - **Implementation & strictness divergences:**
//!   - Pure `#![forbid(unsafe_code)]` / `#![no_std]` decoding replaces upstream's
//!     raw-pointer over-reads and hand-written `.S` assembly kernels with safe
//!     adaptive 8-sequence short-literal and inline extended-literal (`lit_len <= 32`)
//!     fixed-window loops, a 256-byte `FAST_STEP` LUT, and the permanent
//!     [`decode_scalar`] semantic oracle.
//!   - Stricter validation rejects out-of-range match codes (`0`, `30`, `31`),
//!     small-mode trailing bytes ([`crate::Error::TrailingInput`]), and non-converging
//!     `front != back` cursors (upstream permits them if `out == out_limit`).
//!   - `L5` (`encode::optimal`) uses a reusable `#![no_std]` + `alloc` SA-IS
//!     workspace (`suffix::SaisScratch`) with compact `u16` top-level `st16` storage.

mod decode;
#[cfg(feature = "alloc")]
pub mod encode;
pub mod writer;

pub use decode::{
    LITERAL_SUFFIX_MIN, LightStats, MAX_DIS, MAX_MATCH_LEN, MIN_DIS, MIN_MATCH_LEN, decode_fast,
    decode_into, decode_scalar, inspect_stream,
};
#[cfg(feature = "alloc")]
pub use encode::{
    EncodeScratch, encode_l1, encode_l2, encode_l3, encode_l4, encode_l5, row_mask_scalar,
};
pub use writer::LightWriter;
