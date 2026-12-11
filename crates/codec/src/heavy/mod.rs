//! Heavy wire format (`flags = 0x01` codebook A or `0x05` codebook S, produced by level 6).
//!
//! # Upstream Compatibility
//!
//! Pinned upstream reference: `welcome-to-the-sunny-side/misa77` `0.9.0` (`8abad1d`,
//! `src/format.h`, `src/decompressor_zoo/heavy_safe_dimpl.h`, and
//! `src/compressor_zoo/heavy_optimal_cimpl.h`).
//!
//! - **Exact wire & multi-KB encode parity:** Matches upstream's Heavy wire format
//!   identically (Codebooks A & S, 9-byte `[u24 tok][u24 off][u24 lit]` block headers,
//!   cross-block repeat-distance carry, `>= 32`-byte trailing literal suffix, small mode
//!   `n <= 32`) and produces **100% byte-for-byte identical** `L6` streams on all
//!   multi-kilobyte standard and Silesia inputs.
//! - **Known `ramp256` `L6` encode divergence (`117` B vs upstream `119` B):**
//!   On 256-byte `ramp256` (Codebook S, where the `F` window is inactive and the pattern
//!   repeats from offset `0`), upstream `heavy_optimal_cimpl.h` stores `0` as the absent
//!   neighbor sentinel in `pos[]` and collides with real matches at file offset `0` during
//!   neighbor deduplication. Rust uses `usize::MAX` (`NONE_RANK`) and deduplicates by
//!   suffix-array rank, finding the offset-`0` match and emitting a valid stream 2 bytes
//!   smaller (`117` B vs `119` B).
//! - **Intentional safety, strictness & streaming divergences:**
//!   - **Sans-IO streaming extension (`stream`):** [`BlockState`] (`#![no_std]`, zero-alloc)
//!     and `StreamDecoder` (`#[cfg(feature = "alloc")]`) add bounded-memory windowed Heavy
//!     decoding with `const RESUMABLE: bool` intra-block slab pausing and
//!     [`StreamConfig::max_block_compressed_bytes`] zip-bomb protection — none of which
//!     exist in upstream C++ `0.9.0`.
//!   - **Safe decode & stricter checks:** Replaces upstream's `.S` assembly kernels with
//!     safe `PACK_A`/`PACK_S` 64-bit tables, 4-small-token fixed-window batching, inline
//!     `split_at_mut` 64B/128B big-token copies, and a permanent [`decode_scalar`] oracle;
//!     strictly rejects unread block offset bytes ([`crate::CorruptKind::UnusedBlockBytes`])
//!     and trailing bytes after the final block or small payload ([`crate::Error::TrailingInput`]).
//!   - **Encoder internals:** `L6` uses a `#![no_std]` + `alloc` reusable `SaisScratch`
//!     with a compact `u16` top-level byte pass and interleaved `MultiLiveSet` across all
//!     three windows (`F`/`N`/`S`).

mod decode;
#[cfg(feature = "alloc")]
pub mod encode;
pub mod stream;
pub mod writer;

pub use crate::stream::{Step, StepProgress, StreamConfig};
pub use decode::{
    BLOCK_HEADER_SIZE, HeavyStats, LITERAL_SUFFIX_MIN, MIN_DIS, decode_fast, decode_into,
    decode_scalar, inspect_stream,
};
#[cfg(feature = "alloc")]
pub use encode::{HeavyEncodeScratch, encode_l6, encode_l6_scalar};
pub use stream::BlockState;
#[cfg(feature = "alloc")]
pub use stream::StreamDecoder;
pub use writer::{CODEBOOK_S_LIM, HeavyToken, HeavyWriter, codebook_for_size, write_small};
