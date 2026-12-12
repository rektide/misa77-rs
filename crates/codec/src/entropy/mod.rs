//! Entropy wire format (`flags = 0x02`, produced by levels 11–13).
//!
//! Available when the `alloc` feature is enabled (works under `#![no_std]`).
//! Scalar oracle functions (`huffman`, `offset`, `transform`, `decode_scalar`)
//! remain permanently callable for differential verification against optimized paths.
//!
//! # Upstream Compatibility
//!
//! Pinned upstream reference: `welcome-to-the-sunny-side/misa77` `0.9.0` (`8abad1d`,
//! `src/format.h`, `src/entropy/`, `src/decompressor_zoo/entropy_safe_dimpl.h`, and
//! `src/compressor_zoo/entropy_*_cimpl.h`).
//!
//! - **Exact wire & encoder parity:** Identical Entropy framing (small mode `<= 128` B;
//!   80-byte `[32B prefix][48B suffix]` EOF trailer; 256 KiB blocks; modes `0..=4`
//!   plain/SUB/DELTA/SUB+DELTA/stored; 4 KiB DELTA cells with strides `0..=32`;
//!   10-stream coded blocks; 12-way 11-bit canonical Huffman with flat/sparse tables)
//!   and **100% byte-for-byte identical** encoder output across `L11` (`fast`), `L12`
//!   (`mid`), and `L13` (`optimal`) on all standard fixtures and Silesia files.
//! - **Intentional safety, strictness & implementation divergences:**
//!   - Pure `#![forbid(unsafe_code)]` / `#![no_std]` + `alloc`: replaces upstream's
//!     `.S` assembly kernels, raw-pointer over-reads, `__builtin_prefetch`, and `libm`
//!     `std::log2` with safe 128-round L1-tiled Huffman decoding, unified clamped
//!     4-command batching, safe AVX2 offset-merge and strided-DELTA kernels (under
//!     `feature = "simd"`), L11 ring-buffered read-burst cache warming (`PF_DIST` /
//!     `PF_CHUNK`) + `LargeTables` specialization, L13 staggered DP lanes (`LANE_STAGGER`),
//!     and pure-`core` `< 1 ULP` `log2_f64`.
//!   - Permanent scalar semantic oracles ([`decode_scalar`], [`huffman::decode_scalar`],
//!     [`offset::merge_offsets_scalar`], [`transform::delta_restore_block_scalar`]) are
//!     retained for differential verification.
//!   - Strictly rejects trailing input bytes in small mode (`n <= 128`,
//!     [`crate::Error::TrailingInput`]), whereas upstream ignores them.

pub mod decode;
pub mod encode;
pub mod huffman;
pub mod huffman_enc;
pub mod offset;
pub mod stream;
pub mod transform;
pub mod writer;

pub use decode::{
    EntropyBlockStats, EntropyScratch, EntropyStats, decode_into, decode_into_with_scratch,
    decode_scalar, decode_scalar_with_scratch, inspect_stream,
};
pub use encode::{
    EntropyEncodeScratch, encode_l11, encode_l12, encode_l12_scalar, encode_l13, encode_l13_scalar,
};
pub use stream::{BlockState, StreamDecoder};

/// Raw prefix byte count stored at the end of every normal-mode Entropy stream.
pub const PREFIX_SIZE: usize = 32;
/// Raw suffix byte count stored at the very end of every normal-mode Entropy stream.
pub const SUFFIX_SIZE: usize = 48;
/// Total trailing raw edge bytes (`PREFIX_SIZE + SUFFIX_SIZE = 80`).
pub const RAW_SIZE: usize = PREFIX_SIZE + SUFFIX_SIZE;
/// Small-mode threshold (`n <= 128` stored raw immediately after the 8-byte header).
pub const SMALL_LIM: usize = 128;

/// Absolute output cut spacing for Entropy blocks (`256 KiB`).
pub const BLOCK_SIZE: usize = 1 << 18;
/// Absolute output cut spacing for DELTA cells (`4 KiB`).
pub const CELL_SIZE: usize = 1 << 12;

/// Maximum literal bytes emitted by one command.
pub const MAX_LIT: usize = crate::codebook::ENTROPY_MAX_LIT;
/// Maximum match length emitted by one command.
pub const MAX_MATCH_LEN: usize = crate::codebook::ENTROPY_MAX_MATCH_LEN;
/// Fixed literal copy width used by fast decoders.
pub const DEC_LITERAL_COPY: usize = 16;

/// Minimum match distance (`offset 0 => distance 32`).
pub const MIN_DIS: usize = 32;
/// Maximum bytes per offset (`3`).
pub const MAX_OFFSET_BYTES: usize = 3;
/// Maximum expressible distance (`(1 << 24) - 1 + 32`).
pub const MAX_DIS: usize = ((1usize << (8 * MAX_OFFSET_BYTES)) - 1) + MIN_DIS;
/// Initial repeat distance at the start of every normal-mode Entropy stream.
pub const INITIAL_DIS: usize = MIN_DIS;
/// Minimum match length for any `N` (new-distance) command.
pub const MIN_NEW_TOK_MATCH_LEN: usize = crate::codebook::ENTROPY_MIN_NEW_TOK_MATCH_LEN;
/// Maximum valid DELTA cell stride (`0` disables DELTA for a cell).
pub const MAX_STRIDE: usize = 32;

/// Block mode: plain coded block (no SUB, no DELTA).
pub const MODE_VANILLA: u8 = 0;
/// Block mode flag: SUB literal residual coding.
pub const MODE_SUB: u8 = 1;
/// Block mode flag: per-cell DELTA coding.
pub const MODE_DELTA: u8 = 2;
/// Block mode: both SUB and DELTA enabled.
pub const MODE_SUB_DELTA: u8 = MODE_SUB | MODE_DELTA;
/// Block mode: raw stored block (leaves repeat distance unchanged).
pub const MODE_STORED: u8 = 4;

/// Fixed coded-block header size in bytes (`mode + 5*u24 + u16 coded`).
pub const BLOCK_HEADER_SIZE: usize = 18;
/// Number of logical streams inside every coded block.
pub const STREAM_CNT: usize = 10;
/// Byte width of each coded stream's compressed size field (`u24`).
pub const CODED_SIZE_BYTES: usize = 3;

/// Stream index: command bytes.
pub const S_CMD: usize = 0;
/// Stream index: literal bytes (or SUB residuals).
pub const S_LIT: usize = 1;
/// Stream index: 1-byte offsets.
pub const S_O1: usize = 2;
/// Stream index: low bytes of 2-byte offsets.
pub const S_O2L: usize = 3;
/// Stream index: high bytes of 2-byte offsets.
pub const S_O2H: usize = 4;
/// Stream index: low bytes of 3-byte offsets.
pub const S_O3L: usize = 5;
/// Stream index: middle bytes of 3-byte offsets.
pub const S_O3M: usize = 6;
/// Stream index: high bytes of 3-byte offsets.
pub const S_O3H: usize = 7;
/// Stream index: `f1` offset-width flags (`0` => 1-byte, `1` => 2/3-byte).
pub const S_F1: usize = 8;
/// Stream index: `f2` wide-offset flags (`0` => 2-byte, `1` => 3-byte).
pub const S_F2: usize = 9;
