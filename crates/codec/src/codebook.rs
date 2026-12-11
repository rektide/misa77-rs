//! Heavy and Entropy format 256-entry command codebooks and compile-time
//! derived decode tables matching upstream `misa77` 0.9.0 (`src/codebook.h`
//! and `src/format.h`).
//!
//! # Upstream Compatibility
//!
//! Pinned upstream reference: `welcome-to-the-sunny-side/misa77` `0.9.0` (`8abad1d`).
//!
//! - **Exact codebook & invariant parity:** [`CODEBOOK_A`], [`CODEBOOK_S`], and
//!   [`ENTROPY_CODEBOOK`] match upstream `codebook_a`, `codebook_s`, and
//!   `entropy::codebook` entry-for-entry across all 256 command bytes, including
//!   [`HEAVY_MIN_DIS`] (`33`), [`ENTROPY_FIRST_NEW`] (`131`), and all compile-time
//!   well-formedness, distinctness, and power-of-two composability assertions.
//! - **Implementation divergence:** [`TABLES_A`], [`TABLES_S`], and [`ENTROPY_TABLES`]
//!   (alongside the Heavy fast decoder's internal compile-time packed `u64` tables
//!   `PACK_A` / `PACK_S`) are pure `const`-evaluated safe Rust structures replacing
//!   upstream's hand-written `.S` assembly table layouts (`kernel_tables` /
//!   `command_table` ABI-pinned to `x86_64.inc` and `aarch64.inc`).

use crate::wire::HeavyCodebook;

/// Number of entries in each Heavy command codebook (one byte per command).
pub const HEAVY_CODEBOOK_SIZE: usize = 256;

/// Minimum match distance for Heavy streams (`dis = 33 + offset`).
pub const HEAVY_MIN_DIS: usize = 33;

/// Maximum output bytes produced by a single Heavy block (encoder bound).
pub const HEAVY_MAX_BLOCK_OUTPUT: u32 = 1 << 20;

/// Fixed literal copy width in the Heavy fast decoder.
pub const HEAVY_DEC_LITERAL_COPY: usize = 16;

/// Maximum match length handled by a single 32-byte copy in the Heavy fast decoder.
pub const HEAVY_MAX_SMALL_LEN: usize = 32;

/// Flag set in `DecodeTables::nb[c]` when `lit > 16 || len > 32`.
pub const HEAVY_BIG_FLAG: u8 = 0x80;

/// Heavy command token kind.
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
#[repr(u8)]
pub enum HeavyKind {
    /// Literals only (no match, 0 offset bytes).
    L = 0,
    /// Match at the persistent repeat distance (0 offset bytes).
    R = 1,
    /// New distance, 1 little-endian offset byte (`dis in 33..=288`).
    S = 2,
    /// New distance, 2 little-endian offset bytes (`dis in 33..=65_568`).
    N = 3,
    /// New distance, 3 little-endian offset bytes (`dis in 33..=16_777_248`).
    F = 4,
}

impl HeavyKind {
    /// Number of offset bytes consumed from the block's offset stream.
    #[must_use]
    pub const fn offset_bytes(self) -> usize {
        match self {
            Self::L | Self::R => 0,
            Self::S => 1,
            Self::N => 2,
            Self::F => 3,
        }
    }

    /// Maximum distance expressible by this token kind (`0` for `L` and `R`).
    #[must_use]
    pub const fn max_dis(self) -> usize {
        match self {
            Self::L | Self::R => 0,
            Self::S => HEAVY_MIN_DIS + ((1usize << 8) - 1),
            Self::N => HEAVY_MIN_DIS + ((1usize << 16) - 1),
            Self::F => HEAVY_MIN_DIS + ((1usize << 24) - 1),
        }
    }
}

/// One entry in a Heavy command codebook.
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub struct HeavyEntry {
    /// Command class (`L`, `R`, `S`, `N`, or `F`).
    pub kind: HeavyKind,
    /// Number of literal bytes emitted by this token before the match.
    pub lit: u32,
    /// Number of match bytes copied by this token (`0` for literals-only `L` tokens).
    pub len: u32,
}

impl HeavyEntry {
    /// Construct a Heavy codebook entry from its kind, literal count, and match length.
    #[must_use]
    pub const fn new(kind: HeavyKind, lit: u32, len: u32) -> Self {
        Self { kind, lit, len }
    }

    /// True if this entry exceeds the small-token fixed-copy limits (`lit > 16 || len > 32`).
    #[must_use]
    pub const fn is_big(self) -> bool {
        (self.lit as usize) > HEAVY_DEC_LITERAL_COPY || (self.len as usize) > HEAVY_MAX_SMALL_LEN
    }
}

/// Compile-time derived lookup tables for Heavy decoding.
#[derive(Copy, Clone, Debug)]
#[repr(C, align(64))]
pub struct DecodeTables {
    /// Offset byte count (`0..=3`), ORed with [`HEAVY_BIG_FLAG`] if big.
    pub nb: [u8; HEAVY_CODEBOOK_SIZE],
    /// Literal length for small tokens (`0` if big).
    pub lit: [u8; HEAVY_CODEBOOK_SIZE],
    /// Match length for small tokens (`0` if big).
    pub len: [u8; HEAVY_CODEBOOK_SIZE],
    /// Bitmask `(1 << (8 * ob)) - 1` extracting the LE offset from a 4-byte load.
    pub mask: [u32; HEAVY_CODEBOOK_SIZE],
    /// Exact literal length for every command byte.
    pub full_lit: [u32; HEAVY_CODEBOOK_SIZE],
    /// Exact match length for every command byte.
    pub full_len: [u32; HEAVY_CODEBOOK_SIZE],
    /// Token kind for every command byte.
    pub kind: [HeavyKind; HEAVY_CODEBOOK_SIZE],
    /// Largest distance expressible by any code in this table.
    pub max_dis: usize,
}

impl DecodeTables {
    /// Derive decode tables from a 256-entry Heavy codebook at compile time.
    #[must_use]
    pub const fn from_codebook(cb: &[HeavyEntry; HEAVY_CODEBOOK_SIZE]) -> Self {
        let mut nb = [0u8; HEAVY_CODEBOOK_SIZE];
        let mut lit = [0u8; HEAVY_CODEBOOK_SIZE];
        let mut len = [0u8; HEAVY_CODEBOOK_SIZE];
        let mut mask = [0u32; HEAVY_CODEBOOK_SIZE];
        let mut full_lit = [0u32; HEAVY_CODEBOOK_SIZE];
        let mut full_len = [0u32; HEAVY_CODEBOOK_SIZE];
        let mut kind = [HeavyKind::L; HEAVY_CODEBOOK_SIZE];
        let mut max_dis = 0usize;

        let mut c = 0usize;
        while c < HEAVY_CODEBOOK_SIZE {
            let e = cb[c];
            let ob = e.kind.offset_bytes();
            let big = e.is_big();
            nb[c] = (ob as u8) | if big { HEAVY_BIG_FLAG } else { 0 };
            lit[c] = if big { 0 } else { e.lit as u8 };
            len[c] = if big { 0 } else { e.len as u8 };
            mask[c] = ((1u64 << (8 * ob)) - 1) as u32;
            full_lit[c] = e.lit;
            full_len[c] = e.len;
            kind[c] = e.kind;
            let md = e.kind.max_dis();
            if md > max_dis {
                max_dis = md;
            }
            c += 1;
        }

        Self {
            nb,
            lit,
            len,
            mask,
            full_lit,
            full_len,
            kind,
            max_dis,
        }
    }
}

/// Select the raw codebook slice for `codebook`.
#[must_use]
pub const fn codebook_for(codebook: HeavyCodebook) -> &'static [HeavyEntry; HEAVY_CODEBOOK_SIZE] {
    match codebook {
        HeavyCodebook::A => &CODEBOOK_A,
        HeavyCodebook::S => &CODEBOOK_S,
    }
}

/// Select the derived [`DecodeTables`] for `codebook`.
#[must_use]
pub const fn tables_for(codebook: HeavyCodebook) -> &'static DecodeTables {
    match codebook {
        HeavyCodebook::A => &TABLES_A,
        HeavyCodebook::S => &TABLES_S,
    }
}

const fn e(kind: HeavyKind, lit: u32, len: u32) -> HeavyEntry {
    HeavyEntry::new(kind, lit, len)
}

use HeavyKind::{F, L, N, R, S};

/// General Heavy codebook (`flags = 0x01`), supporting 1/2/3-byte offsets.
#[rustfmt::skip]
pub const CODEBOOK_A: [HeavyEntry; HEAVY_CODEBOOK_SIZE] = [
    e(L, 1, 0), e(L, 2, 0), e(L, 4, 0), e(L, 8, 0), // 0..3
    e(L, 16, 0), e(L, 32, 0), e(L, 64, 0), e(L, 128, 0), // 4..7
    e(L, 256, 0), e(L, 512, 0), e(L, 1024, 0), e(L, 2048, 0), // 8..11
    e(L, 4096, 0), e(L, 8192, 0), e(L, 16384, 0), e(L, 32768, 0), // 12..15
    e(R, 0, 16), e(R, 0, 32), e(R, 0, 64), e(R, 0, 128), // 16..19
    e(R, 0, 256), e(R, 0, 512), e(R, 0, 1024), e(R, 0, 2048), // 20..23
    e(R, 0, 4096), e(R, 0, 8192), e(R, 0, 16384), e(R, 0, 32768), // 24..27
    e(R, 0, 65536), e(R, 1, 3), e(N, 0, 8), e(N, 0, 9), // 28..31
    e(N, 0, 32), e(N, 0, 7), e(N, 0, 6), e(R, 1, 6), // 32..35
    e(N, 0, 10), e(F, 0, 11), e(F, 0, 10), e(N, 1, 5), // 36..39
    e(F, 0, 9), e(F, 0, 12), e(N, 0, 11), e(R, 1, 7), // 40..43
    e(R, 1, 15), e(F, 0, 8), e(N, 0, 5), e(F, 1, 7), // 44..47
    e(N, 0, 12), e(F, 0, 32), e(F, 0, 13), e(N, 1, 7), // 48..51
    e(N, 3, 5), e(F, 0, 7), e(R, 1, 11), e(S, 0, 32), // 52..55
    e(N, 0, 13), e(F, 1, 11), e(N, 1, 6), e(R, 1, 4), // 56..59
    e(F, 0, 14), e(F, 1, 9), e(R, 1, 19), e(N, 2, 6), // 60..63
    e(R, 2, 5), e(R, 2, 6), e(S, 0, 7), e(R, 1, 5), // 64..67
    e(N, 0, 14), e(N, 1, 9), e(N, 1, 8), e(S, 0, 6), // 68..71
    e(S, 0, 5), e(N, 0, 15), e(F, 0, 6), e(R, 2, 14), // 72..75
    e(F, 0, 15), e(R, 2, 3), e(N, 2, 5), e(S, 0, 8), // 76..79
    e(R, 2, 10), e(R, 1, 16), e(N, 2, 7), e(N, 1, 11), // 80..83
    e(F, 3, 7), e(N, 0, 16), e(F, 1, 8), e(R, 1, 14), // 84..87
    e(R, 2, 4), e(F, 1, 10), e(N, 1, 10), e(F, 0, 16), // 88..91
    e(N, 5, 5), e(R, 4, 3), e(N, 2, 8), e(F, 2, 6), // 92..95
    e(S, 0, 4), e(S, 0, 9), e(N, 3, 7), e(F, 1, 12), // 96..99
    e(N, 2, 10), e(N, 0, 17), e(N, 3, 6), e(S, 0, 10), // 100..103
    e(F, 1, 6), e(S, 1, 7), e(N, 15, 5), e(R, 1, 23), // 104..107
    e(R, 1, 17), e(N, 0, 18), e(F, 0, 17), e(R, 1, 8), // 108..111
    e(F, 1, 15), e(N, 7, 5), e(N, 2, 9), e(S, 1, 6), // 112..115
    e(F, 1, 13), e(N, 0, 19), e(R, 3, 5), e(F, 2, 8), // 116..119
    e(F, 3, 9), e(S, 0, 11), e(R, 1, 13), e(S, 1, 5), // 120..123
    e(F, 2, 9), e(F, 2, 7), e(N, 0, 20), e(R, 1, 10), // 124..127
    e(R, 2, 7), e(F, 2, 10), e(N, 3, 8), e(F, 0, 18), // 128..131
    e(S, 1, 11), e(N, 3, 9), e(N, 4, 5), e(F, 5, 7), // 132..135
    e(S, 0, 12), e(N, 4, 6), e(N, 1, 12), e(N, 0, 21), // 136..139
    e(F, 3, 8), e(R, 1, 9), e(S, 1, 4), e(R, 5, 3), // 140..143
    e(R, 3, 4), e(S, 0, 13), e(N, 0, 22), e(N, 13, 5), // 144..147
    e(F, 0, 19), e(N, 2, 11), e(R, 3, 3), e(F, 2, 11), // 148..151
    e(S, 2, 6), e(S, 10, 14), e(R, 1, 12), e(R, 2, 8), // 152..155
    e(N, 1, 13), e(N, 11, 5), e(N, 1, 15), e(F, 1, 14), // 156..159
    e(N, 0, 24), e(N, 4, 7), e(F, 15, 5), e(N, 0, 23), // 160..163
    e(F, 3, 10), e(F, 0, 20), e(S, 3, 5), e(N, 9, 5), // 164..167
    e(F, 2, 12), e(S, 0, 14), e(R, 2, 9), e(N, 4, 8), // 168..171
    e(N, 5, 7), e(N, 2, 14), e(F, 3, 6), e(R, 6, 10), // 172..175
    e(R, 3, 6), e(S, 1, 8), e(F, 3, 11), e(N, 14, 5), // 176..179
    e(S, 0, 15), e(N, 0, 25), e(N, 0, 26), e(N, 2, 12), // 180..183
    e(N, 3, 10), e(F, 2, 14), e(F, 0, 21), e(N, 0, 27), // 184..187
    e(R, 2, 13), e(S, 0, 16), e(N, 0, 28), e(R, 2, 11), // 188..191
    e(R, 5, 11), e(F, 4, 8), e(N, 1, 14), e(S, 1, 15), // 192..195
    e(N, 3, 13), e(F, 0, 22), e(N, 4, 12), e(N, 2, 13), // 196..199
    e(N, 5, 6), e(F, 2, 13), e(F, 3, 13), e(S, 2, 5), // 200..203
    e(S, 2, 7), e(N, 3, 11), e(R, 2, 15), e(F, 1, 5), // 204..207
    e(F, 4, 7), e(F, 0, 23), e(R, 1, 18), e(R, 14, 2), // 208..211
    e(R, 2, 12), e(F, 3, 12), e(S, 2, 4), e(N, 6, 5), // 212..215
    e(F, 4, 9), e(F, 4, 6), e(N, 0, 29), e(N, 4, 9), // 216..219
    e(N, 0, 31), e(F, 13, 5), e(N, 0, 30), e(N, 6, 6), // 220..223
    e(N, 14, 4), e(N, 3, 12), e(S, 0, 17), e(F, 4, 10), // 224..227
    e(R, 2, 16), e(F, 0, 24), e(F, 3, 5), e(S, 1, 9), // 228..231
    e(F, 1, 16), e(F, 11, 5), e(R, 1, 31), e(N, 1, 32), // 232..235
    e(R, 4, 4), e(F, 7, 7), e(R, 7, 1), e(F, 0, 26), // 236..239
    e(F, 0, 25), e(N, 4, 10), e(S, 2, 10), e(S, 3, 7), // 240..243
    e(S, 0, 18), e(R, 3, 8), e(N, 12, 4), e(R, 3, 7), // 244..247
    e(N, 1, 16), e(R, 3, 9), e(R, 9, 3), e(F, 0, 27), // 248..251
    e(S, 0, 19), e(N, 2, 15), e(R, 0, 31), e(F, 5, 9), // 252..255
];

/// Small-input Heavy codebook (`flags = 0x05`), no `F` (3-byte offset) entries.
#[rustfmt::skip]
pub const CODEBOOK_S: [HeavyEntry; HEAVY_CODEBOOK_SIZE] = [
    e(L, 1, 0), e(L, 2, 0), e(L, 4, 0), e(L, 8, 0), // 0..3
    e(L, 16, 0), e(L, 32, 0), e(L, 64, 0), e(L, 128, 0), // 4..7
    e(L, 256, 0), e(L, 512, 0), e(L, 1024, 0), e(L, 2048, 0), // 8..11
    e(L, 4096, 0), e(L, 8192, 0), e(L, 16384, 0), e(L, 32768, 0), // 12..15
    e(R, 0, 16), e(R, 0, 32), e(R, 0, 64), e(R, 0, 128), // 16..19
    e(R, 0, 256), e(R, 0, 512), e(R, 0, 1024), e(R, 0, 2048), // 20..23
    e(R, 0, 4096), e(R, 0, 8192), e(R, 0, 16384), e(R, 0, 32768), // 24..27
    e(R, 0, 65536), e(R, 1, 3), e(N, 0, 7), e(N, 0, 8), // 28..31
    e(N, 0, 6), e(N, 1, 5), e(N, 0, 9), e(N, 1, 7), // 32..35
    e(N, 0, 32), e(N, 0, 5), e(R, 1, 6), e(N, 0, 10), // 36..39
    e(N, 3, 5), e(R, 1, 7), e(N, 1, 6), e(N, 0, 11), // 40..43
    e(N, 2, 6), e(N, 1, 8), e(N, 2, 5), e(N, 1, 9), // 44..47
    e(S, 0, 5), e(N, 0, 12), e(R, 1, 4), e(R, 1, 11), // 48..51
    e(N, 2, 7), e(S, 0, 6), e(R, 1, 15), e(N, 3, 6), // 52..55
    e(S, 0, 7), e(N, 3, 7), e(S, 0, 32), e(R, 1, 5), // 56..59
    e(N, 5, 5), e(S, 0, 4), e(R, 2, 5), e(N, 2, 8), // 60..63
    e(N, 0, 13), e(R, 2, 6), e(R, 2, 3), e(N, 4, 5), // 64..67
    e(R, 1, 19), e(N, 0, 14), e(N, 1, 11), e(N, 4, 6), // 68..71
    e(N, 2, 10), e(S, 0, 8), e(R, 2, 10), e(N, 1, 10), // 72..75
    e(N, 0, 15), e(N, 2, 9), e(N, 7, 5), e(S, 1, 7), // 76..79
    e(N, 3, 8), e(R, 2, 14), e(R, 2, 4), e(N, 4, 7), // 80..83
    e(S, 1, 5), e(N, 15, 5), e(S, 1, 6), e(N, 3, 9), // 84..87
    e(N, 0, 16), e(S, 1, 4), e(R, 4, 3), e(S, 0, 9), // 88..91
    e(N, 4, 8), e(N, 5, 7), e(N, 5, 6), e(N, 6, 5), // 92..95
    e(S, 0, 10), e(R, 1, 16), e(N, 0, 17), e(R, 1, 14), // 96..99
    e(R, 1, 8), e(N, 0, 18), e(N, 9, 5), e(N, 6, 6), // 100..103
    e(S, 3, 5), e(N, 0, 19), e(S, 2, 6), e(R, 5, 3), // 104..107
    e(N, 11, 5), e(N, 2, 11), e(S, 0, 11), e(N, 1, 12), // 108..111
    e(S, 2, 4), e(R, 1, 23), e(N, 3, 10), e(N, 0, 20), // 112..115
    e(S, 1, 11), e(R, 1, 10), e(N, 4, 9), e(R, 2, 7), // 116..119
    e(S, 2, 5), e(R, 3, 5), e(N, 13, 5), e(S, 0, 12), // 120..123
    e(N, 1, 13), e(N, 7, 6), e(R, 1, 9), e(N, 9, 6), // 124..127
    e(S, 3, 4), e(N, 8, 5), e(N, 0, 21), e(R, 3, 3), // 128..131
    e(R, 1, 13), e(N, 2, 12), e(N, 1, 15), e(N, 4, 12), // 132..135
    e(N, 3, 11), e(N, 6, 7), e(S, 4, 4), e(R, 1, 17), // 136..139
    e(S, 1, 8), e(N, 2, 14), e(N, 5, 8), e(S, 0, 13), // 140..143
    e(N, 9, 7), e(N, 0, 22), e(N, 4, 10), e(S, 2, 7), // 144..147
    e(R, 6, 10), e(R, 14, 2), e(N, 7, 7), e(S, 10, 14), // 148..151
    e(R, 2, 8), e(N, 1, 14), e(N, 8, 6), e(R, 2, 9), // 152..155
    e(N, 2, 13), e(N, 0, 24), e(S, 0, 14), e(N, 0, 4), // 156..159
    e(R, 1, 12), e(N, 3, 13), e(N, 16, 5), e(N, 14, 5), // 160..163
    e(N, 0, 23), e(S, 0, 15), e(S, 3, 7), e(N, 3, 12), // 164..167
    e(N, 14, 6), e(R, 2, 13), e(R, 2, 15), e(S, 3, 6), // 168..171
    e(N, 10, 5), e(R, 3, 4), e(N, 5, 9), e(S, 1, 15), // 172..175
    e(N, 6, 8), e(N, 0, 26), e(N, 1, 4), e(S, 1, 3), // 176..179
    e(N, 4, 4), e(N, 14, 4), e(N, 0, 25), e(R, 3, 6), // 180..183
    e(N, 4, 11), e(N, 12, 20), e(S, 15, 3), e(S, 0, 16), // 184..187
    e(S, 4, 6), e(N, 10, 6), e(N, 8, 7), e(S, 4, 5), // 188..191
    e(N, 0, 27), e(N, 12, 4), e(S, 1, 9), e(N, 16, 4), // 192..195
    e(R, 2, 11), e(N, 12, 5), e(R, 2, 12), e(R, 2, 16), // 196..199
    e(R, 4, 4), e(N, 2, 4), e(S, 5, 5), e(S, 5, 4), // 200..203
    e(S, 2, 8), e(N, 6, 10), e(S, 2, 10), e(N, 3, 4), // 204..207
    e(N, 0, 28), e(R, 9, 3), e(S, 5, 7), e(N, 7, 8), // 208..211
    e(R, 5, 11), e(N, 1, 16), e(N, 6, 9), e(N, 2, 15), // 212..215
    e(R, 15, 1), e(S, 6, 4), e(S, 0, 17), e(R, 1, 18), // 216..219
    e(S, 13, 3), e(N, 1, 19), e(N, 15, 4), e(S, 1, 10), // 220..223
    e(N, 15, 6), e(N, 13, 6), e(S, 5, 3), e(N, 0, 29), // 224..227
    e(R, 7, 1), e(S, 7, 5), e(N, 8, 8), e(N, 5, 10), // 228..231
    e(R, 5, 7), e(N, 0, 30), e(N, 0, 31), e(N, 1, 17), // 232..235
    e(R, 6, 2), e(S, 3, 8), e(S, 0, 18), e(R, 1, 21), // 236..239
    e(S, 2, 14), e(N, 11, 6), e(S, 4, 7), e(S, 11, 3), // 240..243
    e(R, 2, 17), e(R, 11, 3), e(R, 1, 31), e(N, 16, 6), // 244..247
    e(N, 12, 6), e(N, 15, 3), e(N, 4, 13), e(N, 8, 4), // 248..251
    e(S, 2, 9), e(S, 0, 19), e(N, 13, 4), e(N, 5, 11), // 252..255
];

/// Compile-time derived decode tables for [`CODEBOOK_A`].
pub const TABLES_A: DecodeTables = DecodeTables::from_codebook(&CODEBOOK_A);

/// Compile-time derived decode tables for [`CODEBOOK_S`].
pub const TABLES_S: DecodeTables = DecodeTables::from_codebook(&CODEBOOK_S);

/// Verify every codebook entry outputs `> 0` bytes and respects block bounds.
#[must_use]
pub const fn entries_wellformed(cb: &[HeavyEntry; HEAVY_CODEBOOK_SIZE]) -> bool {
    let mut i = 0;
    while i < HEAVY_CODEBOOK_SIZE {
        let entry = cb[i];
        match entry.kind {
            HeavyKind::L => {
                if entry.lit == 0 || entry.len != 0 {
                    return false;
                }
            }
            HeavyKind::R | HeavyKind::S | HeavyKind::N | HeavyKind::F => {
                if entry.len == 0 {
                    return false;
                }
            }
        }
        if entry.lit > HEAVY_MAX_BLOCK_OUTPUT || entry.len > HEAVY_MAX_BLOCK_OUTPUT {
            return false;
        }
        i += 1;
    }
    true
}

/// Verify all 256 codebook entries are distinct `(kind, lit, len)` triples.
#[must_use]
pub const fn entries_distinct(cb: &[HeavyEntry; HEAVY_CODEBOOK_SIZE]) -> bool {
    let mut i = 0;
    while i < HEAVY_CODEBOOK_SIZE {
        let mut j = i + 1;
        while j < HEAVY_CODEBOOK_SIZE {
            if cb[i].kind as u8 == cb[j].kind as u8
                && cb[i].lit == cb[j].lit
                && cb[i].len == cb[j].len
            {
                return false;
            }
            j += 1;
        }
        i += 1;
    }
    true
}

/// True if `cb` contains an entry matching `(kind, lit, len)`.
#[must_use]
pub const fn has_entry(
    cb: &[HeavyEntry; HEAVY_CODEBOOK_SIZE],
    kind: HeavyKind,
    lit: u32,
    len: u32,
) -> bool {
    let mut i = 0;
    while i < HEAVY_CODEBOOK_SIZE {
        if cb[i].kind as u8 == kind as u8 && cb[i].lit == lit && cb[i].len == len {
            return true;
        }
        i += 1;
    }
    false
}

/// True if `cb` contains any entry of `kind`.
#[must_use]
pub const fn has_kind(cb: &[HeavyEntry; HEAVY_CODEBOOK_SIZE], kind: HeavyKind) -> bool {
    let mut i = 0;
    while i < HEAVY_CODEBOOK_SIZE {
        if cb[i].kind as u8 == kind as u8 {
            return true;
        }
        i += 1;
    }
    false
}

/// Verify power-of-two `L(1..=32768, 0)` and `R(0, 16..=65536)` composability codes exist.
#[must_use]
pub const fn is_composable(cb: &[HeavyEntry; HEAVY_CODEBOOK_SIZE]) -> bool {
    let mut lit = 1u32;
    while lit <= (1u32 << 15) {
        if !has_entry(cb, HeavyKind::L, lit, 0) {
            return false;
        }
        lit *= 2;
    }
    let mut len = 1u32 << 4;
    while len <= (1u32 << 16) {
        if !has_entry(cb, HeavyKind::R, 0, len) {
            return false;
        }
        len *= 2;
    }
    true
}

const _: () = {
    assert!(entries_wellformed(&CODEBOOK_A));
    assert!(entries_wellformed(&CODEBOOK_S));
    assert!(entries_distinct(&CODEBOOK_A));
    assert!(entries_distinct(&CODEBOOK_S));
    assert!(is_composable(&CODEBOOK_A));
    assert!(is_composable(&CODEBOOK_S));
    assert!(!has_kind(&CODEBOOK_S, HeavyKind::F));
    assert!(TABLES_S.max_dis == HeavyKind::N.max_dis());
    assert!(TABLES_A.max_dis == HeavyKind::F.max_dis());
};

// ---------------------------------------------------------------------------
// Entropy format codebook (flags = 0x02, levels 11-13)
// ---------------------------------------------------------------------------

/// Number of entries in the Entropy command codebook (one byte per command).
pub const ENTROPY_CODEBOOK_SIZE: usize = 256;

/// Maximum literal length encoded by a single Entropy command.
pub const ENTROPY_MAX_LIT: usize = 15;

/// Maximum match length encoded by a single Entropy command.
pub const ENTROPY_MAX_MATCH_LEN: usize = 32;

/// Minimum match length for any Entropy `N` (new-distance) command.
pub const ENTROPY_MIN_NEW_TOK_MATCH_LEN: usize = 3;

/// Entropy command token kind.
#[derive(Copy, Clone, Debug, Eq, PartialEq, Ord, PartialOrd)]
#[repr(u8)]
pub enum EntropyKind {
    /// Match at the current repeat distance (or literals-only when `len == 0`).
    R = 0,
    /// Install a new distance from the merged offset stream, then copy `len >= 3` bytes.
    N = 1,
}

/// One entry in the Entropy command codebook.
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub struct EntropyEntry {
    /// Command class (`R` repeat/literals-only or `N` new offset).
    pub kind: EntropyKind,
    /// Number of literal bytes emitted by this command (`0..=15`).
    pub lit: u8,
    /// Number of match bytes copied by this command (`0..=32`).
    pub len: u8,
}

impl EntropyEntry {
    /// Construct an Entropy codebook entry from its kind, literal count, and match length.
    #[must_use]
    pub const fn new(kind: EntropyKind, lit: u8, len: u8) -> Self {
        Self { kind, lit, len }
    }
}

const fn ee(kind: EntropyKind, lit: u8, len: u8) -> EntropyEntry {
    EntropyEntry::new(kind, lit, len)
}

use EntropyKind::{N as EN, R as ER};

/// Canonical 256-entry Entropy command codebook matching upstream `entropy::codebook`.
#[rustfmt::skip]
pub const ENTROPY_CODEBOOK: [EntropyEntry; ENTROPY_CODEBOOK_SIZE] = [
    ee(ER, 1, 0), ee(ER, 2, 0), ee(ER, 3, 0), ee(ER, 4, 0), // 0..3
    ee(ER, 5, 0), ee(ER, 6, 0), ee(ER, 7, 0), ee(ER, 8, 0), // 4..7
    ee(ER, 9, 0), ee(ER, 10, 0), ee(ER, 11, 0), ee(ER, 12, 0), // 8..11
    ee(ER, 13, 0), ee(ER, 14, 0), ee(ER, 15, 0), ee(ER, 0, 1), // 12..15
    ee(ER, 1, 1), ee(ER, 2, 1), ee(ER, 3, 1), ee(ER, 4, 1), // 16..19
    ee(ER, 5, 1), ee(ER, 6, 1), ee(ER, 7, 1), ee(ER, 8, 1), // 20..23
    ee(ER, 9, 1), ee(ER, 11, 1), ee(ER, 12, 1), ee(ER, 13, 1), // 24..27
    ee(ER, 15, 1), ee(ER, 0, 2), ee(ER, 1, 2), ee(ER, 2, 2), // 28..31
    ee(ER, 3, 2), ee(ER, 4, 2), ee(ER, 6, 2), ee(ER, 10, 2), // 32..35
    ee(ER, 0, 3), ee(ER, 1, 3), ee(ER, 2, 3), ee(ER, 3, 3), // 36..39
    ee(ER, 5, 3), ee(ER, 9, 3), ee(ER, 0, 4), ee(ER, 1, 4), // 40..43
    ee(ER, 2, 4), ee(ER, 3, 4), ee(ER, 4, 4), ee(ER, 8, 4), // 44..47
    ee(ER, 12, 4), ee(ER, 0, 5), ee(ER, 1, 5), ee(ER, 2, 5), // 48..51
    ee(ER, 3, 5), ee(ER, 7, 5), ee(ER, 11, 5), ee(ER, 0, 6), // 52..55
    ee(ER, 1, 6), ee(ER, 2, 6), ee(ER, 3, 6), ee(ER, 4, 6), // 56..59
    ee(ER, 0, 7), ee(ER, 1, 7), ee(ER, 2, 7), ee(ER, 5, 7), // 60..63
    ee(ER, 0, 8), ee(ER, 1, 8), ee(ER, 4, 8), ee(ER, 8, 8), // 64..67
    ee(ER, 0, 9), ee(ER, 1, 9), ee(ER, 3, 9), ee(ER, 0, 10), // 68..71
    ee(ER, 1, 10), ee(ER, 2, 10), ee(ER, 0, 11), ee(ER, 1, 11), // 72..75
    ee(ER, 15, 11), ee(ER, 0, 12), ee(ER, 1, 12), ee(ER, 4, 12), // 76..79
    ee(ER, 15, 12), ee(ER, 0, 13), ee(ER, 1, 13), ee(ER, 2, 13), // 80..83
    ee(ER, 3, 13), ee(ER, 0, 14), ee(ER, 1, 14), ee(ER, 2, 14), // 84..87
    ee(ER, 0, 15), ee(ER, 1, 15), ee(ER, 0, 16), ee(ER, 0, 17), // 88..91
    ee(ER, 1, 17), ee(ER, 0, 18), ee(ER, 1, 18), ee(ER, 2, 18), // 92..95
    ee(ER, 0, 19), ee(ER, 1, 19), ee(ER, 2, 19), ee(ER, 0, 20), // 96..99
    ee(ER, 1, 20), ee(ER, 2, 20), ee(ER, 0, 21), ee(ER, 1, 21), // 100..103
    ee(ER, 2, 21), ee(ER, 3, 21), ee(ER, 0, 22), ee(ER, 2, 22), // 104..107
    ee(ER, 3, 22), ee(ER, 4, 22), ee(ER, 0, 23), ee(ER, 1, 23), // 108..111
    ee(ER, 3, 23), ee(ER, 0, 24), ee(ER, 2, 24), ee(ER, 4, 24), // 112..115
    ee(ER, 0, 25), ee(ER, 3, 25), ee(ER, 0, 26), ee(ER, 2, 26), // 116..119
    ee(ER, 0, 27), ee(ER, 1, 27), ee(ER, 0, 28), ee(ER, 0, 29), // 120..123
    ee(ER, 0, 30), ee(ER, 1, 30), ee(ER, 2, 30), ee(ER, 0, 31), // 124..127
    ee(ER, 1, 31), ee(ER, 0, 32), ee(ER, 4, 32), ee(EN, 0, 3), // 128..131
    ee(EN, 1, 3), ee(EN, 2, 3), ee(EN, 3, 3), ee(EN, 4, 3), // 132..135
    ee(EN, 5, 3), ee(EN, 6, 3), ee(EN, 7, 3), ee(EN, 8, 3), // 136..139
    ee(EN, 9, 3), ee(EN, 10, 3), ee(EN, 11, 3), ee(EN, 12, 3), // 140..143
    ee(EN, 13, 3), ee(EN, 14, 3), ee(EN, 15, 3), ee(EN, 0, 4), // 144..147
    ee(EN, 1, 4), ee(EN, 2, 4), ee(EN, 3, 4), ee(EN, 4, 4), // 148..151
    ee(EN, 5, 4), ee(EN, 6, 4), ee(EN, 7, 4), ee(EN, 8, 4), // 152..155
    ee(EN, 9, 4), ee(EN, 10, 4), ee(EN, 11, 4), ee(EN, 12, 4), // 156..159
    ee(EN, 13, 4), ee(EN, 0, 5), ee(EN, 1, 5), ee(EN, 2, 5), // 160..163
    ee(EN, 3, 5), ee(EN, 4, 5), ee(EN, 5, 5), ee(EN, 7, 5), // 164..167
    ee(EN, 11, 5), ee(EN, 12, 5), ee(EN, 0, 6), ee(EN, 1, 6), // 168..171
    ee(EN, 2, 6), ee(EN, 3, 6), ee(EN, 4, 6), ee(EN, 6, 6), // 172..175
    ee(EN, 10, 6), ee(EN, 0, 7), ee(EN, 1, 7), ee(EN, 2, 7), // 176..179
    ee(EN, 3, 7), ee(EN, 4, 7), ee(EN, 5, 7), ee(EN, 0, 8), // 180..183
    ee(EN, 1, 8), ee(EN, 2, 8), ee(EN, 3, 8), ee(EN, 4, 8), // 184..187
    ee(EN, 8, 8), ee(EN, 0, 9), ee(EN, 1, 9), ee(EN, 2, 9), // 188..191
    ee(EN, 3, 9), ee(EN, 0, 10), ee(EN, 1, 10), ee(EN, 2, 10), // 192..195
    ee(EN, 3, 10), ee(EN, 4, 10), ee(EN, 0, 11), ee(EN, 1, 11), // 196..199
    ee(EN, 2, 11), ee(EN, 3, 11), ee(EN, 0, 12), ee(EN, 1, 12), // 200..203
    ee(EN, 2, 12), ee(EN, 3, 12), ee(EN, 4, 12), ee(EN, 0, 13), // 204..207
    ee(EN, 1, 13), ee(EN, 2, 13), ee(EN, 3, 13), ee(EN, 0, 14), // 208..211
    ee(EN, 1, 14), ee(EN, 2, 14), ee(EN, 0, 15), ee(EN, 1, 15), // 212..215
    ee(EN, 2, 15), ee(EN, 0, 16), ee(EN, 1, 16), ee(EN, 4, 16), // 216..219
    ee(EN, 8, 16), ee(EN, 0, 17), ee(EN, 1, 17), ee(EN, 3, 17), // 220..223
    ee(EN, 0, 18), ee(EN, 0, 19), ee(EN, 1, 19), ee(EN, 0, 20), // 224..227
    ee(EN, 10, 20), ee(EN, 11, 20), ee(EN, 12, 20), ee(EN, 0, 21), // 228..231
    ee(EN, 1, 21), ee(EN, 3, 21), ee(EN, 0, 22), ee(EN, 4, 22), // 232..235
    ee(EN, 0, 23), ee(EN, 1, 23), ee(EN, 0, 24), ee(EN, 2, 24), // 236..239
    ee(EN, 4, 24), ee(EN, 0, 25), ee(EN, 1, 25), ee(EN, 3, 25), // 240..243
    ee(EN, 0, 26), ee(EN, 2, 26), ee(EN, 0, 27), ee(EN, 1, 27), // 244..247
    ee(EN, 0, 28), ee(EN, 0, 29), ee(EN, 0, 30), ee(EN, 2, 30), // 248..251
    ee(EN, 1, 31), ee(EN, 0, 32), ee(EN, 1, 32), ee(EN, 4, 32), // 252..255
];

/// First command byte of kind [`EntropyKind::N`].
///
/// Because [`entropy_codebook_wellformed`] enforces non-decreasing kinds,
/// `cmd >= ENTROPY_FIRST_NEW` iff `ENTROPY_CODEBOOK[cmd].kind == EntropyKind::N`.
pub const ENTROPY_FIRST_NEW: usize = first_of_kind_n(&ENTROPY_CODEBOOK);

/// Find the first command byte of kind [`EntropyKind::N`].
#[must_use]
pub const fn first_of_kind_n(cb: &[EntropyEntry; ENTROPY_CODEBOOK_SIZE]) -> usize {
    let mut c = 0usize;
    while c < ENTROPY_CODEBOOK_SIZE && (cb[c].kind as u8) != (EntropyKind::N as u8) {
        c += 1;
    }
    c
}

/// Verify Entropy codebook format invariants matching upstream `entropy::codebook_wellformed`.
#[must_use]
pub const fn entropy_codebook_wellformed(cb: &[EntropyEntry; ENTROPY_CODEBOOK_SIZE]) -> bool {
    let mut lit_only = [false; ENTROPY_MAX_LIT + 1];
    let mut cont = [false; ENTROPY_MAX_MATCH_LEN + 1];
    let mut c = 0usize;
    while c < ENTROPY_CODEBOOK_SIZE {
        let entry = cb[c];
        let lit = entry.lit as usize;
        let len = entry.len as usize;
        if lit > ENTROPY_MAX_LIT || len > ENTROPY_MAX_MATCH_LEN || lit + len == 0 {
            return false;
        }
        if c > 0 && (cb[c - 1].kind as u8) > (entry.kind as u8) {
            return false;
        }
        if (entry.kind as u8) == (EntropyKind::N as u8) && len < ENTROPY_MIN_NEW_TOK_MATCH_LEN {
            return false;
        }
        if (entry.kind as u8) == (EntropyKind::R as u8) && len == 0 {
            lit_only[lit] = true;
        }
        if (entry.kind as u8) == (EntropyKind::R as u8) && lit == 0 {
            cont[len] = true;
        }
        c += 1;
    }

    let mut i = 1usize;
    while i <= ENTROPY_MAX_LIT {
        if !lit_only[i] {
            return false;
        }
        i += 1;
    }
    let mut j = 1usize;
    while j <= ENTROPY_MAX_MATCH_LEN {
        if !cont[j] {
            return false;
        }
        j += 1;
    }
    true
}

/// Verify all 256 Entropy codebook entries are distinct `(kind, lit, len)` triples.
#[must_use]
pub const fn entropy_codebook_distinct(cb: &[EntropyEntry; ENTROPY_CODEBOOK_SIZE]) -> bool {
    let mut i = 0usize;
    while i < ENTROPY_CODEBOOK_SIZE {
        let mut j = 0usize;
        while j < i {
            if (cb[i].kind as u8) == (cb[j].kind as u8)
                && cb[i].lit == cb[j].lit
                && cb[i].len == cb[j].len
            {
                return false;
            }
            j += 1;
        }
        i += 1;
    }
    true
}

/// Pre-packed Entropy command lookup table (`pack[2*c] = lit`, `pack[2*c+1] = lit + len`).
#[derive(Copy, Clone, Debug)]
#[repr(C, align(64))]
pub struct EntropyDecodeTables {
    /// Interleaved `[lit, lit + len]` pairs indexed by `2 * cmd`.
    pub pack: [u8; ENTROPY_CODEBOOK_SIZE * 2],
    /// Literal length for each command byte.
    pub lit: [u8; ENTROPY_CODEBOOK_SIZE],
    /// Match length for each command byte.
    pub len: [u8; ENTROPY_CODEBOOK_SIZE],
    /// Total bytes emitted (`lit + len`) for each command byte.
    pub total: [u8; ENTROPY_CODEBOOK_SIZE],
}

impl EntropyDecodeTables {
    /// Build compact lookup tables from a 256-entry [`EntropyEntry`] codebook.
    #[must_use]
    pub const fn from_codebook(cb: &[EntropyEntry; ENTROPY_CODEBOOK_SIZE]) -> Self {
        let mut pack = [0u8; ENTROPY_CODEBOOK_SIZE * 2];
        let mut lit = [0u8; ENTROPY_CODEBOOK_SIZE];
        let mut len = [0u8; ENTROPY_CODEBOOK_SIZE];
        let mut total = [0u8; ENTROPY_CODEBOOK_SIZE];
        let mut c = 0usize;
        while c < ENTROPY_CODEBOOK_SIZE {
            let e = cb[c];
            let t = e.lit + e.len;
            pack[2 * c] = e.lit;
            pack[2 * c + 1] = t;
            lit[c] = e.lit;
            len[c] = e.len;
            total[c] = t;
            c += 1;
        }
        Self {
            pack,
            lit,
            len,
            total,
        }
    }
}

/// Compile-time derived decode tables for [`ENTROPY_CODEBOOK`].
pub const ENTROPY_TABLES: EntropyDecodeTables =
    EntropyDecodeTables::from_codebook(&ENTROPY_CODEBOOK);

const _: () = {
    assert!(entropy_codebook_wellformed(&ENTROPY_CODEBOOK));
    assert!(entropy_codebook_distinct(&ENTROPY_CODEBOOK));
    assert!(ENTROPY_FIRST_NEW == 131);
};

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn heavy_codebooks_satisfy_format_invariants() {
        assert!(entries_wellformed(&CODEBOOK_A));
        assert!(entries_wellformed(&CODEBOOK_S));
        assert!(entries_distinct(&CODEBOOK_A));
        assert!(entries_distinct(&CODEBOOK_S));
        assert!(is_composable(&CODEBOOK_A));
        assert!(is_composable(&CODEBOOK_S));
        assert!(!has_kind(&CODEBOOK_S, HeavyKind::F));
        assert!(has_kind(&CODEBOOK_A, HeavyKind::F));
        assert_eq!(TABLES_S.max_dis, 65_568);
        assert_eq!(TABLES_A.max_dis, (1 << 24) + 32);
    }

    #[test]
    fn decode_tables_match_codebook_entries() {
        for (cb, tbl) in [(&CODEBOOK_A, &TABLES_A), (&CODEBOOK_S, &TABLES_S)] {
            for (c, entry) in cb.iter().enumerate() {
                let ob = entry.kind.offset_bytes();
                let big = entry.is_big();
                assert_eq!(tbl.nb[c], (ob as u8) | if big { HEAVY_BIG_FLAG } else { 0 });
                assert_eq!(tbl.lit[c], if big { 0 } else { entry.lit as u8 });
                assert_eq!(tbl.len[c], if big { 0 } else { entry.len as u8 });
                assert_eq!(tbl.mask[c], ((1u64 << (8 * ob)) - 1) as u32);
                assert_eq!(tbl.full_lit[c], entry.lit);
                assert_eq!(tbl.full_len[c], entry.len);
                assert_eq!(tbl.kind[c], entry.kind);
            }
        }
    }

    #[test]
    fn ramp256_l6_commands_in_codebook_s() {
        // Documented in design/port/codec0.gpt62a.md: 06 = L(64,0), af = S(1,15), 13 = R(0,128), 10 = R(0,16)
        assert_eq!(CODEBOOK_S[0x06], HeavyEntry::new(HeavyKind::L, 64, 0));
        assert_eq!(CODEBOOK_S[0xaf], HeavyEntry::new(HeavyKind::S, 1, 15));
        assert_eq!(CODEBOOK_S[0x13], HeavyEntry::new(HeavyKind::R, 0, 128));
        assert_eq!(CODEBOOK_S[0x10], HeavyEntry::new(HeavyKind::R, 0, 16));
    }

    #[test]
    fn entropy_codebook_satisfies_format_invariants() {
        assert!(entropy_codebook_wellformed(&ENTROPY_CODEBOOK));
        assert!(entropy_codebook_distinct(&ENTROPY_CODEBOOK));
        assert_eq!(ENTROPY_FIRST_NEW, 131);
        for (c, entry) in ENTROPY_CODEBOOK.iter().enumerate() {
            assert_eq!(entry.kind == EntropyKind::N, c >= ENTROPY_FIRST_NEW);
            assert_eq!(ENTROPY_TABLES.lit[c], entry.lit);
            assert_eq!(ENTROPY_TABLES.len[c], entry.len);
            assert_eq!(ENTROPY_TABLES.total[c], entry.lit + entry.len);
            assert_eq!(ENTROPY_TABLES.pack[2 * c], entry.lit);
            assert_eq!(ENTROPY_TABLES.pack[2 * c + 1], entry.lit + entry.len);
        }
        // Documented in design/port/codec0.gpt62a.md: ramp256 L11 uses command 0xfd = N(0, 32).
        assert_eq!(ENTROPY_CODEBOOK[0xfd], EntropyEntry::new(EntropyKind::N, 0, 32));
    }
}
