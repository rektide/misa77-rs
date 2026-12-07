//! Heavy format 256-entry command codebooks (`A` and `S`) and compile-time
//! derived decode tables matching upstream `misa77` 0.9.0 (`src/codebook.h`
//! and `src/format.h`).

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
    pub kind: HeavyKind,
    pub lit: u32,
    pub len: u32,
}

impl HeavyEntry {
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
}
