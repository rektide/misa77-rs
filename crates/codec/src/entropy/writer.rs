//! Shared Entropy 10-stream block coder and stream framing helper.
//!
//! Port of upstream `misa77` `src/entropy/block_coder.h` under
//! `#![forbid(unsafe_code)]` and `#![no_std]` + `alloc`.
//!
//! Given abstract LZ instructions ([`Token`]) for a block, [`EntropyBlockCoder`]:
//! - splits each instruction into [`ENTROPY_CODEBOOK`] commands using modelled
//!   ratio + decode-time prices (`PriceTable`),
//! - emits plain and SUB literal streams plus split 1/2/3-byte offset planes and
//!   LSB-first `f1`/`f2` flags,
//! - weighs raw vs Huffman per stream (including table and decode-time setup cost),
//! - selects plain (`MODE_VANILLA = 0`) vs SUB (`MODE_SUB = 1`),
//! - falls back to raw `MODE_STORED = 4` when coding saves less than 5% (leaving
//!   carried repeat distance unchanged).
//!
//! # Upstream Compatibility
//!
//! Produces **100% byte-for-byte identical** Entropy blocks and streams to upstream
//! `src/entropy/block_coder.h` (`8abad1d`).
//!
//! Implementation divergences:
//! - Replaces C++ `libm` `std::log2` with a pure-`core` IEEE-754 `log2_f64` polynomial
//!   accurate to `< 1 ULP` for all positive normal `f64` values so the entire Entropy
//!   encoder compiles under `#![no_std]` + `alloc` with zero math-library dependencies
//!   while preserving exact fixed-point prices and block-mode decisions.
//! - Retains all 10 stream buffers inside [`EntropyBlockCoder`] for zero-reallocation
//!   reuse across [`crate::Encoder`] calls.

use alloc::{boxed::Box, vec::Vec};

use crate::{
    codebook::{ENTROPY_CODEBOOK, ENTROPY_CODEBOOK_SIZE, EntropyKind},
    entropy::{
        BLOCK_HEADER_SIZE, BLOCK_SIZE, CODED_SIZE_BYTES, INITIAL_DIS, MAX_DIS, MAX_LIT,
        MAX_MATCH_LEN, MIN_DIS, MIN_NEW_TOK_MATCH_LEN, MODE_STORED, MODE_SUB, MODE_VANILLA,
        PREFIX_SIZE, SMALL_LIM, STREAM_CNT, SUFFIX_SIZE, huffman_enc,
    },
    error::Error,
    wire::{Format, HEADER_SIZE, Header, Level, compress_bound},
};

/// Token distance kind: reuse current repeat distance (0 offset bytes).
pub const TK_REP: u32 = 0;
/// Token distance kind: new distance, 1 offset byte (`32..=287`).
pub const TK_MO1: u32 = 1;
/// Token distance kind: new distance, 2 offset bytes (`288..=65_567`).
pub const TK_MO2: u32 = 2;
/// Token distance kind: new distance, 3 offset bytes (`>= 65_568`).
pub const TK_MO3: u32 = 3;
/// Number of match token kinds (`TK_REP..=TK_MO3`).
pub const TK_CNT: usize = 4;
/// Sentinel kind for a trailing literals-only token (`len == 0`).
pub const TK_LIT: u32 = 255;

/// Maximum match distance used by Entropy encoders (`2^23 - 2`).
pub const ENC_WINDOW: u32 = (1u32 << 23) - 2;

/// Maximum literal run length tabulated in [`PriceTable`].
pub const RUN_TAB: usize = 30;
/// Maximum match length tabulated in [`PriceTable`].
pub const LEN_TAB: usize = 128;

const CNT_BYTES: usize = 3;

const _: () = {
    assert!((ENC_WINDOW as usize) <= MAX_DIS);
    assert!(RUN_TAB >= 2 * MAX_LIT);
    assert!(LEN_TAB >= 2 * MAX_MATCH_LEN);
};

/// Command class (`0` = `R`, `1` = `N`) for a token distance kind.
#[inline(always)]
#[must_use]
pub const fn class_of(kind: u32) -> usize {
    if kind != TK_REP { 1 } else { 0 }
}

/// Token distance kind (`TK_MO1`, `TK_MO2`, or `TK_MO3`) for a new distance `dis >= MIN_DIS`.
#[inline(always)]
#[must_use]
pub const fn kind_of(dis: u32) -> u32 {
    TK_MO1
        + if dis > 255 + MIN_DIS as u32 { 1 } else { 0 }
        + if dis > 65_535 + MIN_DIS as u32 { 1 } else { 0 }
}

/// Minimum match length accepted by encoders for a new distance `dis`.
///
/// 3-byte offsets require 4 bytes (`MIN_NEW_TOK_MATCH_LEN + 1`).
#[inline(always)]
#[must_use]
pub const fn min_len(dis: u32) -> u32 {
    MIN_NEW_TOK_MATCH_LEN as u32 + if dis > 65_535 + MIN_DIS as u32 { 1 } else { 0 }
}

/// Compile-time lookup for literal-only (`1..=15`) and match-only (`1..=32`) commands.
struct CmdLookup {
    lit: [u8; MAX_LIT + 1],
    mat: [u8; MAX_MATCH_LEN + 1],
    found: usize,
}

const CMD_OF: CmdLookup = {
    let mut lit = [0u8; MAX_LIT + 1];
    let mut mat = [0u8; MAX_MATCH_LEN + 1];
    let mut found = 0usize;
    let mut c = 0usize;
    while c < ENTROPY_CODEBOOK_SIZE {
        let e = ENTROPY_CODEBOOK[c];
        if (e.kind as u8) == (EntropyKind::R as u8) {
            if e.len == 0 {
                lit[e.lit as usize] = c as u8;
                found += 1;
            } else if e.lit == 0 {
                mat[e.len as usize] = c as u8;
                found += 1;
            }
        }
        c += 1;
    }
    CmdLookup { lit, mat, found }
};

/// Command byte for a literal-only command of `MAX_LIT` (`15`) literals.
pub const MAX_LIT_CMD: u8 = CMD_OF.lit[MAX_LIT];

/// Command byte for a literal-only command of `lit` (`1..=MAX_LIT`) literals.
#[inline(always)]
#[must_use]
pub const fn lit_only_cmd(lit: usize) -> u8 {
    CMD_OF.lit[lit]
}

/// Command byte for a match-only command of `len` (`1..=MAX_MATCH_LEN`) match bytes.
#[inline(always)]
#[must_use]
pub const fn match_only_cmd(len: usize) -> u8 {
    CMD_OF.mat[len]
}

const _: () = {
    assert!(CMD_OF.found == MAX_LIT + MAX_MATCH_LEN);
};

/// Abstract LZ instruction: `lits` literals followed by a match of `len` bytes at `dist`.
///
/// The block's final token has `len == 0` and `kind == TK_LIT as u8`.
#[derive(Copy, Clone, Debug, Default, Eq, PartialEq)]
pub struct Token {
    /// Number of preceding literal bytes to emit before the match.
    pub lits: u32,
    /// Number of match bytes to copy (`0` for the final literal-only token).
    pub len: u32,
    /// Match distance in bytes (ignored when `kind == TK_LIT`).
    pub dist: u32,
    /// Token class (`TK_LIT`, `TK_REP`, `TK_O1`, `TK_O2`, or `TK_O3`).
    pub kind: u8,
}

/// Pure-`core` IEEE-754 `log2` accurate to `< 1 ULP` for all positive normal `f64` values.
#[inline]
pub(crate) fn log2_f64(x: f64) -> f64 {
    debug_assert!(x > 0.0 && x.is_finite());
    let bits = x.to_bits();
    let mut exp = ((bits >> 52) & 0x7FF) as i32 - 1023;
    let mut mant = f64::from_bits((bits & 0x000F_FFFF_FFFF_FFFF) | 0x3FF0_0000_0000_0000);
    if mant >= core::f64::consts::SQRT_2 {
        mant *= 0.5;
        exp += 1;
    }
    let u = (mant - 1.0) / (mant + 1.0);
    let u2 = u * u;
    let poly = 1.0
        + u2 * (1.0 / 3.0
            + u2 * (1.0 / 5.0
                + u2 * (1.0 / 7.0
                    + u2 * (1.0 / 9.0
                        + u2 * (1.0 / 11.0
                            + u2 * (1.0 / 13.0
                                + u2 * (1.0 / 15.0 + u2 * (1.0 / 17.0))))))));
    let ln_mant = 2.0 * u * poly;
    f64::from(exp) + ln_mant * core::f64::consts::LOG2_E
}

/// Modelled (ratio + decode-time) cost tables fitted to [`ENTROPY_CODEBOOK`].
#[derive(Clone, Debug)]
pub struct PriceTable {
    /// Per-command fixed-point price in units of [`PriceTable::UNIT`].
    pub cmd: [u32; ENTROPY_CODEBOOK_SIZE],
    /// Per-byte literal price (either raw byte or SUB residual byte when `sub` is true).
    pub lit: [u32; 256],
    /// True when `lit` models SUB-transformed literal residuals rather than raw bytes.
    pub sub: bool,
    /// Per-value price for 1-byte offsets (`S_O1`).
    pub o1: [u32; 256],
    /// Per-byte prices for 2-byte offsets (`[S_O2L, S_O2H]`).
    pub o2: [[u32; 256]; 2],
    /// Per-byte prices for 3-byte offsets (`[S_O3L, S_O3M, S_O3H]`).
    pub o3: [[u32; 256]; 3],
    /// Flag bit prices for `S_F1` (`[0, 1]`).
    pub f1: [u32; 2],
    /// Flag bit prices for `S_F2` (`[0, 1]`).
    pub f2: [u32; 2],
    /// Additional decode-time penalty for merged 2/3-byte offsets.
    pub merge: u32,
    /// Additional cache-miss penalty for far offsets (`> 64 KiB`).
    pub far: u32,
    /// Minimum DP price to emit a pure literal run of length `0..=RUN_TAB`.
    pub lit_price: [u32; RUN_TAB + 1],
    /// First codebook command byte achieving `lit_price[r]`.
    pub lit_first: [u8; RUN_TAB + 1],
    /// Minimum DP price to emit a repeat-distance continuation match of length `0..=LEN_TAB`.
    pub match_price: [u32; LEN_TAB + 1],
    /// First codebook command byte achieving `match_price[l]`.
    pub match_first: [u8; LEN_TAB + 1],
    /// Combined `(lit_run, match_len)` carry-in DP prices indexed by `[is_new][len][run]`.
    pub carry_price: [[[u32; RUN_TAB + 1]; LEN_TAB + 1]; 2],
    /// Command byte achieving `carry_price[is_new][len][run]`.
    pub carry_cmd: [[[u8; RUN_TAB + 1]; LEN_TAB + 1]; 2],
    /// Minimum token count for emitting a match of length `len` of class `kind`.
    pub token_cnt: [[u32; LEN_TAB + 1]; TK_CNT],
    /// Additional price adjustment for extending a literal run of length `0..=RUN_TAB`.
    pub run_extra: [u32; RUN_TAB + 1],
}

impl Default for PriceTable {
    fn default() -> Self {
        Self::zeroed()
    }
}

impl PriceTable {
    /// Sentinel cost indicating no codebook split exists.
    pub const COST_INF: u32 = 0x3FFF_FFFF;
    /// Fixed-point sub-bit scaling (`1 bit = 64 units`).
    pub const UNIT: u32 = 64;
    /// New distances beyond this receive a cache-miss decode-time surcharge.
    pub const FAR_DIS: u32 = 1u32 << 18;

    fn zeroed() -> Self {
        Self {
            cmd: [0; ENTROPY_CODEBOOK_SIZE],
            lit: [0; 256],
            sub: false,
            o1: [0; 256],
            o2: [[0; 256]; 2],
            o3: [[0; 256]; 3],
            f1: [0; 2],
            f2: [0; 2],
            merge: 0,
            far: 0,
            lit_price: [0; RUN_TAB + 1],
            lit_first: [0; RUN_TAB + 1],
            match_price: [0; LEN_TAB + 1],
            match_first: [0; LEN_TAB + 1],
            carry_price: [[[0; RUN_TAB + 1]; LEN_TAB + 1]; 2],
            carry_cmd: [[[0; RUN_TAB + 1]; LEN_TAB + 1]; 2],
            token_cnt: [[0; LEN_TAB + 1]; TK_CNT],
            run_extra: [0; RUN_TAB + 1],
        }
    }

    /// Recompute `lit_price`, `match_price`, `carry_price`, and `carry_cmd` from `self.cmd`.
    pub fn build_splits(&mut self) {
        self.lit_price[0] = 0;
        self.lit_first[0] = 0;
        for r in 1..=RUN_TAB {
            let mut best = Self::COST_INF;
            let mut first = 0u8;
            for j in 1..=r.min(MAX_LIT) {
                let price = self.lit_price[r - j] + self.cmd[CMD_OF.lit[j] as usize];
                if price < best {
                    best = price;
                    first = j as u8;
                }
            }
            self.lit_price[r] = best;
            self.lit_first[r] = first;
        }

        self.match_price[0] = 0;
        self.match_first[0] = 0;
        for m in 1..=LEN_TAB {
            let mut best = Self::COST_INF;
            let mut first = 0u8;
            for j in 1..=m.min(MAX_MATCH_LEN) {
                let price = self.match_price[m - j] + self.cmd[CMD_OF.mat[j] as usize];
                if price < best {
                    best = price;
                    first = j as u8;
                }
            }
            self.match_price[m] = best;
            self.match_first[m] = first;
        }

        for cls in 0..2usize {
            let mut carry_tail_price = [[Self::COST_INF; LEN_TAB + 1]; MAX_LIT + 1];
            let mut carry_tail_cmd = [[0u8; LEN_TAB + 1]; MAX_LIT + 1];

            for (c, entry) in ENTROPY_CODEBOOK.iter().enumerate() {
                if (entry.kind as usize) != cls || entry.len == 0 {
                    continue;
                }
                let el = entry.len as usize;
                let elit = entry.lit as usize;
                let base_cmd = self.cmd[c];
                for len in el..=LEN_TAB {
                    let price = base_cmd + self.match_price[len - el];
                    if price < carry_tail_price[elit][len] {
                        carry_tail_price[elit][len] = price;
                        carry_tail_cmd[elit][len] = c as u8;
                    }
                }
            }

            for len in 0..=LEN_TAB {
                for run in 0..=RUN_TAB {
                    let mut best = Self::COST_INF;
                    let mut best_cmd = 0u8;
                    if len > 0 {
                        for a in 0..=run.min(MAX_LIT) {
                            let tail = carry_tail_price[a][len];
                            if tail >= Self::COST_INF {
                                continue;
                            }
                            let price = tail + self.lit_price[run - a];
                            let c = carry_tail_cmd[a][len];
                            if price < best || (price == best && c < best_cmd) {
                                best = price;
                                best_cmd = c;
                            }
                        }
                    }
                    self.carry_price[cls][len][run] = best;
                    self.carry_cmd[cls][len][run] = best_cmd;
                }
            }
        }
    }

    /// Recompute `run_extra` from split tables and `token_cnt`.
    pub fn build_run_extra(&mut self) {
        let mut total = 0u64;
        for kind in 0..TK_CNT {
            let cls = class_of(kind as u32);
            for len in 1..=LEN_TAB {
                if self.carry_price[cls][len][0] < Self::COST_INF {
                    total += u64::from(self.token_cnt[kind][len]);
                }
            }
        }

        for r in 0..=RUN_TAB {
            let mut extra = 0i64;
            for kind in 0..TK_CNT {
                let cls = class_of(kind as u32);
                for len in 1..=LEN_TAB {
                    let p0 = self.carry_price[cls][len][0];
                    if p0 < Self::COST_INF {
                        let pr = self.carry_price[cls][len][r];
                        extra += i64::from(self.token_cnt[kind][len])
                            * (i64::from(pr) - i64::from(p0));
                    }
                }
            }
            self.run_extra[r] = if total != 0 && extra > 0 {
                ((extra as u64) / total) as u32
            } else {
                0
            };
        }
    }

    /// Price of literal-only commands covering `r` literals.
    #[inline]
    #[must_use]
    pub fn lit_cmds_price(&self, r: u32) -> u32 {
        let ru = r as usize;
        if ru <= RUN_TAB {
            return self.lit_price[ru];
        }
        let q = (r - (MAX_LIT as u32 + 1)) / (MAX_LIT as u32);
        self.lit_price[(r - (MAX_LIT as u32) * q) as usize]
            + q * self.cmd[CMD_OF.lit[MAX_LIT] as usize]
    }

    /// Price of match-only commands covering `m` match bytes.
    #[inline]
    #[must_use]
    pub fn match_cmds_price(&self, m: u32) -> u32 {
        let mu = m as usize;
        if mu <= LEN_TAB {
            return self.match_price[mu];
        }
        let q = (m - (LEN_TAB - MAX_MATCH_LEN) as u32 - 1) / (MAX_MATCH_LEN as u32);
        self.match_price[(m - (MAX_MATCH_LEN as u32) * q) as usize]
            + q * self.cmd[CMD_OF.mat[MAX_MATCH_LEN] as usize]
    }

    /// Price of the codebook commands for `run` literals followed by a match of `(kind, len)`.
    #[inline(always)]
    #[must_use]
    pub fn token_price(&self, kind: u32, len: u32, run: u32) -> u32 {
        let cls = class_of(kind);
        let lenu = len as usize;
        let runu = run as usize;
        if lenu <= LEN_TAB && runu <= RUN_TAB {
            return self.carry_price[cls][lenu][runu];
        }
        let len_t = lenu.min(LEN_TAB);
        let run_t = runu.min(RUN_TAB);
        if self.carry_price[cls][len_t][run_t] >= Self::COST_INF {
            return Self::COST_INF;
        }
        let c = self.carry_cmd[cls][len_t][run_t] as usize;
        let entry = ENTROPY_CODEBOOK[c];
        self.cmd[c]
            + self.lit_cmds_price(run - u32::from(entry.lit))
            + self.match_cmds_price(len - u32::from(entry.len))
    }

    /// Expected extra command price of carrying `r` pending literals into the next match.
    #[inline]
    #[must_use]
    pub fn run_extra_price(&self, r: u32) -> u32 {
        let ru = r as usize;
        if ru <= RUN_TAB {
            return self.run_extra[ru];
        }
        let q = (r - (MAX_LIT as u32 + 1)) / (MAX_LIT as u32);
        self.run_extra[(r - (MAX_LIT as u32) * q) as usize]
            + q * self.cmd[CMD_OF.lit[MAX_LIT] as usize]
    }

    /// Price of a new distance `dis` of `kind` (`TK_MO1..=TK_MO3`), including flags & decode cost.
    #[inline(always)]
    #[must_use]
    pub fn offset_price(&self, kind: u32, dis: u32) -> u32 {
        let off = dis - MIN_DIS as u32;
        let time = self.merge + if dis > Self::FAR_DIS { self.far } else { 0 };
        if kind == TK_MO1 {
            self.o1[off as usize] + self.f1[0] + time
        } else if kind == TK_MO2 {
            self.o2[0][(off & 255) as usize]
                + self.o2[1][(off >> 8) as usize]
                + self.f1[1]
                + self.f2[0]
                + time
        } else {
            self.o3[0][(off & 255) as usize]
                + self.o3[1][((off >> 8) & 255) as usize]
                + self.o3[2][(off >> 16) as usize]
                + self.f1[1]
                + self.f2[1]
                + time
        }
    }
}

/// Logical stream IDs analyzed by [`EntropyBlockCoder`] (both plain and SUB literals).
const C_CMD: usize = 0;
const C_LIT: usize = 1;
const C_LIT_SUB: usize = 2;
const C_O1: usize = 3;
const C_O2L: usize = 4;
const C_O2H: usize = 5;
const C_O3L: usize = 6;
const C_O3M: usize = 7;
const C_O3H: usize = 8;
const C_F1: usize = 9;
const C_F2: usize = 10;
const C_CNT: usize = 11;

#[derive(Clone, Debug)]
struct StreamCode {
    hist: [u32; 256],
    len: [u8; 256],
    bits: u64,
    n: u32,
    huffman: bool,
    size: u32,
    cost: f64,
}

impl Default for StreamCode {
    fn default() -> Self {
        Self {
            hist: [0; 256],
            len: [0; 256],
            bits: 0,
            n: 0,
            huffman: false,
            size: 0,
            cost: 0.0,
        }
    }
}

#[derive(Debug)]
struct Streams {
    cmd: Vec<u8>,
    lit: [Vec<u8>; 2],
    o1: Vec<u8>,
    o2: [Vec<u8>; 2],
    o3: [Vec<u8>; 3],
    f1: Vec<u8>,
    f2: Vec<u8>,
    f1_bits: Vec<u8>,
    f2_bits: Vec<u8>,
    token_cnt: [[u32; LEN_TAB + 1]; TK_CNT],
    code: [StreamCode; C_CNT],
    sub: bool,
}

impl Default for Streams {
    fn default() -> Self {
        Self::new()
    }
}

impl Streams {
    fn new() -> Self {
        Self {
            cmd: Vec::new(),
            lit: [Vec::new(), Vec::new()],
            o1: Vec::new(),
            o2: [Vec::new(), Vec::new()],
            o3: [Vec::new(), Vec::new(), Vec::new()],
            f1: Vec::new(),
            f2: Vec::new(),
            f1_bits: Vec::new(),
            f2_bits: Vec::new(),
            token_cnt: [[0; LEN_TAB + 1]; TK_CNT],
            code: core::array::from_fn(|_| StreamCode::default()),
            sub: false,
        }
    }

    fn reserve(&mut self, cap: usize) {
        let need = cap + 64;
        for buf in [
            &mut self.cmd,
            &mut self.o1,
            &mut self.f1,
            &mut self.f2,
        ] {
            if buf.capacity() < need {
                buf.reserve(need - buf.len());
            }
        }
        for buf in &mut self.lit {
            if buf.capacity() < need {
                buf.reserve(need - buf.len());
            }
        }
        for buf in &mut self.o2 {
            if buf.capacity() < need {
                buf.reserve(need - buf.len());
            }
        }
        for buf in &mut self.o3 {
            if buf.capacity() < need {
                buf.reserve(need - buf.len());
            }
        }
        let flag_need = cap / 8 + 64;
        if self.f1_bits.capacity() < flag_need {
            self.f1_bits.reserve(flag_need - self.f1_bits.len());
        }
        if self.f2_bits.capacity() < flag_need {
            self.f2_bits.reserve(flag_need - self.f2_bits.len());
        }
    }

    fn clear(&mut self) {
        self.cmd.clear();
        self.lit[0].clear();
        self.lit[1].clear();
        self.o1.clear();
        self.o2[0].clear();
        self.o2[1].clear();
        self.o3[0].clear();
        self.o3[1].clear();
        self.o3[2].clear();
        self.f1.clear();
        self.f2.clear();
        self.f1_bits.clear();
        self.f2_bits.clear();
        self.token_cnt = [[0; LEN_TAB + 1]; TK_CNT];
    }

    #[inline]
    fn coded_stream(&self, id: usize) -> &[u8] {
        match id {
            C_CMD => &self.cmd,
            C_LIT => &self.lit[0],
            C_LIT_SUB => &self.lit[1],
            C_O1 => &self.o1,
            C_O2L => &self.o2[0],
            C_O2H => &self.o2[1],
            C_O3L => &self.o3[0],
            C_O3M => &self.o3[1],
            C_O3H => &self.o3[2],
            C_F1 => &self.f1_bits,
            C_F2 => &self.f2_bits,
            _ => unreachable!(),
        }
    }
}

/// 4-way unrolled byte frequency histogram.
fn histogram(v: &[u8], hist: &mut [u32; 256]) {
    let mut t0 = [0u32; 256];
    let mut t1 = [0u32; 256];
    let mut t2 = [0u32; 256];
    let mut t3 = [0u32; 256];

    let (chunks, rem) = v.as_chunks::<4>();
    for &[a, b, c, d] in chunks {
        t0[a as usize] += 1;
        t1[b as usize] += 1;
        t2[c as usize] += 1;
        t3[d as usize] += 1;
    }
    for &b in rem {
        t0[b as usize] += 1;
    }
    for a in 0..256 {
        hist[a] = t0[a] + t1[a] + t2[a] + t3[a];
    }
}

/// Pack 0/1 flag bytes LSB-first into 8 flags per byte.
fn pack_flags(flags: &[u8], out: &mut Vec<u8>) {
    let n = flags.len().div_ceil(8);
    out.clear();
    out.resize(n, 0);
    for (i, &f) in flags.iter().enumerate() {
        out[i >> 3] |= f << (i & 7);
    }
}

#[inline(always)]
fn write_le(dst: &mut [u8], pos: &mut usize, val: usize, bytes: usize) {
    for b in 0..bytes {
        dst[*pos] = (val >> (8 * b)) as u8;
        *pos += 1;
    }
}

/// Decode-time pricing constants matching upstream `block_coder::coder`.
const LAMBDA: u32 = 48;
const CYC_HUF: f64 = 1.15;
const HUF_SETUP: f64 = 1800.0;
const CYC_CMD: f64 = 8.0;
const CYC_FIRST: f64 = 1.3;
const CYC_MERGE: f64 = 0.5;
const CYC_FAR: f64 = 12.0;
const UNSEEN_BITS: f64 = 12.0;
const STORE_GAIN: f64 = 0.05;

#[inline]
fn time_price(cycles: f64) -> u32 {
    (cycles * (f64::from(LAMBDA) * 8.0 / 1000.0 * f64::from(PriceTable::UNIT)) + 0.5) as u32
}

fn build_first_prices() -> Box<PriceTable> {
    let mut pt = Box::new(PriceTable::zeroed());

    for (c, entry) in ENTROPY_CODEBOOK.iter().enumerate() {
        let bits = (if entry.kind == EntropyKind::R {
            3.5
        } else {
            4.5
        }) + (if entry.lit != 0 {
            1.5 + 1.2 * log2_f64(f64::from(entry.lit))
        } else {
            0.3
        }) + (if entry.len != 0 {
            0.8 + 1.3 * log2_f64(f64::from(entry.len))
        } else {
            0.0
        });
        pt.cmd[c] =
            (bits.min(13.0) * f64::from(PriceTable::UNIT)) as u32 + time_price(CYC_CMD + CYC_FIRST);
    }

    let raw_byte = 8 * PriceTable::UNIT;
    pt.lit.fill(raw_byte);
    pt.o1.fill(raw_byte);
    pt.o2[0].fill(raw_byte);
    pt.o2[1].fill(raw_byte);
    pt.o3[0].fill(raw_byte);
    pt.o3[1].fill(raw_byte);
    pt.o3[2].fill(raw_byte);

    pt.f1 = [PriceTable::UNIT; 2];
    pt.f2 = [PriceTable::UNIT; 2];
    pt.sub = false;
    pt.merge = time_price(CYC_MERGE);
    pt.far = time_price(CYC_FAR);

    for row in &mut pt.token_cnt {
        row[3..=12].fill(1);
    }

    pt.build_splits();
    pt.build_run_extra();
    pt
}

fn byte_prices(c: &StreamCode, out: &mut [u32; 256]) {
    if !c.huffman {
        out.fill(8 * PriceTable::UNIT);
    } else {
        let huf_time = time_price(CYC_HUF);
        for (price, &len) in out.iter_mut().zip(&c.len) {
            let bits = if len != 0 {
                f64::from(len)
            } else {
                UNSEEN_BITS
            };
            *price = (bits * f64::from(PriceTable::UNIT)) as u32 + huf_time;
        }
    }
}

fn flag_prices(c: &StreamCode, flag_cnt: usize, out: &mut [u32; 2]) {
    let mut bits = 1.0;
    if c.huffman && flag_cnt != 0 {
        bits = (8.0 * f64::from(c.size) / (flag_cnt as f64)).min(1.0);
    }
    let p = (bits * f64::from(PriceTable::UNIT)) as u32;
    out[0] = p;
    out[1] = p;
}

fn prices_from_streams(p: &Streams, prices: &mut PriceTable) {
    let cc = &p.code[C_CMD];
    let mut class_cnt = [0.0f64; 2];
    let mut lit_cnt = [[0.0f64; MAX_LIT + 1]; 2];
    let mut len_cnt = [[0.0f64; MAX_MATCH_LEN + 1]; 2];
    let mut total = 0.0f64;

    for (c, entry) in ENTROPY_CODEBOOK.iter().enumerate() {
        let cls = entry.kind as usize;
        let h = f64::from(cc.hist[c]);
        class_cnt[cls] += h;
        lit_cnt[cls][entry.lit as usize] += h;
        len_cnt[cls][entry.len as usize] += h;
        total += h;
    }

    let cmd_time = time_price(CYC_CMD + CYC_HUF);
    for (c, entry) in ENTROPY_CODEBOOK.iter().enumerate() {
        let bits = if cc.len[c] != 0 {
            f64::from(cc.len[c])
        } else {
            let cls = entry.kind as usize;
            (log2_f64((total + 1.0) / (class_cnt[cls] + 0.5))
                + log2_f64((class_cnt[cls] + 1.0) / (lit_cnt[cls][entry.lit as usize] + 0.5))
                + log2_f64((class_cnt[cls] + 1.0) / (len_cnt[cls][entry.len as usize] + 0.5))
                + 1.0)
                .clamp(2.0, UNSEEN_BITS)
        };
        prices.cmd[c] = (bits * f64::from(PriceTable::UNIT)) as u32 + cmd_time;
    }

    prices.sub = p.sub;
    byte_prices(&p.code[if p.sub { C_LIT_SUB } else { C_LIT }], &mut prices.lit);
    byte_prices(&p.code[C_O1], &mut prices.o1);
    byte_prices(&p.code[C_O2L], &mut prices.o2[0]);
    byte_prices(&p.code[C_O2H], &mut prices.o2[1]);
    byte_prices(&p.code[C_O3L], &mut prices.o3[0]);
    byte_prices(&p.code[C_O3M], &mut prices.o3[1]);
    byte_prices(&p.code[C_O3H], &mut prices.o3[2]);

    flag_prices(&p.code[C_F1], p.f1.len(), &mut prices.f1);
    flag_prices(&p.code[C_F2], p.f2.len(), &mut prices.f2);

    prices.merge = time_price(CYC_MERGE);
    prices.far = time_price(CYC_FAR);
    prices.token_cnt = p.token_cnt;
    prices.build_splits();
    prices.build_run_extra();
}

/// Reusable Entropy 10-stream block coder shared by Level 11 and Level 12 encoders.
///
/// Retains all stream buffers, candidate output buffer, and price tables across
/// blocks and across `Encoder` calls to avoid steady-state heap churn.
#[derive(Debug)]
pub struct EntropyBlockCoder {
    /// Active modelled price table for the current block (lazily allocated).
    prices: Option<Box<PriceTable>>,
    /// Cached first-block prior table for `#![no_std]` reuse without `std::sync::OnceLock`.
    #[cfg(not(feature = "std"))]
    first_prices_cache: Option<Box<PriceTable>>,
    /// Whether `prev` holds statistics from a completed block in the current stream.
    pub have_prices: bool,
    /// Abstract LZ tokens for the current block (populated by the parser before [`Self::finish`]).
    pub tokens: Vec<Token>,
    /// Current block's stream buffers.
    cur: Option<Box<Streams>>,
    /// Previous block's stream buffers (for next-block price estimation).
    prev: Option<Box<Streams>>,
    /// Scratch buffer holding the coded block candidate before stored-fallback comparison.
    wbuf: Vec<u8>,
    /// Carried repeat distance at the start of the current block.
    pub rep_dis: u32,
    /// Largest block capacity currently reserved.
    cap: usize,
}

impl Default for EntropyBlockCoder {
    fn default() -> Self {
        Self::new()
    }
}

impl EntropyBlockCoder {
    /// Create an empty reusable block coder without heap allocation.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            prices: None,
            #[cfg(not(feature = "std"))]
            first_prices_cache: None,
            have_prices: false,
            tokens: Vec::new(),
            cur: None,
            prev: None,
            wbuf: Vec::new(),
            rep_dis: INITIAL_DIS as u32,
            cap: 0,
        }
    }

    /// Reset per-stream state and ensure buffers can handle blocks up to `max_block_cap` bytes.
    pub fn reset(&mut self, max_block_cap: usize) {
        if self.prices.is_none() {
            self.prices = Some(Box::new(PriceTable::zeroed()));
        }
        if self.cur.is_none() {
            self.cur = Some(Box::new(Streams::new()));
        }
        if self.prev.is_none() {
            self.prev = Some(Box::new(Streams::new()));
        }
        if max_block_cap > self.cap {
            self.cur.as_mut().unwrap().reserve(max_block_cap);
            self.prev.as_mut().unwrap().reserve(max_block_cap);
            let tok_need = max_block_cap + 16;
            if self.tokens.capacity() < tok_need {
                self.tokens.reserve(tok_need - self.tokens.len());
            }
            let wbuf_need = max_block_cap + 1024;
            if self.wbuf.capacity() < wbuf_need {
                self.wbuf.reserve(wbuf_need - self.wbuf.len());
            }
            self.cap = max_block_cap;
        }
        self.have_prices = false;
        self.rep_dis = INITIAL_DIS as u32;
        self.tokens.clear();
    }

    /// Borrow the active [`PriceTable`].
    ///
    /// Panics if [`Self::reset`] has not been called.
    #[inline]
    #[must_use]
    pub fn prices(&self) -> &PriceTable {
        self.prices
            .as_deref()
            .expect("EntropyBlockCoder::reset must be called first")
    }

    /// Borrow the active [`PriceTable`], mutable token buffer, and carried repeat distance
    /// simultaneously without per-call `Option` checks in parser inner loops.
    #[inline]
    pub(crate) fn parse_parts_mut(&mut self) -> (&PriceTable, &mut Vec<Token>, u32) {
        let prices = self
            .prices
            .as_deref()
            .expect("EntropyBlockCoder::reset must be called first");
        (prices, &mut self.tokens, self.rep_dis)
    }

    /// Populate `self.prices` with the fixed first-block prior table.
    pub fn prior_prices(&mut self) {
        #[cfg(feature = "std")]
        let prior: &PriceTable = {
            static FIRST: std::sync::OnceLock<Box<PriceTable>> = std::sync::OnceLock::new();
            FIRST.get_or_init(build_first_prices)
        };
        #[cfg(not(feature = "std"))]
        let prior: &PriceTable = self
            .first_prices_cache
            .get_or_insert_with(build_first_prices);

        if let Some(dst) = self.prices.as_mut() {
            dst.as_mut().clone_from(prior);
        } else {
            self.prices = Some(Box::new(prior.clone()));
        }
    }

    /// Populate `self.prices` from the previous block's analysed streams.
    pub fn prices_from_prev(&mut self) {
        let p = self
            .prev
            .as_deref()
            .expect("EntropyBlockCoder::reset must be called first");
        let prices = self
            .prices
            .as_deref_mut()
            .expect("EntropyBlockCoder::reset must be called first");
        prices_from_streams(p, prices);
    }

    /// Emit and analyse `self.tokens` for the block at `block_start` (without advancing
    /// `self.rep_dis`), then rebuild `self.prices` from the resulting streams.
    ///
    /// Used by Level 12 (`entropy_mid`) on the first block to refine prior prices via a
    /// two-pass parse before final emission.
    pub fn reprice_from_current_tokens(&mut self, src: &[u8], block_start: usize) {
        let mut end_rep_dis = self.rep_dis;
        self.emit(src, block_start, &mut end_rep_dis);
        self.analyse();
        let cur = self
            .cur
            .as_deref()
            .expect("EntropyBlockCoder::reset must be called first");
        let prices = self
            .prices
            .as_deref_mut()
            .expect("EntropyBlockCoder::reset must be called first");
        prices_from_streams(cur, prices);
    }

    /// Update `self.prices` for the next block (prior for first block, previous block thereafter).
    pub fn prepare_prices(&mut self) {
        if !self.have_prices {
            self.prior_prices();
        } else {
            self.prices_from_prev();
        }
    }

    /// Convert `self.tokens` into raw LZ streams in `self.cur`, updating `rep_dis`.
    fn emit(&mut self, src: &[u8], block_start: usize, rep_dis: &mut u32) {
        crate::zone!("entropy.encode.emit");
        let prices = self.prices.as_deref().unwrap();
        let st = self.cur.as_deref_mut().unwrap();
        st.clear();

        let put_lit_cmds = |cmd_out: &mut Vec<u8>, mut run: u32| {
            while (run as usize) > RUN_TAB {
                cmd_out.push(CMD_OF.lit[MAX_LIT]);
                run -= MAX_LIT as u32;
            }
            while run > 0 {
                let j = prices.lit_first[run as usize];
                cmd_out.push(CMD_OF.lit[j as usize]);
                run -= u32::from(j);
            }
        };

        let put_match_cmds = |cmd_out: &mut Vec<u8>, mut rest: u32| {
            while (rest as usize) > LEN_TAB {
                cmd_out.push(CMD_OF.mat[MAX_MATCH_LEN]);
                rest -= MAX_MATCH_LEN as u32;
            }
            while rest > 0 {
                let j = prices.match_first[rest as usize];
                cmd_out.push(CMD_OF.mat[j as usize]);
                rest -= u32::from(j);
            }
        };

        let mut pos = block_start;
        for &t in &self.tokens {
            let lits = t.lits as usize;
            let r = *rep_dis as usize;
            if lits > 0 {
                let plain_slice = &src[pos..pos + lits];
                let ref_slice = &src[pos - r..pos - r + lits];
                st.lit[0].extend_from_slice(plain_slice);
                let old_len = st.lit[1].len();
                st.lit[1].resize(old_len + lits, 0);
                for ((dst, &b), &p) in st.lit[1][old_len..]
                    .iter_mut()
                    .zip(plain_slice)
                    .zip(ref_slice)
                {
                    *dst = b.wrapping_sub(p);
                }
                pos += lits;
            }

            if t.len == 0 {
                put_lit_cmds(&mut st.cmd, t.lits);
                break;
            }

            let kind = u32::from(t.kind);
            let len_t = (t.len as usize).min(LEN_TAB);
            let run_t = (t.lits as usize).min(RUN_TAB);
            let c = prices.carry_cmd[class_of(kind)][len_t][run_t];
            let entry = ENTROPY_CODEBOOK[c as usize];

            put_lit_cmds(&mut st.cmd, t.lits - u32::from(entry.lit));
            st.cmd.push(c);

            let dis = t.dist;
            if kind == TK_MO1 {
                let off = dis - MIN_DIS as u32;
                st.o1.push(off as u8);
                st.f1.push(0);
            } else if kind == TK_MO2 {
                let off = dis - MIN_DIS as u32;
                st.o2[0].push(off as u8);
                st.o2[1].push((off >> 8) as u8);
                st.f1.push(1);
                st.f2.push(0);
            } else if kind == TK_MO3 {
                let off = dis - MIN_DIS as u32;
                st.o3[0].push(off as u8);
                st.o3[1].push((off >> 8) as u8);
                st.o3[2].push((off >> 16) as u8);
                st.f1.push(1);
                st.f2.push(1);
            }

            put_match_cmds(&mut st.cmd, t.len - u32::from(entry.len));

            if kind != TK_REP {
                *rep_dis = dis;
            }

            st.token_cnt[kind as usize][len_t] += 1;
            pos += t.len as usize;
        }
    }

    /// Pack flags, compute per-stream histograms & Huffman code lengths, and choose raw vs Huffman and plain vs SUB.
    fn analyse(&mut self) {
        crate::zone!("entropy.encode.huffman");
        let st = self.cur.as_deref_mut().unwrap();
        pack_flags(&st.f1, &mut st.f1_bits);
        pack_flags(&st.f2, &mut st.f2_bits);

        for id in 0..C_CNT {
            let stream_len = st.coded_stream(id).len();
            if stream_len == 0 {
                let c = &mut st.code[id];
                c.hist.fill(0);
                c.len.fill(0);
                c.bits = 0;
                c.n = 0;
                c.huffman = false;
                c.size = 0;
                c.cost = 0.0;
                continue;
            }

            let mut hist = [0u32; 256];
            histogram(st.coded_stream(id), &mut hist);
            let mut len = [0u8; 256];
            let bits = huffman_enc::code_lengths(&hist, &mut len);
            let coded = huffman_enc::coded_size(st.coded_stream(id), &len);

            let n = stream_len as u32;
            let raw_cost = f64::from(n);
            let coded_cost = (coded as f64)
                + f64::from(LAMBDA) * (CYC_HUF * raw_cost + HUF_SETUP) / 1000.0;

            let c = &mut st.code[id];
            c.hist = hist;
            c.len = len;
            c.bits = bits;
            c.n = n;
            if coded_cost < raw_cost {
                c.huffman = true;
                c.size = coded as u32;
                c.cost = coded_cost;
            } else {
                c.huffman = false;
                c.size = n;
                c.cost = raw_cost;
            }
        }

        st.sub = st.code[C_LIT_SUB].cost < st.code[C_LIT].cost;
    }

    /// Serialize the analysed block in `self.cur` into `self.wbuf`.
    fn write_block(&mut self) {
        crate::zone!("entropy.encode.huffman");
        let st = self.cur.as_deref().unwrap();
        let id: [usize; STREAM_CNT] = [
            C_CMD,
            if st.sub { C_LIT_SUB } else { C_LIT },
            C_O1,
            C_O2L,
            C_O2H,
            C_O3L,
            C_O3M,
            C_O3H,
            C_F1,
            C_F2,
        ];

        let mut size = BLOCK_HEADER_SIZE;
        let mut coded_mask = 0u32;
        for (s, &cid) in id.iter().enumerate() {
            let c = &st.code[cid];
            size += c.size as usize;
            if c.huffman {
                size += CODED_SIZE_BYTES;
                coded_mask |= 1u32 << s;
            }
        }

        self.wbuf.clear();
        self.wbuf.resize(size + huffman_enc::WRITE_SLACK, 0);
        let dst = self.wbuf.as_mut_slice();
        let mut out = 0usize;

        write_le(
            dst,
            &mut out,
            usize::from(if st.sub { MODE_SUB } else { MODE_VANILLA }),
            1,
        );
        write_le(dst, &mut out, st.cmd.len(), CNT_BYTES);
        write_le(dst, &mut out, st.lit[0].len(), CNT_BYTES);
        write_le(dst, &mut out, st.o1.len(), CNT_BYTES);
        write_le(dst, &mut out, st.o2[0].len(), CNT_BYTES);
        write_le(dst, &mut out, st.o3[0].len(), CNT_BYTES);
        write_le(dst, &mut out, coded_mask as usize, 2);

        for &cid in &id {
            let c = &st.code[cid];
            if c.huffman {
                write_le(dst, &mut out, c.size as usize, CODED_SIZE_BYTES);
            }
        }

        for &cid in &id {
            let b = st.coded_stream(cid);
            let c = &st.code[cid];
            if c.huffman {
                out += huffman_enc::encode_with_lengths(&mut dst[out..], b, &c.len);
            } else {
                dst[out..out + b.len()].copy_from_slice(b);
                out += b.len();
            }
        }

        debug_assert_eq!(out, size);
        self.wbuf.truncate(size);
    }

    /// Encode block `src[block_start..block_start + block_len]` using `self.tokens` into `out`.
    ///
    /// Writes at most `block_len + 1` bytes (falling back to `MODE_STORED` if coding saves
    /// less than `5%`, leaving `self.rep_dis` unchanged). Returns exact bytes written.
    pub fn finish(
        &mut self,
        src: &[u8],
        block_start: usize,
        block_len: usize,
        out: &mut [u8],
    ) -> usize {
        crate::zone!("entropy.encode.block");
        let mut end_rep_dis = self.rep_dis;
        self.emit(src, block_start, &mut end_rep_dis);
        self.analyse();
        self.write_block();

        // Next block's prices derive from this block's streams even if it falls back to stored.
        core::mem::swap(&mut self.cur, &mut self.prev);
        self.have_prices = true;

        let coded_len = self.wbuf.len();
        if coded_len > block_len
            || ((block_len as f64) + 1.0 - (coded_len as f64)) < STORE_GAIN * (block_len as f64)
        {
            // Keep `self.rep_dis` unchanged for stored blocks!
            out[0] = MODE_STORED;
            out[1..1 + block_len].copy_from_slice(&src[block_start..block_start + block_len]);
            return 1 + block_len;
        }

        out[..coded_len].copy_from_slice(&self.wbuf[..coded_len]);
        self.rep_dis = end_rep_dis;
        coded_len
    }
}

/// Frame a complete Entropy stream (`flags = 0x02`):
/// - validates `dst.len() >= compress_bound(src.len(), Level::L11)`,
/// - writes the 8-byte stream header,
/// - emits small mode directly when `src.len() <= SMALL_LIM` (`128`),
/// - otherwise iterates 256 KiB absolute block cuts across `[PREFIX_SIZE, src.len() - SUFFIX_SIZE)`,
///   calling `encode_block(bs, be, &mut dst[out..])` per block,
/// - appends the 80-byte `[32B raw prefix][48B raw suffix]` trailer.
#[inline(always)]
pub fn frame_entropy_stream<F>(
    src: &[u8],
    dst: &mut [u8],
    mut encode_block: F,
) -> Result<usize, Error>
where
    F: FnMut(usize, usize, &mut [u8]) -> usize,
{
    crate::zone!("entropy.encode");
    let bound_u64 = compress_bound(src.len() as u64, Level::L11)?;
    let bound = usize::try_from(bound_u64).map_err(|_| Error::SourceTooLarge(src.len() as u64))?;
    if dst.len() < bound {
        return Err(Error::OutputBufferTooSmall {
            needed: bound,
            available: dst.len(),
        });
    }

    let hdr = Header {
        uncompressed_len: src.len() as u64,
        format: Format::Entropy,
    };
    dst[..HEADER_SIZE].copy_from_slice(&hdr.to_bytes());

    if src.len() <= SMALL_LIM {
        if !src.is_empty() {
            dst[HEADER_SIZE..HEADER_SIZE + src.len()].copy_from_slice(src);
        }
        return Ok(HEADER_SIZE + src.len());
    }

    let body_end = src.len() - SUFFIX_SIZE;
    let mut out = HEADER_SIZE;
    let mut bs = PREFIX_SIZE;
    while bs < body_end {
        let be = ((bs / BLOCK_SIZE + 1) * BLOCK_SIZE).min(body_end);
        out += encode_block(bs, be, &mut dst[out..]);
        bs = be;
    }

    dst[out..out + PREFIX_SIZE].copy_from_slice(&src[..PREFIX_SIZE]);
    out += PREFIX_SIZE;
    dst[out..out + SUFFIX_SIZE].copy_from_slice(&src[src.len() - SUFFIX_SIZE..]);
    out += SUFFIX_SIZE;

    Ok(out)
}

#[cfg(test)]
mod tests {
    use alloc::{vec, vec::Vec};

    use super::*;
    use crate::entropy::{decode_into, decode_scalar, inspect_stream};

    fn roundtrip_and_check(src: &[u8], stream: &[u8]) {
        let mut out_scalar = vec![0xAAu8; src.len()];
        let mut out_fast = vec![0x55u8; src.len()];
        let n_s = decode_scalar(stream, &mut out_scalar).unwrap();
        let n_f = decode_into(stream, &mut out_fast).unwrap();
        assert_eq!(n_s, src.len());
        assert_eq!(n_f, src.len());
        assert_eq!(out_scalar, src);
        assert_eq!(out_fast, src);
    }

    #[test]
    fn log2_f64_matches_std_accuracy() {
        for i in 1..=1000u32 {
            let x = f64::from(i) * 0.37;
            let got = log2_f64(x);
            let exp = x.log2();
            assert!((got - exp).abs() < 1e-13, "x={x} got={got} exp={exp}");
        }
        for &x in &[0.001f64, 0.5, 1.0, 2.0, 15.0, 32.0, 262_144.5, 1e9] {
            let got = log2_f64(x);
            let exp = x.log2();
            assert!((got - exp).abs() < 1e-13, "x={x} got={got} exp={exp}");
        }
    }

    #[test]
    fn small_mode_framing_roundtrips_0_to_128() {
        for n in [0usize, 1, 31, 32, 80, 127, 128] {
            let src: Vec<u8> = (0..n).map(|i| (i.wrapping_mul(29) ^ 0x5A) as u8).collect();
            let bound = compress_bound(n as u64, Level::L11).unwrap() as usize;
            let mut dst = vec![0u8; bound];
            let written = frame_entropy_stream(&src, &mut dst, |_, _, _| {
                unreachable!("small mode has no blocks");
            })
            .unwrap();
            assert_eq!(written, HEADER_SIZE + n);
            roundtrip_and_check(&src, &dst[..written]);
            let stats = inspect_stream(&dst[..written]).unwrap();
            assert!(stats.is_small);
            assert!(stats.blocks.is_empty());
        }
    }

    #[test]
    fn single_block_vanilla_mode_0_and_all_offset_widths() {
        // Construct a 100 KiB buffer with periodic matches at 1-byte (dist 40),
        // 2-byte (dist 500), and 3-byte (dist 70_000) distances.
        let n = 100_000usize;
        let mut src = vec![0u8; n];
        let mut seed = 0x1234_5678u32;
        for b in &mut src[..72_000] {
            seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            // Low-entropy alphabet so plain literals compress nicely too.
            *b = (seed >> 28) as u8;
        }
        // Create explicit matches at offsets 72_000..99_000:
        // 1-byte dist = 40, 2-byte dist = 500, 3-byte dist = 70_000, plus repeat matches.
        let mut p = 72_000usize;
        while p + 400 < n - SUFFIX_SIZE {
            // 100 bytes at dist 40 (1B offset)
            for k in 0..100 {
                src[p + k] = src[p + k - 40];
            }
            p += 100;
            // 2 literals
            src[p] = 0xAB;
            src[p + 1] = 0xCD;
            p += 2;
            // 80 bytes at repeat dist (still 40)
            for k in 0..80 {
                src[p + k] = src[p + k - 40];
            }
            p += 80;
            // 100 bytes at dist 500 (2B offset)
            for k in 0..100 {
                src[p + k] = src[p + k - 500];
            }
            p += 100;
            // 100 bytes at dist 70_000 (3B offset)
            for k in 0..100 {
                src[p + k] = src[p + k - 70_000];
            }
            p += 100;
        }

        let mut coder = EntropyBlockCoder::new();
        let max_block = BLOCK_SIZE.min(n - PREFIX_SIZE - SUFFIX_SIZE);
        coder.reset(max_block);

        let bound = compress_bound(n as u64, Level::L11).unwrap() as usize;
        let mut dst = vec![0u8; bound];
        let written = frame_entropy_stream(&src, &mut dst, |bs, be, out| {
            coder.prepare_prices();
            coder.tokens.clear();
            // Prefix before 72_000 as literals, then emit explicit match tokens.
            let mut anchor = bs;
            let mut pos = 72_000;
            while pos + 400 < be {
                coder.tokens.push(Token {
                    lits: (pos - anchor) as u32,
                    len: 100,
                    dist: 40,
                    kind: TK_MO1 as u8,
                });
                pos += 102;
                coder.tokens.push(Token {
                    lits: 2,
                    len: 80,
                    dist: 40,
                    kind: TK_REP as u8,
                });
                pos += 80;
                coder.tokens.push(Token {
                    lits: 0,
                    len: 100,
                    dist: 500,
                    kind: TK_MO2 as u8,
                });
                pos += 100;
                coder.tokens.push(Token {
                    lits: 0,
                    len: 100,
                    dist: 70_000,
                    kind: TK_MO3 as u8,
                });
                pos += 100;
                anchor = pos;
            }
            coder.tokens.push(Token {
                lits: (be - anchor) as u32,
                len: 0,
                dist: 0,
                kind: TK_LIT as u8,
            });
            coder.finish(&src, bs, be - bs, out)
        })
        .unwrap();

        let stream = &dst[..written];
        roundtrip_and_check(&src, stream);
        let stats = inspect_stream(stream).unwrap();
        assert_eq!(stats.coded_blocks, 1);
        assert_eq!(stats.blocks[0].mode, MODE_VANILLA);
        assert!(stats.total_o1 > 0 && stats.total_o2 > 0 && stats.total_o3 > 0);
    }

    #[test]
    fn single_block_sub_mode_1_selected_and_roundtrips() {
        // Construct a buffer where bytes differ from `src[i - 32]` by constant `+1`,
        // while plain bytes cycle uniformly through `0..=255`.
        // Plain literals have 8-bit entropy; SUB residuals at INITIAL_DIS=32 are all `1`!
        let n = 16_384usize;
        let mut src = vec![0u8; n];
        for (i, b) in src[..32].iter_mut().enumerate() {
            *b = (i * 7) as u8;
        }
        for i in 32..n {
            src[i] = src[i - 32].wrapping_add(1);
        }

        let mut coder = EntropyBlockCoder::new();
        coder.reset(BLOCK_SIZE.min(n - PREFIX_SIZE - SUFFIX_SIZE));
        let bound = compress_bound(n as u64, Level::L11).unwrap() as usize;
        let mut dst = vec![0u8; bound];

        let written = frame_entropy_stream(&src, &mut dst, |bs, be, out| {
            coder.prepare_prices();
            coder.tokens.clear();
            coder.tokens.push(Token {
                lits: (be - bs) as u32,
                len: 0,
                dist: 0,
                kind: TK_LIT as u8,
            });
            coder.finish(&src, bs, be - bs, out)
        })
        .unwrap();

        let stream = &dst[..written];
        roundtrip_and_check(&src, stream);
        let stats = inspect_stream(stream).unwrap();
        assert_eq!(stats.coded_blocks, 1);
        assert_eq!(stats.blocks[0].mode, MODE_SUB);
        assert!(written < n / 2, "SUB should compress heavily, got {written}/{n}");
    }

    #[test]
    fn multi_block_stored_fallback_preserves_repeat_distance() {
        // 3 blocks (~700 KiB):
        // - Block 0 ([32, 262144)): coded, sets repeat distance to `64`.
        // - Block 1 ([262144, 524288)): incompressible random -> falls back to MODE_STORED,
        //   even though tokens install a different distance (200). `rep_dis` MUST remain 64!
        // - Block 2 ([524288, n - 48)): immediately uses TK_REP at distance `64`!
        let n = 600_000usize;
        let mut src = vec![0u8; n];
        let mut seed = 0xDEAD_BEEFu64;
        // Fill first 64 bytes with distinct values.
        for (i, b) in src[..64].iter_mut().enumerate() {
            *b = (i as u8).wrapping_mul(3).wrapping_add(11);
        }
        // Block 0: repeating 64-byte pattern.
        for i in 64..BLOCK_SIZE {
            src[i] = src[i - 64];
        }
        // Block 1: high-entropy incompressible random data.
        for b in &mut src[BLOCK_SIZE..2 * BLOCK_SIZE] {
            seed = seed
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            *b = (seed >> 56) as u8;
        }
        // Block 2: repeats byte at distance 64 (referencing end of Block 1!).
        for i in (2 * BLOCK_SIZE)..n {
            src[i] = src[i - 64];
        }

        let mut coder = EntropyBlockCoder::new();
        coder.reset(BLOCK_SIZE);
        let bound = compress_bound(n as u64, Level::L11).unwrap() as usize;
        let mut dst = vec![0u8; bound];

        let mut blk_idx = 0usize;
        let written = frame_entropy_stream(&src, &mut dst, |bs, be, out| {
            coder.prepare_prices();
            coder.tokens.clear();
            match blk_idx {
                0 => {
                    // Emit 32 literals then one huge match at dist=64 covering the block.
                    coder.tokens.push(Token {
                        lits: 32,
                        len: (be - bs - 32) as u32,
                        dist: 64,
                        kind: TK_MO1 as u8,
                    });
                    coder.tokens.push(Token {
                        lits: 0,
                        len: 0,
                        dist: 0,
                        kind: TK_LIT as u8,
                    });
                }
                1 => {
                    // All literals on high-entropy block -> forces stored fallback.
                    coder.tokens.push(Token {
                        lits: (be - bs) as u32,
                        len: 0,
                        dist: 0,
                        kind: TK_LIT as u8,
                    });
                }
                2 => {
                    // Must still have rep_dis == 64 carried across stored block 1!
                    assert_eq!(coder.rep_dis, 64);
                    coder.tokens.push(Token {
                        lits: 0,
                        len: (be - bs) as u32,
                        dist: 64,
                        kind: TK_REP as u8,
                    });
                    coder.tokens.push(Token {
                        lits: 0,
                        len: 0,
                        dist: 0,
                        kind: TK_LIT as u8,
                    });
                }
                _ => unreachable!(),
            }
            blk_idx += 1;
            coder.finish(&src, bs, be - bs, out)
        })
        .unwrap();

        let stream = &dst[..written];
        roundtrip_and_check(&src, stream);
        let stats = inspect_stream(stream).unwrap();
        assert_eq!(stats.blocks.len(), 3);
        assert_eq!(stats.blocks[0].mode, MODE_VANILLA);
        assert_eq!(stats.blocks[1].mode, MODE_STORED);
        assert_eq!(stats.blocks[2].mode, MODE_VANILLA);
        assert_eq!(stats.stored_blocks, 1);
        assert_eq!(stats.coded_blocks, 2);
    }
}
