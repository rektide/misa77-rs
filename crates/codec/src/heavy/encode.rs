//! Level-6 Heavy encoder (`heavy_optimal`), ported faithfully from upstream
//! `src/compressor_zoo/heavy_optimal_cimpl.h` under `#![forbid(unsafe_code)]`.
//!
//! # Upstream Compatibility
//!
//! Pinned upstream reference: `welcome-to-the-sunny-side/misa77` `0.9.0` (`8abad1d`).
//!
//! - **Exact wire & multi-KB byte-identity parity:** Identical 1 MiB SA-IS segments,
//!   256 KiB parse/wire blocks, Codebook S (`<= 256 KiB`) vs Codebook A (`> 256 KiB`)
//!   selection, `1/256`-byte fixed-point DP cost model (`UNIT = 256`, `TOKEN_COST = 257`,
//!   `NEAR_DIS = 64`, `NEAR_COST = 512`), cross-block repeat carry, and shift-dominance
//!   pruning. Produces **100% byte-for-byte identical** streams to upstream `8abad1d` on
//!   every multi-kilobyte standard and Silesia file tested.
//! - **Known `ramp256` divergence (`117` B vs upstream `119` B):**
//!   In upstream `heavy_optimal_cimpl.h`, absent suffix-array neighbors (`q[j] < 0`,
//!   including the inactive `F` window under Codebook S) store `pos[j] = 0` with
//!   `len[j] = 0`. When a real neighbor in an active window (`N` or `S`) lies at file
//!   offset `0`, upstream's position-deduplication loop (`while (t < j and pos[t] != pos[j])`)
//!   collides with `pos[0] == 0` and reuses `len[0] = 0` instead of measuring the match.
//!   This encoder marks absent neighbors with `NONE_RANK` (`usize::MAX`) and deduplicates
//!   by suffix-array rank, properly finding the offset-`0` match at `p = 64` on 256-byte
//!   `ramp256` and producing a valid, upstream-decodable stream 2 bytes smaller
//!   (`117` B vs upstream's `119` B).
//! - **Implementation divergences:**
//!   - Uses reusable `#![no_std]` + `alloc` [`SaisScratch`] with a compact `u16` top-level
//!     `(byte << 1) | type` pass (`st16`) instead of upstream's `int32_t`-widened `sais_chan`.
//!   - Packs all three windows' 3-level live rank bitsets (`F`, `N`, `S`) into an
//!     interleaved cache-line-friendly `MultiLiveSet` (vs upstream's three separate
//!     `liveset` structs) and aligns DP `MatchLenEntry` rows to 64 bytes.
//!   - Retains [`encode_l6_scalar`] alongside runtime-dispatched `fearless_simd`
//!     [`encode_l6`] (guaranteed scalar-vs-SIMD byte-identical).

use alloc::vec::Vec;

use crate::{
    codebook::{
        CODEBOOK_A, CODEBOOK_S, HEAVY_CODEBOOK_SIZE, HEAVY_DEC_LITERAL_COPY, HEAVY_MAX_SMALL_LEN,
        HeavyEntry, HeavyKind,
    },
    error::Error,
    heavy::{
        decode::{LITERAL_SUFFIX_MIN, MIN_DIS},
        writer::{HeavyToken, HeavyWriter, codebook_for_size, write_small},
    },
    light::encode::{LcpKernel, ScalarLcp},
    suffix::SaisScratch,
    wire::{HEAVY_SMALL_LIM, HeavyCodebook, MAX_SRC_SIZE},
};

/// Output bytes per Heavy parse and wire block (256 KiB).
pub const BLOCK_SIZE: usize = 1 << 18;

/// Far match search cap in bytes (1 MiB; decoder accepts up to 16 MiB for `F` tokens).
pub const FAR_WINDOW: usize = 1 << 20;

/// Suffix-array segment size in bytes (1 MiB, an exact multiple of [`BLOCK_SIZE`]).
pub const SEGMENT_SIZE: usize = 1 << 20;

/// Number of new-distance match classes (`F`, `N`, `S`), ordered largest window first.
pub const WINDOW_CNT: usize = 3;

/// New-distance token kinds ordered largest window first (`[F, N, S]`).
pub const WINDOW_KINDS: [HeavyKind; WINDOW_CNT] = [HeavyKind::F, HeavyKind::N, HeavyKind::S];

const SHORT_LEN: usize = HEAVY_MAX_SMALL_LEN;
const MAX_LIT: usize = HEAVY_DEC_LITERAL_COPY;
const CARRY_MAX: usize = 1 << 16;
const REUSE_MIN: usize = 1024;

// Parse costs are fixed-point in 1/256 byte (matching upstream `heavy_optimal_detail`).
const UNIT: u32 = 256;
// Extra 1 byte + 1/256 tie-breaker per token to favor faster decoding (fewer tokens).
const TOKEN_COST: u32 = UNIT + 1;
// Near matches (< 64B) incur store-forwarding stalls on decode.
const NEAR_DIS: u32 = 64;
const NEAR_COST: u32 = 2 * UNIT;
const COST_INF: u32 = u32::MAX / 2;

const _: () = {
    assert!(SEGMENT_SIZE.is_multiple_of(BLOCK_SIZE));
    assert!(FAR_WINDOW <= HeavyKind::F.max_dis());
    assert!((BLOCK_SIZE as u64) * (3 * UNIT as u64 + 1) + 64 * (UNIT as u64) < COST_INF as u64);
    assert!(BLOCK_SIZE < (1usize << 24));
    assert!(parse_shape_ok(&CODEBOOK_A));
    assert!(parse_shape_ok(&CODEBOOK_S));
};

/// Verify the DP's structural assumption: only `L` and `R(lit=0, len>32)` entries are big,
/// and all non-`L` entries have `lit <= MAX_LIT`.
const fn parse_shape_ok(cb: &[HeavyEntry; HEAVY_CODEBOOK_SIZE]) -> bool {
    let mut i = 0usize;
    while i < HEAVY_CODEBOOK_SIZE {
        let e = cb[i];
        if (e.kind as u8) != (HeavyKind::L as u8) {
            if (e.lit as usize) > MAX_LIT {
                return false;
            }
            if (e.len as usize) > SHORT_LEN
                && !((e.kind as u8) == (HeavyKind::R as u8) && e.lit == 0)
            {
                return false;
            }
        }
        i += 1;
    }
    true
}

/// Map a new-distance [`HeavyKind`] (`F`, `N`, `S`) to its window index (`0`, `1`, `2`).
#[must_use]
pub const fn window_of(kind: HeavyKind) -> usize {
    match kind {
        HeavyKind::F => 0,
        HeavyKind::N => 1,
        HeavyKind::S => 2,
        HeavyKind::L | HeavyKind::R => 0,
    }
}

/// Maximum match distance searched for window index `w` (`0 = F`, `1 = N`, `2 = S`).
#[must_use]
pub const fn window_reach(w: usize) -> usize {
    match WINDOW_KINDS[w] {
        HeavyKind::F => FAR_WINDOW,
        other => other.max_dis(),
    }
}

/// Active window mask `[has_F, has_N, has_S]` for `codebook`.
#[must_use]
pub const fn active_windows(codebook: HeavyCodebook) -> [bool; WINDOW_CNT] {
    match codebook {
        HeavyCodebook::A => [true, true, true],
        HeavyCodebook::S => [false, true, true],
    }
}

/// Maximum history bytes needed before a segment for `codebook`.
#[must_use]
pub const fn history_for(codebook: HeavyCodebook) -> usize {
    match codebook {
        HeavyCodebook::A => FAR_WINDOW,
        HeavyCodebook::S => HeavyKind::N.max_dis(),
    }
}

/// Packed per-length metadata for new-distance (`F`/`N`/`S`) DP transitions.
///
/// Aligned to 64 bytes (one cache line per distinct length) and padded so all inner-loop
/// lookups (`lits[same_idx & 3]`, `code[best_lit & 31]`) are bounds-check-free.
#[repr(align(64))]
#[derive(Copy, Clone)]
struct MatchLenEntry {
    /// Allowed literal bitmasks pre-masked for each subset of smaller windows sharing `(len, dis)`:
    /// - `W = 2 (S)`: `lits[0]`
    /// - `W = 1 (N)`: `lits[same_s]`
    /// - `W = 0 (F)`: `lits[same_n | (same_s << 1)]`
    lits: [u32; 4],
    shifted: u32,
    shifted0: u32,
    len: u8,
    _pad: [u8; 7],
    code: [u8; 32],
}

impl MatchLenEntry {
    const EMPTY: Self = Self {
        lits: [0; 4],
        shifted: 0,
        shifted0: 0,
        len: 0,
        _pad: [0; 7],
        code: [0; 32],
    };
}

/// Compile-time rearranged codebook lookup tables used by the Level-6 DP parser.
struct ParseBook {
    /// `L` codes in ascending literal count: `(lit, code)`.
    l_cnt: usize,
    l_entries: [(u32, u8); HEAVY_CODEBOOK_SIZE],

    /// Short `R` codes (`len <= 32`) grouped by literal count (padded to 32 for mask indexing),
    /// ascending length `(len, code)`, terminated by `(u8::MAX, 0)`.
    r_entries: [[(u8, u8); SHORT_LEN + 1]; 32],
    /// Bit `l` set iff some short `R` code has `lit == l`.
    r_lits: u64,
    has_r: bool,
    r_shifted: [u64; 32],

    /// Big `R` codes (`len > 32`, all `lit == 0`) in ascending match length: `(len, code)`.
    big_cnt: usize,
    big_entries: [(u32, u8); HEAVY_CODEBOOK_SIZE],

    /// Packed `F`/`N`/`S` entries per window in ascending match length.
    m_cnt: [usize; WINDOW_CNT],
    min_len: [usize; WINDOW_CNT],
    m_entries: [[MatchLenEntry; SHORT_LEN]; WINDOW_CNT],
    has_window: [bool; WINDOW_CNT],

    /// Maximum history distance needed by the match finder.
    history: usize,
}

const fn insert_u32_pair(
    entries: &mut [(u32, u8); HEAVY_CODEBOOK_SIZE],
    n: &mut usize,
    v: u32,
    c: u8,
) {
    let mut j = *n;
    *n += 1;
    while j > 0 && entries[j - 1].0 > v {
        entries[j] = entries[j - 1];
        j -= 1;
    }
    entries[j] = (v, c);
}

const fn insert_u8_pair(entries: &mut [(u8, u8); SHORT_LEN + 1], n: &mut usize, v: u8, c: u8) {
    let mut j = *n;
    *n += 1;
    while j > 0 && entries[j - 1].0 > v {
        entries[j] = entries[j - 1];
        j -= 1;
    }
    entries[j] = (v, c);
}

impl ParseBook {
    const fn from_codebook(cb: &[HeavyEntry; HEAVY_CODEBOOK_SIZE]) -> Self {
        let mut l_cnt = 0usize;
        let mut l_entries = [(0u32, 0u8); HEAVY_CODEBOOK_SIZE];

        let mut r_cnt = [0usize; 32];
        let mut r_entries = [[(u8::MAX, 0u8); SHORT_LEN + 1]; 32];
        let mut r_lits = 0u64;
        let mut has_r = false;

        let mut big_cnt = 0usize;
        let mut big_entries = [(0u32, 0u8); HEAVY_CODEBOOK_SIZE];

        let mut lits = [[0u32; SHORT_LEN + 2]; WINDOW_CNT];
        let mut code = [[[0u8; SHORT_LEN + 1]; MAX_LIT + 1]; WINDOW_CNT];

        let mut c = 0usize;
        while c < HEAVY_CODEBOOK_SIZE {
            let e = cb[c];
            match e.kind {
                HeavyKind::L => {
                    insert_u32_pair(&mut l_entries, &mut l_cnt, e.lit, c as u8);
                }
                HeavyKind::R => {
                    if (e.len as usize) > SHORT_LEN {
                        insert_u32_pair(&mut big_entries, &mut big_cnt, e.len, c as u8);
                    } else {
                        let lit = e.lit as usize;
                        insert_u8_pair(
                            &mut r_entries[lit],
                            &mut r_cnt[lit],
                            e.len as u8,
                            c as u8,
                        );
                        r_lits |= 1u64 << lit;
                        has_r = true;
                    }
                }
                HeavyKind::S | HeavyKind::N | HeavyKind::F => {
                    let w = window_of(e.kind);
                    let lit = e.lit as usize;
                    let len = e.len as usize;
                    code[w][lit][len] = c as u8;
                    lits[w][len] |= 1u32 << lit;
                }
            }
            c += 1;
        }

        let mut m_cnt = [0usize; WINDOW_CNT];
        let mut min_len = [usize::MAX; WINDOW_CNT];
        let mut m_entries = [[MatchLenEntry::EMPTY; SHORT_LEN]; WINDOW_CNT];
        let mut has_window = [false; WINDOW_CNT];
        let mut history = 0usize;

        let mut w = 0usize;
        while w < WINDOW_CNT {
            let mut len = 1usize;
            while len <= SHORT_LEN {
                let raw = lits[w][len];
                if raw != 0 {
                    let idx = m_cnt[w];
                    m_cnt[w] += 1;
                    let mut entry = MatchLenEntry::EMPTY;
                    entry.len = len as u8;
                    entry.shifted = (lits[w][len + 1] << 1) & raw;
                    entry.shifted0 = lits[w][len + 1] & raw & 1;
                    if w == 2 {
                        entry.lits = [raw, raw, raw, raw];
                    } else if w == 1 {
                        let no_s = raw & !lits[2][len];
                        entry.lits = [raw, no_s, raw, no_s];
                    } else {
                        let no_n = raw & !lits[1][len];
                        let no_s = raw & !lits[2][len];
                        let no_ns = no_n & !lits[2][len];
                        entry.lits = [raw, no_n, no_s, no_ns];
                    }
                    let mut lit = 0usize;
                    while lit <= MAX_LIT {
                        entry.code[lit] = code[w][lit][len];
                        lit += 1;
                    }
                    m_entries[w][idx] = entry;
                }
                len += 1;
            }
            has_window[w] = m_cnt[w] > 0;
            if has_window[w] {
                min_len[w] = m_entries[w][0].len as usize;
                let reach = window_reach(w);
                if reach > history {
                    history = reach;
                }
            }
            w += 1;
        }

        let mut r_shifted = [0u64; 32];
        let mut l = 1usize;
        while l <= MAX_LIT {
            let mut j = 0usize;
            while j < r_cnt[l] {
                let mut i = 0usize;
                while i < r_cnt[l - 1] {
                    if r_entries[l - 1][i].0 == r_entries[l][j].0 + 1 {
                        r_shifted[l] |= 1u64 << r_entries[l][j].0;
                    }
                    i += 1;
                }
                j += 1;
            }
            l += 1;
        }

        Self {
            l_cnt,
            l_entries,
            r_entries,
            r_lits,
            has_r,
            r_shifted,
            big_cnt,
            big_entries,
            m_cnt,
            min_len,
            m_entries,
            has_window,
            history,
        }
    }
}

const BOOK_A: ParseBook = ParseBook::from_codebook(&CODEBOOK_A);
const BOOK_S: ParseBook = ParseBook::from_codebook(&CODEBOOK_S);

const _: () = {
    assert!(BOOK_A.has_window[0] && BOOK_A.has_window[1] && BOOK_A.has_window[2]);
    assert!(!BOOK_S.has_window[0] && BOOK_S.has_window[1] && BOOK_S.has_window[2]);
    assert!(BOOK_A.r_lits < (1u64 << (MAX_LIT + 1)));
    assert!(BOOK_S.r_lits < (1u64 << (MAX_LIT + 1)));
};

/// Return a 48-bit mask where bit `i` (`0..48`) is set iff `a[i] != b[i]`.
#[cfg(test)]
#[inline(always)]
fn mismatch48(a: &[u8; 48], b: &[u8; 48]) -> u64 {
    crate::light::encode::mismatch48_scalar(a, b)
}

/// Maximum `l2` words in [`MultiLiveSet`]: covers up to `8 * 64^3 = 2 MiB = SEGMENT_SIZE + FAR_WINDOW`.
const MAX_L2_WORDS: usize = 8;

/// Sentinel for "no live rank neighbor".
const NONE_RANK: usize = usize::MAX;

/// Interleaved 3-window 3-level 64-way hierarchical bitset tracking which suffix-array ranks
/// are currently inside each window's active distance range `[p - reach, p - MIN_DIS]`.
///
/// Interleaving `l0` and `l1` across `[F, N, S]` places all three windows for any given rank
/// word into the same cache line, cutting `set` and `prev`/`next` L2/L3 cache misses up to 3x.
#[derive(Debug)]
pub(crate) struct MultiLiveSet {
    l0: Vec<[u64; WINDOW_CNT]>,
    l1: Vec<[u64; WINDOW_CNT]>,
    l2: [[u64; MAX_L2_WORDS]; WINDOW_CNT],
    l2_len: usize,
}

impl Default for MultiLiveSet {
    fn default() -> Self {
        Self::new()
    }
}

/// Shared rank coordinates and preloaded cache-line rows for probing all active windows at `r`.
#[derive(Copy, Clone)]
struct LiveProbe {
    w: usize,
    w1: usize,
    w2: usize,
    pm0: u64,
    nm0: u64,
    pm1: u64,
    nm1: u64,
    pm2: u64,
    nm2: u64,
    row0: [u64; WINDOW_CNT],
    row1: [u64; WINDOW_CNT],
}

impl LiveProbe {
    #[inline(always)]
    fn at(live: &MultiLiveSet, r: usize) -> Self {
        let w = r >> 6;
        let w1 = w >> 6;
        let w2 = w1 >> 6;
        Self {
            w,
            w1,
            w2,
            pm0: (1u64 << (r & 63)) - 1,
            nm0: (!1u64) << (r & 63),
            pm1: (1u64 << (w & 63)) - 1,
            nm1: (!1u64) << (w & 63),
            pm2: (1u64 << (w1 & 63)) - 1,
            nm2: (!1u64) << (w1 & 63),
            row0: live.l0[w],
            row1: live.l1[w1],
        }
    }
}

impl MultiLiveSet {
    pub(crate) const fn new() -> Self {
        Self {
            l0: Vec::new(),
            l1: Vec::new(),
            l2: [[0; MAX_L2_WORDS]; WINDOW_CNT],
            l2_len: 0,
        }
    }

    /// Rebuild all active windows so rank `r` is live in window `k` iff `lo[k] <= sa[r] <= hi`.
    pub(crate) fn build(
        &mut self,
        sa: &[i32],
        m: usize,
        ss: usize,
        seg0: usize,
        has_window: [bool; WINDOW_CNT],
    ) {
        let l0_len = m.div_ceil(64);
        let l1_len = l0_len.div_ceil(64);
        let l2_len = l1_len.div_ceil(64);
        assert!(
            l2_len <= MAX_L2_WORDS,
            "segment size exceeds MultiLiveSet capacity"
        );

        self.l0.clear();
        self.l0.resize(l0_len, [0; WINDOW_CNT]);
        self.l1.clear();
        self.l1.resize(l1_len, [0; WINDOW_CNT]);
        self.l2 = [[0; MAX_L2_WORDS]; WINDOW_CNT];
        self.l2_len = l2_len;

        let hi = (ss as i64) - (MIN_DIS as i64) - (seg0 as i64);
        if hi < 0 || m == 0 {
            return;
        }

        let lo_f = (ss as i64) - (window_reach(0) as i64) - (seg0 as i64);
        let lo_n = (ss as i64) - (window_reach(1) as i64) - (seg0 as i64);
        let lo_s = (ss as i64) - (window_reach(2) as i64) - (seg0 as i64);
        let has_f = has_window[0];
        let has_n = has_window[1];
        let has_s = has_window[2];

        for (w, row) in self.l0.iter_mut().enumerate() {
            let base = w << 6;
            let top = 64.min(m - base);
            let mut bf = 0u64;
            let mut bn = 0u64;
            let mut bs = 0u64;
            for j in 0..top {
                let s = i64::from(sa[base + j]);
                if s <= hi {
                    let bit = 1u64 << j;
                    if has_f && s >= lo_f {
                        bf |= bit;
                    }
                    if has_n && s >= lo_n {
                        bn |= bit;
                    }
                    if has_s && s >= lo_s {
                        bs |= bit;
                    }
                }
            }
            *row = [bf, bn, bs];
        }
        for (w, row) in self.l0.iter().enumerate() {
            let w1 = w >> 6;
            let bit = 1u64 << (w & 63);
            if row[0] != 0 {
                self.l1[w1][0] |= bit;
            }
            if row[1] != 0 {
                self.l1[w1][1] |= bit;
            }
            if row[2] != 0 {
                self.l1[w1][2] |= bit;
            }
        }
        for (w, row) in self.l1.iter().enumerate() {
            let w2 = (w >> 6) & (MAX_L2_WORDS - 1);
            let bit = 1u64 << (w & 63);
            if row[0] != 0 {
                self.l2[0][w2] |= bit;
            }
            if row[1] != 0 {
                self.l2[1][w2] |= bit;
            }
            if row[2] != 0 {
                self.l2[2][w2] |= bit;
            }
        }
    }

    /// Insert rank `i` into all active windows in a single cache-line touch per level.
    #[inline(always)]
    pub(crate) fn set_all<const HAS_F: bool>(&mut self, i: usize) {
        let w0 = i >> 6;
        let b0 = 1u64 << (i & 63);
        let w1 = i >> 12;
        let b1 = 1u64 << ((i >> 6) & 63);
        let w2 = (i >> 18) & (MAX_L2_WORDS - 1);
        let b2 = 1u64 << ((i >> 12) & 63);

        let r0 = &mut self.l0[w0];
        let r1 = &mut self.l1[w1];
        if HAS_F {
            r0[0] |= b0;
            r1[0] |= b1;
            self.l2[0][w2] |= b2;
        }
        r0[1] |= b0;
        r0[2] |= b0;
        r1[1] |= b1;
        r1[2] |= b1;
        self.l2[1][w2] |= b2;
        self.l2[2][w2] |= b2;
    }

    #[inline(always)]
    pub(crate) fn clear<const K: usize>(&mut self, i: usize) {
        let w0 = i >> 6;
        let v0 = self.l0[w0][K] & !(1u64 << (i & 63));
        self.l0[w0][K] = v0;
        if v0 == 0 {
            let w1 = i >> 12;
            let v1 = self.l1[w1][K] & !(1u64 << ((i >> 6) & 63));
            self.l1[w1][K] = v1;
            if v1 == 0 {
                self.l2[K][(i >> 18) & (MAX_L2_WORDS - 1)] &= !(1u64 << ((i >> 12) & 63));
            }
        }
    }

    /// Largest live rank `< r` in window `K`, or [`NONE_RANK`], reusing preloaded `probe`.
    #[inline(always)]
    fn prev_k<const K: usize>(&self, probe: &LiveProbe) -> usize {
        let v = probe.row0[K] & probe.pm0;
        if v != 0 {
            return (probe.w << 6) + 63 - (v.leading_zeros() as usize);
        }

        let v1 = probe.row1[K] & probe.pm1;
        if v1 != 0 {
            let w0 = (probe.w1 << 6) + 63 - (v1.leading_zeros() as usize);
            return (w0 << 6) + 63 - (self.l0[w0][K].leading_zeros() as usize);
        }

        let l2 = &self.l2[K];
        let mut t = probe.w2;
        loop {
            let v2 = l2[t & (MAX_L2_WORDS - 1)] & if t == probe.w2 { probe.pm2 } else { u64::MAX };
            if v2 != 0 {
                let a = (t << 6) + 63 - (v2.leading_zeros() as usize);
                let b = (a << 6) + 63 - (self.l1[a][K].leading_zeros() as usize);
                return (b << 6) + 63 - (self.l0[b][K].leading_zeros() as usize);
            }
            if t == 0 {
                break;
            }
            t -= 1;
        }
        NONE_RANK
    }

    /// Smallest live rank `> r` in window `K`, or [`NONE_RANK`], reusing preloaded `probe`.
    #[inline(always)]
    fn next_k<const K: usize>(&self, probe: &LiveProbe) -> usize {
        let v = probe.row0[K] & probe.nm0;
        if v != 0 {
            return (probe.w << 6) + (v.trailing_zeros() as usize);
        }

        let v1 = probe.row1[K] & probe.nm1;
        if v1 != 0 {
            let w0 = (probe.w1 << 6) + (v1.trailing_zeros() as usize);
            return (w0 << 6) + (self.l0[w0][K].trailing_zeros() as usize);
        }

        let l2 = &self.l2[K];
        let l2_len = self.l2_len;
        let mut t = probe.w2;
        while t < l2_len {
            let v2 = l2[t & (MAX_L2_WORDS - 1)] & if t == probe.w2 { probe.nm2 } else { u64::MAX };
            if v2 != 0 {
                let a = (t << 6) + (v2.trailing_zeros() as usize);
                let b = (a << 6) + (self.l1[a][K].trailing_zeros() as usize);
                return (b << 6) + (self.l0[b][K].trailing_zeros() as usize);
            }
            t += 1;
        }
        NONE_RANK
    }
}

/// Per-distance-class match-finding state (`F`, `N`, or `S`).
#[derive(Debug)]
pub(crate) struct WindowState {
    #[cfg(test)]
    pub(crate) reach: usize,
    pub(crate) carry: usize,
    pub(crate) carry_dis: u32,
    /// Per block position: longest match length in this window (capped at `32`, or `0`).
    pub(crate) len: Vec<u8>,
    /// Per block position: match distance corresponding to `len[i]`.
    pub(crate) dis: Vec<u32>,
}

impl WindowState {
    pub(crate) const fn new(_reach: usize) -> Self {
        Self {
            #[cfg(test)]
            reach: _reach,
            carry: 0,
            carry_dis: 0,
            len: Vec::new(),
            dis: Vec::new(),
        }
    }
}

/// Packed DP arrival: `from (bits 0..24) | code (bits 24..32) | dis (bits 32..64, 0 for L)`.
#[derive(Copy, Clone, Debug, Default)]
struct Arrival(u64);

impl Arrival {
    #[inline(always)]
    const fn of(from: usize, code: u8, dis: u32) -> Self {
        Self((from as u64) | ((code as u64) << 24) | ((dis as u64) << 32))
    }

    #[inline(always)]
    const fn from(self) -> usize {
        (self.0 & 0x00FF_FFFF) as usize
    }

    #[inline(always)]
    const fn code(self) -> u8 {
        ((self.0 >> 24) & 0xFF) as u8
    }

    #[inline(always)]
    const fn dis(self) -> u32 {
        (self.0 >> 32) as u32
    }
}

/// Segment and block coordinates for a single match-finding pass.
#[derive(Copy, Clone, Debug)]
pub(crate) struct BlockSpan {
    pub(crate) seg0: usize,
    pub(crate) ss: usize,
    pub(crate) bs: usize,
    pub(crate) be: usize,
    pub(crate) match_end_limit: usize,
}

/// Reusable heap workspace for Level-6 Heavy (`heavy_optimal`) encoding.
///
/// Retains SA-IS buffers, suffix/rank arrays, per-distance-class match buffers,
/// and DP arrays across calls so steady-state [`crate::Encoder`] loops perform
/// zero per-call heap reallocation once warmed.
#[derive(Debug)]
pub struct HeavyEncodeScratch {
    pub(crate) sais: SaisScratch,
    pub(crate) sa: Vec<i32>,
    pub(crate) rank: Vec<i32>,
    pub(crate) live: MultiLiveSet,
    pub(crate) windows: [WindowState; WINDOW_CNT],
    cost: Vec<u32>,
    arr: Vec<Arrival>,
    rep_at: Vec<u32>,
    block_tokens: Vec<HeavyToken>,
}

impl Default for HeavyEncodeScratch {
    fn default() -> Self {
        Self::new()
    }
}

impl HeavyEncodeScratch {
    /// Allocate an empty reusable Heavy encoder workspace.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            sais: SaisScratch::new(),
            sa: Vec::new(),
            rank: Vec::new(),
            live: MultiLiveSet::new(),
            windows: [
                WindowState::new(window_reach(0)),
                WindowState::new(window_reach(1)),
                WindowState::new(window_reach(2)),
            ],
            cost: Vec::new(),
            arr: Vec::new(),
            rep_at: Vec::new(),
            block_tokens: Vec::new(),
        }
    }

    /// Build the suffix array and inverse rank over `[seg0, se)` (where `seg0 = ss.saturating_sub(history)`)
    /// and initialize each active window's live rank bitset at segment start `ss`.
    ///
    /// Returns `seg0`.
    pub(crate) fn prepare_segment(
        &mut self,
        src: &[u8],
        ss: usize,
        se: usize,
        has_window: [bool; WINDOW_CNT],
        history: usize,
    ) -> usize {
        let seg0 = ss.saturating_sub(history);
        let m = se - seg0;

        {
            crate::zone!("heavy.encode.sais");
            self.sa.resize(m, 0);
            self.rank.resize(m, 0);
            self.sais
                .build_sa_and_rank(&src[seg0..se], &mut self.sa[..m], &mut self.rank[..m]);
        }

        self.live.build(&self.sa[..m], m, ss, seg0, has_window);
        for (k, w) in self.windows.iter_mut().enumerate() {
            if has_window[k] {
                w.carry = 0;
                w.carry_dis = 0;
            }
        }

        seg0
    }

    /// Populate per-position best `(len, dis)` matches across all active distance classes
    /// (`F <= 1 MiB`, `N <= 65,568`, `S <= 288`) for the block `[span.bs, span.be)` inside segment `[span.ss, se)`.
    #[inline(always)]
    pub(crate) fn find_block_matches<const IS_BOOK_A: bool, K: LcpKernel>(
        &mut self,
        src: &[u8],
        span: BlockSpan,
        kernel: &K,
    ) {
        const REACH_F: usize = window_reach(0);
        const REACH_N: usize = window_reach(1);
        const REACH_S: usize = window_reach(2);

        let BlockSpan {
            seg0,
            ss,
            bs,
            be,
            match_end_limit,
        } = span;
        let blen = be - bs;
        let hard = be.min(match_end_limit);

        for (k, w) in self.windows.iter_mut().enumerate() {
            if IS_BOOK_A || k > 0 {
                if w.len.len() < blen {
                    w.len.resize(blen, 0);
                }
                if w.dis.len() < blen {
                    w.dis.resize(blen, 0);
                }
                if hard < be {
                    let tail_start = hard.saturating_sub(bs);
                    w.len[tail_start..blen].fill(0);
                    w.dis[tail_start..blen].fill(0);
                }
            } else {
                w.len.clear();
                w.len.resize(blen, 0);
                w.dis.clear();
                w.dis.resize(blen, 0);
            }
        }

        let sa = self.sa.as_slice();
        let rank = self.rank.as_slice();
        let live = &mut self.live;

        let [w0, w1, w2] = &mut self.windows;
        let mut carry0 = w0.carry;
        let mut carry_dis0 = w0.carry_dis;
        let mut carry1 = w1.carry;
        let mut carry_dis1 = w1.carry_dis;
        let mut carry2 = w2.carry;
        let mut carry_dis2 = w2.carry_dis;
        let w0_len = &mut w0.len[..blen];
        let w0_dis = &mut w0.dis[..blen];
        let w1_len = &mut w1.len[..blen];
        let w1_dis = &mut w1.dis[..blen];
        let w2_len = &mut w2.len[..blen];
        let w2_dis = &mut w2.dis[..blen];

        for p in bs..be {
            // Slide each active window's source range [p - reach, p - MIN_DIS].
            if p > ss {
                if p >= seg0 + MIN_DIS {
                    live.set_all::<IS_BOOK_A>(rank[p - MIN_DIS - seg0] as usize);
                }
                if IS_BOOK_A && p > seg0 + REACH_F {
                    live.clear::<0>(rank[p - REACH_F - 1 - seg0] as usize);
                }
                if p > seg0 + REACH_N {
                    live.clear::<1>(rank[p - REACH_N - 1 - seg0] as usize);
                }
                if p > seg0 + REACH_S {
                    live.clear::<2>(rank[p - REACH_S - 1 - seg0] as usize);
                }
            }

            if p >= hard {
                continue;
            }
            let limit = SHORT_LEN.min(hard - p);
            let reuse_lim = limit.max(REUSE_MIN);

            let s0 = IS_BOOK_A && carry0 < reuse_lim;
            let s1 = carry1 < reuse_lim;
            let s2 = carry2 < reuse_lim;

            if s0 || s1 || s2 {
                // Gather all rank neighbors across windows first, reusing shared l0/l1 cache lines.
                let r = rank[p - seg0] as usize;
                let probe = LiveProbe::at(live, r);

                let (q0, q1) = if s0 {
                    (live.prev_k::<0>(&probe), live.next_k::<0>(&probe))
                } else {
                    (NONE_RANK, NONE_RANK)
                };
                let (q2, q3) = if s1 {
                    (live.prev_k::<1>(&probe), live.next_k::<1>(&probe))
                } else {
                    (NONE_RANK, NONE_RANK)
                };
                let (q4, q5) = if s2 {
                    (live.prev_k::<2>(&probe), live.next_k::<2>(&probe))
                } else {
                    (NONE_RANK, NONE_RANK)
                };

                // Deduplicate same-direction ranks before `sa` lookup and LCP comparison.
                let dup2 = q2 == q0;
                let dup3 = q3 == q1;
                let dup4_2 = q4 == q2;
                let dup4_0 = q4 == q0;
                let dup5_3 = q5 == q3;
                let dup5_1 = q5 == q1;

                let pos0 = if q0 != NONE_RANK {
                    seg0 + (sa[q0] as usize)
                } else {
                    NONE_RANK
                };
                let pos1 = if q1 != NONE_RANK {
                    seg0 + (sa[q1] as usize)
                } else {
                    NONE_RANK
                };
                let pos2 = if dup2 {
                    pos0
                } else if q2 != NONE_RANK {
                    seg0 + (sa[q2] as usize)
                } else {
                    NONE_RANK
                };
                let pos3 = if dup3 {
                    pos1
                } else if q3 != NONE_RANK {
                    seg0 + (sa[q3] as usize)
                } else {
                    NONE_RANK
                };
                let pos4 = if dup4_2 {
                    pos2
                } else if dup4_0 {
                    pos0
                } else if q4 != NONE_RANK {
                    seg0 + (sa[q4] as usize)
                } else {
                    NONE_RANK
                };
                let pos5 = if dup5_3 {
                    pos3
                } else if dup5_1 {
                    pos1
                } else if q5 != NONE_RANK {
                    seg0 + (sa[q5] as usize)
                } else {
                    NONE_RANK
                };

                let cap = (match_end_limit - p).min(CARRY_MAX);
                #[inline(always)]
                fn measure_loaded<K: LcpKernel>(
                    kernel: &K,
                    src: &[u8],
                    p: usize,
                    pj: usize,
                    q32: K::Query,
                    cap: usize,
                ) -> usize {
                    let head = kernel.lcp32_loaded(q32, src[pj..pj + 32].try_into().unwrap());
                    if head < 32 {
                        head
                    } else {
                        32 + lcp_long(kernel, &src[p + 32..], &src[pj + 32..], cap - 32)
                    }
                }
                let (l0, l1, l2, l3, l4, l5) = if cap >= 32 {
                    let q32 = kernel.load_query(src[p..p + 32].try_into().unwrap());
                    let l0 = if pos0 != NONE_RANK {
                        measure_loaded(kernel, src, p, pos0, q32, cap)
                    } else {
                        0
                    };
                    let l1 = if pos1 != NONE_RANK {
                        measure_loaded(kernel, src, p, pos1, q32, cap)
                    } else {
                        0
                    };
                    let l2 = if dup2 {
                        l0
                    } else if pos2 != NONE_RANK {
                        measure_loaded(kernel, src, p, pos2, q32, cap)
                    } else {
                        0
                    };
                    let l3 = if dup3 {
                        l1
                    } else if pos3 != NONE_RANK {
                        measure_loaded(kernel, src, p, pos3, q32, cap)
                    } else {
                        0
                    };
                    let l4 = if dup4_2 {
                        l2
                    } else if dup4_0 {
                        l0
                    } else if pos4 != NONE_RANK {
                        measure_loaded(kernel, src, p, pos4, q32, cap)
                    } else {
                        0
                    };
                    let l5 = if dup5_3 {
                        l3
                    } else if dup5_1 {
                        l1
                    } else if pos5 != NONE_RANK {
                        measure_loaded(kernel, src, p, pos5, q32, cap)
                    } else {
                        0
                    };
                    (l0, l1, l2, l3, l4, l5)
                } else {
                    let l0 = if pos0 != NONE_RANK {
                        lcp_long(kernel, &src[p..], &src[pos0..], cap)
                    } else {
                        0
                    };
                    let l1 = if pos1 != NONE_RANK {
                        lcp_long(kernel, &src[p..], &src[pos1..], cap)
                    } else {
                        0
                    };
                    let l2 = if dup2 {
                        l0
                    } else if pos2 != NONE_RANK {
                        lcp_long(kernel, &src[p..], &src[pos2..], cap)
                    } else {
                        0
                    };
                    let l3 = if dup3 {
                        l1
                    } else if pos3 != NONE_RANK {
                        lcp_long(kernel, &src[p..], &src[pos3..], cap)
                    } else {
                        0
                    };
                    let l4 = if dup4_2 {
                        l2
                    } else if dup4_0 {
                        l0
                    } else if pos4 != NONE_RANK {
                        lcp_long(kernel, &src[p..], &src[pos4..], cap)
                    } else {
                        0
                    };
                    let l5 = if dup5_3 {
                        l3
                    } else if dup5_1 {
                        l1
                    } else if pos5 != NONE_RANK {
                        lcp_long(kernel, &src[p..], &src[pos5..], cap)
                    } else {
                        0
                    };
                    (l0, l1, l2, l3, l4, l5)
                };

                #[inline(always)]
                fn pick_best(p: usize, pos_a: usize, la: usize, pos_b: usize, lb: usize) -> (usize, u32) {
                    let mut best_l = 0usize;
                    let mut best_d = 0u32;
                    if pos_a != NONE_RANK && la > 0 {
                        best_l = la;
                        best_d = (p - pos_a) as u32;
                    }
                    if pos_b != NONE_RANK {
                        let db = (p - pos_b) as u32;
                        if lb > best_l || (lb == best_l && lb > 0 && db < best_d) {
                            best_l = lb;
                            best_d = db;
                        }
                    }
                    (best_l, best_d)
                }

                if s0 {
                    (carry0, carry_dis0) = pick_best(p, pos0, l0, pos1, l1);
                }
                if s1 {
                    (carry1, carry_dis1) = pick_best(p, pos2, l2, pos3, l3);
                }
                if s2 {
                    (carry2, carry_dis2) = pick_best(p, pos4, l4, pos5, l5);
                }
            }

            let i = p - bs;
            if IS_BOOK_A {
                if carry0 >= 2 {
                    w0_len[i] = carry0.min(limit) as u8;
                    w0_dis[i] = carry_dis0;
                } else {
                    w0_len[i] = 0;
                    w0_dis[i] = 0;
                }
                carry0 = carry0.saturating_sub(1);
            }
            if carry1 >= 2 {
                w1_len[i] = carry1.min(limit) as u8;
                w1_dis[i] = carry_dis1;
            } else {
                w1_len[i] = 0;
                w1_dis[i] = 0;
            }
            carry1 = carry1.saturating_sub(1);
            if carry2 >= 2 {
                w2_len[i] = carry2.min(limit) as u8;
                w2_dis[i] = carry_dis2;
            } else {
                w2_len[i] = 0;
                w2_dis[i] = 0;
            }
            carry2 = carry2.saturating_sub(1);
        }

        w0.carry = carry0;
        w0.carry_dis = carry_dis0;
        w1.carry = carry1;
        w1.carry_dis = carry_dis1;
        w2.carry = carry2;
        w2.carry_dis = carry_dis2;
    }

    /// Scalar entry point to find matches for a single block (used in tests).
    #[cfg(test)]
    pub(crate) fn find_block_matches_scalar(
        &mut self,
        src: &[u8],
        span: BlockSpan,
        has_window: [bool; WINDOW_CNT],
    ) {
        if has_window[0] {
            self.find_block_matches::<true, _>(src, span, &ScalarLcp);
        } else {
            self.find_block_matches::<false, _>(src, span, &ScalarLcp);
        }
    }

    /// Run the codebook-priced DP shortest-path parse over block `[span.bs, span.be)` and backtrack
    /// the optimal token list (in reverse execution order) into `self.block_tokens`.
    #[inline(always)]
    fn parse_block<const IS_BOOK_A: bool, K: LcpKernel>(
        &mut self,
        src: &[u8],
        span: BlockSpan,
        init_rep: u32,
        kernel: &K,
    ) {
        crate::zone!("heavy.encode.parse");
        let book: &'static ParseBook = if IS_BOOK_A { &BOOK_A } else { &BOOK_S };
        let bs = span.bs;
        let be = span.be;
        let blen = be - bs;
        let hard = be.min(span.match_end_limit);
        let lim = hard.saturating_sub(bs);

        self.cost.clear();
        self.cost.resize(lim + 1, COST_INF);
        self.arr.resize(lim + 1, Arrival::default());
        self.rep_at.resize(lim + 1, 0);

        let cost = &mut self.cost[..=lim];
        let arr = &mut self.arr[..=lim];
        let rep_at = &mut self.rep_at[..=lim];

        let w0_len = &self.windows[0].len[..lim];
        let w0_dis = &self.windows[0].dis[..lim];
        let w1_len = &self.windows[1].len[..lim];
        let w1_dis = &self.windows[1].dis[..lim];
        let w2_len = &self.windows[2].len[..lim];
        let w2_dis = &self.windows[2].dis[..lim];

        cost[0] = 0;
        arr[0] = Arrival::of(0, 0, 0);

        // Memoized big-repeat LCP across consecutive positions at the same repeat distance.
        let mut memo_p = usize::MAX;
        let mut memo_dis = 0u32;
        let mut memo_len = 0usize;
        let mut memo_cap = 0usize;
        let mut rep_len = |p: usize, d: u32, cap: usize| -> usize {
            let known = if memo_p.wrapping_add(1) == p && memo_dis == d && memo_len > 0 {
                (memo_len - 1).min(cap)
            } else {
                0
            };
            let mut len = known;
            if known == 0 || memo_len >= memo_cap {
                let du = d as usize;
                len += lcp_long(
                    kernel,
                    &src[p + known..],
                    &src[p + known - du..],
                    cap - known,
                );
            }
            memo_p = p;
            memo_dis = d;
            memo_len = len;
            memo_cap = cap;
            len
        };

        #[inline(always)]
        fn relax_tail(
            cost_tail: &mut [u32],
            arr_tail: &mut [Arrival],
            off: usize,
            c: u32,
            a: Arrival,
        ) {
            let old_c = cost_tail[off];
            let old_a = arr_tail[off];
            let take = c <= old_c;
            cost_tail[off] = core::hint::select_unpredictable(take, c, old_c);
            arr_tail[off] = core::hint::select_unpredictable(take, a, old_a);
        }

        #[inline(always)]
        #[allow(clippy::too_many_arguments)]
        fn relax_window<const W: usize>(
            entries: &[MatchLenEntry],
            cost_tail: &mut [u32],
            arr_tail: &mut [Arrival],
            p: usize,
            ml: usize,
            d: u32,
            same_idx: usize,
            prev_len: usize,
            prev_cheaper: bool,
            c_lit: &[u32; 32],
            pre_plus1: &[u32; 32],
            pre_lit_plus1: &[usize; 32],
        ) {
            let extra = UNIT
                + TOKEN_COST
                + (WINDOW_KINDS[W].offset_bytes() as u32) * UNIT
                + if d < NEAR_DIS { NEAR_COST } else { 0 };
            let shifted0_mask = if prev_cheaper { u32::MAX } else { 0 };

            for entry in entries {
                let len = usize::from(entry.len);
                if len > ml {
                    break;
                }
                let mut mask = entry.lits[same_idx & 3];
                if len < prev_len {
                    let dom = entry.shifted | (entry.shifted0 & shifted0_mask);
                    mask &= !dom;
                }
                if mask == 0 {
                    continue;
                }

                // Prefix `0..a` all exist in `mask` -> O(1) branchless prefix-min lookup.
                let a = ((!mask).trailing_zeros() as usize) & 31;
                let mut best = pre_plus1[a];
                let mut best_lit = pre_lit_plus1[a];
                let mut s = (mask >> a) << a;
                while s != 0 {
                    let l = (s.trailing_zeros() as usize) & 31;
                    s &= s - 1;
                    let c = c_lit[l];
                    let take = c < best;
                    best = if take { c } else { best };
                    best_lit = if take { l } else { best_lit };
                }
                if best < COST_INF {
                    let code = entry.code[best_lit & 31];
                    relax_tail(
                        cost_tail,
                        arr_tail,
                        len,
                        best + extra,
                        Arrival::of(p - best_lit, code, d),
                    );
                }
            }
        }

        let s_entries = &book.m_entries[2][..book.m_cnt[2]];
        let n_entries = &book.m_entries[1][..book.m_cnt[1]];
        let f_entries = &book.m_entries[0][..book.m_cnt[0]];
        let l_entries = &book.l_entries[..book.l_cnt];
        let big_entries = &book.big_entries[..book.big_cnt];

        for p in 0..lim {
            let (cost_head, cost_tail) = cost.split_at_mut(p);
            let arr_tail = &mut arr[p..];
            let room = cost_tail.len() - 1;
            let cp = cost_tail[0];

            // Repeat distance after the best path to `p`: a match sets it; an L token inherits it.
            let r = if p > 0 {
                let ap0 = arr_tail[0];
                let d = ap0.dis();
                if d != 0 { d } else { rep_at[ap0.from()] }
            } else {
                init_rep
            };
            rep_at[p] = r;

            // Check whether any active window has a usable match at `p`.
            let ml_s = usize::from(w2_len[p]).min(room);
            let ml_n = usize::from(w1_len[p]).min(room);
            let ml_f = if IS_BOOK_A {
                usize::from(w0_len[p]).min(room)
            } else {
                0
            };

            let do_s = ml_s >= book.min_len[2];
            let do_n = ml_n >= book.min_len[1];
            let do_f = IS_BOOK_A && ml_f >= book.min_len[0];

            if do_s || do_n || do_f {
                let mut c_lit = [COST_INF; 32];
                let mut pre_plus1 = [COST_INF; 32];
                let mut pre_lit_plus1 = [0usize; 32];

                c_lit[0] = cp;
                pre_plus1[1] = cp;
                pre_lit_plus1[1] = 0;

                let mut best_c = cp;
                let mut best_l = 0usize;
                if p >= MAX_LIT {
                    let prev_costs = &cost_head[p - MAX_LIT..p];
                    for l in 1..=MAX_LIT {
                        let c = prev_costs[MAX_LIT - l] + (l as u32) * UNIT;
                        c_lit[l] = c;
                        let take = c < best_c;
                        best_c = if take { c } else { best_c };
                        best_l = if take { l } else { best_l };
                        pre_plus1[l + 1] = best_c;
                        pre_lit_plus1[l + 1] = best_l;
                    }
                } else {
                    for l in 1..=MAX_LIT {
                        let c = if l <= p {
                            cost_head[p - l] + (l as u32) * UNIT
                        } else {
                            COST_INF
                        };
                        c_lit[l] = c;
                        let take = c < best_c;
                        best_c = if take { c } else { best_c };
                        best_l = if take { l } else { best_l };
                        pre_plus1[l + 1] = best_c;
                        pre_lit_plus1[l + 1] = best_l;
                    }
                }

                let prev_cheaper = cost_head.last().is_some_and(|&c| c <= cp);

                // Smallest window (cheapest offset) first: S (2) -> N (1) -> F (0).
                if do_s {
                    let d = w2_dis[p];
                    let prev_len = if p > 0 && w2_dis[p - 1] == d {
                        usize::from(w2_len[p - 1]).min(room + 1)
                    } else {
                        0
                    };
                    relax_window::<2>(
                        s_entries,
                        cost_tail,
                        arr_tail,
                        p,
                        ml_s,
                        d,
                        0,
                        prev_len,
                        prev_cheaper,
                        &c_lit,
                        &pre_plus1,
                        &pre_lit_plus1,
                    );
                }

                if do_n {
                    let d = w1_dis[p];
                    let same_s = usize::from(w2_dis[p] == d && w2_len[p] == w1_len[p]);
                    let prev_len = if p > 0 && w1_dis[p - 1] == d {
                        usize::from(w1_len[p - 1]).min(room + 1)
                    } else {
                        0
                    };
                    relax_window::<1>(
                        n_entries,
                        cost_tail,
                        arr_tail,
                        p,
                        ml_n,
                        d,
                        same_s,
                        prev_len,
                        prev_cheaper,
                        &c_lit,
                        &pre_plus1,
                        &pre_lit_plus1,
                    );
                }

                if do_f {
                    let d = w0_dis[p];
                    let same_n = usize::from(w1_dis[p] == d && w1_len[p] == w0_len[p]);
                    let same_s = usize::from(w2_dis[p] == d && w2_len[p] == w0_len[p]);
                    let same_idx = same_n | (same_s << 1);
                    let prev_len = if p > 0 && w0_dis[p - 1] == d {
                        usize::from(w0_len[p - 1]).min(room + 1)
                    } else {
                        0
                    };
                    relax_window::<0>(
                        f_entries,
                        cost_tail,
                        arr_tail,
                        p,
                        ml_f,
                        d,
                        same_idx,
                        prev_len,
                        prev_cheaper,
                        &c_lit,
                        &pre_plus1,
                        &pre_lit_plus1,
                    );
                }
            }

            let base = cp + UNIT + TOKEN_COST;

            // Literal-only runs (`L`).
            for &(l_u32, code) in l_entries {
                let l = l_u32 as usize;
                if l > room {
                    break;
                }
                relax_tail(
                    cost_tail,
                    arr_tail,
                    l,
                    base + l_u32 * UNIT,
                    Arrival::of(p, code, 0),
                );
            }

            // Repeat matches (`R`).
            if r == 0 || !book.has_r {
                continue;
            }

            let ap = bs + p;
            let ru = r as usize;
            let miss = if ap + 48 <= src.len() && ru <= ap {
                let a: &[u8; 48] = src[ap..ap + 48].try_into().unwrap();
                let b: &[u8; 48] = src[ap - ru..ap - ru + 48].try_into().unwrap();
                kernel.mismatch48(a, b)
            } else {
                let mut m = 0u64;
                for t in 0..48usize {
                    if ap + t >= src.len() || src[ap + t] != src[ap + t - ru] {
                        m |= 1u64 << t;
                    }
                }
                m
            };

            let rep_base = base + if r < NEAR_DIS { NEAR_COST } else { 0 };
            let room_lits = if room > MAX_LIT {
                u64::MAX
            } else {
                (1u64 << room) - 1
            };

            let mut cand = !miss & book.r_lits & room_lits;
            while cand != 0 {
                let l = (cand.trailing_zeros() as usize) & 31;
                cand &= cand - 1;
                let shifted_miss = miss >> l;
                let run = if shifted_miss != 0 {
                    shifted_miss.trailing_zeros() as usize
                } else {
                    48 - l
                };
                let ml = run.min(room - l);
                let c = rep_base + (l as u32) * UNIT;

                let dom = if l > 0 && ((miss >> (l - 1)) & 1) == 0 {
                    book.r_shifted[l]
                } else {
                    0
                };

                for &(rlen_u8, rcode) in &book.r_entries[l] {
                    let rlen = usize::from(rlen_u8);
                    if rlen > ml {
                        break;
                    }
                    if ((dom >> rlen) & 1) == 0 {
                        relax_tail(cost_tail, arr_tail, l + rlen, c, Arrival::of(p, rcode, r));
                    }
                }
            }

            // Big repeats (`len > 32`, `lit == 0`), only when all 48 bytes matched.
            if !big_entries.is_empty()
                && (miss & ((1u64 << 48) - 1)) == 0
                && room >= big_entries[0].0 as usize
            {
                let cap = room.min(big_entries[big_entries.len() - 1].0 as usize);
                let ml = rep_len(ap, r, cap);
                for &(bl_u32, bcode) in big_entries {
                    let bl = bl_u32 as usize;
                    if bl > ml {
                        break;
                    }
                    relax_tail(cost_tail, arr_tail, bl, rep_base, Arrival::of(p, bcode, r));
                }
            }
        }

        // Choose the cheapest commit position `x` in `0..=lim`; remaining bytes are trailing literals.
        let mut commit = 0usize;
        let mut best_total = u64::MAX;
        for (x, &cx) in cost.iter().enumerate() {
            if cx < COST_INF {
                let total = u64::from(cx) + ((blen - x) as u64) * u64::from(UNIT);
                if total < best_total {
                    best_total = total;
                    commit = x;
                }
            }
        }

        // Backtrack chosen tokens in reverse order (consumed directly by `HeavyWriter::emit_block_rev`).
        self.block_tokens.clear();
        let mut x = commit;
        while x > 0 {
            let a = arr[x];
            self.block_tokens.push(HeavyToken::new(a.code(), a.dis()));
            x = a.from();
        }
    }

    /// Snapshot of current Vec capacities for verifying zero-reallocation scratch reuse.
    #[cfg(test)]
    pub(crate) fn capacities(&self) -> ScratchCaps {
        ScratchCaps {
            sa: self.sa.capacity(),
            rank: self.rank.capacity(),
            live_l0: self.live.l0.capacity(),
            live_l1: self.live.l1.capacity(),
            windows: core::array::from_fn(|k| {
                let w = &self.windows[k];
                WindowCaps {
                    len: w.len.capacity(),
                    dis: w.dis.capacity(),
                }
            }),
            cost: self.cost.capacity(),
            arr: self.arr.capacity(),
            rep_at: self.rep_at.capacity(),
            block_tokens: self.block_tokens.capacity(),
        }
    }
}

#[cfg(test)]
#[derive(Debug, Eq, PartialEq)]
pub(crate) struct WindowCaps {
    len: usize,
    dis: usize,
}

#[cfg(test)]
#[derive(Debug, Eq, PartialEq)]
pub(crate) struct ScratchCaps {
    sa: usize,
    rank: usize,
    live_l0: usize,
    live_l1: usize,
    windows: [WindowCaps; WINDOW_CNT],
    cost: usize,
    arr: usize,
    rep_at: usize,
    block_tokens: usize,
}

/// Longest common prefix of `a` and `b` up to `max_len`, using 32-byte `LcpKernel` chunks.
#[inline(always)]
pub(crate) fn lcp_long<K: LcpKernel>(kernel: &K, a: &[u8], b: &[u8], max_len: usize) -> usize {
    let (a_chunks, a_rem) = a[..max_len].as_chunks::<32>();
    let (b_chunks, b_rem) = b[..max_len].as_chunks::<32>();
    let mut i = 0usize;
    for (ac, bc) in a_chunks.iter().zip(b_chunks.iter()) {
        let len = kernel.lcp32(ac, bc);
        i += len;
        if len < 32 {
            return i;
        }
    }
    for (&ab, &bb) in a_rem.iter().zip(b_rem.iter()) {
        if ab != bb {
            break;
        }
        i += 1;
    }
    i
}

/// Encode `src` into `dst` at Level 6 (`heavy_optimal`), reusing `scratch`.
pub fn encode_l6(
    src: &[u8],
    dst: &mut [u8],
    scratch: &mut HeavyEncodeScratch,
) -> Result<usize, Error> {
    #[cfg(feature = "simd")]
    {
        let level = fearless_simd::Level::new();
        fearless_simd::dispatch!(level, simd => {
            encode_l6_with(src, dst, scratch, crate::light::encode::SimdLcp(simd))
        })
    }
    #[cfg(not(feature = "simd"))]
    {
        encode_l6_scalar(src, dst, scratch)
    }
}

/// Pure scalar Level-6 Heavy encoder (semantic reference for scalar vs SIMD equivalence tests).
pub fn encode_l6_scalar(
    src: &[u8],
    dst: &mut [u8],
    scratch: &mut HeavyEncodeScratch,
) -> Result<usize, Error> {
    encode_l6_with(src, dst, scratch, ScalarLcp)
}

#[inline(always)]
fn encode_l6_with<K: LcpKernel>(
    src: &[u8],
    dst: &mut [u8],
    scratch: &mut HeavyEncodeScratch,
    kernel: K,
) -> Result<usize, Error> {
    crate::zone!("heavy.encode");
    let src_len = src.len();
    if (src_len as u64) > MAX_SRC_SIZE {
        return Err(Error::SourceTooLarge(src_len as u64));
    }

    let codebook = codebook_for_size(src_len);
    if (src_len as u64) <= HEAVY_SMALL_LIM {
        return write_small(src, codebook, dst);
    }

    match codebook {
        HeavyCodebook::S => encode_l6_book::<false, K>(src, dst, scratch, kernel),
        HeavyCodebook::A => encode_l6_book::<true, K>(src, dst, scratch, kernel),
    }
}

#[inline(always)]
fn encode_l6_book<const IS_BOOK_A: bool, K: LcpKernel>(
    src: &[u8],
    dst: &mut [u8],
    scratch: &mut HeavyEncodeScratch,
    kernel: K,
) -> Result<usize, Error> {
    let src_len = src.len();
    let codebook = if IS_BOOK_A {
        HeavyCodebook::A
    } else {
        HeavyCodebook::S
    };
    let book: &'static ParseBook = if IS_BOOK_A { &BOOK_A } else { &BOOK_S };

    let mut writer = HeavyWriter::new(dst, src_len, codebook)?;
    let match_end_limit = src_len - LITERAL_SUFFIX_MIN;

    // Persistent repeat distance carried across blocks (0 = none yet).
    let mut rep = 0u32;

    let mut ss = 0usize;
    while ss < src_len {
        let se = (ss + SEGMENT_SIZE).min(src_len);
        let seg0 = scratch.prepare_segment(src, ss, se, book.has_window, book.history);

        let mut bs = ss;
        while bs < se {
            let be = (bs + BLOCK_SIZE).min(se);
            let span = BlockSpan {
                seg0,
                ss,
                bs,
                be,
                match_end_limit,
            };
            scratch.find_block_matches::<IS_BOOK_A, K>(src, span, &kernel);
            scratch.parse_block::<IS_BOOK_A, K>(src, span, rep, &kernel);
            let next_rep = writer.emit_block_rev(&src[bs..be], &scratch.block_tokens, true)?;
            rep = next_rep.unwrap_or(0) as u32;
            bs += BLOCK_SIZE;
        }
        ss += SEGMENT_SIZE;
    }

    writer.finish()
}

#[cfg(test)]
mod tests {
    use alloc::{vec, vec::Vec};

    use super::*;
    use crate::{
        fixtures,
        heavy::{decode_fast, decode_scalar, inspect_stream},
        wire::{Format, Header, Level, compress_bound},
    };

    fn assert_l6_roundtrips_both(stream: &[u8], expected: &[u8], label: &str) {
        let hdr = Header::parse(stream).expect("valid Heavy header");
        let expected_cb = codebook_for_size(expected.len());
        assert_eq!(hdr.format, Format::Heavy(expected_cb), "{label} codebook");
        assert_eq!(hdr.uncompressed_len as usize, expected.len(), "{label} len");

        let stats = inspect_stream(stream).expect("inspect_stream must succeed");
        assert_eq!(stats.uncompressed_len, expected.len(), "{label} stats len");
        assert_eq!(stats.compressed_len, stream.len(), "{label} stats stream len");

        let mut dec_scalar = vec![0xA5u8; expected.len()];
        assert_eq!(
            decode_scalar(stream, &mut dec_scalar),
            Ok(expected.len()),
            "{label} decode_scalar"
        );
        assert_eq!(dec_scalar, expected, "{label} decode_scalar bytes");

        let mut dec_fast = vec![0x5Au8; expected.len()];
        assert_eq!(
            decode_fast(stream, &mut dec_fast),
            Ok(expected.len()),
            "{label} decode_fast"
        );
        assert_eq!(dec_fast, expected, "{label} decode_fast bytes");
    }

    /// Validate every emitted match in all windows for `[bs, be)` against the actual source bytes,
    /// distance bounds, and suffix-boundary limits.
    fn assert_block_matches_valid(
        src: &[u8],
        bs: usize,
        be: usize,
        match_end_limit: usize,
        has_window: [bool; WINDOW_CNT],
        scratch: &HeavyEncodeScratch,
    ) {
        let blen = be - bs;
        let hard = be.min(match_end_limit);
        for (k, w) in scratch.windows.iter().enumerate() {
            assert_eq!(w.len.len(), blen);
            assert_eq!(w.dis.len(), blen);
            for i in 0..blen {
                let p = bs + i;
                let l = usize::from(w.len[i]);
                let d = w.dis[i] as usize;
                if !has_window[k] || p >= hard {
                    assert_eq!(l, 0, "unexpected match at p={p} in window {k}");
                    continue;
                }
                if l == 0 {
                    continue;
                }
                let min_expected = 2.min(hard - p);
                assert!(
                    (min_expected..=SHORT_LEN).contains(&l),
                    "match len {l} out of range [{min_expected}, {SHORT_LEN}] at p={p}"
                );
                assert!(p + l <= hard, "match crosses hard limit at p={p}, len={l}");
                assert!(
                    (MIN_DIS..=w.reach).contains(&d),
                    "match dist {d} outside [{MIN_DIS}, {}] at p={p}",
                    w.reach
                );
                assert!(d <= p, "match dist {d} > pos {p}");
                assert_eq!(
                    &src[p..p + l],
                    &src[p - d..p - d + l],
                    "match byte mismatch at p={p}, dist={d}, len={l}"
                );
            }
        }
    }

    #[test]
    fn mismatch48_matches_bytewise_oracle() {
        let a = [0x3Cu8; 48];
        assert_eq!(mismatch48(&a, &a), 0);

        for pos in 0..48 {
            let mut b = a;
            b[pos] ^= 0x01;
            assert_eq!(mismatch48(&a, &b), 1u64 << pos, "low bit at {pos}");
            b[pos] = a[pos] ^ 0x80;
            assert_eq!(mismatch48(&a, &b), 1u64 << pos, "high bit at {pos}");
            b[pos] = a[pos] ^ 0xFF;
            assert_eq!(mismatch48(&a, &b), 1u64 << pos, "all bits at {pos}");
        }

        let mut x = 0x1234_5678_9ABC_DEF0u64;
        for _ in 0..256 {
            let mut pa = [0u8; 48];
            let mut pb = [0u8; 48];
            let mut expected = 0u64;
            for i in 0..48 {
                x ^= x << 13;
                x ^= x >> 7;
                x ^= x << 17;
                pa[i] = (x & 0xff) as u8;
                pb[i] = if (x >> 8) & 3 == 0 {
                    pa[i] ^ (((x >> 16) as u8) | 1)
                } else {
                    pa[i]
                };
                if pa[i] != pb[i] {
                    expected |= 1u64 << i;
                }
            }
            assert_eq!(mismatch48(&pa, &pb), expected);
        }
    }

    #[test]
    fn finder_matches_exhaustive_oracle_on_small_input() {
        let src = fixtures::edge_payload(512, 0xCAFE_0123);
        let match_end_limit = src.len() - LITERAL_SUFFIX_MIN;
        let has_window = active_windows(HeavyCodebook::A);
        let mut scratch = HeavyEncodeScratch::new();
        let seg0 = scratch.prepare_segment(
            &src,
            0,
            src.len(),
            has_window,
            history_for(HeavyCodebook::A),
        );
        scratch.find_block_matches_scalar(
            &src,
            BlockSpan {
                seg0,
                ss: 0,
                bs: 0,
                be: src.len(),
                match_end_limit,
            },
            has_window,
        );
        assert_block_matches_valid(&src, 0, src.len(), match_end_limit, has_window, &scratch);

        let hard = match_end_limit;
        for p in 0..hard {
            let limit = SHORT_LEN.min(hard - p);
            for (k, w) in scratch.windows.iter().enumerate() {
                let mut best_len = 0usize;
                let lo = p.saturating_sub(w.reach);
                if p >= MIN_DIS {
                    let hi = p - MIN_DIS;
                    for s in lo..=hi {
                        let mut l = 0usize;
                        while l < limit && src[p + l] == src[s + l] {
                            l += 1;
                        }
                        if l > best_len {
                            best_len = l;
                        }
                    }
                }
                let expected = if best_len >= 2 { best_len } else { 0 };
                assert_eq!(
                    usize::from(w.len[p]),
                    expected,
                    "window {k} (reach={}) mismatch at p={p}",
                    w.reach
                );
            }
        }
    }

    #[test]
    fn finder_distinguishes_s_n_f_distance_classes() {
        let total = 110_000usize;
        let mut src: Vec<u8> = (0..total)
            .map(|i| ((i * 131 + (i >> 7) * 17) & 0xff) as u8)
            .collect();
        let motif_s: [u8; 32] = core::array::from_fn(|i| 0xA0 ^ (i as u8));
        let motif_n: [u8; 32] = core::array::from_fn(|i| 0x50 ^ (i as u8));
        let motif_f: [u8; 32] = core::array::from_fn(|i| 0xC3 ^ (i as u8));

        let pos_f = 105_000usize;
        let pos_n = 105_100usize;
        let pos_s = 105_400usize;

        src[pos_f - 100_000..pos_f - 100_000 + 32].copy_from_slice(&motif_f);
        src[pos_f..pos_f + 32].copy_from_slice(&motif_f);

        src[pos_n - 1_000..pos_n - 1_000 + 32].copy_from_slice(&motif_n);
        src[pos_n..pos_n + 32].copy_from_slice(&motif_n);

        src[pos_s - 100..pos_s - 100 + 32].copy_from_slice(&motif_s);
        src[pos_s..pos_s + 32].copy_from_slice(&motif_s);

        let match_end_limit = src.len() - LITERAL_SUFFIX_MIN;
        let has_window = active_windows(HeavyCodebook::A);
        let mut scratch = HeavyEncodeScratch::new();
        let seg0 = scratch.prepare_segment(
            &src,
            0,
            src.len(),
            has_window,
            history_for(HeavyCodebook::A),
        );
        scratch.find_block_matches_scalar(
            &src,
            BlockSpan {
                seg0,
                ss: 0,
                bs: 0,
                be: src.len(),
                match_end_limit,
            },
            has_window,
        );
        assert_block_matches_valid(&src, 0, src.len(), match_end_limit, has_window, &scratch);

        assert_eq!(scratch.windows[0].len[pos_f], 32);
        assert_eq!(scratch.windows[0].dis[pos_f], 100_000);
        assert!(scratch.windows[1].len[pos_f] < 32);
        assert!(scratch.windows[2].len[pos_f] < 32);

        assert_eq!(scratch.windows[0].len[pos_n], 32);
        assert_eq!(scratch.windows[0].dis[pos_n], 1_000);
        assert_eq!(scratch.windows[1].len[pos_n], 32);
        assert_eq!(scratch.windows[1].dis[pos_n], 1_000);
        assert!(scratch.windows[2].len[pos_n] < 32);

        for w in &scratch.windows {
            assert_eq!(w.len[pos_s], 32);
            assert_eq!(w.dis[pos_s], 100);
        }
    }

    #[test]
    fn finder_reuses_long_carry_on_highly_repetitive_data() {
        let mut src = Vec::with_capacity(8192);
        for _ in 0..128 {
            for b in 0..64u8 {
                src.push(b);
            }
        }
        let match_end_limit = src.len() - LITERAL_SUFFIX_MIN;
        let has_window = active_windows(HeavyCodebook::S);
        let mut scratch = HeavyEncodeScratch::new();
        let seg0 = scratch.prepare_segment(
            &src,
            0,
            src.len(),
            has_window,
            history_for(HeavyCodebook::S),
        );
        scratch.find_block_matches_scalar(
            &src,
            BlockSpan {
                seg0,
                ss: 0,
                bs: 0,
                be: src.len(),
                match_end_limit,
            },
            has_window,
        );
        assert_block_matches_valid(&src, 0, src.len(), match_end_limit, has_window, &scratch);

        for p in 64..(match_end_limit - SHORT_LEN) {
            assert_eq!(scratch.windows[1].len[p], 32, "N window len at p={p}");
            assert_eq!(scratch.windows[1].dis[p], 64, "N window dis at p={p}");
            assert_eq!(scratch.windows[2].len[p], 32, "S window len at p={p}");
            assert_eq!(scratch.windows[2].dis[p], 64, "S window dis at p={p}");
        }
    }

    #[test]
    fn l6_roundtrip_standard_fixtures_with_reused_scratch() {
        let mut scratch = HeavyEncodeScratch::new();
        for spec in fixtures::STANDARD_FIXTURES {
            let plain = fixtures::generate_named(spec.name).unwrap();
            let bound = compress_bound(plain.len() as u64, Level::L6).unwrap() as usize;
            let mut compressed = vec![0u8; bound];
            let written = encode_l6(&plain, &mut compressed, &mut scratch).unwrap();
            assert!(written <= bound, "L6 {}: {written} > {bound}", spec.name);
            assert_l6_roundtrips_both(&compressed[..written], &plain, spec.name);
        }
    }

    #[test]
    fn l6_roundtrip_all_edge_sizes() {
        let mut scratch = HeavyEncodeScratch::new();
        for &sz in fixtures::EDGE_SIZES {
            let plain = fixtures::edge_payload(sz, 0x6666_7777);
            let bound = compress_bound(plain.len() as u64, Level::L6).unwrap() as usize;
            let mut compressed = vec![0u8; bound];
            let written = encode_l6(&plain, &mut compressed, &mut scratch).unwrap();
            assert!(written <= bound, "L6 edge {sz}: {written} > {bound}");
            assert_l6_roundtrips_both(&compressed[..written], &plain, "edge");
        }
    }

    #[test]
    fn l6_multi_segment_and_zero_reallocation_scratch_reuse() {
        let mut big = fixtures::mixed1m();
        big.extend_from_slice(&fixtures::edge_payload(131_072, 0x9988_7766));

        let small = fixtures::walk64k();
        let bound_b = compress_bound(big.len() as u64, Level::L6).unwrap() as usize;
        let bound_s = compress_bound(small.len() as u64, Level::L6).unwrap() as usize;

        let mut fresh = HeavyEncodeScratch::new();
        let mut out_fresh = vec![0u8; bound_s];
        let n_fresh = encode_l6(&small, &mut out_fresh, &mut fresh).unwrap();

        let mut reused = HeavyEncodeScratch::new();
        let mut out_big = vec![0u8; bound_b];
        let n_big = encode_l6(&big, &mut out_big, &mut reused).unwrap();
        assert_l6_roundtrips_both(&out_big[..n_big], &big, "big_1152k");
        let warmed_caps = reused.capacities();

        let mut out_reused = vec![0u8; bound_s];
        let n_reused = encode_l6(&small, &mut out_reused, &mut reused).unwrap();
        assert_eq!(n_fresh, n_reused);
        assert_eq!(&out_fresh[..n_fresh], &out_reused[..n_reused]);
        assert_eq!(
            reused.capacities(),
            warmed_caps,
            "unexpected scratch reallocation when reusing HeavyEncodeScratch"
        );
    }

    #[cfg(feature = "simd")]
    #[test]
    fn simd_mismatch48_matches_scalar_oracle() {
        let level = fearless_simd::Level::new();
        fearless_simd::dispatch!(level, simd => {
            let a = [0x3Cu8; 48];
            assert_eq!(crate::simd::mismatch48(simd, &a, &a), 0);
            for pos in 0..48 {
                let mut b = a;
                b[pos] ^= 0x01;
                assert_eq!(crate::simd::mismatch48(simd, &a, &b), 1u64 << pos);
                b[pos] = a[pos] ^ 0x80;
                assert_eq!(crate::simd::mismatch48(simd, &a, &b), 1u64 << pos);
            }
            let mut x = 0x1234_5678_9ABC_DEF0u64;
            for _ in 0..256 {
                let mut pa = [0u8; 48];
                let mut pb = [0u8; 48];
                for i in 0..48 {
                    x ^= x << 13;
                    x ^= x >> 7;
                    x ^= x << 17;
                    pa[i] = (x & 0xff) as u8;
                    pb[i] = if (x >> 8) & 3 == 0 {
                        pa[i] ^ (((x >> 16) as u8) | 1)
                    } else {
                        pa[i]
                    };
                }
                assert_eq!(
                    crate::simd::mismatch48(simd, &pa, &pb),
                    mismatch48(&pa, &pb)
                );
            }
        });
    }

    #[cfg(feature = "simd")]
    #[test]
    fn simd_and_scalar_l6_are_byte_identical_on_all_standard_fixtures() {
        let mut s_scalar = HeavyEncodeScratch::new();
        let mut s_simd = HeavyEncodeScratch::new();
        for spec in fixtures::STANDARD_FIXTURES {
            let plain = fixtures::generate_named(spec.name).unwrap();
            let bound = compress_bound(plain.len() as u64, Level::L6).unwrap() as usize;
            let mut out_scalar = vec![0u8; bound];
            let mut out_simd = vec![0u8; bound];
            let n_scalar = encode_l6_scalar(&plain, &mut out_scalar, &mut s_scalar).unwrap();
            let n_simd = encode_l6(&plain, &mut out_simd, &mut s_simd).unwrap();
            assert_eq!(n_scalar, n_simd, "L6 length mismatch on {}", spec.name);
            assert_eq!(
                &out_scalar[..n_scalar],
                &out_simd[..n_simd],
                "L6 scalar vs simd byte divergence on {}",
                spec.name
            );
        }
    }
}
