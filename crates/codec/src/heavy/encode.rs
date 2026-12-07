//! Level-6 Heavy encoder (`heavy_optimal`), ported faithfully from upstream
//! `src/compressor_zoo/heavy_optimal_cimpl.h` under `#![forbid(unsafe_code)]`.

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

/// Compile-time rearranged codebook lookup tables used by the Level-6 DP parser.
struct ParseBook {
    /// `L` codes in ascending literal count.
    l_cnt: usize,
    l_lit: [u32; HEAVY_CODEBOOK_SIZE],
    l_code: [u8; HEAVY_CODEBOOK_SIZE],

    /// Short `R` codes (`len <= 32`) grouped by literal count, ascending length.
    r_cnt: [usize; MAX_LIT + 1],
    r_len: [[u8; SHORT_LEN]; MAX_LIT + 1],
    r_code: [[u8; SHORT_LEN]; MAX_LIT + 1],
    /// Bit `l` set iff some short `R` code has `lit == l`.
    r_lits: u64,
    has_r: bool,

    /// Big `R` codes (`len > 32`, all `lit == 0`) in ascending match length.
    big_cnt: usize,
    big_len: [u32; HEAVY_CODEBOOK_SIZE],
    big_code: [u8; HEAVY_CODEBOOK_SIZE],

    /// `F`/`N`/`S` codes per window: distinct lengths (ascending), literal bitmask per length,
    /// and direct `(window, lit, len) -> code` lookup.
    m_cnt: [usize; WINDOW_CNT],
    m_len: [[u8; SHORT_LEN]; WINDOW_CNT],
    lits: [[u32; SHORT_LEN + 2]; WINDOW_CNT],
    code: [[[u8; SHORT_LEN + 1]; MAX_LIT + 1]; WINDOW_CNT],
    has_window: [bool; WINDOW_CNT],

    /// Shift-dominance bitmasks (exact): skip `(l, m)` when `(l - 1, m + 1)` exists and covers it.
    shifted: [[u32; SHORT_LEN + 1]; WINDOW_CNT],
    shifted0: [[u32; SHORT_LEN + 1]; WINDOW_CNT],
    r_shifted: [u64; MAX_LIT + 1],

    /// Maximum history distance needed by the match finder.
    history: usize,
}

const fn insert_u32(
    vals: &mut [u32; HEAVY_CODEBOOK_SIZE],
    codes: &mut [u8; HEAVY_CODEBOOK_SIZE],
    n: &mut usize,
    v: u32,
    c: u8,
) {
    let mut j = *n;
    *n += 1;
    while j > 0 && vals[j - 1] > v {
        vals[j] = vals[j - 1];
        codes[j] = codes[j - 1];
        j -= 1;
    }
    vals[j] = v;
    codes[j] = c;
}

const fn insert_u8(
    vals: &mut [u8; SHORT_LEN],
    codes: &mut [u8; SHORT_LEN],
    n: &mut usize,
    v: u8,
    c: u8,
) {
    let mut j = *n;
    *n += 1;
    while j > 0 && vals[j - 1] > v {
        vals[j] = vals[j - 1];
        codes[j] = codes[j - 1];
        j -= 1;
    }
    vals[j] = v;
    codes[j] = c;
}

impl ParseBook {
    const fn from_codebook(cb: &[HeavyEntry; HEAVY_CODEBOOK_SIZE]) -> Self {
        let mut l_cnt = 0usize;
        let mut l_lit = [0u32; HEAVY_CODEBOOK_SIZE];
        let mut l_code = [0u8; HEAVY_CODEBOOK_SIZE];

        let mut r_cnt = [0usize; MAX_LIT + 1];
        let mut r_len = [[0u8; SHORT_LEN]; MAX_LIT + 1];
        let mut r_code = [[0u8; SHORT_LEN]; MAX_LIT + 1];
        let mut r_lits = 0u64;
        let mut has_r = false;

        let mut big_cnt = 0usize;
        let mut big_len = [0u32; HEAVY_CODEBOOK_SIZE];
        let mut big_code = [0u8; HEAVY_CODEBOOK_SIZE];

        let mut m_cnt = [0usize; WINDOW_CNT];
        let mut m_len = [[0u8; SHORT_LEN]; WINDOW_CNT];
        let mut lits = [[0u32; SHORT_LEN + 2]; WINDOW_CNT];
        let mut code = [[[0u8; SHORT_LEN + 1]; MAX_LIT + 1]; WINDOW_CNT];
        let mut has_window = [false; WINDOW_CNT];

        let mut shifted = [[0u32; SHORT_LEN + 1]; WINDOW_CNT];
        let mut shifted0 = [[0u32; SHORT_LEN + 1]; WINDOW_CNT];
        let mut r_shifted = [0u64; MAX_LIT + 1];
        let mut history = 0usize;

        let mut c = 0usize;
        while c < HEAVY_CODEBOOK_SIZE {
            let e = cb[c];
            match e.kind {
                HeavyKind::L => {
                    insert_u32(&mut l_lit, &mut l_code, &mut l_cnt, e.lit, c as u8);
                }
                HeavyKind::R => {
                    if (e.len as usize) > SHORT_LEN {
                        insert_u32(&mut big_len, &mut big_code, &mut big_cnt, e.len, c as u8);
                    } else {
                        let lit = e.lit as usize;
                        insert_u8(
                            &mut r_len[lit],
                            &mut r_code[lit],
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

        let mut w = 0usize;
        while w < WINDOW_CNT {
            let mut len = 1usize;
            while len <= SHORT_LEN {
                if lits[w][len] != 0 {
                    m_len[w][m_cnt[w]] = len as u8;
                    m_cnt[w] += 1;
                    shifted[w][len] = (lits[w][len + 1] << 1) & lits[w][len];
                    shifted0[w][len] = lits[w][len + 1] & lits[w][len] & 1;
                }
                len += 1;
            }
            has_window[w] = m_cnt[w] > 0;
            if has_window[w] {
                let reach = window_reach(w);
                if reach > history {
                    history = reach;
                }
            }
            w += 1;
        }

        let mut l = 1usize;
        while l <= MAX_LIT {
            let mut j = 0usize;
            while j < r_cnt[l] {
                let mut i = 0usize;
                while i < r_cnt[l - 1] {
                    if r_len[l - 1][i] == r_len[l][j] + 1 {
                        r_shifted[l] |= 1u64 << r_len[l][j];
                    }
                    i += 1;
                }
                j += 1;
            }
            l += 1;
        }

        Self {
            l_cnt,
            l_lit,
            l_code,
            r_cnt,
            r_len,
            r_code,
            r_lits,
            has_r,
            big_cnt,
            big_len,
            big_code,
            m_cnt,
            m_len,
            lits,
            code,
            has_window,
            shifted,
            shifted0,
            r_shifted,
            history,
        }
    }
}

const BOOK_A: ParseBook = ParseBook::from_codebook(&CODEBOOK_A);
const BOOK_S: ParseBook = ParseBook::from_codebook(&CODEBOOK_S);

/// Return a 48-bit mask where bit `i` (`0..48`) is set iff `a[i] != b[i]`.
#[inline(always)]
fn mismatch48(a: &[u8; 48], b: &[u8; 48]) -> u64 {
    const LOW7: u64 = 0x7F7F_7F7F_7F7F_7F7F;
    const GATHER: u64 = 0x0102_0408_1020_4080;
    let mut m = 0u64;
    let mut j = 0usize;
    while j < 6 {
        let off = 8 * j;
        let va = u64::from_le_bytes(a[off..off + 8].try_into().unwrap());
        let vb = u64::from_le_bytes(b[off..off + 8].try_into().unwrap());
        let x = va ^ vb;
        let hi = (((x & LOW7) + LOW7) | x) & !LOW7;
        m |= (((hi >> 7).wrapping_mul(GATHER)) >> 56) << off;
        j += 1;
    }
    m
}

/// 3-level 64-way hierarchical bitset tracking which suffix-array ranks are
/// currently inside a window's active distance range `[p - reach, p - MIN_DIS]`.
#[derive(Debug, Default)]
pub(crate) struct LiveSet {
    l0: Vec<u64>,
    l1: Vec<u64>,
    l2: Vec<u64>,
}

impl LiveSet {
    pub(crate) const fn new() -> Self {
        Self {
            l0: Vec::new(),
            l1: Vec::new(),
            l2: Vec::new(),
        }
    }

    /// Rebuild bitset so rank `r` is live iff `lo <= sa[r] <= hi`.
    pub(crate) fn build(&mut self, sa: &[i32], m: usize, lo: i64, hi: i64) {
        let l0_len = m.div_ceil(64);
        let l1_len = l0_len.div_ceil(64);
        let l2_len = l1_len.div_ceil(64);

        self.l0.clear();
        self.l0.resize(l0_len, 0);
        self.l1.clear();
        self.l1.resize(l1_len, 0);
        self.l2.clear();
        self.l2.resize(l2_len, 0);

        if hi < lo || m == 0 {
            return;
        }

        for (w, word) in self.l0.iter_mut().enumerate() {
            let base = w << 6;
            let top = 64.min(m - base);
            let mut bits = 0u64;
            for j in 0..top {
                let s = i64::from(sa[base + j]);
                if s >= lo && s <= hi {
                    bits |= 1u64 << j;
                }
            }
            *word = bits;
        }
        for w in 0..l0_len {
            if self.l0[w] != 0 {
                self.l1[w >> 6] |= 1u64 << (w & 63);
            }
        }
        for w in 0..l1_len {
            if self.l1[w] != 0 {
                self.l2[w >> 6] |= 1u64 << (w & 63);
            }
        }
    }

    #[inline(always)]
    pub(crate) fn set(&mut self, i: usize) {
        self.l0[i >> 6] |= 1u64 << (i & 63);
        self.l1[i >> 12] |= 1u64 << ((i >> 6) & 63);
        self.l2[i >> 18] |= 1u64 << ((i >> 12) & 63);
    }

    #[inline(always)]
    pub(crate) fn clear(&mut self, i: usize) {
        self.l0[i >> 6] &= !(1u64 << (i & 63));
        if self.l0[i >> 6] == 0 {
            self.l1[i >> 12] &= !(1u64 << ((i >> 6) & 63));
            if self.l1[i >> 12] == 0 {
                self.l2[i >> 18] &= !(1u64 << ((i >> 12) & 63));
            }
        }
    }

    /// Largest live rank `< i`, or `None`.
    #[inline(always)]
    pub(crate) fn prev(&self, i: usize) -> Option<usize> {
        let w = i >> 6;
        let mask = if (i & 63) != 0 {
            (1u64 << (i & 63)) - 1
        } else {
            0
        };
        let v = self.l0[w] & mask;
        if v != 0 {
            return Some((w << 6) + 63 - (v.leading_zeros() as usize));
        }

        let w1 = w >> 6;
        let m1 = if (w & 63) != 0 {
            (1u64 << (w & 63)) - 1
        } else {
            0
        };
        let v1 = self.l1[w1] & m1;
        if v1 != 0 {
            let w0 = (w1 << 6) + 63 - (v1.leading_zeros() as usize);
            return Some((w0 << 6) + 63 - (self.l0[w0].leading_zeros() as usize));
        }

        let w2 = w1 >> 6;
        let m2 = if (w1 & 63) != 0 {
            (1u64 << (w1 & 63)) - 1
        } else {
            0
        };
        for t in (0..=w2).rev() {
            let v2 = self.l2[t] & if t == w2 { m2 } else { u64::MAX };
            if v2 == 0 {
                continue;
            }
            let a = (t << 6) + 63 - (v2.leading_zeros() as usize);
            let b = (a << 6) + 63 - (self.l1[a].leading_zeros() as usize);
            return Some((b << 6) + 63 - (self.l0[b].leading_zeros() as usize));
        }
        None
    }

    /// Smallest live rank `> i`, or `None`.
    #[inline(always)]
    pub(crate) fn next(&self, i: usize) -> Option<usize> {
        let w = i >> 6;
        let mask = if (i & 63) == 63 {
            0
        } else {
            !((2u64 << (i & 63)) - 1)
        };
        let v = self.l0[w] & mask;
        if v != 0 {
            return Some((w << 6) + (v.trailing_zeros() as usize));
        }

        let w1 = w >> 6;
        let m1 = if (w & 63) == 63 {
            0
        } else {
            !((2u64 << (w & 63)) - 1)
        };
        let v1 = self.l1[w1] & m1;
        if v1 != 0 {
            let w0 = (w1 << 6) + (v1.trailing_zeros() as usize);
            return Some((w0 << 6) + (self.l0[w0].trailing_zeros() as usize));
        }

        let w2 = w1 >> 6;
        let m2 = if (w1 & 63) == 63 {
            0
        } else {
            !((2u64 << (w1 & 63)) - 1)
        };
        for t in w2..self.l2.len() {
            let v2 = self.l2[t] & if t == w2 { m2 } else { u64::MAX };
            if v2 == 0 {
                continue;
            }
            let a = (t << 6) + (v2.trailing_zeros() as usize);
            let b = (a << 6) + (self.l1[a].trailing_zeros() as usize);
            return Some((b << 6) + (self.l0[b].trailing_zeros() as usize));
        }
        None
    }
}

/// Per-distance-class match-finding state (`F`, `N`, or `S`).
#[derive(Debug)]
pub(crate) struct WindowState {
    pub(crate) reach: usize,
    pub(crate) live: LiveSet,
    pub(crate) carry: usize,
    pub(crate) carry_dis: u32,
    /// Per block position: longest match length in this window (capped at `32`, or `0`).
    pub(crate) len: Vec<u8>,
    /// Per block position: match distance corresponding to `len[i]`.
    pub(crate) dis: Vec<u32>,
}

impl WindowState {
    pub(crate) const fn new(reach: usize) -> Self {
        Self {
            reach,
            live: LiveSet::new(),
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

        for (k, w) in self.windows.iter_mut().enumerate() {
            if has_window[k] {
                let lo = (ss as i64) - (w.reach as i64) - (seg0 as i64);
                let hi = (ss as i64) - (MIN_DIS as i64) - (seg0 as i64);
                w.live.build(&self.sa[..m], m, lo, hi);
                w.carry = 0;
                w.carry_dis = 0;
            }
        }

        seg0
    }

    /// Populate per-position best `(len, dis)` matches across all active distance classes
    /// (`F <= 1 MiB`, `N <= 65,568`, `S <= 288`) for the block `[span.bs, span.be)` inside segment `[span.ss, se)`.
    pub(crate) fn find_block_matches<K: LcpKernel>(
        &mut self,
        src: &[u8],
        span: BlockSpan,
        has_window: [bool; WINDOW_CNT],
        kernel: &K,
    ) {
        let BlockSpan {
            seg0,
            ss,
            bs,
            be,
            match_end_limit,
        } = span;
        let blen = be - bs;
        let hard = be.min(match_end_limit);

        for w in &mut self.windows {
            w.len.clear();
            w.len.resize(blen, 0);
            w.dis.clear();
            w.dis.resize(blen, 0);
        }

        let sa = &self.sa;
        let rank = &self.rank;

        for p in bs..be {
            // Slide each active window's source range [p - reach, p - MIN_DIS].
            if p > ss {
                for (k, w) in self.windows.iter_mut().enumerate() {
                    if has_window[k] {
                        if p >= seg0 + MIN_DIS {
                            w.live.set(rank[p - MIN_DIS - seg0] as usize);
                        }
                        if p > seg0 + w.reach {
                            w.live.clear(rank[p - w.reach - 1 - seg0] as usize);
                        }
                    }
                }
            }

            if p >= hard {
                continue;
            }
            let limit = SHORT_LEN.min(hard - p);

            // Gather all rank neighbors across windows first, then resolve positions, then compare LCPs.
            let r = rank[p - seg0] as usize;
            let mut search = [false; WINDOW_CNT];
            let mut q = [None::<usize>; 2 * WINDOW_CNT];
            for (k, w) in self.windows.iter().enumerate() {
                let need = has_window[k] && w.carry < limit.max(REUSE_MIN);
                search[k] = need;
                if need {
                    q[2 * k] = w.live.prev(r);
                    q[2 * k + 1] = w.live.next(r);
                }
            }

            let mut pos = [None::<usize>; 2 * WINDOW_CNT];
            for j in 0..(2 * WINDOW_CNT) {
                pos[j] = q[j].map(|rank_idx| seg0 + (sa[rank_idx] as usize));
            }

            let mut lcp_lens = [0usize; 2 * WINDOW_CNT];
            let cap = (match_end_limit - p).min(CARRY_MAX);
            for j in 0..(2 * WINDOW_CNT) {
                let Some(pj) = pos[j] else {
                    continue;
                };
                // Windows frequently share the exact same rank neighbor; reuse its LCP.
                let mut dup = None;
                for (t, &pt) in pos[..j].iter().enumerate() {
                    if pt == Some(pj) {
                        dup = Some(t);
                        break;
                    }
                }
                lcp_lens[j] = if let Some(t) = dup {
                    lcp_lens[t]
                } else {
                    lcp_long(kernel, &src[p..], &src[pj..], cap)
                };
            }

            let i = p - bs;
            for (k, w) in self.windows.iter_mut().enumerate() {
                if search[k] {
                    w.carry = 0;
                    w.carry_dis = 0;
                    for j in (2 * k)..(2 * k + 2) {
                        let Some(pj) = pos[j] else {
                            continue;
                        };
                        let l = lcp_lens[j];
                        let d = (p - pj) as u32;
                        // On equal length, prefer the closer distance.
                        if l > w.carry || (l == w.carry && l > 0 && d < w.carry_dis) {
                            w.carry = l;
                            w.carry_dis = d;
                        }
                    }
                }
                if w.carry >= 2 {
                    w.len[i] = w.carry.min(limit) as u8;
                    w.dis[i] = w.carry_dis;
                }
                w.carry = w.carry.saturating_sub(1);
            }
        }
    }

    /// Scalar entry point to find matches for a single block (used in tests).
    #[cfg(test)]
    pub(crate) fn find_block_matches_scalar(
        &mut self,
        src: &[u8],
        span: BlockSpan,
        has_window: [bool; WINDOW_CNT],
    ) {
        self.find_block_matches(src, span, has_window, &ScalarLcp);
    }

    /// Run the codebook-priced DP shortest-path parse over block `[span.bs, span.be)` and backtrack
    /// the optimal token list (in reverse execution order) into `self.block_tokens`.
    fn parse_block<K: LcpKernel>(
        &mut self,
        src: &[u8],
        span: BlockSpan,
        book: &ParseBook,
        init_rep: u32,
        kernel: &K,
    ) {
        crate::zone!("heavy.encode.parse");
        let bs = span.bs;
        let be = span.be;
        let blen = be - bs;
        let hard = be.min(span.match_end_limit);
        let lim = hard.saturating_sub(bs);

        self.cost.clear();
        self.cost.resize(lim + 1, COST_INF);
        self.arr.resize(lim + 1, Arrival::default());
        self.rep_at.resize(lim + 1, 0);

        let cost = &mut self.cost;
        let arr = &mut self.arr;
        let rep_at = &mut self.rep_at;
        let win = &self.windows;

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
        fn relax(cost: &mut [u32], arr: &mut [Arrival], x: usize, c: u32, a: Arrival) {
            let take = c <= cost[x];
            cost[x] = if take { c } else { cost[x] };
            arr[x] = if take { a } else { arr[x] };
        }

        for p in 0..lim {
            let room = lim - p;
            let cp = cost[p];

            // Repeat distance after the best path to `p`: a match sets it; an L token inherits it.
            let r = if p > 0 {
                let d = arr[p].dis();
                if d != 0 { d } else { rep_at[arr[p].from()] }
            } else {
                init_rep
            };
            rep_at[p] = r;

            // New-distance matches starting at `p` (token begins at `p - lit`).
            let mut pre = [0u32; MAX_LIT + 1];
            let mut pre_lit = [0usize; MAX_LIT + 1];
            let mut gathered = false;

            // Smallest window (cheapest offset) first: S (2) -> N (1) -> F (0).
            for w in (0..WINDOW_CNT).rev() {
                if !book.has_window[w] {
                    continue;
                }
                let ml = usize::from(win[w].len[p]).min(room);
                if ml < usize::from(book.m_len[w][0]) {
                    continue;
                }

                if !gathered {
                    for l in 0..=MAX_LIT {
                        let c = if l <= p {
                            cost[p - l] + (l as u32) * UNIT
                        } else {
                            COST_INF
                        };
                        let take = l == 0 || c < pre[l - 1];
                        pre[l] = if take { c } else { pre[l - 1] };
                        pre_lit[l] = if take { l } else { pre_lit[l - 1] };
                    }
                    gathered = true;
                }

                let d = win[w].dis[p];

                // A smaller window with the exact same match has cheaper offset bytes,
                // so only relax `(lit, len)` pairs missing from those smaller windows.
                let mut same = 0u32;
                for v in (w + 1)..WINDOW_CNT {
                    if book.has_window[v] && win[v].dis[p] == d && win[v].len[p] == win[w].len[p] {
                        same |= 1u32 << v;
                    }
                }

                let extra = UNIT
                    + TOKEN_COST
                    + (WINDOW_KINDS[w].offset_bytes() as u32) * UNIT
                    + if d < NEAR_DIS { NEAR_COST } else { 0 };

                let prev_len = if p > 0 && win[w].dis[p - 1] == d {
                    usize::from(win[w].len[p - 1]).min(room + 1)
                } else {
                    0
                };
                let prev_cheaper = p > 0 && cost[p - 1] <= cp;

                for j in 0..book.m_cnt[w] {
                    let len = usize::from(book.m_len[w][j]);
                    if len > ml {
                        break;
                    }
                    let mut mask = book.lits[w][len];
                    for (v, lits_v) in book.lits.iter().enumerate().skip(w + 1) {
                        if ((same >> v) & 1) != 0 {
                            mask &= !lits_v[len];
                        }
                    }
                    if len < prev_len {
                        let dom = book.shifted[w][len]
                            | if prev_cheaper {
                                book.shifted0[w][len]
                            } else {
                                0
                            };
                        mask &= !dom;
                    }
                    if mask == 0 {
                        continue;
                    }

                    // Prefix `0..a` all exist in `mask` -> O(1) prefix-min lookup.
                    let a = (!mask).trailing_zeros() as usize;
                    let mut best = if a > 0 { pre[a - 1] } else { COST_INF };
                    let mut best_lit = if a > 0 { pre_lit[a - 1] } else { 0 };
                    let mut s = (mask >> a) << a;
                    while s != 0 {
                        let l = s.trailing_zeros() as usize;
                        s &= s - 1;
                        let c = if l <= p {
                            cost[p - l] + (l as u32) * UNIT
                        } else {
                            COST_INF
                        };
                        if c < best {
                            best = c;
                            best_lit = l;
                        }
                    }
                    if best < COST_INF {
                        relax(
                            cost,
                            arr,
                            p + len,
                            best + extra,
                            Arrival::of(p - best_lit, book.code[w][best_lit][len], d),
                        );
                    }
                }
            }

            let base = cp + UNIT + TOKEN_COST;

            // Literal-only runs (`L`).
            for j in 0..book.l_cnt {
                let l = book.l_lit[j] as usize;
                if l > room {
                    break;
                }
                relax(
                    cost,
                    arr,
                    p + l,
                    base + (l as u32) * UNIT,
                    Arrival::of(p, book.l_code[j], 0),
                );
            }

            // Repeat matches (`R`).
            if r == 0 || !book.has_r {
                continue;
            }

            let ap = bs + p;
            let ru = r as usize;
            let miss = if ap + 48 <= src.len() {
                let a: &[u8; 48] = src[ap..ap + 48].try_into().unwrap();
                let b: &[u8; 48] = src[ap - ru..ap - ru + 48].try_into().unwrap();
                mismatch48(a, b)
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
                let l = cand.trailing_zeros() as usize;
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

                for j in 0..book.r_cnt[l] {
                    let rlen = usize::from(book.r_len[l][j]);
                    if rlen > ml {
                        break;
                    }
                    if ((dom >> rlen) & 1) == 0 {
                        relax(
                            cost,
                            arr,
                            p + l + rlen,
                            c,
                            Arrival::of(p, book.r_code[l][j], r),
                        );
                    }
                }
            }

            // Big repeats (`len > 32`, `lit == 0`), only when all 48 bytes matched.
            if book.big_cnt > 0
                && (miss & ((1u64 << 48) - 1)) == 0
                && room >= book.big_len[0] as usize
            {
                let cap = room.min(book.big_len[book.big_cnt - 1] as usize);
                let ml = rep_len(ap, r, cap);
                for j in 0..book.big_cnt {
                    let bl = book.big_len[j] as usize;
                    if bl > ml {
                        break;
                    }
                    relax(
                        cost,
                        arr,
                        p + bl,
                        rep_base,
                        Arrival::of(p, book.big_code[j], r),
                    );
                }
            }
        }

        // Choose the cheapest commit position `x` in `0..=lim`; remaining bytes are trailing literals.
        let mut commit = 0usize;
        let mut best_total = u64::MAX;
        for (x, &cx) in cost[..=lim].iter().enumerate() {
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
            windows: core::array::from_fn(|k| {
                let w = &self.windows[k];
                WindowCaps {
                    l0: w.live.l0.capacity(),
                    l1: w.live.l1.capacity(),
                    l2: w.live.l2.capacity(),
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
    l0: usize,
    l1: usize,
    l2: usize,
    len: usize,
    dis: usize,
}

#[cfg(test)]
#[derive(Debug, Eq, PartialEq)]
pub(crate) struct ScratchCaps {
    sa: usize,
    rank: usize,
    windows: [WindowCaps; WINDOW_CNT],
    cost: usize,
    arr: usize,
    rep_at: usize,
    block_tokens: usize,
}

/// Longest common prefix of `a` and `b` up to `max_len`, using 32-byte `LcpKernel` chunks.
#[inline(always)]
pub(crate) fn lcp_long<K: LcpKernel>(kernel: &K, a: &[u8], b: &[u8], max_len: usize) -> usize {
    let mut i = 0usize;
    while i + 32 <= max_len {
        let av: &[u8; 32] = a[i..i + 32].try_into().unwrap();
        let bv: &[u8; 32] = b[i..i + 32].try_into().unwrap();
        let len = kernel.lcp32(av, bv);
        i += len;
        if len < 32 {
            return i;
        }
    }
    while i < max_len && a[i] == b[i] {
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

    let book = match codebook {
        HeavyCodebook::S => &BOOK_S,
        HeavyCodebook::A => &BOOK_A,
    };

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
            scratch.find_block_matches(src, span, book.has_window, &kernel);
            scratch.parse_block(src, span, book, rep, &kernel);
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
