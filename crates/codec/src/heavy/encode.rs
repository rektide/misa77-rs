//! Level-6 Heavy encoder (`heavy_optimal`) match finder and reusable scratch workspace,
//! ported from upstream `src/compressor_zoo/heavy_optimal_cimpl.h` under `#![forbid(unsafe_code)]`.

use alloc::vec::Vec;

use crate::{
    codebook::{HEAVY_MAX_SMALL_LEN, HeavyKind},
    heavy::decode::{LITERAL_SUFFIX_MIN, MIN_DIS},
    light::encode::{LcpKernel, ScalarLcp},
    suffix::SaisScratch,
    wire::HeavyCodebook,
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
const CARRY_MAX: usize = 1 << 16;
const REUSE_MIN: usize = 1024;

const _: () = {
    assert!(SEGMENT_SIZE.is_multiple_of(BLOCK_SIZE));
    assert!(FAR_WINDOW <= HeavyKind::F.max_dis());
};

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
    #[allow(dead_code)]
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
    /// Per block position: longest match length in this window (capped at `32`, or `0` if `< 2`).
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
/// Retains SA-IS buffers, suffix/rank arrays, and per-distance-class match buffers
/// across calls so steady-state [`crate::Encoder`] loops avoid per-call reallocation.
#[derive(Debug)]
pub struct HeavyEncodeScratch {
    #[allow(dead_code)]
    pub(crate) sais: SaisScratch,
    pub(crate) sa: Vec<i32>,
    pub(crate) rank: Vec<i32>,
    pub(crate) windows: [WindowState; WINDOW_CNT],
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
        }
    }

    /// Build the suffix array and inverse rank over `[seg0, se)` (where `seg0 = ss.saturating_sub(history)`)
    /// and initialize each active window's live rank bitset at segment start `ss`.
    ///
    /// Returns `seg0`.
    #[allow(dead_code)]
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
    #[allow(dead_code)]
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

    /// Scalar entry point to find matches for a single block (used in tests and scalar paths).
    #[allow(dead_code)]
    pub(crate) fn find_block_matches_scalar(
        &mut self,
        src: &[u8],
        span: BlockSpan,
        has_window: [bool; WINDOW_CNT],
    ) {
        self.find_block_matches(src, span, has_window, &ScalarLcp);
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

/// Helper verifying the match-end limit for a non-small Heavy input (`src.len() > 32`).
#[inline(always)]
#[allow(dead_code)]
pub(crate) fn match_end_limit_for(src_len: usize) -> usize {
    src_len.saturating_sub(LITERAL_SUFFIX_MIN)
}

#[cfg(test)]
mod tests {
    use alloc::{vec, vec::Vec};

    use super::*;
    use crate::fixtures;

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
    fn finder_matches_exhaustive_oracle_on_small_input() {
        // Test exact match-length optimality (when carry reuse is not active) against a brute-force oracle.
        let src = fixtures::edge_payload(512, 0xCAFE_0123);
        let match_end_limit = match_end_limit_for(src.len());
        let has_window = active_windows(HeavyCodebook::A);
        let mut scratch = HeavyEncodeScratch::new();
        let seg0 = scratch.prepare_segment(&src, 0, src.len(), has_window, history_for(HeavyCodebook::A));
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
        // Place three distinct 32-byte motifs at exact distances:
        // - S range: dist = 100 (<= 288)
        // - N range: dist = 1000 (> 288, <= 65_568)
        // - F range: dist = 100_000 (> 65_568, <= 1 MiB)
        let total = 110_000usize;
        let mut src: Vec<u8> = (0..total).map(|i| ((i * 131 + (i >> 7) * 17) & 0xff) as u8).collect();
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

        let match_end_limit = match_end_limit_for(src.len());
        let has_window = active_windows(HeavyCodebook::A);
        let mut scratch = HeavyEncodeScratch::new();
        let seg0 = scratch.prepare_segment(&src, 0, src.len(), has_window, history_for(HeavyCodebook::A));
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

        // At pos_f: F window (0) finds full 32B at dist=100_000; N (1) and S (2) cannot reach it.
        assert_eq!(scratch.windows[0].len[pos_f], 32);
        assert_eq!(scratch.windows[0].dis[pos_f], 100_000);
        assert!(scratch.windows[1].len[pos_f] < 32);
        assert!(scratch.windows[2].len[pos_f] < 32);

        // At pos_n: F (0) and N (1) find full 32B at dist=1_000; S (2) cannot reach it.
        assert_eq!(scratch.windows[0].len[pos_n], 32);
        assert_eq!(scratch.windows[0].dis[pos_n], 1_000);
        assert_eq!(scratch.windows[1].len[pos_n], 32);
        assert_eq!(scratch.windows[1].dis[pos_n], 1_000);
        assert!(scratch.windows[2].len[pos_n] < 32);

        // At pos_s: all three windows find 32B at dist=100.
        for w in &scratch.windows {
            assert_eq!(w.len[pos_s], 32);
            assert_eq!(w.dis[pos_s], 100);
        }
    }

    #[test]
    fn finder_multi_block_multi_segment_and_zero_reallocation_scratch_reuse() {
        // Test across repetitive, mixed, small, and >1 MiB multi-segment inputs.
        let mut big = fixtures::mixed1m();
        // Append 128 KiB so we cross the 1 MiB SEGMENT_SIZE boundary into segment 2 (with 1 MiB history!).
        let tail = fixtures::edge_payload(131_072, 0x9988_7766);
        big.extend_from_slice(&tail);

        let inputs: Vec<(&str, Vec<u8>, HeavyCodebook)> = vec![
            ("big_mixed_1152k", big, HeavyCodebook::A),
            ("rep1m", fixtures::rep1m(), HeavyCodebook::A),
            ("walk64k", fixtures::walk64k(), HeavyCodebook::S),
            ("ramp256", fixtures::ramp256(), HeavyCodebook::S),
        ];

        let mut scratch = HeavyEncodeScratch::new();

        // Warm scratch on the largest input (crosses segment boundary -> peaks sa/rank at 1 MiB + 128 KiB).
        {
            let (_, ref src, cb) = inputs[0];
            let has_window = active_windows(cb);
            let history = history_for(cb);
            let match_end_limit = match_end_limit_for(src.len());
            let mut ss = 0usize;
            while ss < src.len() {
                let se = (ss + SEGMENT_SIZE).min(src.len());
                let seg0 = scratch.prepare_segment(src, ss, se, has_window, history);
                let mut bs = ss;
                while bs < se {
                    let be = (bs + BLOCK_SIZE).min(se);
                    scratch.find_block_matches_scalar(
                        src,
                        BlockSpan {
                            seg0,
                            ss,
                            bs,
                            be,
                            match_end_limit,
                        },
                        has_window,
                    );
                    assert_block_matches_valid(src, bs, be, match_end_limit, has_window, &scratch);
                    bs += BLOCK_SIZE;
                }
                ss += SEGMENT_SIZE;
            }
        }

        let warmed_caps = scratch.capacities();

        // Run all smaller & equal inputs again and assert ZERO heap reallocations (capacities unchanged).
        for &(name, ref src, cb) in &inputs {
            let has_window = active_windows(cb);
            let history = history_for(cb);
            let match_end_limit = match_end_limit_for(src.len());
            let mut ss = 0usize;
            while ss < src.len() {
                let se = (ss + SEGMENT_SIZE).min(src.len());
                let seg0 = scratch.prepare_segment(src, ss, se, has_window, history);
                let mut bs = ss;
                while bs < se {
                    let be = (bs + BLOCK_SIZE).min(se);
                    scratch.find_block_matches_scalar(
                        src,
                        BlockSpan {
                            seg0,
                            ss,
                            bs,
                            be,
                            match_end_limit,
                        },
                        has_window,
                    );
                    assert_block_matches_valid(src, bs, be, match_end_limit, has_window, &scratch);
                    bs += BLOCK_SIZE;
                }
                ss += SEGMENT_SIZE;
            }
            assert_eq!(
                scratch.capacities(),
                warmed_caps,
                "unexpected scratch reallocation while processing {name}"
            );
        }
    }

    #[test]
    fn finder_reuses_long_carry_on_highly_repetitive_data() {
        // 8 KiB of repeating 64-byte ramp triggers carry >= REUSE_MIN (1024).
        let mut src = Vec::with_capacity(8192);
        for _ in 0..128 {
            for b in 0..64u8 {
                src.push(b);
            }
        }
        let match_end_limit = match_end_limit_for(src.len());
        let has_window = active_windows(HeavyCodebook::S);
        let mut scratch = HeavyEncodeScratch::new();
        let seg0 = scratch.prepare_segment(&src, 0, src.len(), has_window, history_for(HeavyCodebook::S));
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

        // From position 64 up to hard - 32, both N and S windows must find full 32B matches at dist=64.
        for p in 64..(match_end_limit - SHORT_LEN) {
            assert_eq!(scratch.windows[1].len[p], 32, "N window len at p={p}");
            assert_eq!(scratch.windows[1].dis[p], 64, "N window dis at p={p}");
            assert_eq!(scratch.windows[2].len[p], 32, "S window len at p={p}");
            assert_eq!(scratch.windows[2].dis[p], 64, "S window dis at p={p}");
        }
    }
}
