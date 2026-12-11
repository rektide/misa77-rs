//! Safe `#![no_std]` + `alloc` SA-IS suffix array construction, ported faithfully
//! from upstream `src/suffix/sais.h` under `#![forbid(unsafe_code)]`.
//!
//! Designed to be reused across blocks and calls by both Light L5 (`light_optimal`)
//! and Heavy L6 (`heavy_optimal`) with zero per-block heap reallocation once warmed.
//!
//! # Upstream Compatibility
//!
//! Produces identical suffix arrays and inverse rank arrays to upstream `sais_chan`
//! (`8abad1d`). Intentional implementation divergences:
//! - Specializes the top-level byte pass directly on `&[u8]` with compact `u16`
//!   `(byte << 1) | type` storage (`st16`) and stack `[u32; 257]` bucket cursors
//!   (upstream widens `uint8_t` inputs into `std::vector<int32_t> s32` and uses
//!   32-bit `st_pool` entries at every level).
//! - Omits upstream's `__builtin_prefetch` (`pd = 64`, `pd2 = 5`) hints to uphold
//!   `#![forbid(unsafe_code)]` and `#![no_std]`.

use alloc::vec::Vec;

const EMPTY: i32 = -1;

/// Reusable scratch buffers for linear-time SA-IS suffix array construction.
#[derive(Debug, Default)]
pub struct SaisScratch {
    /// Compact top-level `(byte << 1) | type` array (`u16` halves cache footprint vs `u32`).
    st16: Vec<u16>,
    /// Disjoint recursion pool of packed `(symbol << 1) | type` entries (`1 = S`, `0 = L`).
    st_pool: Vec<u32>,
    /// Disjoint recursion pool of bucket prefix sums (`k + 1` entries per level).
    cnt_pool: Vec<u32>,
    /// Disjoint recursion pool of LMS positions (`n / 2 + 1` entries per level).
    lms_pool: Vec<u32>,
    /// Temporary LMS substring name table (`(n + 1) / 2` entries).
    nm: Vec<i32>,
    /// Shared per-symbol bucket write cursors for recursive levels.
    bkt: Vec<u32>,
}

impl SaisScratch {
    /// Allocate an empty reusable SA-IS workspace.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            st16: Vec::new(),
            st_pool: Vec::new(),
            cnt_pool: Vec::new(),
            lms_pool: Vec::new(),
            nm: Vec::new(),
            bkt: Vec::new(),
        }
    }

    /// Build the suffix array `sa[0..src.len()]` of `src`.
    ///
    /// Specializes the top-level byte pass directly on `src: &[u8]` with a compact
    /// `u16` `(byte << 1) | type` array and stack `[u32; 257]` bucket cursors, avoiding
    /// input widening and halving random-access `st` cache pressure during induction.
    ///
    /// Panics if `sa.len() < src.len()` or `src.len() > i32::MAX as usize`.
    pub fn build_sa(&mut self, src: &[u8], sa: &mut [i32]) {
        let n = src.len();
        assert!(sa.len() >= n, "sa slice shorter than input");
        assert!(n <= i32::MAX as usize, "input exceeds i32 suffix index range");
        if n == 0 {
            return;
        }
        if n == 1 {
            sa[0] = 0;
            return;
        }

        let lms_end = n / 2 + 1;
        let nm_need = n.div_ceil(2);
        if self.st16.len() < n {
            self.st16.resize(n, 0);
        }
        if self.lms_pool.len() < lms_end {
            self.lms_pool.resize(lms_end, 0);
        }
        if self.nm.len() < nm_need {
            self.nm.resize(nm_need, 0);
        }

        // Classify L/S types, compute byte frequencies, and collect LMS indices in reverse text order.
        let mut cnt = [0u32; 257];
        let lcnt = {
            let st = &mut self.st16[..n];
            let lms = &mut self.lms_pool[..lms_end];

            let mut next_b = src[n - 1];
            st[n - 1] = u16::from(next_b) << 1;
            cnt[usize::from(next_b)] += 1;

            let mut lcnt = 0usize;
            let mut t = 0u16;
            for i in (0..n - 1).rev() {
                let b = src[i];
                cnt[usize::from(b)] += 1;

                let tn = t;
                t = if b < next_b {
                    1
                } else if b > next_b {
                    0
                } else {
                    t
                };
                next_b = b;
                st[i] = (u16::from(b) << 1) | t;

                // i + 1 is LMS iff type[i + 1] == S (1) and type[i] == L (0).
                lms[lcnt] = (i + 1) as u32;
                lcnt += usize::from(tn & (t ^ 1));
            }

            let mut acc = 0u32;
            for c in &mut cnt {
                let x = *c;
                *c = acc;
                acc += x;
            }
            lcnt
        };

        // Stage 1: induce and sort LMS substrings.
        let sa = &mut sa[..n];
        sa.fill(EMPTY);
        if lcnt == 0 {
            induce_u16(&self.st16[..n], &cnt, sa);
            return;
        }

        {
            let st = &self.st16[..n];
            let lms = &self.lms_pool[..lcnt];
            let mut bk = cnt;
            for &pos_u32 in lms {
                let sym_next = ((st[pos_u32 as usize] >> 1) as usize & 255) + 1;
                bk[sym_next] -= 1;
                sa[bk[sym_next] as usize] = pos_u32 as i32;
            }
            induce_u16(st, &cnt, sa);
        }

        // Compact sorted LMS positions into `sa[0..lcnt]`.
        {
            let st = &self.st16[..n];
            let mut w = 0usize;
            for i in 0..n {
                let j = sa[i];
                if j > 0 {
                    let ju = j as usize;
                    if (st[ju] & 1) != 0 && (st[ju - 1] & 1) == 0 {
                        sa[w] = j;
                        w += 1;
                    }
                }
            }
            debug_assert_eq!(w, lcnt);
        }

        // Assign lexicographic names to sorted LMS substrings.
        let label = {
            let st = &self.st16[..n];
            let names = &mut self.nm[..nm_need];
            let mut prev = sa[0] as usize;
            let mut label = 1usize;
            names[prev >> 1] = 0;

            for &cur_i32 in &sa[1..lcnt] {
                let cur = cur_i32 as usize;
                let mut eq = true;
                let mut d = 0usize;
                loop {
                    let px = prev + d;
                    let qx = cur + d;
                    if px == n || qx == n || st[px] != st[qx] {
                        eq = false;
                        break;
                    }
                    if d > 0 {
                        let pe = (st[px] & 1) != 0 && (st[px - 1] & 1) == 0;
                        let qe = (st[qx] & 1) != 0 && (st[qx - 1] & 1) == 0;
                        if pe && qe {
                            break;
                        }
                        if pe != qe {
                            eq = false;
                            break;
                        }
                    }
                    d += 1;
                }
                if !eq {
                    label += 1;
                }
                names[cur >> 1] = (label - 1) as i32;
                prev = cur;
            }
            label
        };

        // Build the reduced string in `sa[n - lcnt..n]` in text order (`lms` reversed).
        {
            let lms = &self.lms_pool[..lcnt];
            let names = &self.nm[..nm_need];
            let rs = &mut sa[n - lcnt..n];
            for i in 0..lcnt {
                rs[i] = names[(lms[lcnt - 1 - i] as usize) >> 1];
            }
        }

        // Recursively sort LMS suffixes (or invert directly if all names are unique).
        if label < lcnt {
            let (sa_head, rs_tail) = sa.split_at_mut(n - lcnt);
            self.core(rs_tail, &mut sa_head[..lcnt], label, 0, 0, lms_end);
        } else {
            let (sa_head, rs_tail) = sa.split_at_mut(n - lcnt);
            for (i, &name) in rs_tail.iter().enumerate() {
                sa_head[name as usize] = i as i32;
            }
        }

        // Stage 2: place LMS suffixes in exact sorted order and run final induction.
        sa[lcnt..n].fill(EMPTY);
        let st = &self.st16[..n];
        let lms = &self.lms_pool[..lcnt];
        let mut bk = cnt;

        for i in (0..lcnt).rev() {
            let lms_rank = sa[i] as usize;
            let j = lms[lcnt - 1 - lms_rank] as usize;
            sa[i] = EMPTY;
            let sym_next = ((st[j] >> 1) as usize & 255) + 1;
            bk[sym_next] -= 1;
            sa[bk[sym_next] as usize] = j as i32;
        }
        induce_u16(st, &cnt, sa);
    }

    /// Build both the suffix array `sa[0..src.len()]` and its inverse permutation
    /// `rank[0..src.len()]` (`rank[sa[i]] == i`).
    pub fn build_sa_and_rank(&mut self, src: &[u8], sa: &mut [i32], rank: &mut [i32]) {
        let n = src.len();
        assert!(rank.len() >= n, "rank slice shorter than input");
        self.build_sa(src, sa);
        for (i, &s) in sa[..n].iter().enumerate() {
            rank[s as usize] = i as i32;
        }
    }

    fn core(
        &mut self,
        s: &[i32],
        sa: &mut [i32],
        k: usize,
        st_off: usize,
        cnt_off: usize,
        lms_off: usize,
    ) {
        let n = s.len();
        if n == 0 {
            return;
        }
        if n == 1 {
            sa[0] = 0;
            return;
        }

        let st_end = st_off + n;
        let cnt_end = cnt_off + k + 1;
        let lms_end = lms_off + n / 2 + 1;
        if self.st_pool.len() < st_end {
            self.st_pool.resize(st_end, 0);
        }
        if self.cnt_pool.len() < cnt_end {
            self.cnt_pool.resize(cnt_end, 0);
        }
        if self.lms_pool.len() < lms_end {
            self.lms_pool.resize(lms_end, 0);
        }
        if self.bkt.len() < k + 1 {
            self.bkt.resize(k + 1, 0);
        }
        let nm_need = n.div_ceil(2);
        if self.nm.len() < nm_need {
            self.nm.resize(nm_need, 0);
        }

        // Classify L/S types, compute bucket prefix sums, and collect LMS indices (in reverse text order).
        let lcnt = {
            let st = &mut self.st_pool[st_off..st_end];
            let cnt = &mut self.cnt_pool[cnt_off..cnt_end];
            let lms = &mut self.lms_pool[lms_off..lms_end];

            cnt.fill(0);
            let last_sym = s[n - 1] as usize;
            st[n - 1] = (last_sym as u32) << 1;
            cnt[last_sym] += 1;

            let mut lcnt = 0usize;
            let mut t = 0u32;
            for i in (0..n - 1).rev() {
                let si = s[i];
                let sym = si as usize;
                cnt[sym] += 1;

                let tn = t;
                let si1 = s[i + 1];
                t = if si < si1 {
                    1
                } else if si > si1 {
                    0
                } else {
                    t
                };
                st[i] = ((sym as u32) << 1) | t;

                // i + 1 is LMS iff type[i + 1] == S (1) and type[i] == L (0).
                lms[lcnt] = (i + 1) as u32;
                lcnt += (tn & (t ^ 1)) as usize;
            }

            let mut acc = 0u32;
            for c in cnt.iter_mut() {
                let x = *c;
                *c = acc;
                acc += x;
            }
            lcnt
        };

        // Stage 1: induce and sort LMS substrings.
        sa.fill(EMPTY);
        if lcnt == 0 {
            induce(
                &self.st_pool[st_off..st_end],
                &self.cnt_pool[cnt_off..cnt_end],
                &mut self.bkt[..k + 1],
                sa,
            );
            return;
        }

        {
            let st = &self.st_pool[st_off..st_end];
            let cnt = &self.cnt_pool[cnt_off..cnt_end];
            let lms = &self.lms_pool[lms_off..lms_end];
            let bk = &mut self.bkt[..k + 1];
            bk.copy_from_slice(cnt);
            for &pos_u32 in &lms[..lcnt] {
                let sym_next = (st[pos_u32 as usize] >> 1) as usize + 1;
                bk[sym_next] -= 1;
                sa[bk[sym_next] as usize] = pos_u32 as i32;
            }
            induce(st, cnt, bk, sa);
        }

        // Compact sorted LMS positions into `sa[0..lcnt]`.
        {
            let st = &self.st_pool[st_off..st_end];
            let mut w = 0usize;
            for i in 0..n {
                let j = sa[i];
                if j > 0 {
                    let ju = j as usize;
                    if (st[ju] & 1) != 0 && (st[ju - 1] & 1) == 0 {
                        sa[w] = j;
                        w += 1;
                    }
                }
            }
            debug_assert_eq!(w, lcnt);
        }

        // Assign lexicographic names to sorted LMS substrings.
        let label = {
            let st = &self.st_pool[st_off..st_end];
            let names = &mut self.nm[..nm_need];
            let mut prev = sa[0] as usize;
            let mut label = 1usize;
            names[prev >> 1] = 0;

            for &cur_i32 in &sa[1..lcnt] {
                let cur = cur_i32 as usize;
                let mut eq = true;
                let mut d = 0usize;
                loop {
                    let px = prev + d;
                    let qx = cur + d;
                    if px == n || qx == n || st[px] != st[qx] {
                        eq = false;
                        break;
                    }
                    if d > 0 {
                        let pe = (st[px] & 1) != 0 && (st[px - 1] & 1) == 0;
                        let qe = (st[qx] & 1) != 0 && (st[qx - 1] & 1) == 0;
                        if pe && qe {
                            break;
                        }
                        if pe != qe {
                            eq = false;
                            break;
                        }
                    }
                    d += 1;
                }
                if !eq {
                    label += 1;
                }
                names[cur >> 1] = (label - 1) as i32;
                prev = cur;
            }
            label
        };

        // Build the reduced string in `sa[n - lcnt..n]` in text order (`lms` reversed).
        {
            let lms = &self.lms_pool[lms_off..lms_end];
            let names = &self.nm[..nm_need];
            let rs = &mut sa[n - lcnt..n];
            for i in 0..lcnt {
                rs[i] = names[(lms[lcnt - 1 - i] as usize) >> 1];
            }
        }

        // Recursively sort LMS suffixes (or invert directly if all names are unique).
        if label < lcnt {
            let (sa_head, rs_tail) = sa.split_at_mut(n - lcnt);
            self.core(
                rs_tail,
                &mut sa_head[..lcnt],
                label,
                st_end,
                cnt_end,
                lms_end,
            );
        } else {
            let (sa_head, rs_tail) = sa.split_at_mut(n - lcnt);
            for (i, &name) in rs_tail.iter().enumerate() {
                sa_head[name as usize] = i as i32;
            }
        }

        // Stage 2: place LMS suffixes in exact sorted order and run final induction.
        sa[lcnt..n].fill(EMPTY);
        let st = &self.st_pool[st_off..st_end];
        let cnt = &self.cnt_pool[cnt_off..cnt_end];
        let lms = &self.lms_pool[lms_off..lms_end];
        let bk = &mut self.bkt[..k + 1];
        bk.copy_from_slice(cnt);

        for i in (0..lcnt).rev() {
            let lms_rank = sa[i] as usize;
            let j = lms[lcnt - 1 - lms_rank] as usize;
            sa[i] = EMPTY;
            let sym_next = (st[j] >> 1) as usize + 1;
            bk[sym_next] -= 1;
            sa[bk[sym_next] as usize] = j as i32;
        }
        induce(st, cnt, bk, sa);
    }
}

/// Top-level byte-alphabet induced sorting pass with compact `u16` `st` and stack cursors.
#[inline]
fn induce_u16(st: &[u16], cnt: &[u32; 257], sa: &mut [i32]) {
    let n = sa.len();
    assert_eq!(st.len(), n);

    // Induce L-type suffixes from left to right.
    let mut bk = *cnt;
    let last_sym = (st[n - 1] >> 1) as usize & 255;
    let p = bk[last_sym] as usize;
    bk[last_sym] += 1;
    sa[p] = (n - 1) as i32;

    for i in 0..n {
        let j = sa[i];
        if j > 0 {
            let jm1 = (j - 1) as usize;
            let v = st[jm1];
            if (v & 1) == 0 {
                let sym = (v >> 1) as usize & 255;
                let dst = bk[sym] as usize;
                bk[sym] += 1;
                sa[dst] = j - 1;
            }
        }
    }

    // Induce S-type suffixes from right to left.
    bk = *cnt;
    for i in (0..n).rev() {
        let j = sa[i];
        if j > 0 {
            let jm1 = (j - 1) as usize;
            let v = st[jm1];
            if (v & 1) != 0 {
                let sym_next = ((v >> 1) as usize & 255) + 1;
                bk[sym_next] -= 1;
                let dst = bk[sym_next] as usize;
                sa[dst] = j - 1;
            }
        }
    }
}

/// Induced sorting pass (L-type left-to-right, then S-type right-to-left).
#[inline]
fn induce(st: &[u32], cnt: &[u32], bk: &mut [u32], sa: &mut [i32]) {
    let n = sa.len();
    // Induce L-type suffixes from left to right.
    bk.copy_from_slice(cnt);
    let last_sym = (st[n - 1] >> 1) as usize;
    let p = bk[last_sym] as usize;
    bk[last_sym] += 1;
    sa[p] = (n - 1) as i32;

    for i in 0..n {
        let j = sa[i];
        if j > 0 {
            let jm1 = (j - 1) as usize;
            let v = st[jm1];
            if (v & 1) == 0 {
                let sym = (v >> 1) as usize;
                let dst = bk[sym] as usize;
                bk[sym] += 1;
                sa[dst] = j - 1;
            }
        }
    }

    // Induce S-type suffixes from right to left.
    bk.copy_from_slice(cnt);
    for i in (0..n).rev() {
        let j = sa[i];
        if j > 0 {
            let jm1 = (j - 1) as usize;
            let v = st[jm1];
            if (v & 1) != 0 {
                let sym_next = (v >> 1) as usize + 1;
                bk[sym_next] -= 1;
                let dst = bk[sym_next] as usize;
                sa[dst] = j - 1;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use alloc::{vec, vec::Vec};

    use super::*;

    fn verify_sa_and_rank(s: &[u8], sa: &[i32], rank: &[i32]) {
        let n = s.len();
        assert_eq!(sa.len(), n);
        assert_eq!(rank.len(), n);
        let mut seen = vec![false; n];
        for (i, &pos) in sa.iter().enumerate() {
            assert!(pos >= 0 && (pos as usize) < n, "sa[{i}]={pos} out of range");
            let u = pos as usize;
            assert!(!seen[u], "duplicate suffix position {u}");
            seen[u] = true;
            assert_eq!(rank[u], i as i32, "rank[{u}] != {i}");
        }
        for i in 1..n {
            let a = &s[sa[i - 1] as usize..];
            let b = &s[sa[i] as usize..];
            assert!(
                a < b,
                "suffix order violated at rank {i}: sa[{}]={:?} >= sa[{}]={:?}",
                i - 1,
                sa[i - 1],
                i,
                sa[i]
            );
        }
    }

    #[test]
    fn sais_empty_tiny_and_classic_strings() {
        let mut scratch = SaisScratch::new();
        let cases: &[&[u8]] = &[
            b"",
            b"a",
            b"aa",
            b"ab",
            b"ba",
            b"aaa",
            b"aba",
            b"bab",
            b"banana",
            b"mississippi",
            b"mmiissiissiippii",
            b"abababababababab",
            b"aaaaaaaaaaaaaaaaaaaaaaaa",
            b"\x00\xff\x00\xff\x00\x00\xff\xff",
        ];
        for &s in cases {
            let mut sa = vec![0i32; s.len()];
            let mut rank = vec![0i32; s.len()];
            scratch.build_sa_and_rank(s, &mut sa, &mut rank);
            verify_sa_and_rank(s, &sa, &rank);
        }
    }

    #[test]
    fn sais_fibonacci_and_de_bruijn_stress_deep_recursion() {
        let mut scratch = SaisScratch::new();
        // Fibonacci word: deeply nested repeated LMS substrings.
        let mut a: Vec<u8> = b"a".to_vec();
        let mut b: Vec<u8> = b"ab".to_vec();
        while b.len() < 4096 {
            let mut next = b.clone();
            next.extend_from_slice(&a);
            a = b;
            b = next;
        }
        let mut sa = vec![0i32; b.len()];
        let mut rank = vec![0i32; b.len()];
        scratch.build_sa_and_rank(&b, &mut sa, &mut rank);
        verify_sa_and_rank(&b, &sa, &rank);

        // Thue-Morse word: cube-free binary string with deep recursion.
        let mut tm = Vec::with_capacity(4096);
        for i in 0u32..4096 {
            tm.push((i.count_ones() & 1) as u8);
        }
        let mut sa_tm = vec![0i32; tm.len()];
        let mut rank_tm = vec![0i32; tm.len()];
        scratch.build_sa_and_rank(&tm, &mut sa_tm, &mut rank_tm);
        verify_sa_and_rank(&tm, &sa_tm, &rank_tm);
    }

    #[test]
    fn sais_random_and_reused_scratch_large_to_small() {
        let mut scratch = SaisScratch::new();
        let mut state = 0xDEAD_BEEF_CAFE_BABEu64;
        let mut next_byte = || -> u8 {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            (state >> 24) as u8
        };

        for &(len, mask) in &[
            (2000usize, 0x01u8),
            (1500, 0x03),
            (1024, 0x0F),
            (2048, 0xFF),
            (63, 0x03),
            (7, 0x01),
            (1, 0xFF),
        ] {
            let data: Vec<u8> = (0..len).map(|_| next_byte() & mask).collect();
            let mut sa = vec![0i32; len];
            let mut rank = vec![0i32; len];
            scratch.build_sa_and_rank(&data, &mut sa, &mut rank);
            verify_sa_and_rank(&data, &sa, &rank);
        }
    }
}
