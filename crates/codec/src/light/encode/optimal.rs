//! Level-5 Light encoder (`light_optimal`), ported faithfully from upstream
//! `src/compressor_zoo/light_optimal_cimpl.h` under `#![forbid(unsafe_code)]`.
//!
//! # Upstream Compatibility
//!
//! Produces **100% byte-for-byte identical** Light streams to upstream `light_optimal_cimpl`
//! (`8abad1d`), including identical 384 KiB parse blocks (`3 << 17`), 3-level 64-way
//! `LiveSet` window tracking, and DP tie-breaking.
//!
//! Implementation divergence: delegates suffix-array construction to the reusable
//! `#![no_std]` + `alloc` [`SaisScratch`] (with a compact `u16` top-level byte pass)
//! stored inside [`EncodeScratch`] instead of upstream's per-call `sais_chan` with
//! widened `int32_t` input and `__builtin_prefetch`.

use alloc::vec::Vec;

use crate::{
    error::Error,
    light::{
        decode::{LITERAL_SUFFIX_MIN, MAX_DIS, MAX_MATCH_LEN, MIN_DIS, MIN_MATCH_LEN},
        encode::{EncodeScratch, LcpKernel, ScalarLcp},
        writer::{LightWriter, write_small},
    },
    suffix::SaisScratch,
    wire::{LIGHT_SMALL_LIM, MAX_SRC_SIZE},
};

/// 384 KiB parse blocks (matches upstream `light_optimal_detail::block_size`).
const BLOCK_SIZE: usize = 3 << 17;
/// Lookahead pad past block end so matches near the seam match accurately.
const PAD_LEN: usize = MAX_MATCH_LEN + 1;
const LIT_LIM: usize = 7;
const DIS_LIM: usize = 1 << 16;
const DP_INF: u64 = u64::MAX;

#[inline(always)]
const fn lit_extras(run: usize) -> u64 {
    if run < LIT_LIM {
        0
    } else {
        1 + ((run - LIT_LIM) / 255) as u64
    }
}

/// 3-level 64-way hierarchical bitset tracking which suffix-array ranks are
/// currently inside the active distance window `[p - MAX_DIS, p - MIN_DIS]`.
#[derive(Debug, Default)]
struct LiveSet {
    l0: Vec<u64>,
    l1: Vec<u64>,
    l2: Vec<u64>,
}

impl LiveSet {
    fn build(&mut self, sa: &[i32], m: usize, lim: u32) {
        let l0_len = m.div_ceil(64);
        let l1_len = l0_len.div_ceil(64);
        let l2_len = l1_len.div_ceil(64);

        self.l0.clear();
        self.l0.resize(l0_len, 0);
        self.l1.clear();
        self.l1.resize(l1_len, 0);
        self.l2.clear();
        self.l2.resize(l2_len, 0);

        for (w, word) in self.l0.iter_mut().enumerate() {
            let base = w << 6;
            let top = 64.min(m - base);
            let mut bits = 0u64;
            for j in 0..top {
                if (sa[base + j] as u32) < lim {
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
    fn set(&mut self, i: usize) {
        self.l0[i >> 6] |= 1u64 << (i & 63);
        self.l1[i >> 12] |= 1u64 << ((i >> 6) & 63);
        self.l2[i >> 18] |= 1u64 << ((i >> 12) & 63);
    }

    #[inline(always)]
    fn clear(&mut self, i: usize) {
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
    fn prev(&self, i: usize) -> Option<usize> {
        let w = i >> 6;
        let mask = (1u64 << (i & 63)) - 1;
        let v = self.l0[w] & mask;
        if v != 0 {
            return Some((w << 6) + 63 - (v.leading_zeros() as usize));
        }

        let w1 = w >> 6;
        let m1 = (1u64 << (w & 63)) - 1;
        let v1 = self.l1[w1] & m1;
        if v1 != 0 {
            let w0 = (w1 << 6) + 63 - (v1.leading_zeros() as usize);
            return Some((w0 << 6) + 63 - (self.l0[w0].leading_zeros() as usize));
        }

        let w2 = w1 >> 6;
        let m2 = (1u64 << (w1 & 63)) - 1;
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
    fn next(&self, i: usize) -> Option<usize> {
        let w = i >> 6;
        let mask = (u64::MAX << (i & 63)) << 1;
        let v = self.l0[w] & mask;
        if v != 0 {
            return Some((w << 6) + (v.trailing_zeros() as usize));
        }

        let w1 = w >> 6;
        let m1 = (u64::MAX << (w & 63)) << 1;
        let v1 = self.l1[w1] & m1;
        if v1 != 0 {
            let w0 = (w1 << 6) + (v1.trailing_zeros() as usize);
            return Some((w0 << 6) + (self.l0[w0].trailing_zeros() as usize));
        }

        let w2 = w1 >> 6;
        let m2 = (u64::MAX << (w1 & 63)) << 1;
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

#[derive(Copy, Clone, Debug, Default)]
struct Arrival {
    dis: u32,
    len: u32,
    lit_run: usize,
}

#[derive(Copy, Clone, Debug)]
struct TokenRec {
    match_start: usize,
    len: usize,
    dis: usize,
}

/// Reusable per-block state for Level-5 (`light_optimal`), owned lazily inside [`EncodeScratch`].
#[derive(Debug, Default)]
pub(crate) struct OptimalScratch {
    sais: SaisScratch,
    sa: Vec<i32>,
    rank: Vec<i32>,
    live: LiveSet,
    max_len: Vec<u8>,
    match_dis: Vec<u32>,
    dp: Vec<u64>,
    arr: Vec<Arrival>,
    block_tokens: Vec<TokenRec>,
}

#[inline(always)]
fn lcp_long<K: LcpKernel>(kernel: &K, a: &[u8], b: &[u8], max_len: usize) -> usize {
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

/// Encode `src` into `dst` at Level 5 (`light_optimal`), reusing `scratch`.
pub fn encode_l5(src: &[u8], dst: &mut [u8], scratch: &mut EncodeScratch) -> Result<usize, Error> {
    #[cfg(feature = "simd")]
    {
        let level = fearless_simd::Level::new();
        fearless_simd::dispatch!(level, simd => {
            encode_l5_with(src, dst, scratch, super::SimdLcp(simd))
        })
    }
    #[cfg(not(feature = "simd"))]
    {
        encode_l5_scalar(src, dst, scratch)
    }
}

/// Pure scalar Level-5 encoder (semantic reference for scalar vs SIMD byte-identity tests).
pub fn encode_l5_scalar(
    src: &[u8],
    dst: &mut [u8],
    scratch: &mut EncodeScratch,
) -> Result<usize, Error> {
    encode_l5_with(src, dst, scratch, ScalarLcp)
}

#[inline(always)]
fn encode_l5_with<K: LcpKernel>(
    src: &[u8],
    dst: &mut [u8],
    scratch: &mut EncodeScratch,
    kernel: K,
) -> Result<usize, Error> {
    crate::zone!("light.encode");
    let src_len = src.len();
    if (src_len as u64) > MAX_SRC_SIZE {
        return Err(Error::SourceTooLarge(src_len as u64));
    }
    if (src_len as u64) <= LIGHT_SMALL_LIM {
        return write_small(src, dst);
    }

    let mut writer = LightWriter::new(dst, src_len)?;
    let match_end_limit = src_len - LITERAL_SUFFIX_MIN;
    let opt = scratch.prepare_l5();

    let mut lit = 0usize;
    let mut qstar = 0usize;
    let mut qstar_cost = 16u64;

    let mut bs = 0usize;
    while bs < src_len {
        let be = (bs + BLOCK_SIZE).min(src_len);
        let blen = be - bs;

        // 1. Suffix array + inverse rank over [history | block | pad].
        let seg0 = bs.saturating_sub(MAX_DIS);
        let seg_end = src_len.min(be + PAD_LEN);
        let m = seg_end - seg0;
        {
            crate::zone!("light.encode.sais");
            opt.sa.resize(m, 0);
            opt.rank.resize(m, 0);
            opt.sais
                .build_sa_and_rank(&src[seg0..seg_end], &mut opt.sa[..m], &mut opt.rank[..m]);
        }

        // 2. Bounded longest-match discovery via sliding 3-level liveset.
        {
            crate::zone!("light.encode.match");
            opt.max_len.clear();
            opt.max_len.resize(blen, 0);
            opt.match_dis.clear();
            opt.match_dis.resize(blen, 0);

            let hard = be.min(match_end_limit);
            let init_lim = if bs >= MIN_DIS && bs - MIN_DIS >= seg0 {
                (bs - MIN_DIS - seg0 + 1) as u32
            } else {
                0
            };
            opt.live.build(&opt.sa[..m], m, init_lim);

            let mut carry_len = 0usize;
            let mut carry_dis = 0u32;

            for p in bs..be {
                if p >= MIN_DIS && p - MIN_DIS >= seg0 {
                    opt.live.set(opt.rank[p - MIN_DIS - seg0] as usize);
                }
                if p > MAX_DIS && p - MAX_DIS > seg0 {
                    opt.live.clear(opt.rank[p - MAX_DIS - 1 - seg0] as usize);
                }

                if p + MIN_MATCH_LEN > hard {
                    continue;
                }
                let limit = MAX_MATCH_LEN.min(hard - p);

                if carry_len >= limit {
                    opt.max_len[p - bs] = limit as u8;
                    opt.match_dis[p - bs] = carry_dis;
                    carry_len -= 1;
                    continue;
                }

                let r = opt.rank[p - seg0] as usize;
                let mut best = 0usize;
                let mut best_dis = 0u32;

                let prev_q = opt.live.prev(r);
                let next_q = opt.live.next(r);
                if limit == MAX_MATCH_LEN {
                    let query_arr: &[u8; 32] = src[p..p + 32].try_into().unwrap();
                    let query = kernel.load_query(query_arr);
                    if let Some(q) = prev_q {
                        let s = seg0 + (opt.sa[q] as usize);
                        let cand: &[u8; 32] = src[s..s + 32].try_into().unwrap();
                        let l = kernel.lcp32_loaded(query, cand);
                        if l > best {
                            best = l;
                            best_dis = (p - s) as u32;
                        }
                    }
                    if let Some(q) = next_q {
                        let s = seg0 + (opt.sa[q] as usize);
                        let cand: &[u8; 32] = src[s..s + 32].try_into().unwrap();
                        let l = kernel.lcp32_loaded(query, cand);
                        if l > best {
                            best = l;
                            best_dis = (p - s) as u32;
                        }
                    }
                } else {
                    for q in [prev_q, next_q].into_iter().flatten() {
                        let s = seg0 + (opt.sa[q] as usize);
                        let l = lcp_long(&kernel, &src[p..], &src[s..], limit);
                        if l > best {
                            best = l;
                            best_dis = (p - s) as u32;
                        }
                    }
                }

                if best >= MIN_MATCH_LEN {
                    opt.max_len[p - bs] = best as u8;
                    opt.match_dis[p - bs] = best_dis;
                    if best >= limit {
                        let room = src_len - (p + limit);
                        let ext = lcp_long(
                            &kernel,
                            &src[p + limit..],
                            &src[(p - best_dis as usize) + limit..],
                            room.min(DIS_LIM),
                        );
                        carry_len = limit + ext - 1;
                        carry_dis = best_dis;
                    } else {
                        carry_len = best - 1;
                        carry_dis = best_dis;
                    }
                } else {
                    carry_len = carry_len.saturating_sub(1);
                }
            }
        }

        // 3. Exact byte-cost DP over block boundaries [bs, be].
        {
            crate::zone!("light.encode.dp");
            opt.dp.clear();
            opt.dp.resize(blen + 1, DP_INF);
            opt.arr.resize(blen + 1, Arrival::default());

            let mut g_run = bs - qstar;
            let mut g_cost = qstar_cost + (g_run as u64) + lit_extras(g_run);
            let mut g_next = if g_run < LIT_LIM {
                LIT_LIM
            } else {
                g_run + 255 - (g_run - LIT_LIM) % 255
            };
            let dp = &mut opt.dp[..=blen];
            let arr = &mut opt.arr[..=blen];
            let max_len = &opt.max_len[..blen];
            let match_dis = &opt.match_dis[..blen];

            if bs == 0 {
                dp[0] = qstar_cost;
            }

            for i in 0..blen {
                if i > 0 {
                    g_run += 1;
                    if g_run >= g_next {
                        g_cost += 1;
                        g_next = g_run + 255;
                    }
                    g_cost += 1;
                    let di = dp[i];
                    if di <= g_cost {
                        g_cost = di;
                        g_run = 0;
                        g_next = LIT_LIM;
                    }
                }

                let lmax = usize::from(max_len[i]);
                if lmax >= MIN_MATCH_LEN {
                    let c = g_cost + 3;
                    let dis = match_dis[i];
                    let dp_win = &mut dp[i + MIN_MATCH_LEN..=i + lmax];
                    let arr_win = &mut arr[i + MIN_MATCH_LEN..=i + lmax];
                    for (k, (d, a)) in dp_win.iter_mut().zip(arr_win.iter_mut()).enumerate() {
                        if c < *d {
                            *d = c;
                            *a = Arrival {
                                dis,
                                len: (MIN_MATCH_LEN + k) as u32,
                                lit_run: g_run,
                            };
                        }
                    }
                }
            }

            if blen > 0 {
                g_run += 1;
                if g_run >= g_next {
                    g_cost += 1;
                }
                g_cost += 1;
                let di = dp[blen];
                if di <= g_cost {
                    g_cost = di;
                    g_run = 0;
                }
            }

            // 4. Commit at block seam (or global minimum on final block) and backtrack.
            let (commit, commit_cost) = if be < src_len {
                (be - g_run, g_cost - (g_run as u64) - lit_extras(g_run))
            } else {
                let mut best_total = qstar_cost + (src_len - qstar) as u64;
                let mut best_commit = qstar;
                let mut best_cost = qstar_cost;
                for p in bs..=be {
                    let d = opt.dp[p - bs];
                    if d != DP_INF {
                        let cand = d + (src_len - p) as u64;
                        if cand < best_total {
                            best_total = cand;
                            best_commit = p;
                            best_cost = d;
                        }
                    }
                }
                (best_commit, best_cost)
            };

            opt.block_tokens.clear();
            let mut cur = commit;
            while cur > qstar {
                let a = opt.arr[cur - bs];
                let len = a.len as usize;
                debug_assert!(len >= MIN_MATCH_LEN);
                let next = cur - len - a.lit_run;
                debug_assert!(next >= bs || next == qstar);
                opt.block_tokens.push(TokenRec {
                    match_start: cur - len,
                    len,
                    dis: a.dis as usize,
                });
                cur = next;
            }

            for tok in opt.block_tokens.iter().rev() {
                writer.emit_sequence_from(src, lit, tok.match_start, tok.dis, tok.len)?;
                lit = tok.match_start + tok.len;
            }

            qstar = commit;
            qstar_cost = commit_cost;
        }

        bs += BLOCK_SIZE;
    }

    writer.finish(&src[lit..])
}

#[cfg(test)]
mod tests {
    use alloc::vec;

    use super::*;
    use crate::{
        fixtures,
        light::{decode_into, inspect_stream},
        wire::{Format, Header, Level, compress_bound},
    };

    #[test]
    fn roundtrip_standard_fixtures_with_reused_scratch() {
        let mut scratch = EncodeScratch::new();
        for spec in fixtures::STANDARD_FIXTURES {
            let plain = fixtures::generate_named(spec.name).unwrap();
            let bound = compress_bound(plain.len() as u64, Level::L5).unwrap() as usize;
            let mut compressed = vec![0u8; bound];
            let written = encode_l5(&plain, &mut compressed, &mut scratch).unwrap();
            assert!(written <= bound, "{}: {written} > {bound}", spec.name);
            let stream = &compressed[..written];

            let hdr = Header::parse(stream).unwrap();
            assert_eq!(hdr.format, Format::Light);
            assert_eq!(hdr.uncompressed_len as usize, plain.len());
            let stats = inspect_stream(stream).unwrap();
            assert_eq!(stats.uncompressed_len, plain.len());
            assert_eq!(stats.compressed_len, written);

            let mut decoded = vec![0u8; plain.len()];
            assert_eq!(decode_into(stream, &mut decoded), Ok(plain.len()));
            assert_eq!(decoded, plain, "L5 roundtrip mismatch for {}", spec.name);
        }
    }

    #[test]
    fn roundtrip_all_edge_sizes() {
        let mut scratch = EncodeScratch::new();
        for &sz in fixtures::EDGE_SIZES {
            let plain = fixtures::edge_payload(sz, 0x5555_6666);
            let bound = compress_bound(plain.len() as u64, Level::L5).unwrap() as usize;
            let mut compressed = vec![0u8; bound];
            let written = encode_l5(&plain, &mut compressed, &mut scratch).unwrap();
            assert!(written <= bound, "L5 edge {sz}: {written} > {bound}");
            let stream = &compressed[..written];

            let mut decoded = vec![0u8; sz];
            assert_eq!(decode_into(stream, &mut decoded), Ok(sz));
            assert_eq!(decoded, plain, "L5 edge size {sz} roundtrip mismatch");
        }
    }

    #[test]
    fn encode_determinism_across_scratch_reuse() {
        let large = fixtures::mixed1m();
        let small = fixtures::walk64k();

        let mut fresh = EncodeScratch::new();
        let bound_s = compress_bound(small.len() as u64, Level::L5).unwrap() as usize;
        let mut out_fresh = vec![0u8; bound_s];
        let n_fresh = encode_l5(&small, &mut out_fresh, &mut fresh).unwrap();

        let mut reused = EncodeScratch::new();
        let bound_l = compress_bound(large.len() as u64, Level::L5).unwrap() as usize;
        let mut out_large = vec![0u8; bound_l];
        let _ = encode_l5(&large, &mut out_large, &mut reused).unwrap();

        let mut out_reused = vec![0u8; bound_s];
        let n_reused = encode_l5(&small, &mut out_reused, &mut reused).unwrap();

        assert_eq!(n_fresh, n_reused);
        assert_eq!(&out_fresh[..n_fresh], &out_reused[..n_reused]);
    }

    #[cfg(feature = "simd")]
    #[test]
    fn simd_and_scalar_l5_are_byte_identical_on_all_standard_fixtures() {
        let mut s_scalar = EncodeScratch::new();
        let mut s_simd = EncodeScratch::new();
        for spec in fixtures::STANDARD_FIXTURES {
            let plain = fixtures::generate_named(spec.name).unwrap();
            let bound = compress_bound(plain.len() as u64, Level::L5).unwrap() as usize;
            let mut out_scalar = vec![0u8; bound];
            let mut out_simd = vec![0u8; bound];
            let n_scalar = encode_l5_scalar(&plain, &mut out_scalar, &mut s_scalar).unwrap();
            let n_simd = encode_l5(&plain, &mut out_simd, &mut s_simd).unwrap();
            assert_eq!(n_scalar, n_simd, "L5 length mismatch on {}", spec.name);
            assert_eq!(
                &out_scalar[..n_scalar],
                &out_simd[..n_simd],
                "L5 scalar vs simd byte divergence on {}",
                spec.name
            );
        }
    }
}
