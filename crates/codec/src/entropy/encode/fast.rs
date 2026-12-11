//! Level 11 Entropy encoder (`entropy_fast`).
//!
//! Port of upstream `misa77` `src/compressor_zoo/entropy_fast_cimpl.h` under
//! `#![forbid(unsafe_code)]` and `#![no_std]` + `alloc`.
//!
//! Uses 3/4/8-byte hash tables, greedy scoring with lookahead and back-extension,
//! previous-block price table reuse, and the shared [`EntropyBlockCoder`] (plain,
//! SUB, and stored modes; no DELTA).
//!
//! # Upstream Compatibility
//!
//! Produces **100% byte-for-byte identical** streams to upstream `entropy_fast_cimpl`
//! (`8abad1d`) on all standard fixtures and Silesia files.
//!
//! Implementation divergences:
//! - Replaces upstream's per-position `__builtin_prefetch` (`pf_dist = 64`) with a
//!   `#![forbid(unsafe_code)]` ring-buffered read-burst cache warmer (`PF_DIST = 32`,
//!   `PF_CHUNK = 128`, `HQ_N = 256`) that touches target hash buckets in batches ahead
//!   of insertion without unsafe intrinsics.
//! - Specializes the `> 512 KiB` full-size table path via fixed-array `LargeTables`
//!   to eliminate inner-loop bounds checks while retaining dynamic table sizing for
//!   smaller inputs.

use crate::{
    entropy::{
        BLOCK_SIZE, MIN_DIS, MIN_NEW_TOK_MATCH_LEN, PREFIX_SIZE, SUFFIX_SIZE,
        encode::{
            EntropyEncodeScratch,
            hash_tables::{
                MAX_THRESHOLD, PMASK, ROW8, Row8, eqmask8, hash4, hash8, mlen_loaded, push_row8,
                slot, table_bits,
            },
        },
        writer::{
            ENC_WINDOW, EntropyBlockCoder, PriceTable, TK_LIT, TK_REP, Token, frame_entropy_stream,
            kind_of, min_len,
        },
    },
    error::Error,
    light::encode::{LcpKernel, ScalarLcp},
};

const H3_MAX_BITS: u32 = 14;
const H4_MAX_BITS: u32 = 20;
const H8_MAX_BITS: u32 = 19;

const H3_MAX_LEN: usize = 1 << H3_MAX_BITS;
const H4_MAX_LEN: usize = 1 << H4_MAX_BITS;
const H8_MAX_LEN: usize = 1 << H8_MAX_BITS;

const H3_MAX_MASK: usize = H3_MAX_LEN - 1;
const H4_MAX_MASK: usize = H4_MAX_LEN - 1;
const H8_MAX_MASK: usize = H8_MAX_LEN - 1;

const LOOK_BIAS: i64 = 2 * (PriceTable::UNIT as i64);
const NEAR_MAX: u32 = 1 << 8;

/// Ring buffer size for precomputed hash entries (`hq` + `hq3`).
const HQ_N: usize = 256;
const HQ_MASK: usize = HQ_N - 1;

/// Read-ahead distance (in positions ahead of `next_ins`) for safe batched cache warming.
const PF_DIST: usize = 32;
/// Number of positions warmed per read-burst (power of 2 dividing `HQ_N`).
const PF_CHUNK: usize = 128;

const _: () = {
    assert!(HQ_N.is_power_of_two());
    assert!(PF_CHUNK.is_power_of_two());
    assert!(PF_CHUNK >= 4);
    assert!(HQ_N.is_multiple_of(PF_CHUNK));
    assert!(PF_DIST >= MIN_DIS);
    assert!(PF_DIST + PF_CHUNK < HQ_N);
};

#[inline(always)]
const fn hash3_u32(w: u32, bits: u32) -> u16 {
    (((w & 0x00FF_FFFF).wrapping_mul(0x9E37_79B1)) >> (32 - bits)) as u16
}

/// Kernel policy for Level 11 (`entropy_fast`), combining 32-byte LCP with
/// 8-lane tag matching (`eqmask8_tag`).
trait FastKernel: LcpKernel {
    fn eqmask8_tag(&self, row: &[u32; ROW8], tag: u32) -> u32;
}

impl FastKernel for ScalarLcp {
    #[inline(always)]
    fn eqmask8_tag(&self, row: &[u32; ROW8], tag: u32) -> u32 {
        eqmask8(row, tag)
    }
}

#[cfg(feature = "simd")]
impl<S: fearless_simd::Simd> FastKernel for crate::light::encode::SimdLcp<S> {
    #[inline(always)]
    fn eqmask8_tag(&self, row: &[u32; ROW8], tag: u32) -> u32 {
        use fearless_simd::{prelude::*, u32x8};
        let simd = self.0;
        (u32x8::from_slice(simd, row) >> 24)
            .simd_eq(u32x8::splat(simd, tag))
            .to_bitmask() as u32
    }
}

/// Hash-table storage abstraction allowing fixed-size, bounds-check-free arrays
/// on the common `> 512 KiB` path and dynamic slices on small inputs.
trait FastTables {
    fn fill_hq(&mut self, src_win: &[u8], hq: &mut [u64], hq3: &mut [u16], pf_sink: &mut u32);
    fn h3_get(&self, idx: usize) -> u16;
    fn h3_set(&mut self, idx: usize, v: u16);
    fn h4_get(&self, idx: usize) -> u32;
    fn h4_set(&mut self, idx: usize, v: u32);
    fn h8_get(&self, idx: usize) -> &[u32; ROW8];
    fn h8_push(&mut self, idx: usize, v: u32);
}

struct LargeTables<'a> {
    h3: &'a mut [u16; H3_MAX_LEN],
    h4: &'a mut [u32; H4_MAX_LEN],
    h8: &'a mut [Row8; H8_MAX_LEN],
}

impl FastTables for LargeTables<'_> {
    #[inline(always)]
    fn fill_hq(&mut self, src_win: &[u8], hq: &mut [u64], hq3: &mut [u16], pf_sink: &mut u32) {
        let count = hq.len();
        debug_assert_eq!(hq3.len(), count);
        debug_assert!(src_win.len() >= count + 8);
        for i in 0..count {
            let w = u64::from_le_bytes(src_win[i..i + 8].try_into().unwrap());
            hq3[i] = hash3_u32(w as u32, H3_MAX_BITS);
            let h4 = hash4(w, H4_MAX_BITS);
            let h8 = hash8(w, H8_MAX_BITS);
            hq[i] = (u64::from(h8) << 32) | u64::from(h4);
        }

        // Tight 4-way unrolled store-free read burst with independent accumulators:
        // keeps ~60-72 loads in flight simultaneously across Zen/Intel ROB & MSHRs.
        let mut s0 = *pf_sink;
        let mut s1 = 0u32;
        let mut s2 = 0u32;
        let mut s3 = 0u32;
        let (chunks, rem) = hq.as_chunks::<4>();
        for &[h0, h1, h2, h3] in chunks {
            let i8_0 = ((h0 >> 40) as usize) & H8_MAX_MASK;
            let i4_0 = (((h0 as u32) >> 8) as usize) & H4_MAX_MASK;
            let i8_1 = ((h1 >> 40) as usize) & H8_MAX_MASK;
            let i4_1 = (((h1 as u32) >> 8) as usize) & H4_MAX_MASK;
            let i8_2 = ((h2 >> 40) as usize) & H8_MAX_MASK;
            let i4_2 = (((h2 as u32) >> 8) as usize) & H4_MAX_MASK;
            let i8_3 = ((h3 >> 40) as usize) & H8_MAX_MASK;
            let i4_3 = (((h3 as u32) >> 8) as usize) & H4_MAX_MASK;
            s0 = s0
                .wrapping_add(self.h8[i8_0].0[0])
                .wrapping_add(self.h4[i4_0]);
            s1 = s1
                .wrapping_add(self.h8[i8_1].0[0])
                .wrapping_add(self.h4[i4_1]);
            s2 = s2
                .wrapping_add(self.h8[i8_2].0[0])
                .wrapping_add(self.h4[i4_2]);
            s3 = s3
                .wrapping_add(self.h8[i8_3].0[0])
                .wrapping_add(self.h4[i4_3]);
        }
        for &h in rem {
            let i8 = ((h >> 40) as usize) & H8_MAX_MASK;
            let i4 = (((h as u32) >> 8) as usize) & H4_MAX_MASK;
            s0 = s0.wrapping_add(self.h8[i8].0[0]).wrapping_add(self.h4[i4]);
        }
        *pf_sink = s0.wrapping_add(s1).wrapping_add(s2).wrapping_add(s3);
    }

    #[inline(always)]
    fn h3_get(&self, idx: usize) -> u16 {
        self.h3[idx & H3_MAX_MASK]
    }

    #[inline(always)]
    fn h3_set(&mut self, idx: usize, v: u16) {
        self.h3[idx & H3_MAX_MASK] = v;
    }

    #[inline(always)]
    fn h4_get(&self, idx: usize) -> u32 {
        self.h4[idx & H4_MAX_MASK]
    }

    #[inline(always)]
    fn h4_set(&mut self, idx: usize, v: u32) {
        self.h4[idx & H4_MAX_MASK] = v;
    }

    #[inline(always)]
    fn h8_get(&self, idx: usize) -> &[u32; ROW8] {
        &self.h8[idx & H8_MAX_MASK].0
    }

    #[inline(always)]
    fn h8_push(&mut self, idx: usize, v: u32) {
        push_row8(&mut self.h8[idx & H8_MAX_MASK].0, v);
    }
}

struct SmallTables<'a> {
    h3_bits: u32,
    h4_bits: u32,
    h8_bits: u32,
    h3_mask: usize,
    h4_mask: usize,
    h8_mask: usize,
    h3: &'a mut [u16],
    h4: &'a mut [u32],
    h8: &'a mut [Row8],
}

impl FastTables for SmallTables<'_> {
    #[inline(always)]
    fn fill_hq(&mut self, src_win: &[u8], hq: &mut [u64], hq3: &mut [u16], _pf_sink: &mut u32) {
        let count = hq.len();
        let h3_bits = self.h3_bits;
        let h4_bits = self.h4_bits;
        let h8_bits = self.h8_bits;
        for i in 0..count {
            let w = u64::from_le_bytes(src_win[i..i + 8].try_into().unwrap());
            hq3[i] = hash3_u32(w as u32, h3_bits);
            let h4 = hash4(w, h4_bits);
            let h8 = hash8(w, h8_bits);
            hq[i] = (u64::from(h8) << 32) | u64::from(h4);
        }
    }

    #[inline(always)]
    fn h3_get(&self, idx: usize) -> u16 {
        self.h3[idx & self.h3_mask]
    }

    #[inline(always)]
    fn h3_set(&mut self, idx: usize, v: u16) {
        self.h3[idx & self.h3_mask] = v;
    }

    #[inline(always)]
    fn h4_get(&self, idx: usize) -> u32 {
        self.h4[idx & self.h4_mask]
    }

    #[inline(always)]
    fn h4_set(&mut self, idx: usize, v: u32) {
        self.h4[idx & self.h4_mask] = v;
    }

    #[inline(always)]
    fn h8_get(&self, idx: usize) -> &[u32; ROW8] {
        &self.h8[idx & self.h8_mask].0
    }

    #[inline(always)]
    fn h8_push(&mut self, idx: usize, v: u32) {
        push_row8(&mut self.h8[idx & self.h8_mask].0, v);
    }
}

#[derive(Copy, Clone, Debug)]
struct Cand {
    len: u32,
    dis: u32,
    kind: u32,
    gain: i64,
}

impl Cand {
    const NONE: Self = Self {
        len: 0,
        dis: 0,
        kind: TK_LIT,
        gain: i64::MIN,
    };
}

struct FastEncoder<'a, K: FastKernel, T: FastTables> {
    src: &'a [u8],
    body_end: usize,
    lit_pre: &'a mut [u32],
    sub_lit_pre: &'a mut [u32],
    tables: T,
    kernel: K,
    next_ins: usize,
    next_pf: usize,
    pf_sink: u32,
    cur_bs: usize,
    sub_rep_dis: u32,
    sub_base: usize,
    sub_end: usize,
    hq: [u64; HQ_N],
    hq3: [u16; HQ_N],
}

impl<'a, K: FastKernel, T: FastTables> FastEncoder<'a, K, T> {
    #[inline(always)]
    fn new(
        src: &'a [u8],
        body_end: usize,
        lit_pre: &'a mut [u32],
        sub_lit_pre: &'a mut [u32],
        tables: T,
        kernel: K,
    ) -> Self {
        let mut enc = Self {
            src,
            body_end,
            lit_pre,
            sub_lit_pre,
            tables,
            kernel,
            next_ins: 0,
            next_pf: 0,
            pf_sink: 0,
            cur_bs: 0,
            sub_rep_dis: 0,
            sub_base: 0,
            sub_end: 0,
            hq: [0; HQ_N],
            hq3: [0; HQ_N],
        };
        let init_end = (PF_DIST.div_ceil(PF_CHUNK) * PF_CHUNK).min(body_end);
        let mut pos = 0usize;
        while pos < init_end {
            let chunk_end = (pos + PF_CHUNK).min(init_end);
            enc.pf_burst(pos, chunk_end);
            pos = chunk_end;
        }
        enc.next_pf = init_end;
        enc
    }

    #[inline(always)]
    fn pf_burst(&mut self, pf_start: usize, pf_end: usize) {
        let count = pf_end - pf_start;
        let base = pf_start & HQ_MASK;
        debug_assert!(base + count <= HQ_N);
        let src_win = &self.src[pf_start..pf_end + 8];
        self.tables.fill_hq(
            src_win,
            &mut self.hq[base..base + count],
            &mut self.hq3[base..base + count],
            &mut self.pf_sink,
        );
    }

    #[inline(always)]
    fn insert_upto(&mut self, p: usize) {
        if self.next_ins + MIN_DIS > p {
            return;
        }
        let end = p - MIN_DIS + 1;
        let mut q = self.next_ins;
        while q < end {
            if self.next_pf <= q + PF_DIST && self.next_pf < self.body_end {
                let pf_start = self.next_pf;
                let pf_end = (pf_start + PF_CHUNK).min(self.body_end);
                self.pf_burst(pf_start, pf_end);
                self.next_pf = pf_end;
            }
            let slot_idx = q & HQ_MASK;
            let idx3 = usize::from(self.hq3[slot_idx]);
            let h = self.hq[slot_idx];
            let h4 = h as u32;
            let h8 = (h >> 32) as u32;
            self.tables.h3_set(idx3, q as u16);
            self.tables.h4_set((h4 >> 8) as usize, slot(h4, q));
            self.tables.h8_push((h8 >> 8) as usize, slot(h8, q));
            q += 1;
        }
        self.next_ins = end;
    }

    #[inline(always)]
    fn litsum(&mut self, prices: &PriceTable, p: usize, len: u32, rep_dis: u32) -> i64 {
        let sum_len = (len as usize).min(64);
        let sum = if !prices.sub {
            i64::from(self.lit_pre[p + sum_len - self.cur_bs])
                - i64::from(self.lit_pre[p - self.cur_bs])
        } else {
            if rep_dis != self.sub_rep_dis {
                self.sub_rep_dis = rep_dis;
                self.sub_base = p;
                self.sub_end = p;
                self.sub_lit_pre[0] = 0;
            }
            if p + sum_len > self.sub_end {
                let mut acc = self.sub_lit_pre[self.sub_end - self.sub_base];
                let rd = rep_dis as usize;
                let lit_prices = &prices.lit;
                let src = self.src;
                for x in self.sub_end..(p + sum_len) {
                    let diff = src[x].wrapping_sub(src[x - rd]);
                    acc += lit_prices[diff as usize];
                    self.sub_lit_pre[x - self.sub_base + 1] = acc;
                }
                self.sub_end = p + sum_len;
            }
            i64::from(self.sub_lit_pre[p + sum_len - self.sub_base])
                - i64::from(self.sub_lit_pre[p - self.sub_base])
        };

        if (len as usize) > sum_len {
            sum * i64::from(len) / (sum_len as i64)
        } else {
            sum
        }
    }

    #[inline(always)]
    #[allow(clippy::too_many_arguments)]
    fn consider(
        &mut self,
        prices: &PriceTable,
        best: &mut Cand,
        p: usize,
        kind: u32,
        len: u32,
        dis: u32,
        run: u32,
        rep_dis: u32,
    ) {
        let mp = prices.token_price(kind, len, run);
        if mp >= PriceTable::COST_INF {
            return;
        }
        let off_price = if kind == TK_REP {
            0
        } else {
            i64::from(prices.offset_price(kind, dis))
        };
        let run_extra = i64::from(prices.run_extra_price(run + len));
        let gain = self.litsum(prices, p, len, rep_dis) + run_extra - i64::from(mp) - off_price;
        if gain > 0 && (gain > best.gain || (gain == best.gain && len > best.len)) {
            *best = Cand {
                len,
                dis,
                kind,
                gain,
            };
        }
    }

    #[inline(always)]
    fn best_at(
        &mut self,
        prices: &PriceTable,
        p: usize,
        be: usize,
        rep_dis: u32,
        run: u32,
    ) -> Cand {
        let mut best = Cand::NONE;
        let max_len = be - p;
        self.insert_upto(p);
        debug_assert!(p < self.next_pf && self.next_pf - p <= HQ_N);

        let cur32: &[u8; 32] = self.src[p..p + 32].try_into().unwrap();
        let head = self.kernel.load_query(cur32);

        // (1) Repeat distance candidate.
        if cur32[0] == self.src[p - rep_dis as usize] {
            let rep_mlen = mlen_loaded(
                &self.kernel,
                self.src,
                p,
                p - rep_dis as usize,
                head,
                max_len,
            ) as u32;
            self.consider(
                prices, &mut best, p, TK_REP, rep_mlen, rep_dis, run, rep_dis,
            );
        }

        if max_len < MIN_NEW_TOK_MATCH_LEN {
            return best;
        }

        let slot_idx = p & HQ_MASK;
        let idx3 = usize::from(self.hq3[slot_idx]);
        let hq_val = self.hq[slot_idx];
        let h4 = hq_val as u32;
        let h8 = (hq_val >> 32) as u32;

        let min_d = MIN_DIS as u32;
        let max_off = (ENC_WINDOW as usize).min(p) as u32 - min_d;

        // (2) 3-byte hash table (short 1-byte-offset matches only).
        let near_slot = u32::from(self.tables.h3_get(idx3));
        let near_dis = (p as u32).wrapping_sub(near_slot) & 0xFFFF;
        if near_dis.wrapping_sub(min_d) < NEAR_MAX && near_dis != rep_dis {
            let len = mlen_loaded(
                &self.kernel,
                self.src,
                p,
                p - near_dis as usize,
                head,
                max_len,
            ) as u32;
            if len >= MIN_NEW_TOK_MATCH_LEN as u32 {
                self.consider(
                    prices,
                    &mut best,
                    p,
                    kind_of(near_dis),
                    len,
                    near_dis,
                    run,
                    rep_dis,
                );
            }
        }

        // (3) 4-byte tagged hash table.
        let slot4 = self.tables.h4_get((h4 >> 8) as usize);
        let dis4 = (p as u32).wrapping_sub(slot4) & PMASK;
        if (slot4 >> 24) == (h4 & 255) && dis4.wrapping_sub(min_d) <= max_off && dis4 != rep_dis {
            let len =
                mlen_loaded(&self.kernel, self.src, p, p - dis4 as usize, head, max_len) as u32;
            if len >= min_len(dis4) {
                self.consider(prices, &mut best, p, kind_of(dis4), len, dis4, run, rep_dis);
            }
        }

        // (4) 8-byte tagged 8-way associative hash table.
        let row = self.tables.h8_get((h8 >> 8) as usize);
        let mut hits = self.kernel.eqmask8_tag(row, h8 & 255);
        if hits != 0 {
            let mut row_mlen = 0u32;
            let mut row_dis = 0u32;
            while hits != 0 {
                let idx = hits.trailing_zeros() as usize;
                let dis = (p as u32).wrapping_sub(row[idx]) & PMASK;
                if dis.wrapping_sub(min_d) <= max_off && dis != rep_dis {
                    let len =
                        mlen_loaded(&self.kernel, self.src, p, p - dis as usize, head, max_len)
                            as u32;
                    if len >= min_len(dis) && len > row_mlen {
                        row_mlen = len;
                        row_dis = dis;
                    }
                }
                hits &= hits - 1;
            }
            if row_mlen > 0 {
                self.consider(
                    prices,
                    &mut best,
                    p,
                    kind_of(row_dis),
                    row_mlen,
                    row_dis,
                    run,
                    rep_dis,
                );
            }
        }

        best
    }

    #[inline(always)]
    fn parse(&mut self, bs: usize, be: usize, coder: &mut EntropyBlockCoder) {
        let (prices, tokens, mut rep_dis) = coder.parse_parts_mut();
        tokens.clear();
        let mut anchor = bs;
        let mut p = bs;
        let mut have_cur = false;
        let mut cur = Cand::NONE;
        let mut q = bs;

        // Single-call-site state machine so `best_at` is inlined only once inside
        // the SIMD dispatch body (keeping L1I / uop-cache footprint small).
        while p < be {
            let c = self.best_at(prices, p, be, rep_dis, (p - anchor) as u32);
            if !have_cur {
                if c.kind == TK_LIT {
                    p += 1;
                    continue;
                }
                cur = c;
                q = p;
                have_cur = true;
                p += 1;
                continue;
            }

            if c.kind != TK_LIT && c.gain > cur.gain + LOOK_BIAS {
                cur = c;
                q = p;
                p += 1;
                continue;
            }

            let dis = cur.dis as usize;
            while q > anchor && q > dis && self.src[q - 1] == self.src[q - 1 - dis] {
                q -= 1;
                cur.len += 1;
            }

            tokens.push(Token {
                lits: (q - anchor) as u32,
                len: cur.len,
                dist: cur.dis,
                kind: cur.kind as u8,
            });
            if cur.kind != TK_REP {
                rep_dis = cur.dis;
            }

            p = q + cur.len as usize;
            anchor = p;
            have_cur = false;
        }

        if have_cur {
            let dis = cur.dis as usize;
            while q > anchor && q > dis && self.src[q - 1] == self.src[q - 1 - dis] {
                q -= 1;
                cur.len += 1;
            }

            tokens.push(Token {
                lits: (q - anchor) as u32,
                len: cur.len,
                dist: cur.dis,
                kind: cur.kind as u8,
            });
            anchor = q + cur.len as usize;
        }

        tokens.push(Token {
            lits: (be - anchor) as u32,
            len: 0,
            dist: 0,
            kind: TK_LIT as u8,
        });
    }

    #[inline(always)]
    fn encode_block(
        &mut self,
        coder: &mut EntropyBlockCoder,
        bs: usize,
        be: usize,
        out: &mut [u8],
    ) -> usize {
        coder.prepare_prices();
        self.cur_bs = bs;
        self.sub_rep_dis = 0;

        if !coder.prices().sub {
            let lit_prices = coder.prices().lit;
            let block_len = be - bs;
            let lit_pre = &mut self.lit_pre[..=block_len];
            let mut acc = 0u32;
            lit_pre[0] = 0;
            for (dst, &b) in lit_pre[1..].iter_mut().zip(&self.src[bs..be]) {
                acc += lit_prices[b as usize];
                *dst = acc;
            }
        }

        self.parse(bs, be, coder);
        coder.finish(self.src, bs, be - bs, out)
    }

    #[inline(always)]
    fn run_stream(&mut self, coder: &mut EntropyBlockCoder, dst: &mut [u8]) -> usize {
        let hdr = crate::wire::Header {
            uncompressed_len: self.src.len() as u64,
            format: crate::wire::Format::Entropy,
        };
        dst[..crate::wire::HEADER_SIZE].copy_from_slice(&hdr.to_bytes());
        let mut out = crate::wire::HEADER_SIZE;
        let mut bs = PREFIX_SIZE;
        while bs < self.body_end {
            let be = ((bs / BLOCK_SIZE + 1) * BLOCK_SIZE).min(self.body_end);
            out += self.encode_block(coder, bs, be, &mut dst[out..]);
            bs = be;
        }
        core::hint::black_box(self.pf_sink);
        dst[out..out + PREFIX_SIZE].copy_from_slice(&self.src[..PREFIX_SIZE]);
        out += PREFIX_SIZE;
        dst[out..out + SUFFIX_SIZE].copy_from_slice(&self.src[self.src.len() - SUFFIX_SIZE..]);
        out += SUFFIX_SIZE;
        out
    }
}

#[inline(always)]
fn encode_l11_large<K: FastKernel>(
    src: &[u8],
    dst: &mut [u8],
    scratch: &mut EntropyEncodeScratch,
    kernel: K,
) -> usize {
    let body_end = src.len() - SUFFIX_SIZE;
    let max_block = BLOCK_SIZE.min(body_end - PREFIX_SIZE);
    scratch.prepare_fast(max_block, H3_MAX_BITS, H4_MAX_BITS, H8_MAX_BITS);
    let tables = LargeTables {
        h3: (&mut scratch.h3_tab[..H3_MAX_LEN]).try_into().unwrap(),
        h4: (&mut scratch.h4_tab[..H4_MAX_LEN]).try_into().unwrap(),
        h8: (&mut scratch.h8_tab[..H8_MAX_LEN]).try_into().unwrap(),
    };
    let mut enc = FastEncoder::new(
        src,
        body_end,
        &mut scratch.lit_pre,
        &mut scratch.sub_lit_pre,
        tables,
        kernel,
    );
    enc.run_stream(&mut scratch.coder, dst)
}

#[inline(always)]
fn encode_l11_small<K: FastKernel>(
    src: &[u8],
    dst: &mut [u8],
    scratch: &mut EntropyEncodeScratch,
    kernel: K,
) -> usize {
    let body_end = src.len() - SUFFIX_SIZE;
    let max_block = BLOCK_SIZE.min(body_end - PREFIX_SIZE);
    let h3_bits = table_bits(H3_MAX_BITS, src.len());
    let h4_bits = table_bits(H4_MAX_BITS, src.len());
    let h8_bits = table_bits(H8_MAX_BITS, src.len());
    scratch.prepare_fast(max_block, h3_bits, h4_bits, h8_bits);
    let h3_len = 1usize << h3_bits;
    let h4_len = 1usize << h4_bits;
    let h8_len = 1usize << h8_bits;
    let tables = SmallTables {
        h3_bits,
        h4_bits,
        h8_bits,
        h3_mask: h3_len - 1,
        h4_mask: h4_len - 1,
        h8_mask: h8_len - 1,
        h3: &mut scratch.h3_tab[..h3_len],
        h4: &mut scratch.h4_tab[..h4_len],
        h8: &mut scratch.h8_tab[..h8_len],
    };
    let mut enc = FastEncoder::new(
        src,
        body_end,
        &mut scratch.lit_pre,
        &mut scratch.sub_lit_pre,
        tables,
        kernel,
    );
    enc.run_stream(&mut scratch.coder, dst)
}

/// Encode `src` into `dst` at Level 11 (`entropy_fast`), reusing `scratch`.
pub fn encode_l11(
    src: &[u8],
    dst: &mut [u8],
    scratch: &mut EntropyEncodeScratch,
) -> Result<usize, Error> {
    if src.len() <= crate::entropy::SMALL_LIM {
        return frame_entropy_stream(src, dst, |_, _, _| unreachable!());
    }
    let bound_u64 = crate::wire::compress_bound(src.len() as u64, crate::wire::Level::L11)?;
    let bound = usize::try_from(bound_u64).map_err(|_| Error::SourceTooLarge(src.len() as u64))?;
    if dst.len() < bound {
        return Err(Error::OutputBufferTooSmall {
            needed: bound,
            available: dst.len(),
        });
    }

    #[cfg(feature = "simd")]
    {
        let level = fearless_simd::Level::new();
        if src.len() > MAX_THRESHOLD {
            Ok(fearless_simd::dispatch!(level, simd => {
                encode_l11_large(src, dst, scratch, crate::light::encode::SimdLcp(simd))
            }))
        } else {
            Ok(fearless_simd::dispatch!(level, simd => {
                encode_l11_small(src, dst, scratch, crate::light::encode::SimdLcp(simd))
            }))
        }
    }
    #[cfg(not(feature = "simd"))]
    {
        if src.len() > MAX_THRESHOLD {
            Ok(encode_l11_large(
                src,
                dst,
                scratch,
                crate::light::encode::ScalarLcp,
            ))
        } else {
            Ok(encode_l11_small(
                src,
                dst,
                scratch,
                crate::light::encode::ScalarLcp,
            ))
        }
    }
}

#[cfg(test)]
mod tests {
    use alloc::{vec, vec::Vec};

    use super::*;
    use crate::{
        entropy::{decode_into, decode_scalar},
        fixtures,
        wire::{Level, compress_bound},
    };

    #[test]
    fn l11_roundtrip_all_edge_sizes_and_reused_scratch() {
        let mut scratch = EntropyEncodeScratch::new();
        for &sz in fixtures::EDGE_SIZES {
            let plain = fixtures::edge_payload(sz, 0x5151_7777);
            let bound = compress_bound(plain.len() as u64, Level::L11).unwrap() as usize;
            let mut dst = vec![0u8; bound];
            let written = encode_l11(&plain, &mut dst, &mut scratch).unwrap();
            let stream = &dst[..written];

            let mut out_s = vec![0xAAu8; plain.len()];
            let mut out_f = vec![0x55u8; plain.len()];
            assert_eq!(decode_scalar(stream, &mut out_s).unwrap(), plain.len());
            assert_eq!(decode_into(stream, &mut out_f).unwrap(), plain.len());
            assert_eq!(out_s, plain, "scalar mismatch edge size {sz}");
            assert_eq!(out_f, plain, "fast mismatch edge size {sz}");
        }
    }

    #[test]
    fn l11_roundtrip_standard_fixtures_and_ramp256_size() {
        let mut scratch = EntropyEncodeScratch::new();
        for spec in fixtures::STANDARD_FIXTURES {
            let plain = fixtures::generate_named(spec.name).unwrap();
            let bound = compress_bound(plain.len() as u64, Level::L11).unwrap() as usize;
            let mut dst = vec![0u8; bound];
            let written = encode_l11(&plain, &mut dst, &mut scratch).unwrap();
            let stream = &dst[..written];

            if spec.name == "ramp256" {
                assert_eq!(written, 148, "ramp256 L11 size should match upstream 148 B");
            }

            let mut out = vec![0u8; plain.len()];
            assert_eq!(decode_into(stream, &mut out).unwrap(), plain.len());
            assert_eq!(out, plain, "roundtrip mismatch for {}", spec.name);
        }
    }

    #[test]
    fn l11_reused_scratch_matches_fresh_scratch() {
        let mut reused = EntropyEncodeScratch::new();
        let warm = fixtures::generate_named("mixed1m").unwrap();
        let mut buf = vec![0u8; compress_bound(warm.len() as u64, Level::L11).unwrap() as usize];
        encode_l11(&warm, &mut buf, &mut reused).unwrap();

        for name in ["ramp256", "walk64k", "rep1m"] {
            let plain = fixtures::generate_named(name).unwrap();
            let bound = compress_bound(plain.len() as u64, Level::L11).unwrap() as usize;
            let mut a = vec![0u8; bound];
            let mut b = vec![0u8; bound];
            let mut fresh = EntropyEncodeScratch::new();
            let wa = encode_l11(&plain, &mut a, &mut reused).unwrap();
            let wb = encode_l11(&plain, &mut b, &mut fresh).unwrap();
            assert_eq!(
                &a[..wa],
                &b[..wb],
                "reused scratch diverged from fresh scratch on {name}"
            );
        }
    }

    #[test]
    fn l11_sub_block_and_multiblock_roundtrip() {
        // Synthetic multi-block input where block 0 uses SUB (wrapping +1 every 32 bytes),
        // exercising `prices.sub == true` and `sub_lit_pre` in block 1.
        let n = 400_000usize;
        let mut src = Vec::with_capacity(n);
        for i in 0..32 {
            src.push((i * 11) as u8);
        }
        for i in 32..n {
            src.push(src[i - 32].wrapping_add(1));
        }
        let mut scratch = EntropyEncodeScratch::new();
        let bound = compress_bound(src.len() as u64, Level::L11).unwrap() as usize;
        let mut dst = vec![0u8; bound];
        let written = encode_l11(&src, &mut dst, &mut scratch).unwrap();
        let mut out = vec![0u8; src.len()];
        assert_eq!(decode_into(&dst[..written], &mut out).unwrap(), src.len());
        assert_eq!(out, src);
    }
}
