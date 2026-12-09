//! Level 11 Entropy encoder (`entropy_fast`).
//!
//! Port of upstream `misa77` `src/compressor_zoo/entropy_fast_cimpl.h` under
//! `#![forbid(unsafe_code)]` and `#![no_std]` + `alloc`.
//!
//! Uses 3/4/8-byte hash tables, greedy scoring with lookahead and back-extension,
//! previous-block price table reuse, and the shared [`EntropyBlockCoder`] (plain,
//! SUB, and stored modes; no DELTA).

use crate::{
    entropy::{
        BLOCK_SIZE, MIN_DIS, MIN_NEW_TOK_MATCH_LEN, PREFIX_SIZE, SUFFIX_SIZE,
        encode::{
            EntropyEncodeScratch,
            hash_tables::{
                PMASK, ROW8, eqmask8, hash3, hash4, hash8, load_u64_le, mlen_loaded, push_row8,
                slot, table_bits,
            },
        },
        writer::{
            ENC_WINDOW, PriceTable, TK_LIT, TK_REP, Token, frame_entropy_stream, kind_of, min_len,
        },
    },
    error::Error,
    light::encode::{LcpKernel, ScalarLcp},
};

const H3_MAX_BITS: u32 = 14;
const H4_MAX_BITS: u32 = 20;
const H8_MAX_BITS: u32 = 19;

const LOOK_BIAS: i64 = 2 * (PriceTable::UNIT as i64);
const NEAR_MAX: u32 = 1 << 8;

const FAST_BATCH: usize = 32;
const BLOOM_WORDS: usize = 16;
const BLOOM_MASK: usize = BLOOM_WORDS * 64 - 1;

const _: () = {
    assert!(FAST_BATCH == MIN_DIS);
};

#[inline(always)]
fn bloom_set(m: &mut [u64; BLOOM_WORDS], idx: usize) {
    let b1 = idx & BLOOM_MASK;
    let b2 = ((idx >> 7) ^ (idx >> 13)) & BLOOM_MASK;
    m[b1 >> 6] |= 1u64 << (b1 & 63);
    m[b2 >> 6] |= 1u64 << (b2 & 63);
}

#[inline(always)]
fn bloom_test(m: &[u64; BLOOM_WORDS], idx: usize) -> bool {
    let b1 = idx & BLOOM_MASK;
    let b2 = ((idx >> 7) ^ (idx >> 13)) & BLOOM_MASK;
    ((m[b1 >> 6] >> (b1 & 63)) & (m[b2 >> 6] >> (b2 & 63)) & 1) != 0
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
        (u32x8::from_slice(simd, row) & u32x8::splat(simd, 0xFF00_0000))
            .simd_eq(u32x8::splat(simd, tag << 24))
            .to_bitmask() as u32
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

struct FastEncoder<'a, K: FastKernel> {
    src: &'a [u8],
    scratch: &'a mut EntropyEncodeScratch,
    kernel: K,
    h3_bits: u32,
    h4_bits: u32,
    h8_bits: u32,
    next_ins: usize,
    cur_bs: usize,
    sub_rep_dis: u32,
    sub_base: usize,
    sub_end: usize,
    // Batched query cache `[batch_start..batch_end)` for memory-level parallelism.
    batch_start: usize,
    batch_end: usize,
    q_idx3: [u32; FAST_BATCH],
    q_h4: [u32; FAST_BATCH],
    q_h8: [u32; FAST_BATCH],
    q_v3: [u16; FAST_BATCH],
    q_v4: [u32; FAST_BATCH],
    q_r8: [[u32; ROW8]; FAST_BATCH],
    prev_idx3: [u32; MIN_DIS],
    prev_h4: [u32; MIN_DIS],
    prev_h8: [u32; MIN_DIS],
    prev_end: usize,
}

impl<'a, K: FastKernel> FastEncoder<'a, K> {
    fn new(
        src: &'a [u8],
        scratch: &'a mut EntropyEncodeScratch,
        kernel: K,
        max_block: usize,
    ) -> Self {
        let h3_bits = table_bits(H3_MAX_BITS, src.len());
        let h4_bits = table_bits(H4_MAX_BITS, src.len());
        let h8_bits = table_bits(H8_MAX_BITS, src.len());
        scratch.prepare_fast(max_block, h3_bits, h4_bits, h8_bits);
        Self {
            src,
            scratch,
            kernel,
            h3_bits,
            h4_bits,
            h8_bits,
            next_ins: 0,
            cur_bs: 0,
            sub_rep_dis: 0,
            sub_base: 0,
            sub_end: 0,
            batch_start: usize::MAX,
            batch_end: 0,
            q_idx3: [0; FAST_BATCH],
            q_h4: [0; FAST_BATCH],
            q_h8: [0; FAST_BATCH],
            q_v3: [0; FAST_BATCH],
            q_v4: [0; FAST_BATCH],
            q_r8: [[0; ROW8]; FAST_BATCH],
            prev_idx3: [0; MIN_DIS],
            prev_h4: [0; MIN_DIS],
            prev_h8: [0; MIN_DIS],
            prev_end: 0,
        }
    }

    #[inline(always)]
    fn refill_batch(&mut self, p0: usize, be: usize, target_b: usize) {
        let b = target_b.min(FAST_BATCH).min(be - p0);
        let h3_bits = self.h3_bits;
        let h4_bits = self.h4_bits;
        let h8_bits = self.h8_bits;
        let h3_mask = (1usize << h3_bits) - 1;
        let h4_mask = (1usize << h4_bits) - 1;
        let h8_mask = (1usize << h8_bits) - 1;

        let src = self.src;
        let h3_tab = &mut self.scratch.h3_tab[..=h3_mask];
        let h4_tab = &mut self.scratch.h4_tab[..=h4_mask];
        let h8_tab = &mut self.scratch.h8_tab[..=h8_mask];

        // Catch up any deferred inserts before `p0 - MIN_DIS`.
        let ins_start = p0 - MIN_DIS;
        if self.next_ins < ins_start {
            let mut q0 = self.next_ins;
            while q0 < ins_start {
                let chunk = FAST_BATCH.min(ins_start - q0);
                for j in 0..chunk {
                    let q = q0 + j;
                    let w = load_u64_le(src, q);
                    self.q_idx3[j] = hash3(w, h3_bits) as u32;
                    self.q_h4[j] = hash4(w, h4_bits);
                    self.q_h8[j] = hash8(w, h8_bits);
                }
                for j in 0..chunk {
                    let q = q0 + j;
                    h3_tab[(self.q_idx3[j] as usize) & h3_mask] = q as u16;
                    let h4 = self.q_h4[j];
                    h4_tab[((h4 >> 8) as usize) & h4_mask] = slot(h4, q);
                    let h8 = self.q_h8[j];
                    push_row8(&mut h8_tab[((h8 >> 8) as usize) & h8_mask].0, slot(h8, q));
                }
                q0 += chunk;
            }
            self.next_ins = ins_start;
        }
        debug_assert_eq!(self.next_ins, ins_start);

        // Phase 1a: compute query hashes for `p0..p0 + b` and populate 2-bit bloom masks.
        let mut m3 = [0u64; BLOOM_WORDS];
        let mut m4 = [0u64; BLOOM_WORDS];
        let mut m8 = [0u64; BLOOM_WORDS];
        for k in 0..b {
            let p = p0 + k;
            let w = load_u64_le(src, p);
            let i3 = hash3(w, h3_bits) as u32;
            let h4 = hash4(w, h4_bits);
            let h8 = hash8(w, h8_bits);
            self.q_idx3[k] = i3;
            self.q_h4[k] = h4;
            self.q_h8[k] = h8;
            bloom_set(&mut m3, i3 as usize);
            bloom_set(&mut m4, (h4 >> 8) as usize);
            bloom_set(&mut m8, (h8 >> 8) as usize);
        }

        // Phase 1b: branchless, bounds-check-free MLP read burst across h3/h4/h8.
        for k in 0..b {
            self.q_v3[k] = h3_tab[(self.q_idx3[k] as usize) & h3_mask];
            self.q_v4[k] = h4_tab[((self.q_h4[k] >> 8) as usize) & h4_mask];
            self.q_r8[k] = h8_tab[((self.q_h8[k] >> 8) as usize) & h8_mask].0;
        }

        // Phase 2: apply the `b` inserts `ins_start..ins_start + b` (hitting L1/L2 cache
        // from the previous batch's Phase 1b) and forward-patch colliding queries `k >= j`.
        if self.prev_end != p0 {
            for j in 0..b {
                let q = ins_start + j;
                let w = load_u64_le(src, q);
                self.prev_idx3[j] = hash3(w, h3_bits) as u32;
                self.prev_h4[j] = hash4(w, h4_bits);
                self.prev_h8[j] = hash8(w, h8_bits);
            }
        }

        for j in 0..b {
            let q = ins_start + j;
            let i3 = self.prev_idx3[j];
            let h4 = self.prev_h4[j];
            let h8 = self.prev_h8[j];

            let idx3 = (i3 as usize) & h3_mask;
            h3_tab[idx3] = q as u16;
            if bloom_test(&m3, idx3) {
                for k in j..b {
                    if self.q_idx3[k] == i3 {
                        self.q_v3[k] = q as u16;
                    }
                }
            }

            let idx4_u32 = h4 >> 8;
            let idx4 = (idx4_u32 as usize) & h4_mask;
            let s4 = slot(h4, q);
            h4_tab[idx4] = s4;
            if bloom_test(&m4, idx4) {
                for k in j..b {
                    if (self.q_h4[k] >> 8) == idx4_u32 {
                        self.q_v4[k] = s4;
                    }
                }
            }

            let idx8_u32 = h8 >> 8;
            let idx8 = (idx8_u32 as usize) & h8_mask;
            let s8 = slot(h8, q);
            push_row8(&mut h8_tab[idx8].0, s8);
            if bloom_test(&m8, idx8) {
                for k in j..b {
                    if (self.q_h8[k] >> 8) == idx8_u32 {
                        push_row8(&mut self.q_r8[k], s8);
                    }
                }
            }
        }
        self.next_ins = ins_start + b;

        if b == FAST_BATCH {
            self.prev_idx3 = self.q_idx3;
            self.prev_h4 = self.q_h4;
            self.prev_h8 = self.q_h8;
            self.prev_end = p0 + b;
        } else {
            self.prev_end = 0;
        }

        self.batch_start = p0;
        self.batch_end = p0 + b;
    }

    #[inline(always)]
    fn litsum(&mut self, p: usize, len: u32, rep_dis: u32) -> i64 {
        let prices = self.scratch.coder.prices();
        let sum_len = (len as usize).min(64);
        let sum = if !prices.sub {
            i64::from(self.scratch.lit_pre[p + sum_len - self.cur_bs])
                - i64::from(self.scratch.lit_pre[p - self.cur_bs])
        } else {
            if rep_dis != self.sub_rep_dis {
                self.sub_rep_dis = rep_dis;
                self.sub_base = p;
                self.sub_end = p;
                self.scratch.sub_lit_pre[0] = 0;
            }
            if p + sum_len > self.sub_end {
                let mut acc = self.scratch.sub_lit_pre[self.sub_end - self.sub_base];
                let rd = rep_dis as usize;
                let lit_prices = &prices.lit;
                let src = self.src;
                for x in self.sub_end..(p + sum_len) {
                    let diff = src[x].wrapping_sub(src[x - rd]);
                    acc += lit_prices[diff as usize];
                    self.scratch.sub_lit_pre[x - self.sub_base + 1] = acc;
                }
                self.sub_end = p + sum_len;
            }
            i64::from(self.scratch.sub_lit_pre[p + sum_len - self.sub_base])
                - i64::from(self.scratch.sub_lit_pre[p - self.sub_base])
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
        best: &mut Cand,
        p: usize,
        kind: u32,
        len: u32,
        dis: u32,
        run: u32,
        rep_dis: u32,
    ) {
        let (match_price, off_price, run_extra) = {
            let prices = self.scratch.coder.prices();
            let mp = prices.token_price(kind, len, run);
            if mp >= PriceTable::COST_INF {
                return;
            }
            let op = if kind == TK_REP {
                0
            } else {
                i64::from(prices.offset_price(kind, dis))
            };
            let re = i64::from(prices.run_extra_price(run + len));
            (i64::from(mp), op, re)
        };

        let gain = self.litsum(p, len, rep_dis) + run_extra - match_price - off_price;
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
    fn best_at(&mut self, p: usize, be: usize, rep_dis: u32, run: u32, target_b: usize) -> Cand {
        let mut best = Cand::NONE;
        let max_len = be - p;
        if p < self.batch_start || p >= self.batch_end {
            self.refill_batch(p, be, target_b);
        }
        let bk = p - self.batch_start;

        // (1) Repeat distance candidate.
        if self.src[p] == self.src[p - rep_dis as usize] {
            let head = self
                .kernel
                .load_query(self.src[p..p + 32].try_into().unwrap());
            let rep_mlen = mlen_loaded(
                &self.kernel,
                self.src,
                p,
                p - rep_dis as usize,
                head,
                max_len,
            ) as u32;
            self.consider(&mut best, p, TK_REP, rep_mlen, rep_dis, run, rep_dis);
        }

        if max_len < MIN_NEW_TOK_MATCH_LEN {
            return best;
        }

        let h4 = self.q_h4[bk];
        let h8 = self.q_h8[bk];

        let min_d = MIN_DIS as u32;
        let max_off = (ENC_WINDOW as usize).min(p) as u32 - min_d;

        // (2) 3-byte hash table (short 1-byte-offset matches only).
        let near_slot = u32::from(self.q_v3[bk]);
        let near_dis = (p as u32).wrapping_sub(near_slot) & 0xFFFF;
        if near_dis.wrapping_sub(min_d) < NEAR_MAX && near_dis != rep_dis {
            let head = self
                .kernel
                .load_query(self.src[p..p + 32].try_into().unwrap());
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
        let slot4 = self.q_v4[bk];
        let dis4 = (p as u32).wrapping_sub(slot4) & PMASK;
        if (slot4 >> 24) == (h4 & 255) && dis4.wrapping_sub(min_d) <= max_off && dis4 != rep_dis {
            let head = self
                .kernel
                .load_query(self.src[p..p + 32].try_into().unwrap());
            let len = mlen_loaded(
                &self.kernel,
                self.src,
                p,
                p - dis4 as usize,
                head,
                max_len,
            ) as u32;
            if len >= min_len(dis4) {
                self.consider(&mut best, p, kind_of(dis4), len, dis4, run, rep_dis);
            }
        }

        // (4) 8-byte tagged 8-way associative hash table.
        let mut hits = self.kernel.eqmask8_tag(&self.q_r8[bk], h8 & 255);
        if hits != 0 {
            let row = self.q_r8[bk];
            let head = self
                .kernel
                .load_query(self.src[p..p + 32].try_into().unwrap());
            let mut row_mlen = 0u32;
            let mut row_dis = 0u32;
            while hits != 0 {
                let idx = hits.trailing_zeros() as usize;
                let dis = (p as u32).wrapping_sub(row[idx]) & PMASK;
                if dis.wrapping_sub(min_d) <= max_off && dis != rep_dis {
                    let len = mlen_loaded(
                        &self.kernel,
                        self.src,
                        p,
                        p - dis as usize,
                        head,
                        max_len,
                    ) as u32;
                    if len >= min_len(dis) && len > row_mlen {
                        row_mlen = len;
                        row_dis = dis;
                    }
                }
                hits &= hits - 1;
            }
            if row_mlen > 0 {
                self.consider(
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
    fn parse(&mut self, bs: usize, be: usize) {
        self.scratch.coder.tokens.clear();
        self.batch_start = usize::MAX;
        self.batch_end = 0;
        let mut rep_dis = self.scratch.coder.rep_dis;
        let mut anchor = bs;
        let mut p = bs;
        let mut lit_streak = 0u32;

        while p < be {
            let target_b = if lit_streak >= 2 { FAST_BATCH } else { 4 };
            let mut cur = self.best_at(p, be, rep_dis, (p - anchor) as u32, target_b);
            if cur.kind == TK_LIT {
                p += 1;
                lit_streak += 1;
                continue;
            }
            lit_streak = 0;

            let mut q = p;
            while q + 1 < be {
                let c = self.best_at(q + 1, be, rep_dis, (q + 1 - anchor) as u32, 4);
                if c.kind == TK_LIT || c.gain <= cur.gain + LOOK_BIAS {
                    break;
                }
                cur = c;
                q += 1;
            }

            let dis = cur.dis as usize;
            while q > anchor && q > dis && self.src[q - 1] == self.src[q - 1 - dis] {
                q -= 1;
                cur.len += 1;
            }

            self.scratch.coder.tokens.push(Token {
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
        }

        self.scratch.coder.tokens.push(Token {
            lits: (be - anchor) as u32,
            len: 0,
            dist: 0,
            kind: TK_LIT as u8,
        });
    }

    #[inline(always)]
    fn encode_block(&mut self, bs: usize, be: usize, out: &mut [u8]) -> usize {
        self.scratch.coder.prepare_prices();
        self.cur_bs = bs;
        self.sub_rep_dis = 0;

        if !self.scratch.coder.prices().sub {
            let lit_prices = self.scratch.coder.prices().lit;
            let lit_pre = &mut self.scratch.lit_pre;
            let mut acc = 0u32;
            lit_pre[0] = 0;
            for (i, &b) in self.src[bs..be].iter().enumerate() {
                acc += lit_prices[b as usize];
                lit_pre[i + 1] = acc;
            }
        }

        self.parse(bs, be);
        self.scratch.coder.finish(self.src, bs, be - bs, out)
    }
}

#[inline(always)]
fn encode_l11_with<K: FastKernel>(
    src: &[u8],
    dst: &mut [u8],
    scratch: &mut EntropyEncodeScratch,
    kernel: K,
) -> Result<usize, Error> {
    if src.len() <= crate::entropy::SMALL_LIM {
        return frame_entropy_stream(src, dst, |_, _, _| unreachable!());
    }
    let max_block = BLOCK_SIZE.min(src.len() - PREFIX_SIZE - SUFFIX_SIZE);
    let mut enc = FastEncoder::new(src, scratch, kernel, max_block);
    // Avoid passing a closure across `frame_entropy_stream` so the active SIMD
    // target-feature context propagates directly into `parse` and `best_at`.
    let bound_u64 = crate::wire::compress_bound(src.len() as u64, crate::wire::Level::L11)?;
    let bound = usize::try_from(bound_u64).map_err(|_| Error::SourceTooLarge(src.len() as u64))?;
    if dst.len() < bound {
        return Err(Error::OutputBufferTooSmall {
            needed: bound,
            available: dst.len(),
        });
    }
    let hdr = crate::wire::Header {
        uncompressed_len: src.len() as u64,
        format: crate::wire::Format::Entropy,
    };
    dst[..crate::wire::HEADER_SIZE].copy_from_slice(&hdr.to_bytes());
    let body_end = src.len() - SUFFIX_SIZE;
    let mut out = crate::wire::HEADER_SIZE;
    let mut bs = PREFIX_SIZE;
    while bs < body_end {
        let be = ((bs / BLOCK_SIZE + 1) * BLOCK_SIZE).min(body_end);
        out += enc.encode_block(bs, be, &mut dst[out..]);
        bs = be;
    }
    dst[out..out + PREFIX_SIZE].copy_from_slice(&src[..PREFIX_SIZE]);
    out += PREFIX_SIZE;
    dst[out..out + SUFFIX_SIZE].copy_from_slice(&src[src.len() - SUFFIX_SIZE..]);
    out += SUFFIX_SIZE;
    Ok(out)
}

/// Encode `src` into `dst` at Level 11 (`entropy_fast`), reusing `scratch`.
pub fn encode_l11(
    src: &[u8],
    dst: &mut [u8],
    scratch: &mut EntropyEncodeScratch,
) -> Result<usize, Error> {
    #[cfg(feature = "simd")]
    {
        let level = fearless_simd::Level::new();
        fearless_simd::dispatch!(level, simd => {
            encode_l11_with(src, dst, scratch, crate::light::encode::SimdLcp(simd))
        })
    }
    #[cfg(not(feature = "simd"))]
    {
        encode_l11_with(src, dst, scratch, crate::light::encode::ScalarLcp)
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
