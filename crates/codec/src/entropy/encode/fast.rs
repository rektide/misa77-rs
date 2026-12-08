//! Level 11 Entropy encoder (`entropy_fast`).
//!
//! Port of upstream `misa77` `src/compressor_zoo/entropy_fast_cimpl.h` under
//! `#![forbid(unsafe_code)]` and `#![no_std]` + `alloc`.
//!
//! Uses 3/4/8-byte hash tables, greedy scoring with lookahead and back-extension,
//! previous-block price table reuse, and the shared [`EntropyBlockCoder`] (plain,
//! SUB, and stored modes; no DELTA).

use alloc::vec::Vec;

use crate::{
    entropy::{
        BLOCK_SIZE, MIN_DIS, MIN_NEW_TOK_MATCH_LEN, PREFIX_SIZE, SUFFIX_SIZE,
        encode::hash_tables::{
            PMASK, ROW8, Row8, eqmask8, hash3, hash4, hash8, load_u64_le, mlen, push_row8, slot,
            table_bits,
        },
        writer::{
            ENC_WINDOW, EntropyBlockCoder, PriceTable, TK_LIT, TK_REP, Token, frame_entropy_stream,
            kind_of, min_len,
        },
    },
    error::Error,
    light::encode::LcpKernel,
};

const H3_MAX_BITS: u32 = 14;
const H4_MAX_BITS: u32 = 20;
const H8_MAX_BITS: u32 = 19;

const LOOK_BIAS: i64 = 2 * (PriceTable::UNIT as i64);
const NEAR_MAX: u32 = 1 << 8;

/// Reusable scratch workspace for Entropy encoders (Level 11 and future levels).
///
/// Retains the [`EntropyBlockCoder`], hash tables, and literal prefix-sum buffers
/// across [`crate::Encoder::encode_into`] calls to avoid steady-state reallocations.
#[derive(Debug, Default)]
pub struct EntropyEncodeScratch {
    coder: EntropyBlockCoder,
    h3_tab: Vec<u16>,
    h4_tab: Vec<u32>,
    h8_tab: Vec<Row8>,
    lit_pre: Vec<u32>,
    sub_lit_pre: Vec<u32>,
}

impl EntropyEncodeScratch {
    /// Create an empty reusable Entropy encoder scratch without allocating.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            coder: EntropyBlockCoder::new(),
            h3_tab: Vec::new(),
            h4_tab: Vec::new(),
            h8_tab: Vec::new(),
            lit_pre: Vec::new(),
            sub_lit_pre: Vec::new(),
        }
    }

    fn prepare_fast(&mut self, max_block: usize, h3_bits: u32, h4_bits: u32, h8_bits: u32) {
        self.coder.reset(max_block);

        let h3_len = 1usize << h3_bits;
        if self.h3_tab.len() < h3_len {
            self.h3_tab.resize(h3_len, 0);
        }
        self.h3_tab[..h3_len].fill(0);

        let h4_len = 1usize << h4_bits;
        if self.h4_tab.len() < h4_len {
            self.h4_tab.resize(h4_len, 0);
        }
        self.h4_tab[..h4_len].fill(0);

        let h8_len = 1usize << h8_bits;
        if self.h8_tab.len() < h8_len {
            self.h8_tab.resize(h8_len, Row8::default());
        }
        self.h8_tab[..h8_len].fill(Row8::default());

        let lit_len = max_block + 1;
        if self.lit_pre.len() < lit_len {
            self.lit_pre.resize(lit_len, 0);
        }
        let sub_len = max_block + 128;
        if self.sub_lit_pre.len() < sub_len {
            self.sub_lit_pre.resize(sub_len, 0);
        }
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

struct FastEncoder<'a, K: LcpKernel> {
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
}

impl<'a, K: LcpKernel> FastEncoder<'a, K> {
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
        }
    }

    #[inline(always)]
    fn insert_upto(&mut self, p: usize) {
        if self.next_ins + MIN_DIS > p {
            return;
        }
        let end = p - MIN_DIS + 1;
        let h3_bits = self.h3_bits;
        let h4_bits = self.h4_bits;
        let h8_bits = self.h8_bits;
        let h3_tab = &mut self.scratch.h3_tab;
        let h4_tab = &mut self.scratch.h4_tab;
        let h8_tab = &mut self.scratch.h8_tab;
        let src = self.src;

        for q in self.next_ins..end {
            let w = load_u64_le(src, q);
            h3_tab[hash3(w, h3_bits)] = q as u16;
            let h4 = hash4(w, h4_bits);
            h4_tab[(h4 >> 8) as usize] = slot(h4, q);
            let h8 = hash8(w, h8_bits);
            push_row8(&mut h8_tab[(h8 >> 8) as usize].0, slot(h8, q));
        }
        self.next_ins = end;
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

    fn best_at(&mut self, p: usize, be: usize, rep_dis: u32, run: u32) -> Cand {
        let mut best = Cand::NONE;
        let max_len = be - p;
        self.insert_upto(p);

        let head: [u8; 32] = self.src[p..p + 32].try_into().unwrap();

        // (1) Repeat distance candidate.
        let rep_mlen = mlen(
            &self.kernel,
            self.src,
            p,
            p - rep_dis as usize,
            &head,
            max_len,
        ) as u32;
        if rep_mlen >= 1 {
            self.consider(&mut best, p, TK_REP, rep_mlen, rep_dis, run, rep_dis);
        }

        if max_len < MIN_NEW_TOK_MATCH_LEN {
            return best;
        }

        let w = load_u64_le(self.src, p);
        let h4 = hash4(w, self.h4_bits);
        let h8 = hash8(w, self.h8_bits);

        let min_d = MIN_DIS as u32;
        let max_off = (ENC_WINDOW as usize).min(p) as u32 - min_d;

        // (2) 3-byte hash table (short 1-byte-offset matches only).
        let near_slot = u32::from(self.scratch.h3_tab[hash3(w, self.h3_bits)]);
        let near_dis = (p as u32).wrapping_sub(near_slot) & 0xFFFF;
        if near_dis.wrapping_sub(min_d) < NEAR_MAX && near_dis != rep_dis {
            let len = mlen(
                &self.kernel,
                self.src,
                p,
                p - near_dis as usize,
                &head,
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
        let slot4 = self.scratch.h4_tab[(h4 >> 8) as usize];
        let dis4 = (p as u32).wrapping_sub(slot4) & PMASK;
        if (slot4 >> 24) == (h4 & 255) && dis4.wrapping_sub(min_d) <= max_off && dis4 != rep_dis {
            let len = mlen(
                &self.kernel,
                self.src,
                p,
                p - dis4 as usize,
                &head,
                max_len,
            ) as u32;
            if len >= min_len(dis4) {
                self.consider(&mut best, p, kind_of(dis4), len, dis4, run, rep_dis);
            }
        }

        // (4) 8-byte tagged 8-way associative hash table.
        let row: [u32; ROW8] = self.scratch.h8_tab[(h8 >> 8) as usize].0;
        let mut hits = eqmask8(&row, h8 & 255);
        let mut row_mlen = 0u32;
        let mut row_dis = 0u32;
        while hits != 0 {
            let idx = hits.trailing_zeros() as usize;
            let dis = (p as u32).wrapping_sub(row[idx]) & PMASK;
            if dis.wrapping_sub(min_d) <= max_off && dis != rep_dis {
                let len = mlen(
                    &self.kernel,
                    self.src,
                    p,
                    p - dis as usize,
                    &head,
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

        best
    }

    fn parse(&mut self, bs: usize, be: usize) {
        self.scratch.coder.tokens.clear();
        let mut rep_dis = self.scratch.coder.rep_dis;
        let mut anchor = bs;
        let mut p = bs;

        while p < be {
            let mut cur = self.best_at(p, be, rep_dis, (p - anchor) as u32);
            if cur.kind == TK_LIT {
                p += 1;
                continue;
            }

            let mut q = p;
            while q + 1 < be {
                let c = self.best_at(q + 1, be, rep_dis, (q + 1 - anchor) as u32);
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

fn encode_l11_with<K: LcpKernel>(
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
    frame_entropy_stream(src, dst, |bs, be, out| enc.encode_block(bs, be, out))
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
