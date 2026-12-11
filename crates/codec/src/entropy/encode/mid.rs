//! Level 12 Entropy encoder (`entropy_mid`).
//!
//! Port of upstream `misa77` `src/compressor_zoo/entropy_mid_cimpl.h` under
//! `#![forbid(unsafe_code)]` and `#![no_std]` + `alloc`.
//!
//! Uses 3/4/8/16-byte hash tables, candidate gathering with long-match skipping
//! and back-extension, 2-arrival repeat-distance-aware DP with 8-lane length cost
//! relaxation (scalar and `fearless_simd`, 100% byte-identical), and the shared
//! [`EntropyBlockCoder`](crate::entropy::writer::EntropyBlockCoder).
//!
//! # Upstream Compatibility
//!
//! Produces **100% byte-for-byte identical** streams to upstream `entropy_mid_cimpl`
//! (`8abad1d`) on all standard fixtures and Silesia files.
//!
//! Implementation divergences:
//! - Replaces C++ multi-TU intrinsics and `__builtin_prefetch` with safe batched
//!   table lookups (`TABLE_BATCH = 32`), staggered DP lanes (`DP_STAGGER = 168`) to
//!   avoid L1 set-aliasing across arrival arrays, single-entry `fearless_simd` 8-lane
//!   relaxation, and reusable `MidScratch` inside [`EntropyEncodeScratch`].
//! - Retains [`encode_l12_scalar`] as a permanent scalar reference oracle.

use alloc::vec::Vec;

use crate::{
    entropy::{
        BLOCK_SIZE, MAX_LIT, MIN_DIS, PREFIX_SIZE, SUFFIX_SIZE,
        encode::{
            EntropyEncodeScratch,
            hash_tables::{
                PMASK, hash3, hash4, hash8, hash16, load_u64_le, mlen_loaded, push_row, slot,
                table_bits,
            },
        },
        writer::{
            ENC_WINDOW, MAX_LIT_CMD, PriceTable, RUN_TAB, TK_LIT, TK_REP, Token,
            frame_entropy_stream, kind_of, min_len,
        },
    },
    error::Error,
    light::encode::{LcpKernel, ScalarLcp},
};

const H3_MAX_BITS: u32 = 16;
const H4_MAX_BITS: u32 = 20;
const H8_MAX_BITS: u32 = 20;
const H16_MAX_BITS: u32 = 20;

const ROW8_MID: usize = 4;
const ROW16_MID: usize = 2;
const SLOT_CNT: usize = 1 + 1 + ROW8_MID + ROW16_MID;

const ALL_LENS: u32 = 32;
const WHOLE_ONLY: u32 = ALL_LENS + 1;

const SKIP_MIN_LEN: u32 = 8;
const SKIP_HEAD: u32 = 2;
const SKIP_TAIL: u32 = 1;
const BACK_MAX: u32 = 8;
const NICE_LEN: u32 = 256;

const UNREACHED: u32 = 0x3FFF_FFFF;
const NO_PRICE: u32 = UNREACHED + 1;

const STEP_KIND_SHIFT: u32 = 24;
const STEP_FROM_SHIFT: u32 = 23;
const STEP_LEN_MASK: u32 = (1u32 << STEP_FROM_SHIFT) - 1;

const LANES: usize = 8;
const DP_SLACK: usize = 48;
const DP_STAGGER: usize = 168;

const TABLE_BATCH: usize = 32;
const BLOOM_WORDS: usize = 16;
const BLOOM_MASK: usize = BLOOM_WORDS * 64 - 1;

const _: () = {
    assert!(TABLE_BATCH == MIN_DIS);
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

const _: () = {
    assert!(ENC_WINDOW < (1u32 << 24));
    assert!(SKIP_TAIL <= SKIP_MIN_LEN);
    assert!(BACK_MAX <= 8);
    assert!(BLOCK_SIZE <= STEP_LEN_MASK as usize);
    assert!((ALL_LENS as usize) + LANES <= DP_SLACK);
    assert!((ALL_LENS as usize) + LANES <= crate::entropy::writer::LEN_TAB + 1);
};

#[derive(Copy, Clone, Debug, Default)]
#[repr(C, align(16))]
struct Row4([u32; ROW8_MID]);

#[derive(Copy, Clone, Debug, Default)]
#[repr(C, align(8))]
struct Row2([u32; ROW16_MID]);

#[derive(Copy, Clone, Debug, Default)]
struct Cand {
    /// `[first_len: 8 bits][dis: 24 bits]`
    first_dis: u32,
    len: u32,
}

/// Reusable workspace for Level 12 (`entropy_mid`), retained lazily inside
/// [`EntropyEncodeScratch`].
#[derive(Debug)]
pub(crate) struct MidScratch {
    h3_tab: Vec<u32>,
    h4_tab: Vec<u32>,
    h8_tab: Vec<Row4>,
    h16_tab: Vec<Row2>,
    cands: Vec<Cand>,
    cand_at: Vec<u32>,
    back_len: Vec<u32>,
    back_dis: Vec<u32>,
    nice_at: Vec<u32>,
    dp_mem: Vec<u32>,
    len_price: [[[u32; ALL_LENS as usize + LANES]; RUN_TAB + 1]; 2],
}

impl Default for MidScratch {
    fn default() -> Self {
        Self {
            h3_tab: Vec::new(),
            h4_tab: Vec::new(),
            h8_tab: Vec::new(),
            h16_tab: Vec::new(),
            cands: Vec::new(),
            cand_at: Vec::new(),
            back_len: Vec::new(),
            back_dis: Vec::new(),
            nice_at: Vec::new(),
            dp_mem: Vec::new(),
            len_price: [[[0; ALL_LENS as usize + LANES]; RUN_TAB + 1]; 2],
        }
    }
}

impl MidScratch {
    fn prepare(
        &mut self,
        max_block: usize,
        h3_bits: u32,
        h4_bits: u32,
        h8_bits: u32,
        h16_bits: u32,
    ) -> usize {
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
            self.h8_tab.resize(h8_len, Row4::default());
        }
        self.h8_tab[..h8_len].fill(Row4::default());

        let h16_len = 1usize << h16_bits;
        if self.h16_tab.len() < h16_len {
            self.h16_tab.resize(h16_len, Row2::default());
        }
        self.h16_tab[..h16_len].fill(Row2::default());

        let cands_need = (SLOT_CNT + 1) * max_block + 1;
        if self.cands.len() < cands_need {
            self.cands.resize(cands_need, Cand::default());
        }
        if self.cand_at.len() < max_block + 1 {
            self.cand_at.resize(max_block + 1, 0);
        }
        if self.back_len.len() < max_block {
            self.back_len.resize(max_block, 0);
        }
        if self.back_dis.len() < max_block {
            self.back_dis.resize(max_block, 0);
        }
        self.nice_at.clear();

        let dp_stride = max_block + 1 + DP_SLACK + DP_STAGGER;
        let dp_need = 6 * dp_stride;
        if self.dp_mem.len() < dp_need {
            self.dp_mem.resize(dp_need, 0);
        }
        dp_stride
    }
}

/// Kernel policy for Level 12 (`entropy_mid`), combining 32-byte LCP and
/// 8-lane DP relaxation (dispatched once per stream).
trait MidKernel: LcpKernel {
    #[allow(clippy::too_many_arguments)]
    fn relax_chunk<const WITH_SECOND: bool>(
        &self,
        key0: &mut [u32; LANES],
        rep0: &mut [u32; LANES],
        step0: &mut [u32; LANES],
        key1: &mut [u32; LANES],
        rep1: &mut [u32; LANES],
        step1: &mut [u32; LANES],
        base: u32,
        prices: &[u32; LANES],
        dis: u32,
        step_base: u32,
        len: u32,
        valid_cnt: u32,
    );
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn relax_chunk_scalar<const WITH_SECOND: bool>(
    key0: &mut [u32; LANES],
    rep0: &mut [u32; LANES],
    step0: &mut [u32; LANES],
    key1: &mut [u32; LANES],
    rep1: &mut [u32; LANES],
    step1: &mut [u32; LANES],
    base: u32,
    prices: &[u32; LANES],
    dis: u32,
    step_base: u32,
    len: u32,
    valid_cnt: u32,
) {
    let mut j = 0usize;
    while j < LANES {
        let new_key = base.wrapping_add(prices[j]);
        debug_assert!(new_key < (1u32 << 31));
        debug_assert!(key0[j] < (1u32 << 31));
        let new_step = step_base | (len + j as u32);
        let valid = (j as u32) < valid_cnt;
        let wins = valid && new_key < key0[j];

        if WITH_SECOND {
            let other = rep0[j] != dis;
            if wins && other {
                key1[j] = key0[j];
                rep1[j] = rep0[j];
                step1[j] = step0[j];
            } else if !wins && valid && other && new_key < key1[j] {
                key1[j] = new_key;
                rep1[j] = dis;
                step1[j] = new_step;
            }
        }

        if wins {
            key0[j] = new_key;
            rep0[j] = dis;
            step0[j] = new_step;
        }
        j += 1;
    }
}

impl MidKernel for ScalarLcp {
    #[inline(always)]
    fn relax_chunk<const WITH_SECOND: bool>(
        &self,
        key0: &mut [u32; LANES],
        rep0: &mut [u32; LANES],
        step0: &mut [u32; LANES],
        key1: &mut [u32; LANES],
        rep1: &mut [u32; LANES],
        step1: &mut [u32; LANES],
        base: u32,
        prices: &[u32; LANES],
        dis: u32,
        step_base: u32,
        len: u32,
        valid_cnt: u32,
    ) {
        relax_chunk_scalar::<WITH_SECOND>(
            key0, rep0, step0, key1, rep1, step1, base, prices, dis, step_base, len, valid_cnt,
        );
    }
}

#[cfg(feature = "simd")]
impl<S: fearless_simd::Simd> MidKernel for crate::light::encode::SimdLcp<S> {
    #[inline(always)]
    fn relax_chunk<const WITH_SECOND: bool>(
        &self,
        key0: &mut [u32; LANES],
        rep0: &mut [u32; LANES],
        step0: &mut [u32; LANES],
        key1: &mut [u32; LANES],
        rep1: &mut [u32; LANES],
        step1: &mut [u32; LANES],
        base: u32,
        prices: &[u32; LANES],
        dis: u32,
        step_base: u32,
        len: u32,
        valid_cnt: u32,
    ) {
        use fearless_simd::{i32x8, prelude::*, u32x8};

        const LANE_OFFS: [u32; 8] = [0, 1, 2, 3, 4, 5, 6, 7];
        const LANE_OFFS_I32: [i32; 8] = [0, 1, 2, 3, 4, 5, 6, 7];

        let simd = self.0;
        let new_key = u32x8::splat(simd, base) + u32x8::from_slice(simd, prices);
        let new_rep = u32x8::splat(simd, dis);
        let new_step =
            u32x8::splat(simd, step_base | len) + u32x8::from_slice(simd, &LANE_OFFS);

        let k0 = u32x8::from_slice(simd, key0);
        let r0 = u32x8::from_slice(simd, rep0);
        let s0 = u32x8::from_slice(simd, step0);

        let valid_m =
            i32x8::from_slice(simd, &LANE_OFFS_I32).simd_lt(i32x8::splat(simd, valid_cnt as i32));
        // Every DP key and `base + price` stays strictly below 2^31, so signed
        // `i32x8::simd_lt` is bit-identical to unsigned `u32` comparison and maps
        // directly to a single `vpcmpgtd` on x86-64 without sign-bit biasing.
        let new_key_i = i32x8::from_bytes(new_key.to_bytes());
        let k0_i = i32x8::from_bytes(k0.to_bytes());
        let wins = valid_m & new_key_i.simd_lt(k0_i);

        if WITH_SECOND {
            let k1 = u32x8::from_slice(simd, key1);
            let r1 = u32x8::from_slice(simd, rep1);
            let s1 = u32x8::from_slice(simd, step1);

            let other = !r0.simd_eq(new_rep);
            let down = wins & other;
            let second = (!wins)
                & valid_m
                & other
                & new_key_i.simd_lt(i32x8::from_bytes(k1.to_bytes()));

            second.select(new_key, down.select(k0, k1)).store_slice(key1);
            second.select(new_rep, down.select(r0, r1)).store_slice(rep1);
            second.select(new_step, down.select(s0, s1)).store_slice(step1);
        }

        wins.select(new_key, k0).store_slice(key0);
        wins.select(new_rep, r0).store_slice(rep0);
        wins.select(new_step, s0).store_slice(step0);
    }
}

struct DpSlices<'a> {
    key0: &'a mut [u32],
    rep0: &'a mut [u32],
    step0: &'a mut [u32],
    key1: &'a mut [u32],
    rep1: &'a mut [u32],
    step1: &'a mut [u32],
}

impl<'a> DpSlices<'a> {
    fn from_mem(dp_mem: &'a mut [u32], dp_stride: usize, dp_len: usize) -> Self {
        let (key0, rest) = dp_mem.split_at_mut(dp_stride);
        let (rep0, rest) = rest.split_at_mut(dp_stride);
        let (step0, rest) = rest.split_at_mut(dp_stride);
        let (key1, rest) = rest.split_at_mut(dp_stride);
        let (rep1, rest) = rest.split_at_mut(dp_stride);
        let (step1, _) = rest.split_at_mut(dp_stride);
        Self {
            key0: &mut key0[..dp_len],
            rep0: &mut rep0[..dp_len],
            step0: &mut step0[..dp_len],
            key1: &mut key1[..dp_len],
            rep1: &mut rep1[..dp_len],
            step1: &mut step1[..dp_len],
        }
    }

    #[inline(always)]
    fn arrive(&mut self, q: usize, new_key: u32, new_rep: u32, new_step: u32) {
        let k0 = self.key0[q];
        let r0 = self.rep0[q];
        let s0 = self.step0[q];
        if new_key < k0 {
            if r0 != new_rep {
                self.key1[q] = k0;
                self.rep1[q] = r0;
                self.step1[q] = s0;
            }
            self.key0[q] = new_key;
            self.rep0[q] = new_rep;
            self.step0[q] = new_step;
        } else if new_rep != r0 && new_key < self.key1[q] {
            self.key1[q] = new_key;
            self.rep1[q] = new_rep;
            self.step1[q] = new_step;
        }
    }

    #[inline(always)]
    #[allow(clippy::too_many_arguments)]
    fn relax<const WITH_SECOND: bool, K: MidKernel>(
        &mut self,
        kernel: &K,
        i: usize,
        base: u32,
        price_row: &[u32; ALL_LENS as usize + LANES],
        dis: u32,
        step_base: u32,
        first_len: u32,
        last_len: u32,
    ) {
        let last_len = last_len.min(ALL_LENS);
        let mut len = first_len;
        let mut dummy_k1 = [0u32; LANES];
        let mut dummy_r1 = [0u32; LANES];
        let mut dummy_s1 = [0u32; LANES];
        while len <= last_len {
            let q = i + len as usize;
            let valid_cnt = (last_len - len + 1).min(LANES as u32);
            let prices: &[u32; LANES] = price_row[len as usize..len as usize + LANES]
                .try_into()
                .unwrap();
            let k0: &mut [u32; LANES] = (&mut self.key0[q..q + LANES]).try_into().unwrap();
            let r0: &mut [u32; LANES] = (&mut self.rep0[q..q + LANES]).try_into().unwrap();
            let s0: &mut [u32; LANES] = (&mut self.step0[q..q + LANES]).try_into().unwrap();
            if WITH_SECOND {
                let k1: &mut [u32; LANES] = (&mut self.key1[q..q + LANES]).try_into().unwrap();
                let r1: &mut [u32; LANES] = (&mut self.rep1[q..q + LANES]).try_into().unwrap();
                let s1: &mut [u32; LANES] = (&mut self.step1[q..q + LANES]).try_into().unwrap();
                kernel.relax_chunk::<true>(
                    k0, r0, s0, k1, r1, s1, base, prices, dis, step_base, len, valid_cnt,
                );
            } else {
                kernel.relax_chunk::<false>(
                    k0,
                    r0,
                    s0,
                    &mut dummy_k1,
                    &mut dummy_r1,
                    &mut dummy_s1,
                    base,
                    prices,
                    dis,
                    step_base,
                    len,
                    valid_cnt,
                );
            }
            len += LANES as u32;
        }
    }
}

struct MidEncoder<'a, K: MidKernel> {
    src: &'a [u8],
    scratch: &'a mut EntropyEncodeScratch,
    kernel: K,
    h3_bits: u32,
    h4_bits: u32,
    h8_bits: u32,
    h16_bits: u32,
    dp_stride: usize,
    next_ins: usize,
}

impl<'a, K: MidKernel> MidEncoder<'a, K> {
    fn new(
        src: &'a [u8],
        scratch: &'a mut EntropyEncodeScratch,
        kernel: K,
        max_block: usize,
    ) -> Self {
        let h3_bits = table_bits(H3_MAX_BITS, src.len());
        let h4_bits = table_bits(H4_MAX_BITS, src.len());
        let h8_bits = table_bits(H8_MAX_BITS, src.len());
        let h16_bits = table_bits(H16_MAX_BITS, src.len());
        scratch.coder.reset(max_block);
        let dp_stride = scratch
            .prepare_mid()
            .prepare(max_block, h3_bits, h4_bits, h8_bits, h16_bits);
        Self {
            src,
            scratch,
            kernel,
            h3_bits,
            h4_bits,
            h8_bits,
            h16_bits,
            dp_stride,
            next_ins: 0,
        }
    }

    #[inline(always)]
    #[allow(clippy::too_many_arguments)]
    fn slot_len_with(
        kernel: &K,
        src: &[u8],
        p: usize,
        dis: u32,
        ok: bool,
        head: K::Query,
        max_len: usize,
        floor_len: u32,
    ) -> u32 {
        let valid = ok
            && dis.wrapping_sub(MIN_DIS as u32) <= ENC_WINDOW - MIN_DIS as u32
            && (dis as usize) <= p;
        if !valid {
            return 0;
        }
        let cand = p - dis as usize;
        let len = mlen_loaded(kernel, src, p, cand, head, max_len) as u32;
        if len >= floor_len { len } else { 0 }
    }

    #[inline(always)]
    fn table_pass(&mut self, bs: usize, be: usize) {
        crate::zone!("entropy.encode.find_matches");
        let block_len = be - bs;
        let h3_bits = self.h3_bits;
        let h4_bits = self.h4_bits;
        let h8_bits = self.h8_bits;
        let h16_bits = self.h16_bits;
        let h3_mask = (1usize << h3_bits) - 1;
        let h4_mask = (1usize << h4_bits) - 1;
        let h8_mask = (1usize << h8_bits) - 1;
        let h16_mask = (1usize << h16_bits) - 1;

        let src = self.src;
        let kernel = &self.kernel;
        let mid = self.scratch.mid.as_deref_mut().unwrap();
        mid.nice_at.clear();

        let h3_tab = &mut mid.h3_tab[..=h3_mask];
        let h4_tab = &mut mid.h4_tab[..=h4_mask];
        let h8_tab = &mut mid.h8_tab[..=h8_mask];
        let h16_tab = &mut mid.h16_tab[..=h16_mask];
        let cands = &mut mid.cands[..(SLOT_CNT + 1) * block_len + 1];
        let cand_at = &mut mid.cand_at[..=block_len];
        let back_len = &mut mid.back_len[..block_len];
        let back_dis = &mut mid.back_dis[..block_len];
        let nice_at = &mut mid.nice_at;

        let mut next_ins = self.next_ins;
        let mut cnt = 0usize;

        let mut force_pos = 0u32;
        let mut force_len = 0u32;
        let mut force_dis = 0u32;
        let mut skip_lo = 0u32;
        let mut skip_hi = 0u32;

        // Per-batch query scratch (kept on stack in L1 cache).
        let mut q_idx3 = [0u32; TABLE_BATCH];
        let mut q_h4 = [0u32; TABLE_BATCH];
        let mut q_h8 = [0u32; TABLE_BATCH];
        let mut q_h16 = [0u32; TABLE_BATCH];
        let mut q_v3 = [0u32; TABLE_BATCH];
        let mut q_v4 = [0u32; TABLE_BATCH];
        let mut q_r8 = [[0u32; ROW8_MID]; TABLE_BATCH];
        let mut q_r16 = [[0u32; ROW16_MID]; TABLE_BATCH];

        // Saved hashes for the trailing `MIN_DIS` positions of the previous batch
        // so consecutive batches compute each position's hashes only once.
        let mut prev_idx3 = [0u32; MIN_DIS];
        let mut prev_h4 = [0u32; MIN_DIS];
        let mut prev_h8 = [0u32; MIN_DIS];
        let mut prev_h16 = [0u32; MIN_DIS];
        let mut prev_end = 0usize;

        let mut i0 = 0usize;
        while i0 < block_len {
            let i0_u32 = i0 as u32;
            if i0_u32 >= skip_lo && i0_u32 < skip_hi {
                let skip_end = (skip_hi as usize).min(block_len);
                let ok_min = min_len(force_dis);
                let fd = force_dis | (WHOLE_ONLY << 24);
                for i_usize in i0..skip_end {
                    cand_at[i_usize] = cnt as u32;
                    back_len[i_usize] = 0;
                    let rest = force_len - (i_usize as u32 - force_pos);
                    cands[cnt] = Cand {
                        first_dis: fd,
                        len: rest,
                    };
                    cnt += usize::from(rest >= ok_min);
                }
                i0 = skip_end;
                continue;
            }

            let p0 = bs + i0;
            let b = TABLE_BATCH.min(block_len - i0);

            // Catch up any deferred inserts before `p0 - MIN_DIS` (e.g. after a long skip).
            let ins_start = p0 - MIN_DIS;
            if next_ins < ins_start {
                let mut q0 = next_ins;
                while q0 < ins_start {
                    let chunk = TABLE_BATCH.min(ins_start - q0);
                    for j in 0..chunk {
                        let q = q0 + j;
                        let w = load_u64_le(src, q);
                        let w2 = load_u64_le(src, q + 8);
                        q_idx3[j] = hash3(w, h3_bits) as u32;
                        q_h4[j] = hash4(w, h4_bits);
                        q_h8[j] = hash8(w, h8_bits);
                        q_h16[j] = hash16(w, w2, h16_bits);
                    }
                    for j in 0..chunk {
                        let q = q0 + j;
                        h3_tab[(q_idx3[j] as usize) & h3_mask] = q as u32;
                        let h4 = q_h4[j];
                        h4_tab[((h4 >> 8) as usize) & h4_mask] = slot(h4, q);
                        let h8 = q_h8[j];
                        push_row(&mut h8_tab[((h8 >> 8) as usize) & h8_mask].0, slot(h8, q));
                        let h16 = q_h16[j];
                        push_row(
                            &mut h16_tab[((h16 >> 8) as usize) & h16_mask].0,
                            slot(h16, q),
                        );
                    }
                    q0 += chunk;
                }
                next_ins = ins_start;
            }
            debug_assert_eq!(next_ins, ins_start);

            // Phase 1a: compute query hashes for `p0..p0 + b` and build bloom masks.
            let mut m3 = [0u64; BLOOM_WORDS];
            let mut m4 = [0u64; BLOOM_WORDS];
            let mut m8 = [0u64; BLOOM_WORDS];
            let mut m16 = [0u64; BLOOM_WORDS];

            for k in 0..b {
                let p = p0 + k;
                let w = load_u64_le(src, p);
                let w2 = load_u64_le(src, p + 8);
                let i3 = hash3(w, h3_bits) as u32;
                let h4 = hash4(w, h4_bits);
                let h8 = hash8(w, h8_bits);
                let h16 = hash16(w, w2, h16_bits);
                q_idx3[k] = i3;
                q_h4[k] = h4;
                q_h8[k] = h8;
                q_h16[k] = h16;
                bloom_set(&mut m3, i3 as usize);
                bloom_set(&mut m4, (h4 >> 8) as usize);
                bloom_set(&mut m8, (h8 >> 8) as usize);
                bloom_set(&mut m16, (h16 >> 8) as usize);
            }

            // Phase 1b: branchless, bounds-check-free read burst across all 4 tables for MLP.
            for k in 0..b {
                q_v3[k] = h3_tab[(q_idx3[k] as usize) & h3_mask];
                q_v4[k] = h4_tab[((q_h4[k] >> 8) as usize) & h4_mask];
                q_r8[k] = h8_tab[((q_h8[k] >> 8) as usize) & h8_mask].0;
                q_r16[k] = h16_tab[((q_h16[k] >> 8) as usize) & h16_mask].0;
            }

            // Phase 2: apply the `b` inserts `ins_start..ins_start + b` (which hit L1/L2
            // from the previous batch's Phase 1b) and forward-patch any colliding queries `k >= j`.
            if prev_end != p0 {
                for j in 0..b {
                    let q = ins_start + j;
                    let w = load_u64_le(src, q);
                    let w2 = load_u64_le(src, q + 8);
                    prev_idx3[j] = hash3(w, h3_bits) as u32;
                    prev_h4[j] = hash4(w, h4_bits);
                    prev_h8[j] = hash8(w, h8_bits);
                    prev_h16[j] = hash16(w, w2, h16_bits);
                }
            }

            for j in 0..b {
                let q = ins_start + j;
                let i3 = prev_idx3[j];
                let h4 = prev_h4[j];
                let h8 = prev_h8[j];
                let h16 = prev_h16[j];

                let idx3 = (i3 as usize) & h3_mask;
                h3_tab[idx3] = q as u32;
                if bloom_test(&m3, idx3) {
                    for k in j..b {
                        if q_idx3[k] == i3 {
                            q_v3[k] = q as u32;
                        }
                    }
                }

                let idx4_u32 = h4 >> 8;
                let idx4 = (idx4_u32 as usize) & h4_mask;
                let s4 = slot(h4, q);
                h4_tab[idx4] = s4;
                if bloom_test(&m4, idx4) {
                    for k in j..b {
                        if (q_h4[k] >> 8) == idx4_u32 {
                            q_v4[k] = s4;
                        }
                    }
                }

                let idx8_u32 = h8 >> 8;
                let idx8 = (idx8_u32 as usize) & h8_mask;
                let s8 = slot(h8, q);
                push_row(&mut h8_tab[idx8].0, s8);
                if bloom_test(&m8, idx8) {
                    for k in j..b {
                        if (q_h8[k] >> 8) == idx8_u32 {
                            push_row(&mut q_r8[k], s8);
                        }
                    }
                }

                let idx16_u32 = h16 >> 8;
                let idx16 = (idx16_u32 as usize) & h16_mask;
                let s16 = slot(h16, q);
                push_row(&mut h16_tab[idx16].0, s16);
                if bloom_test(&m16, idx16) {
                    for k in j..b {
                        if (q_h16[k] >> 8) == idx16_u32 {
                            push_row(&mut q_r16[k], s16);
                        }
                    }
                }
            }
            next_ins = ins_start + b;

            if b == TABLE_BATCH {
                prev_idx3 = q_idx3;
                prev_h4 = q_h4;
                prev_h8 = q_h8;
                prev_h16 = q_h16;
                prev_end = p0 + b;
            } else {
                prev_end = 0;
            }

            // Phase 3: evaluate match lengths, emit candidates, and update back-extensions.
            for k in 0..b {
                let i_usize = i0 + k;
                let i = i_usize as u32;
                let p = bs + i_usize;
                cand_at[i_usize] = cnt as u32;
                back_len[i_usize] = 0;

                if i >= skip_lo && i < skip_hi {
                    let rest = force_len - (i - force_pos);
                    cands[cnt] = Cand {
                        first_dis: force_dis | (WHOLE_ONLY << 24),
                        len: rest,
                    };
                    cnt += usize::from(rest >= min_len(force_dis));
                    continue;
                }

                let max_len = be - p;
                let head = kernel.load_query(src[p..p + 32].try_into().unwrap());
                let mut best_len = 0u32;
                let mut best_dis = 0u32;
                let mut has_force_dis = false;

                macro_rules! record_slot {
                    ($l:expr, $d:expr) => {{
                        let l: u32 = $l;
                        if l != 0 {
                            let d: u32 = $d;
                            let first_len = min_len(d);
                            let ok = l >= first_len;
                            cands[cnt] = Cand {
                                first_dis: d | (first_len << 24),
                                len: l,
                            };
                            cnt += usize::from(ok);

                            if l > best_len || (l == best_len && d < best_dis) {
                                best_len = l;
                                best_dis = d;
                            }
                            has_force_dis |= d == force_dis;

                            if ok && p >= (d as usize) + 8 {
                                let x =
                                    load_u64_le(src, p - 8) ^ load_u64_le(src, p - 8 - d as usize);
                                let back = (x.leading_zeros() >> 3).min(i).min(BACK_MAX);
                                for bk in 1..=back {
                                    let idx = i_usize - bk as usize;
                                    if back_len[idx] < l + bk {
                                        back_len[idx] = l + bk;
                                        back_dis[idx] = d;
                                    }
                                }
                            }
                        }
                    }};
                }

                // Slot 0: 3-byte hash table (untagged full position).
                let v3 = q_v3[k];
                let d3 = (p as u32).wrapping_sub(v3);
                let l3 = Self::slot_len_with(kernel, src, p, d3, true, head, max_len, 3);
                let l3 = if l3 == 3 && min_len(d3) > 3 { 0 } else { l3 };
                record_slot!(l3, d3);

                // Slot 1: 4-byte tagged hash table.
                let v4 = q_v4[k];
                if (v4 >> 24) == (q_h4[k] & 255) {
                    let d4 = (p as u32).wrapping_sub(v4) & PMASK;
                    let l4 = Self::slot_len_with(kernel, src, p, d4, true, head, max_len, 4);
                    record_slot!(l4, d4);
                }

                // Slots 2..6: 8-byte tagged 4-way hash table.
                let tag8 = q_h8[k] & 255;
                for v in q_r8[k] {
                    if (v >> 24) == tag8 {
                        let d = (p as u32).wrapping_sub(v) & PMASK;
                        let l = Self::slot_len_with(kernel, src, p, d, true, head, max_len, 4);
                        record_slot!(l, d);
                    }
                }

                // Slots 6..8: 16-byte tagged 2-way hash table.
                let tag16 = q_h16[k] & 255;
                for v in q_r16[k] {
                    if (v >> 24) == tag16 {
                        let d = (p as u32).wrapping_sub(v) & PMASK;
                        let l = Self::slot_len_with(kernel, src, p, d, true, head, max_len, 4);
                        record_slot!(l, d);
                    }
                }

                if i > force_pos && i < force_pos + force_len {
                    let rest = force_len - (i - force_pos);
                    cands[cnt] = Cand {
                        first_dis: force_dis | (WHOLE_ONLY << 24),
                        len: rest,
                    };
                    cnt += usize::from(rest >= min_len(force_dis) && !has_force_dis);
                }

                if best_len >= SKIP_MIN_LEN && i + best_len > force_pos + force_len {
                    force_pos = i;
                    force_len = best_len;
                    force_dis = best_dis;
                    skip_lo = i + 1 + SKIP_HEAD;
                    skip_hi = i + best_len - SKIP_TAIL;
                }

                if best_len >= NICE_LEN {
                    nice_at.push(i);
                }
            }

            i0 += b;
        }

        self.next_ins = next_ins;
        cand_at[block_len] = cnt as u32;
        nice_at.push(u32::MAX);
    }

    #[inline(always)]
    fn forward(&mut self, bs: usize, be: usize) {
        crate::zone!("entropy.encode.parse");
        let block_len = be - bs;
        let prices = self.scratch.coder.prices();
        let initial_rep_dis = self.scratch.coder.rep_dis;
        let mid = self.scratch.mid.as_deref_mut().unwrap();

        for c in 0..2usize {
            for run in 0..=RUN_TAB {
                for len in 0..(ALL_LENS as usize + LANES) {
                    let p = prices.carry_price[c][len][run];
                    mid.len_price[c][run][len] = if p >= PriceTable::COST_INF { NO_PRICE } else { p };
                }
            }
        }

        let whole_cmd_price = prices.cmd[MAX_LIT_CMD as usize];
        let dp_len = block_len + DP_SLACK;
        let mut dp = DpSlices::from_mem(&mut mid.dp_mem, self.dp_stride, dp_len);
        dp.key0.fill(UNREACHED);
        dp.key1.fill(UNREACHED);
        dp.key0[0] = 0;
        dp.rep0[0] = initial_rep_dis;
        dp.step0[0] = TK_LIT << STEP_KIND_SHIFT;

        let cands = &mid.cands;
        let cand_at = &mid.cand_at;
        let back_len = &mid.back_len;
        let back_dis = &mid.back_dis;
        let nice_at = &mid.nice_at;
        let len_price = &mid.len_price;
        let src = self.src;
        let kernel = &self.kernel;

        let mut nice_idx = 0usize;
        let mut skip_until = 0usize;

        for i in 0..block_len {
            while (nice_at[nice_idx] as usize) < i {
                nice_idx += 1;
            }
            if dp.key0[i] == UNREACHED || i < skip_until {
                continue;
            }

            let at = bs + i;
            let max_len = block_len - i;
            let head = kernel.load_query(src[at..at + 32].try_into().unwrap());

            let mut lits = [(0u32, 0u32, 0u32); 2];
            let mut lit_cnt = 0usize;

            for a in 0..2usize {
                let key_ai = if a == 0 { dp.key0[i] } else { dp.key1[i] };
                if key_ai == UNREACHED {
                    break;
                }
                let rep_dis = if a == 0 { dp.rep0[i] } else { dp.rep1[i] };
                let last = if a == 0 { dp.step0[i] } else { dp.step1[i] };
                let from = (a as u32) << STEP_FROM_SHIFT;

                let run = if (last >> STEP_KIND_SHIFT) == TK_LIT {
                    last & STEP_LEN_MASK
                } else {
                    0
                };

                let (run_rest, whole_cmds) = if (run as usize) > RUN_TAB {
                    let wc = (run - (MAX_LIT as u32 + 1)) / (MAX_LIT as u32);
                    (run - (MAX_LIT as u32) * wc, wc)
                } else {
                    (run, 0)
                };

                let whole_price = whole_cmds * whole_cmd_price;
                let cost = key_ai - (prices.run_extra[run_rest as usize] + whole_price);
                let base = cost + whole_price;

                let rep_len =
                    mlen_loaded(kernel, src, at, at - rep_dis as usize, head, max_len) as u32;

                if a == 0 && (rep_len >= NICE_LEN || nice_at[nice_idx] == i as u32) {
                    let resume = long_match(
                        &mut dp,
                        prices,
                        cands,
                        cand_at,
                        back_len,
                        back_dis,
                        i,
                        cost,
                        run,
                        rep_dis,
                        rep_len,
                    );
                    if resume != 0 {
                        skip_until = resume;
                        break;
                    }
                }

                // One more literal (offered after matches).
                {
                    let x = if prices.sub {
                        src[at].wrapping_sub(src[at - rep_dis as usize])
                    } else {
                        src[at]
                    };
                    lits[lit_cnt] = (
                        cost + prices.lit[x as usize] + prices.run_extra_price(run + 1),
                        rep_dis,
                        (TK_LIT << STEP_KIND_SHIFT) | from | (run + 1),
                    );
                    lit_cnt += 1;
                }

                // Repeat match.
                let rep_step = (TK_REP << STEP_KIND_SHIFT) | from;
                if rep_len != 0 && a == 1 {
                    let len = rep_len.min(ALL_LENS);
                    let price = len_price[0][run_rest as usize][len as usize];
                    if price < NO_PRICE {
                        dp.arrive(i + len as usize, base + price, rep_dis, rep_step | len);
                    }
                } else if rep_len != 0 {
                    dp.relax::<true, K>(
                        kernel,
                        i,
                        base,
                        &len_price[0][run_rest as usize],
                        rep_dis,
                        rep_step,
                        1,
                        rep_len.min(ALL_LENS),
                    );
                }
                if rep_len > ALL_LENS {
                    let price = prices.token_price(TK_REP, rep_len, run);
                    if price < PriceTable::COST_INF {
                        dp.arrive(i + rep_len as usize, cost + price, rep_dis, rep_step | rep_len);
                    }
                }

                // Arrival 1 skips non-repeat candidates.
                if a == 1 {
                    break;
                }

                let price_row_n = &len_price[1][run_rest as usize];
                let c_start = cand_at[i] as usize;
                let c_end = cand_at[i + 1] as usize;
                for c in &cands[c_start..c_end] {
                    let first_len = c.first_dis >> 24;
                    let len = c.len;
                    let fl = if first_len == WHOLE_ONLY {
                        len.min(WHOLE_ONLY)
                    } else {
                        first_len
                    };
                    try_match_cand(
                        &mut dp,
                        kernel,
                        prices,
                        price_row_n,
                        i,
                        cost,
                        base,
                        run,
                        rep_dis,
                        c.first_dis & 0x00FF_FFFF,
                        fl,
                        len,
                    );
                }
                if back_len[i] != 0 {
                    let d = back_dis[i];
                    try_match_cand(
                        &mut dp,
                        kernel,
                        prices,
                        price_row_n,
                        i,
                        cost,
                        base,
                        run,
                        rep_dis,
                        d,
                        min_len(d),
                        back_len[i].min(max_len as u32),
                    );
                }
            }

            for &(k, r, st) in &lits[..lit_cnt] {
                dp.arrive(i + 1, k, r, st);
            }
        }
    }

    fn backward(&mut self, block_len: usize) {
        let mid = self.scratch.mid.as_deref_mut().unwrap();
        let dp = DpSlices::from_mem(&mut mid.dp_mem, self.dp_stride, block_len + 1);
        let tokens = &mut self.scratch.coder.tokens;
        tokens.clear();

        let mut trail = 0u32;
        let mut seen_match = false;

        let mut i = block_len;
        let mut a = 0usize;
        while i > 0 {
            let (st, dis) = if a == 0 {
                (dp.step0[i], dp.rep0[i])
            } else {
                (dp.step1[i], dp.rep1[i])
            };
            let kind = st >> STEP_KIND_SHIFT;
            a = ((st >> STEP_FROM_SHIFT) & 1) as usize;

            if kind == TK_LIT {
                if seen_match {
                    tokens.last_mut().unwrap().lits += 1;
                } else {
                    trail += 1;
                }
                i -= 1;
            } else {
                let len = st & STEP_LEN_MASK;
                tokens.push(Token {
                    lits: 0,
                    len,
                    dist: dis,
                    kind: kind as u8,
                });
                seen_match = true;
                i -= len as usize;
            }
        }

        tokens.reverse();
        tokens.push(Token {
            lits: trail,
            len: 0,
            dist: 0,
            kind: TK_LIT as u8,
        });
    }

    #[inline(always)]
    fn encode_block(&mut self, bs: usize, be: usize, out: &mut [u8]) -> usize {
        let block_len = be - bs;
        self.table_pass(bs, be);

        if !self.scratch.coder.have_prices {
            self.scratch.coder.prior_prices();
            self.forward(bs, be);
            self.backward(block_len);
            self.scratch.coder.reprice_from_current_tokens(self.src, bs);
        } else {
            self.scratch.coder.prices_from_prev();
        }

        self.forward(bs, be);
        self.backward(block_len);
        self.scratch.coder.finish(self.src, bs, block_len, out)
    }
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn try_match_cand<K: MidKernel>(
    dp: &mut DpSlices<'_>,
    kernel: &K,
    prices: &PriceTable,
    price_row_n: &[u32; ALL_LENS as usize + LANES],
    i: usize,
    cost: u32,
    base: u32,
    run: u32,
    rep_dis: u32,
    dis: u32,
    first_len: u32,
    len: u32,
) {
    if dis == rep_dis {
        return;
    }
    let kind = kind_of(dis);
    let off_price = prices.offset_price(kind, dis);
    dp.relax::<false, K>(
        kernel,
        i,
        base + off_price,
        price_row_n,
        dis,
        kind << STEP_KIND_SHIFT,
        first_len,
        len.min(ALL_LENS),
    );
    if len > ALL_LENS {
        let price = prices.token_price(kind, len, run);
        if price < PriceTable::COST_INF {
            dp.arrive(
                i + len as usize,
                cost + price + off_price,
                dis,
                (kind << STEP_KIND_SHIFT) | len,
            );
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn long_match(
    dp: &mut DpSlices<'_>,
    prices: &PriceTable,
    cands: &[Cand],
    cand_at: &[u32],
    back_len: &[u32],
    back_dis: &[u32],
    i: usize,
    cost: u32,
    run: u32,
    rep_dis: u32,
    rep_len: u32,
) -> usize {
    let mut len = 0u32;
    let mut dis = 0u32;
    for c in &cands[cand_at[i] as usize..cand_at[i + 1] as usize] {
        if c.len > len {
            len = c.len;
            dis = c.first_dis & 0x00FF_FFFF;
        }
    }
    if back_len[i] > len {
        len = back_len[i];
        dis = back_dis[i];
    }

    if len.max(rep_len) < NICE_LEN {
        return 0;
    }

    let mut resume = len.max(rep_len);
    if rep_len >= NICE_LEN {
        let price = prices.token_price(TK_REP, rep_len, run);
        if price < PriceTable::COST_INF {
            dp.arrive(
                i + rep_len as usize,
                cost + price,
                rep_dis,
                (TK_REP << STEP_KIND_SHIFT) | rep_len,
            );
        }
        resume = resume.min(rep_len);
    }
    if len >= NICE_LEN && dis != rep_dis {
        let kind = kind_of(dis);
        let price = prices.token_price(kind, len, run);
        if price < PriceTable::COST_INF {
            dp.arrive(
                i + len as usize,
                cost + price + prices.offset_price(kind, dis),
                dis,
                (kind << STEP_KIND_SHIFT) | len,
            );
        }
        resume = resume.min(len);
    }
    i + resume as usize
}

#[inline(always)]
fn encode_l12_with<K: MidKernel>(
    src: &[u8],
    dst: &mut [u8],
    scratch: &mut EntropyEncodeScratch,
    kernel: K,
) -> Result<usize, Error> {
    if src.len() <= crate::entropy::SMALL_LIM {
        return frame_entropy_stream(src, dst, |_, _, _| unreachable!());
    }
    let max_block = BLOCK_SIZE.min(src.len() - PREFIX_SIZE - SUFFIX_SIZE);
    let mut enc = MidEncoder::new(src, scratch, kernel, max_block);
    // Avoid passing a closure across `frame_entropy_stream` so the active SIMD
    // target-feature context propagates directly into `table_pass` and `forward`.
    let bound_u64 = crate::wire::compress_bound(src.len() as u64, crate::wire::Level::L12)?;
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

/// Encode `src` into `dst` at Level 12 (`entropy_mid`) using the pure-scalar kernel.
///
/// Kept permanently callable for differential verification against SIMD paths.
pub fn encode_l12_scalar(
    src: &[u8],
    dst: &mut [u8],
    scratch: &mut EntropyEncodeScratch,
) -> Result<usize, Error> {
    encode_l12_with(src, dst, scratch, ScalarLcp)
}

/// Encode `src` into `dst` at Level 12 (`entropy_mid`), reusing `scratch`.
pub fn encode_l12(
    src: &[u8],
    dst: &mut [u8],
    scratch: &mut EntropyEncodeScratch,
) -> Result<usize, Error> {
    #[cfg(feature = "simd")]
    {
        let level = fearless_simd::Level::new();
        fearless_simd::dispatch!(level, simd => {
            encode_l12_with(src, dst, scratch, crate::light::encode::SimdLcp(simd))
        })
    }
    #[cfg(not(feature = "simd"))]
    {
        encode_l12_scalar(src, dst, scratch)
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
    fn l12_roundtrip_all_edge_sizes_and_reused_scratch() {
        let mut scratch = EntropyEncodeScratch::new();
        for &sz in fixtures::EDGE_SIZES {
            let plain = fixtures::edge_payload(sz, 0x5151_7777);
            let bound = compress_bound(plain.len() as u64, Level::L12).unwrap() as usize;
            let mut dst = vec![0u8; bound];
            let written = encode_l12(&plain, &mut dst, &mut scratch).unwrap();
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
    fn l12_roundtrip_standard_fixtures_and_scalar_simd_identity() {
        let mut scratch = EntropyEncodeScratch::new();
        let mut scalar_scratch = EntropyEncodeScratch::new();
        for spec in fixtures::STANDARD_FIXTURES {
            let plain = fixtures::generate_named(spec.name).unwrap();
            let bound = compress_bound(plain.len() as u64, Level::L12).unwrap() as usize;
            let mut dst = vec![0u8; bound];
            let mut dst_s = vec![0u8; bound];
            let written = encode_l12(&plain, &mut dst, &mut scratch).unwrap();
            let written_s = encode_l12_scalar(&plain, &mut dst_s, &mut scalar_scratch).unwrap();
            assert_eq!(
                &dst[..written],
                &dst_s[..written_s],
                "L12 scalar vs dispatched mismatch on {}",
                spec.name
            );

            if spec.name == "ramp256" {
                assert_eq!(written, 148, "ramp256 L12 size should match upstream 148 B");
            }

            let mut out = vec![0u8; plain.len()];
            assert_eq!(decode_into(&dst[..written], &mut out).unwrap(), plain.len());
            assert_eq!(out, plain, "roundtrip mismatch for {}", spec.name);
        }
    }

    #[test]
    fn l12_reused_scratch_matches_fresh_scratch() {
        let mut reused = EntropyEncodeScratch::new();
        let warm = fixtures::generate_named("mixed1m").unwrap();
        let mut buf = vec![0u8; compress_bound(warm.len() as u64, Level::L12).unwrap() as usize];
        encode_l12(&warm, &mut buf, &mut reused).unwrap();

        for name in ["ramp256", "walk64k", "rep1m"] {
            let plain = fixtures::generate_named(name).unwrap();
            let bound = compress_bound(plain.len() as u64, Level::L12).unwrap() as usize;
            let mut a = vec![0u8; bound];
            let mut b = vec![0u8; bound];
            let mut fresh = EntropyEncodeScratch::new();
            let wa = encode_l12(&plain, &mut a, &mut reused).unwrap();
            let wb = encode_l12(&plain, &mut b, &mut fresh).unwrap();
            assert_eq!(
                &a[..wa],
                &b[..wb],
                "reused scratch diverged from fresh scratch on {name}"
            );
        }
    }

    #[test]
    fn l12_sub_block_and_multiblock_roundtrip() {
        let n = 400_000usize;
        let mut src = Vec::with_capacity(n);
        for i in 0..32 {
            src.push((i * 11) as u8);
        }
        for i in 32..n {
            src.push(src[i - 32].wrapping_add(1));
        }
        let mut scratch = EntropyEncodeScratch::new();
        let bound = compress_bound(src.len() as u64, Level::L12).unwrap() as usize;
        let mut dst = vec![0u8; bound];
        let written = encode_l12(&src, &mut dst, &mut scratch).unwrap();
        let mut out = vec![0u8; src.len()];
        assert_eq!(decode_into(&dst[..written], &mut out).unwrap(), src.len());
        assert_eq!(out, src);
    }
}
