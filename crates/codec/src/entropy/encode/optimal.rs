//! Level 13 Entropy encoder (`entropy_optimal`).
//!
//! Port of upstream `misa77` `src/compressor_zoo/entropy_optimal_cimpl.h` under
//! `#![forbid(unsafe_code)]` and `#![no_std]` + `alloc`.
//!
//! For each 256 KiB block:
//! - A bounded binary-tree match finder produces strictly-increasing match lists
//!   (plus 2-byte and 3-byte direct head tables and long-match carry).
//! - A per-4 KiB-cell DELTA stride proposer evaluates strides `{1,2,3,4,6,8,12,16,24,32}`
//!   against plain via order-0 entropy filtering and a greedy bit-cost estimator.
//! - Pass 1 runs a 1-arrival DP parse under prior/previous-block prices (on both plain
//!   and DELTA forms when any cell proposes a stride; plain wins ties).
//! - Pass 2 reprices from pass-1 streams and runs a 3-arrival repeat-distance-aware DP
//!   parse, emitting modes `0..=4` (plain, SUB, DELTA, SUB+DELTA, or stored fallback).
//!
//! # Upstream Compatibility
//!
//! Produces **100% byte-for-byte identical** streams to upstream `entropy_optimal_cimpl`
//! (`8abad1d`) on all standard fixtures and Silesia files, preserving exact binary-tree
//! match lists, DELTA stride proposals, and 3-arrival DP tie-breaking.
//!
//! Implementation divergences:
//! - Uses index-based safe `TreeFinder` `hang` slots (instead of C++ `uint32_t*`
//!   pointer-to-slot links) and pure-`core` `< 1 ULP` `log2_f64` (instead of `libm`
//!   `std::log2`) for `#![forbid(unsafe_code)]` and `#![no_std]` + `alloc`.
//! - Arranges DP arrival lanes inside a single reusable buffer with cache-set
//!   staggering (`LANE_STAGGER = 168`) to avoid L1 aliasing while keeping identical
//!   tie-breaking semantics.
//! - Retains [`encode_l13_scalar`] alongside runtime-dispatched `fearless_simd`
//!   [`encode_l13`].

use alloc::{boxed::Box, vec::Vec};

use crate::{
    codebook::{ENTROPY_CODEBOOK, ENTROPY_CODEBOOK_SIZE, EntropyKind},
    entropy::{
        BLOCK_HEADER_SIZE, BLOCK_SIZE, CELL_SIZE, CODED_SIZE_BYTES, INITIAL_DIS, MAX_DIS, MAX_LIT,
        MAX_MATCH_LEN, MAX_STRIDE, MIN_DIS, MIN_NEW_TOK_MATCH_LEN, MODE_DELTA, MODE_STORED,
        MODE_SUB, MODE_VANILLA, PREFIX_SIZE, S_LIT, SMALL_LIM, STREAM_CNT, SUFFIX_SIZE,
        encode::{
            EntropyEncodeScratch,
            hash_tables::{Row8, lcp_bounded, load_u64_le, mlen_loaded},
        },
        huffman_enc,
        writer::{
            LEN_TAB, RUN_TAB, TK_CNT, TK_LIT, TK_MO1, TK_MO2, TK_MO3, TK_REP, Token, class_of,
            kind_of, lit_only_cmd, log2_f64, match_only_cmd, min_len,
        },
    },
    error::Error,
    light::encode::{LcpKernel, ScalarLcp},
    wire::{Format, HEADER_SIZE, Header, Level, compress_bound},
};

const CNT_BYTES: usize = 3;

const LAMBDA: u32 = 48;
const CYC_HUF: f64 = 1.15;
const HUF_SETUP: f64 = 1800.0;
const CYC_CMD: f64 = 8.0;
const CYC_FIRST: f64 = 1.3;
const CYC_MERGE: f64 = 0.5;
const CYC_FAR: f64 = 12.0;
const UNSEEN_BITS: f64 = 12.0;
const STORE_GAIN: f64 = 0.05;

const NICE_LEN: u32 = 256;
const ALL_LENS: u32 = 32;

const MAX_ARRIVALS: usize = 3;
const EMPTY_KEY: u32 = 0x7FFF_FFFF;
const LANE_PAD: usize = 8;
const LANE_STAGGER: usize = 168;
const LINK_LIT: u32 = 7;

const SPAN_SIZE: usize = 1usize << 31;
const SPAN_HISTORY: usize = 1usize << 23;

const LOCAL_HISTORY: usize = 32;
const LOCAL_LOOKAHEAD: usize = 1024;
const DELTA_SLACK: usize = 64;

const _: () = {
    assert!(SPAN_SIZE.is_multiple_of(BLOCK_SIZE));
    assert!(SPAN_HISTORY.is_multiple_of(BLOCK_SIZE));
    assert!(SPAN_HISTORY >= TreeFinder::WINDOW as usize);
    assert!(BLOCK_SIZE <= 0x00FF_FFFF && TK_CNT <= LINK_LIT as usize);
};

#[derive(Copy, Clone, Debug, Default)]
struct Match {
    len: u32,
    dis: u32,
}

#[inline(always)]
fn load_u16_le(src: &[u8], pos: usize) -> u16 {
    let bytes: [u8; 2] = src[pos..pos + 2].try_into().unwrap();
    u16::from_le_bytes(bytes)
}

#[inline(always)]
fn load_u32_le(src: &[u8], pos: usize) -> u32 {
    let bytes: [u8; 4] = src[pos..pos + 4].try_into().unwrap();
    u32::from_le_bytes(bytes)
}

/// 8-byte-stepped LCP up to `max`, never reading past `max`.
#[inline(always)]
fn lcp_scalar(a: &[u8], b: &[u8], max: usize) -> usize {
    let a = &a[..max];
    let b = &b[..max];
    let mut i = 0usize;
    while i + 8 <= max {
        let diff = load_u64_le(a, i) ^ load_u64_le(b, i);
        if diff != 0 {
            return i + ((diff.trailing_zeros() as usize) >> 3);
        }
        i += 8;
    }
    while i < max && a[i] == b[i] {
        i += 1;
    }
    i
}

#[derive(Debug, Default)]
struct MatchLists {
    first: Vec<u32>,
    all: Vec<Match>,
}

impl MatchLists {
    fn clear(&mut self) {
        self.first.clear();
        self.all.clear();
    }
}

/// Bounded binary-tree match finder (port of upstream `entropy_optimal_detail::tree_finder`).
///
/// Uses index-based `hang` slots into `child` (`#![forbid(unsafe_code)]`) with power-of-2
/// table masking to eliminate inner-loop bounds checks while producing the exact same
/// per-hash binary trees and match lists as upstream.
#[derive(Debug)]
struct TreeFinder {
    max_dis_here: u32,
    hash_bits: u32,
    root: Vec<u32>,
    child: Vec<u32>,
    wrap: bool,
    wrap_mask: u32,
    head2: Vec<u32>,
    head3: Vec<u32>,
    head2_next: u32,
    head3_next: u32,
    next_insert: u32,
    carried_len: u32,
    carried_dis: u32,
    replaced: [u32; Self::REPLACED_RING],
}

impl Default for TreeFinder {
    fn default() -> Self {
        Self {
            max_dis_here: 0,
            hash_bits: 0,
            root: Vec::new(),
            child: Vec::new(),
            wrap: false,
            wrap_mask: 0,
            head2: Vec::new(),
            head3: Vec::new(),
            head2_next: 0,
            head3_next: 0,
            next_insert: 0,
            carried_len: 0,
            carried_dis: 0,
            replaced: [Self::NIL; Self::REPLACED_RING],
        }
    }
}

impl TreeFinder {
    const NIL: u32 = u32::MAX;
    const CMP_MAX: u32 = 128;
    const DEPTH: u32 = 32;
    const MIN_HASH_BITS: u32 = 14;
    const MAX_HASH_BITS: u32 = 20;
    const HASH_MUL: u32 = 0x9E37_79B1;
    const SIDE_WALK: u32 = 8;
    const RING: u32 = 64;
    const WINDOW: u32 = (1u32 << 23) - 2 - Self::RING;
    const MAX_MATCHES: usize = Self::CMP_MAX as usize;
    const REPLACED_RING: usize = 256;
    const REPLACED_MASK: usize = Self::REPLACED_RING - 1;
    const HEAD3_BITS: u32 = 18;
    const HEAD3_MASK: usize = (1usize << Self::HEAD3_BITS) - 1;

    const _ASSERTS: () = {
        assert!((Self::WINDOW as usize) <= MAX_DIS);
        assert!(Self::REPLACED_RING >= (Self::RING as usize) + MIN_DIS);
        assert!(Self::REPLACED_RING.is_power_of_two());
    };

    #[inline(always)]
    fn slot_of_raw(wrap: bool, wrap_mask: u32, p: u32) -> usize {
        if wrap {
            (p & wrap_mask) as usize
        } else {
            p as usize
        }
    }

    #[inline(always)]
    fn hash3(v: u32) -> usize {
        ((v & 0x00FF_FFFF).wrapping_mul(Self::HASH_MUL) >> (32 - Self::HEAD3_BITS)) as usize
    }

    fn init(&mut self, size: u32) {
        self.max_dis_here = Self::WINDOW.min(size);

        let mut lg = 0u32;
        while (1u64 << lg) < u64::from(size) {
            lg += 1;
        }
        self.hash_bits = (lg + 1).clamp(Self::MIN_HASH_BITS, Self::MAX_HASH_BITS);

        let root_len = 1usize << self.hash_bits;
        if self.root.len() < root_len {
            self.root.resize(root_len, Self::NIL);
        }
        self.root[..root_len].fill(Self::NIL);

        let h2_len = 1usize << 16;
        if self.head2.len() < h2_len {
            self.head2.resize(h2_len, Self::NIL);
        }
        self.head2[..h2_len].fill(Self::NIL);

        let h3_len = 1usize << Self::HEAD3_BITS;
        if self.head3.len() < h3_len {
            self.head3.resize(h3_len, Self::NIL);
        }
        self.head3[..h3_len].fill(Self::NIL);

        self.wrap = self.max_dis_here + 1 < size;
        let child_need = if self.wrap {
            let mut nodes = 1u32;
            while nodes < self.max_dis_here + 2 + Self::RING {
                nodes <<= 1;
            }
            self.wrap_mask = nodes - 1;
            (nodes as usize) * 2
        } else {
            self.wrap_mask = 0;
            (size as usize) * 2 + 2
        };
        if self.child.len() < child_need {
            self.child.resize(child_need, Self::NIL);
        }

        self.next_insert = 0;
        self.head2_next = 0;
        self.head3_next = 0;
        self.carried_len = 0;
        self.carried_dis = 0;
    }

    #[inline(always)]
    fn compare(s: &[u8], p: usize, node: usize, known: usize, lim: usize) -> usize {
        if known + 8 <= lim {
            let diff = load_u64_le(s, node + known) ^ load_u64_le(s, p + known);
            if diff != 0 {
                return known + ((diff.trailing_zeros() as usize) >> 3);
            }
            return known
                + 8
                + lcp_scalar(
                    &s[node + known + 8..],
                    &s[p + known + 8..],
                    lim - known - 8,
                );
        }
        known + lcp_scalar(&s[node + known..], &s[p + known..], lim - known)
    }

    #[inline(always)]
    #[allow(clippy::too_many_arguments)]
    fn add_match_slice(
        child: &[u32],
        wrap: bool,
        wrap_mask: u32,
        max_dis_here: u32,
        s: &[u8],
        p: u32,
        lim: u32,
        node: u32,
        pair0: u32,
        pair1: u32,
        len: u32,
        known: u32,
        best: &mut u32,
        out: &mut [Match; Self::MAX_MATCHES],
        match_cnt: &mut usize,
    ) {
        if p - node >= MIN_DIS as u32 {
            out[*match_cnt] = Match { len, dis: p - node };
            *match_cnt += 1;
            *best = len;
            return;
        }
        if len == lim {
            return;
        }

        let before = s[(node + len) as usize] < s[(p + len) as usize];
        let mut y = if before { pair0 } else { pair1 };
        let next_side = usize::from(before);
        let mut steps = Self::SIDE_WALK;
        while y != Self::NIL && p - y <= max_dis_here && steps != 0 {
            steps -= 1;
            let l = known
                + lcp_scalar(
                    &s[(y + known) as usize..],
                    &s[(p + known) as usize..],
                    (lim - known) as usize,
                ) as u32;
            if l > *best && p - y >= MIN_DIS as u32 && l <= len {
                out[*match_cnt] = Match { len: l, dis: p - y };
                *match_cnt += 1;
                *best = l;
            }
            y = child[Self::slot_of_raw(wrap, wrap_mask, y) * 2 + next_side];
        }
    }

    #[inline(always)]
    #[allow(clippy::too_many_arguments)]
    fn replace_node_slice(
        child: &mut [u32],
        replaced: &mut [u32; Self::REPLACED_RING],
        max_dis_here: u32,
        p: u32,
        lim: u32,
        report: bool,
        node: u32,
        pair0: u32,
        pair1: u32,
        hang0: usize,
        hang1: usize,
        best: &mut u32,
        out: &mut [Match; Self::MAX_MATCHES],
        match_cnt: &mut usize,
    ) {
        child[hang1] = pair0;
        child[hang0] = pair1;
        replaced[(p as usize) & Self::REPLACED_MASK] = node;

        if report && p - node < MIN_DIS as u32 && lim > *best {
            let mut older = node;
            while older != Self::NIL && p - older < MIN_DIS as u32 {
                older = replaced[(older as usize) & Self::REPLACED_MASK];
            }
            if older != Self::NIL && p - older <= max_dis_here {
                out[*match_cnt] = Match {
                    len: lim,
                    dis: p - older,
                };
                *match_cnt += 1;
                *best = lim;
            }
        }
    }

    fn find_block(&mut self, s: &[u8], bs: u32, be: u32, out: &mut MatchLists) {
        crate::zone!("entropy.encode.find_matches");
        let n = s.len() as u32;
        out.clear();
        let need_first = (be - bs) as usize + 1;
        if out.first.capacity() < need_first {
            out.first.reserve(need_first - out.first.len());
        }

        let start_p = self.next_insert.min(bs);
        self.next_insert = be;

        let mut covered = if self.carried_len > Self::CMP_MAX {
            bs + (self.carried_len - Self::CMP_MAX) - 1
        } else {
            0
        };

        let hash_shift = 32 - self.hash_bits;
        let root_mask = (1usize << self.hash_bits) - 1;
        let wrap = self.wrap;
        let wrap_mask = self.wrap_mask;
        let max_dis_here = self.max_dis_here;

        let root = &mut self.root[..=root_mask];
        let head2 = &mut self.head2[..1usize << 16];
        let head3 = &mut self.head3[..=Self::HEAD3_MASK];
        let child = self.child.as_mut_slice();
        let replaced = &mut self.replaced;

        let mut head2_next = self.head2_next;
        let mut head3_next = self.head3_next;
        let mut buf = [Match::default(); Self::MAX_MATCHES];

        for p in start_p..be {
            let report = p >= bs && p > covered;
            let mut match_cnt = 0usize;
            let mut best = 2u32;
            replaced[(p as usize) & Self::REPLACED_MASK] = Self::NIL;

            if n - p >= 4 {
                let lim = Self::CMP_MAX.min(n - p);
                let v4 = load_u32_le(s, p as usize);
                if report {
                    while head2_next + MIN_DIS as u32 <= p {
                        let q = head2_next;
                        head2[load_u16_le(s, q as usize) as usize] = q;
                        head2_next += 1;
                    }
                    let c2 = head2[(v4 & 0xFFFF) as usize];
                    if c2 != Self::NIL && p - c2 <= max_dis_here {
                        let len =
                            lcp_scalar(&s[p as usize..], &s[c2 as usize..], lim as usize) as u32;
                        buf[match_cnt] = Match { len, dis: p - c2 };
                        match_cnt += 1;
                        best = best.max(len);
                    }

                    while head3_next + MIN_DIS as u32 <= p {
                        let q = head3_next;
                        head3[Self::hash3(load_u32_le(s, q as usize)) & Self::HEAD3_MASK] = q;
                        head3_next += 1;
                    }
                    let c3 = head3[Self::hash3(v4) & Self::HEAD3_MASK];
                    if c3 != Self::NIL && p - c3 <= max_dis_here {
                        let len =
                            lcp_scalar(&s[p as usize..], &s[c3 as usize..], lim as usize) as u32;
                        if len > best {
                            buf[match_cnt] = Match { len, dis: p - c3 };
                            match_cnt += 1;
                            best = len;
                        }
                    }
                }

                let h = ((v4.wrapping_mul(Self::HASH_MUL) >> hash_shift) as usize) & root_mask;
                let mut node = root[h];
                root[h] = p;
                let p_slot = Self::slot_of_raw(wrap, wrap_mask, p) * 2;
                let mut hang0 = p_slot + 1;
                let mut hang1 = p_slot;
                let mut len0 = 0u32;
                let mut len1 = 0u32;
                let mut steps_left = Self::DEPTH;

                loop {
                    if node == Self::NIL || p - node > max_dis_here || steps_left == 0 {
                        child[hang0] = Self::NIL;
                        child[hang1] = Self::NIL;
                        break;
                    }
                    steps_left -= 1;

                    let pair_idx = Self::slot_of_raw(wrap, wrap_mask, node) * 2;
                    let pair0 = child[pair_idx];
                    let pair1 = child[pair_idx + 1];
                    let known = len0.min(len1);
                    let len = Self::compare(
                        s,
                        p as usize,
                        node as usize,
                        known as usize,
                        lim as usize,
                    ) as u32;
                    if report && len > best {
                        Self::add_match_slice(
                            child,
                            wrap,
                            wrap_mask,
                            max_dis_here,
                            s,
                            p,
                            lim,
                            node,
                            pair0,
                            pair1,
                            len,
                            known,
                            &mut best,
                            &mut buf,
                            &mut match_cnt,
                        );
                    }
                    if len == lim {
                        Self::replace_node_slice(
                            child,
                            replaced,
                            max_dis_here,
                            p,
                            lim,
                            report,
                            node,
                            pair0,
                            pair1,
                            hang0,
                            hang1,
                            &mut best,
                            &mut buf,
                            &mut match_cnt,
                        );
                        break;
                    }

                    if s[(node + len) as usize] < s[(p + len) as usize] {
                        child[hang1] = node;
                        hang1 = pair_idx + 1;
                        node = pair1;
                        len1 = len;
                    } else {
                        child[hang0] = node;
                        hang0 = pair_idx;
                        node = pair0;
                        len0 = len;
                    }
                }
            }

            if p < bs {
                continue;
            }
            out.first.push(out.all.len() as u32);

            if self.carried_len > Self::CMP_MAX {
                self.carried_len -= 1;
                out.all.push(Match {
                    len: self.carried_len,
                    dis: self.carried_dis,
                });
                continue;
            }
            self.carried_len = 0;

            if match_cnt == 0 {
                continue;
            }

            let lim = Self::CMP_MAX.min(n - p);
            let longest = &mut buf[match_cnt - 1];
            if longest.len == lim {
                let ext = lcp_scalar(
                    &s[(p + lim) as usize..],
                    &s[(p + lim - longest.dis) as usize..],
                    (n - p - lim) as usize,
                ) as u32;
                longest.len += ext;
            }
            if longest.len > Self::CMP_MAX {
                self.carried_len = longest.len;
                self.carried_dis = longest.dis;
                covered = p + (self.carried_len - Self::CMP_MAX);
            }
            out.all.extend_from_slice(&buf[..match_cnt]);
        }

        self.head2_next = head2_next;
        self.head3_next = head3_next;
        out.first.push(out.all.len() as u32);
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

/// Per-4 KiB-cell DELTA stride proposer (port of `entropy_optimal_detail::stride_proposer`).
#[derive(Debug, Default)]
struct StrideProposer {
    text: Vec<u8>,
    decided_len: Vec<u8>,
    decided_rows: Vec<Row8>,
    try_head: Vec<u32>,
    try_prev: Vec<u16>,
    try_id: u16,
    log2_of: Vec<f64>,
    count_bits: Vec<f64>,
    count_bits_len: u32,
    rep_dis: u32,
}

impl StrideProposer {
    const NIL_TRY: u16 = u16::MAX;
    const STRIDES: [u32; 10] = [1, 2, 3, 4, 6, 8, 12, 16, 24, 32];
    const GAIN: f64 = 0.15;
    const DEPTH: u32 = 8;
    const CMD_BITS: f64 = 6.0;
    const DIS_BITS: f64 = 1.5;
    const MIN_LIT_BITS: f64 = 0.5;
    const HASH_MUL: u32 = 2_654_435_761;
    const DECIDED_BITS: u32 = 16;
    const TRIED_BITS: u32 = 15;
    const POS_BITS: u32 = 18;
    const POS_MASK: u32 = (1u32 << Self::POS_BITS) - 1;
    const TAG_MASK: u32 = !Self::POS_MASK;
    const REL_BITS: u32 = 12;
    const REL_MASK: u16 = (1u16 << Self::REL_BITS) - 1;
    const TRY_TAG_MASK: u16 = !Self::REL_MASK;

    const _ASSERTS: () = {
        assert!(Self::STRIDES[Self::STRIDES.len() - 1] <= MAX_STRIDE as u32);
        assert!(BLOCK_SIZE <= (1usize << Self::POS_BITS));
        assert!(BLOCK_SIZE - 4 < Self::POS_MASK as usize);
        assert!(CELL_SIZE <= (1usize << Self::REL_BITS));
        assert!(CELL_SIZE - 4 < Self::REL_MASK as usize);
    };

    fn prepare(&mut self, cap: usize) {
        if self.text.len() < cap + 8 {
            self.text.resize(cap + 8, 0);
        }
        let decided_len = 1usize << Self::DECIDED_BITS;
        if self.decided_len.len() < decided_len {
            self.decided_len.resize(decided_len, 0);
        }
        if self.decided_rows.len() < decided_len {
            self.decided_rows.resize(decided_len, Row8::default());
        }
        let tried_len = 1usize << Self::TRIED_BITS;
        if self.try_head.len() < tried_len {
            self.try_head.resize(tried_len, 0);
        }
        if self.try_prev.len() < CELL_SIZE {
            self.try_prev.resize(CELL_SIZE, Self::NIL_TRY);
        }
        if self.log2_of.len() <= cap {
            let old = self.log2_of.len().max(1);
            self.log2_of.resize(cap + 1, 0.0);
            for (d, slot) in self.log2_of[old..=cap].iter_mut().enumerate() {
                *slot = log2_f64((old + d) as f64);
            }
        }
    }

    #[inline(always)]
    fn hash_mix(v: u32) -> u32 {
        v.wrapping_mul(Self::HASH_MUL)
    }

    #[inline(always)]
    fn tag_of(vh: u32) -> u32 {
        vh << Self::POS_BITS
    }

    #[inline(always)]
    fn try_tag_of(vh: u32) -> u16 {
        ((vh & 0xF) as u16) << Self::REL_BITS
    }

    fn entropy_bits(&self, hist: &[u32; 256], n: u32) -> f64 {
        if n == 0 {
            return 0.0;
        }
        let mut bits = 0.0;
        if n == self.count_bits_len {
            for &h in hist {
                if h != 0 {
                    bits -= self.count_bits[h as usize];
                }
            }
            return bits;
        }
        let nf = f64::from(n);
        for &h in hist {
            if h != 0 {
                let hf = f64::from(h);
                bits -= hf * log2_f64(hf / nf);
            }
        }
        bits
    }

    #[inline(always)]
    fn estimate<KRN: OptimalKernel>(
        &mut self,
        kernel: &KRN,
        p0: usize,
        p1: usize,
        bound: f64,
        end_rep: &mut u32,
    ) -> f64 {
        self.try_id = self.try_id.wrapping_add(1);
        if self.try_id == 0 {
            self.try_head.fill(0);
            self.try_id = 1;
        }
        let try_id = u32::from(self.try_id);
        let cell_len = (p1 - p0) as u32;

        let mut cell_hist = [0u32; 256];
        histogram(&self.text[p0..p1], &mut cell_hist);
        let lit_bits =
            Self::MIN_LIT_BITS.max(self.entropy_bits(&cell_hist, cell_len) / f64::from(cell_len));

        let mut lit_hist = [0u32; 256];
        let mut sub_hist = [0u32; 256];
        let mut lit_cnt = 0u32;

        let mut bits = 0.0f64;
        let mut rep = self.rep_dis as usize;
        let mut run = 0u32;

        let text = &self.text[..p1];
        let try_head = &mut self.try_head[..1usize << Self::TRIED_BITS];
        let try_prev = &mut self.try_prev[..p1 - p0];
        let decided_len = &self.decided_len[..1usize << Self::DECIDED_BITS];
        let decided_rows = &self.decided_rows[..1usize << Self::DECIDED_BITS];
        let log2_of = &self.log2_of[..=p1];

        let mut p = p0;
        while p < p1 {
            let mut best_len = 0usize;
            let mut best_dis = 0usize;
            let mut best_gain = 0.0f64;
            let mut found = false;
            let mut is_new = false;

            if rep <= p && text[p] == text[p - rep] {
                let len = 1 + lcp_scalar(&text[p + 1..], &text[p - rep + 1..], p1 - p - 1);
                let g = (len as f64) * lit_bits - Self::CMD_BITS;
                if g > best_gain {
                    best_gain = g;
                    best_len = len;
                    found = true;
                }
            }

            let mut h_try_saved = 0usize;
            let mut prev_th_saved = 0u32;
            let mut entry_try_saved = 0u16;
            if p + 4 <= p1 {
                let v = load_u32_le(text, p);
                let vh = Self::hash_mix(v);
                let try_tag = Self::try_tag_of(vh);
                entry_try_saved = try_tag | ((p - p0) as u16);

                // Search tried cell's chain.
                let h_try = (vh >> (32 - Self::TRIED_BITS)) as usize;
                h_try_saved = h_try;
                let th = try_head[h_try];
                prev_th_saved = th;
                let mut entry = if (th >> 16) == try_id {
                    th as u16
                } else {
                    Self::NIL_TRY
                };
                let mut steps = Self::DEPTH;
                while entry != Self::NIL_TRY && steps != 0 {
                    steps -= 1;
                    let rel = (entry & Self::REL_MASK) as usize;
                    if (entry & Self::TRY_TAG_MASK) == try_tag {
                        let qu = p0 + rel;
                        let d = p - qu;
                        if d >= MIN_DIS && load_u32_le(text, qu) == v {
                            let len =
                                4 + lcp_scalar(&text[p + 4..], &text[qu + 4..], p1 - p - 4);
                            let g = (len as f64) * lit_bits
                                - Self::CMD_BITS
                                - Self::DIS_BITS
                                - log2_of[d];
                            if len >= MIN_NEW_TOK_MATCH_LEN && g > best_gain {
                                best_gain = g;
                                best_len = len;
                                best_dis = d;
                                found = true;
                                is_new = true;
                            }
                        }
                    }
                    entry = try_prev[rel];
                }

                // Search decided cells' contiguous tagged 8-slot row via 8-lane SIMD mask.
                let h_dec = (vh >> (32 - Self::DECIDED_BITS)) as usize;
                let dlen = decided_len[h_dec];
                if dlen != 0 {
                    let row = &decided_rows[h_dec].0;
                    let tag = Self::tag_of(vh);
                    let mut hits = kernel.masked_eqmask8(row, Self::TAG_MASK, tag)
                        & ((1u32 << u32::from(dlen)) - 1);
                    while hits != 0 {
                        let idx = hits.trailing_zeros() as usize;
                        let qu = (row[idx] & Self::POS_MASK) as usize;
                        let d = p - qu;
                        if d >= MIN_DIS && load_u32_le(text, qu) == v {
                            let len =
                                4 + lcp_scalar(&text[p + 4..], &text[qu + 4..], p1 - p - 4);
                            let g = (len as f64) * lit_bits
                                - Self::CMD_BITS
                                - Self::DIS_BITS
                                - log2_of[d];
                            if len >= MIN_NEW_TOK_MATCH_LEN && g > best_gain {
                                best_gain = g;
                                best_len = len;
                                best_dis = d;
                                found = true;
                                is_new = true;
                            }
                        }
                        hits &= hits - 1;
                    }
                }
            }

            if !found {
                let cur = text[p];
                lit_hist[cur as usize] += 1;
                let ref_b = if rep <= p { text[p - rep] } else { 0 };
                sub_hist[cur.wrapping_sub(ref_b) as usize] += 1;
                lit_cnt += 1;
                run += 1;
                if p + 4 <= p1 {
                    try_prev[p - p0] = if (prev_th_saved >> 16) == try_id {
                        prev_th_saved as u16
                    } else {
                        Self::NIL_TRY
                    };
                    try_head[h_try_saved] = (try_id << 16) | u32::from(entry_try_saved);
                }
                p += 1;
                continue;
            }

            bits += Self::CMD_BITS
                + if (run as usize) > MAX_LIT {
                    f64::from((run - 1) / (MAX_LIT as u32)) * Self::CMD_BITS
                } else {
                    0.0
                };
            if bits >= bound {
                return bits;
            }
            run = 0;
            if is_new {
                bits += Self::DIS_BITS + log2_of[best_dis];
                rep = best_dis;
            }
            for k in 0..best_len {
                let pk = p + k;
                if pk + 4 <= p1 {
                    let vh = Self::hash_mix(load_u32_le(text, pk));
                    let h = (vh >> (32 - Self::TRIED_BITS)) as usize;
                    let ent = Self::try_tag_of(vh) | ((pk - p0) as u16);
                    let prev_th = try_head[h];
                    try_prev[pk - p0] = if (prev_th >> 16) == try_id {
                        prev_th as u16
                    } else {
                        Self::NIL_TRY
                    };
                    try_head[h] = (try_id << 16) | u32::from(ent);
                }
            }
            p += best_len;
        }

        if run != 0 {
            bits += Self::CMD_BITS * f64::from(run.div_ceil(MAX_LIT as u32));
        }

        *end_rep = rep as u32;
        bits + self
            .entropy_bits(&lit_hist, lit_cnt)
            .min(self.entropy_bits(&sub_hist, lit_cnt))
    }

    fn fill_cell(&mut self, src: &[u8], bs: usize, p0: usize, p1: usize, stride: usize) {
        let len = p1 - p0;
        let dst = &mut self.text[p0..p1];
        let cur = &src[bs + p0..bs + p1];
        if stride == 0 {
            dst.copy_from_slice(cur);
        } else {
            let prev = &src[bs + p0 - stride..bs + p1 - stride];
            for i in 0..len {
                dst[i] = cur[i].wrapping_sub(prev[i]);
            }
        }
    }

    fn cell_entropy(&self, p0: usize, p1: usize) -> f64 {
        let len = (p1 - p0) as u32;
        let mut hist = [0u32; 256];
        histogram(&self.text[p0..p1], &mut hist);
        self.entropy_bits(&hist, len) / f64::from(len)
    }

    #[inline(always)]
    fn propose<KRN: OptimalKernel>(
        &mut self,
        kernel: &KRN,
        src: &[u8],
        bs: usize,
        be: usize,
        out: &mut Vec<u8>,
    ) -> bool {
        crate::zone!("entropy.encode.propose");
        let first_cell = bs / CELL_SIZE;
        let last_cell = (be - 1) / CELL_SIZE;
        let cell_cnt = last_cell - first_cell + 1;
        out.clear();
        out.resize(cell_cnt, 0);
        self.decided_len.fill(0);
        self.rep_dis = MIN_DIS as u32;

        let mut any = false;
        for c in first_cell..=last_cell {
            let p0 = (c * CELL_SIZE).max(bs) - bs;
            let p1 = ((c + 1) * CELL_SIZE).min(be) - bs;
            let len = (p1 - p0) as u32;

            if self.count_bits_len != len {
                self.count_bits_len = len;
                self.count_bits.resize(len as usize + 1, 0.0);
                self.count_bits[0] = 0.0;
                let len_f = f64::from(len);
                for x in 1..=len {
                    let xf = f64::from(x);
                    self.count_bits[x as usize] = xf * log2_f64(xf / len_f);
                }
            }

            self.fill_cell(src, bs, p0, p1, 0);
            let plain_entropy = self.cell_entropy(p0, p1);
            let mut worth = [0u32; Self::STRIDES.len()];
            let mut worth_cnt = 0usize;
            for &stride in &Self::STRIDES {
                self.fill_cell(src, bs, p0, p1, stride as usize);
                if self.cell_entropy(p0, p1) <= plain_entropy {
                    worth[worth_cnt] = stride;
                    worth_cnt += 1;
                }
            }

            let mut best_stride = 0u32;
            let mut best_rep = self.rep_dis;
            if worth_cnt != 0 {
                self.fill_cell(src, bs, p0, p1, 0);
                let mut end_rep = 0u32;
                let plain_bits = self.estimate(kernel, p0, p1, 1e300, &mut end_rep);
                best_rep = end_rep;

                let mut best_bits = plain_bits * (1.0 - Self::GAIN);
                for &stride in &worth[..worth_cnt] {
                    self.fill_cell(src, bs, p0, p1, stride as usize);
                    let bits = self.estimate(kernel, p0, p1, best_bits, &mut end_rep);
                    if bits < best_bits {
                        best_bits = bits;
                        best_stride = stride;
                        best_rep = end_rep;
                    }
                }
            }

            self.fill_cell(src, bs, p0, p1, best_stride as usize);
            let text = &self.text[..p1];
            let decided_len = &mut self.decided_len[..1usize << Self::DECIDED_BITS];
            let decided_rows = &mut self.decided_rows[..1usize << Self::DECIDED_BITS];
            let mut p = p0;
            while p + 4 <= p1 {
                let vh = Self::hash_mix(load_u32_le(text, p));
                let h = (vh >> (32 - Self::DECIDED_BITS)) as usize;
                let ent = Self::tag_of(vh) | (p as u32);
                let dlen = decided_len[h] as usize;
                let row = &mut decided_rows[h].0;
                let keep = dlen.min(Self::DEPTH as usize - 1);
                row.copy_within(0..keep, 1);
                row[0] = ent;
                decided_len[h] = (keep + 1) as u8;
                p += 1;
            }
            self.rep_dis = best_rep;
            out[c - first_cell] = best_stride as u8;
            any |= best_stride != 0;
        }
        any
    }
}

/// Logical stream IDs analyzed by the Level 13 block writer.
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

#[inline]
fn time_price(cycles: f64) -> u32 {
    (cycles * (f64::from(LAMBDA) * 8.0 / 1000.0 * f64::from(OptPriceTable::UNIT)) + 0.5) as u32
}

/// Level 13 modelled cost table with `carry_price[cls][run][len]` layout so 8 consecutive
/// lengths are contiguous for SIMD `addltmask8`.
#[derive(Clone, Debug)]
struct OptPriceTable {
    cmd: [u32; ENTROPY_CODEBOOK_SIZE],
    lit: [u32; 256],
    sub: bool,
    o1: [u32; 256],
    o2: [[u32; 256]; 2],
    o3: [[u32; 256]; 3],
    f1: [u32; 2],
    f2: [u32; 2],
    merge: u32,
    far: u32,
    lit_price: [u32; RUN_TAB + 1],
    lit_first: [u8; RUN_TAB + 1],
    match_price: [u32; LEN_TAB + 1],
    match_first: [u8; LEN_TAB + 1],
    carry_price: [[[u32; LEN_TAB + 1]; RUN_TAB + 1]; 2],
    carry_cmd: [[[u8; LEN_TAB + 1]; RUN_TAB + 1]; 2],
    token_cnt: [[u32; LEN_TAB + 1]; TK_CNT],
    run_extra: [u32; RUN_TAB + 1],
}

impl OptPriceTable {
    const UNIT: u32 = 64;
    const FAR_DIS: u32 = 1u32 << 18;
    const NO_SPLIT: u32 = 0x3FFF_FFFF;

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
            carry_price: [[[0; LEN_TAB + 1]; RUN_TAB + 1]; 2],
            carry_cmd: [[[0; LEN_TAB + 1]; RUN_TAB + 1]; 2],
            token_cnt: [[0; LEN_TAB + 1]; TK_CNT],
            run_extra: [0; RUN_TAB + 1],
        }
    }

    fn build_splits(&mut self) {
        self.lit_price[0] = 0;
        self.lit_first[0] = 0;
        for r in 1..=RUN_TAB {
            let mut best = Self::NO_SPLIT;
            let mut first = 0u8;
            for j in 1..=r.min(MAX_LIT) {
                let price = self.lit_price[r - j] + self.cmd[lit_only_cmd(j) as usize];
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
            let mut best = Self::NO_SPLIT;
            let mut first = 0u8;
            for j in 1..=m.min(MAX_MATCH_LEN) {
                let price = self.match_price[m - j] + self.cmd[match_only_cmd(j) as usize];
                if price < best {
                    best = price;
                    first = j as u8;
                }
            }
            self.match_price[m] = best;
            self.match_first[m] = first;
        }

        for cls in 0..2usize {
            let mut tail_price = [[Self::NO_SPLIT; LEN_TAB + 1]; MAX_LIT + 1];
            let mut tail_cmd = [[0u8; LEN_TAB + 1]; MAX_LIT + 1];

            for (c, entry) in ENTROPY_CODEBOOK.iter().enumerate() {
                if (entry.kind as usize) != cls || entry.len == 0 {
                    continue;
                }
                let el = entry.len as usize;
                let elit = entry.lit as usize;
                let base_cmd = self.cmd[c];
                for len in el..=LEN_TAB {
                    let price = base_cmd + self.match_price[len - el];
                    if price < tail_price[elit][len] {
                        tail_price[elit][len] = price;
                        tail_cmd[elit][len] = c as u8;
                    }
                }
            }

            for run in 0..=RUN_TAB {
                for len in 0..=LEN_TAB {
                    let mut best = Self::NO_SPLIT;
                    let mut best_cmd = 0u8;
                    for a in 0..=run.min(MAX_LIT) {
                        let tp = tail_price[a][len];
                        if tp == Self::NO_SPLIT {
                            continue;
                        }
                        let price = tp + self.lit_price[run - a];
                        let c = tail_cmd[a][len];
                        if price < best || (price == best && c < best_cmd) {
                            best = price;
                            best_cmd = c;
                        }
                    }
                    self.carry_price[cls][run][len] = best;
                    self.carry_cmd[cls][run][len] = best_cmd;
                }
            }
        }
    }

    fn build_run_extra(&mut self) {
        let mut total = 0u64;
        for kind in 0..TK_CNT {
            let cls = class_of(kind as u32);
            for len in 1..=LEN_TAB {
                if self.carry_price[cls][0][len] != Self::NO_SPLIT {
                    total += u64::from(self.token_cnt[kind][len]);
                }
            }
        }

        for r in 0..=RUN_TAB {
            let mut extra = 0i64;
            for kind in 0..TK_CNT {
                let cls = class_of(kind as u32);
                for len in 1..=LEN_TAB {
                    let p0 = self.carry_price[cls][0][len];
                    if p0 != Self::NO_SPLIT {
                        let pr = self.carry_price[cls][r][len];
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

    #[inline(always)]
    fn lit_cmds_price(&self, r: u32) -> u32 {
        let ru = r as usize;
        if ru <= RUN_TAB {
            return self.lit_price[ru];
        }
        let q = (r - (MAX_LIT as u32 + 1)) / (MAX_LIT as u32);
        self.lit_price[(r - (MAX_LIT as u32) * q) as usize]
            + q * self.cmd[lit_only_cmd(MAX_LIT) as usize]
    }

    #[inline(always)]
    fn match_cmds_price(&self, m: u32) -> u32 {
        let mu = m as usize;
        if mu <= LEN_TAB {
            return self.match_price[mu];
        }
        let q = (m - (LEN_TAB - MAX_MATCH_LEN) as u32 - 1) / (MAX_MATCH_LEN as u32);
        self.match_price[(m - (MAX_MATCH_LEN as u32) * q) as usize]
            + q * self.cmd[match_only_cmd(MAX_MATCH_LEN) as usize]
    }

    #[inline(always)]
    fn token_price(&self, kind: u32, len: u32, run: u32) -> u32 {
        let cls = class_of(kind);
        let lenu = len as usize;
        let runu = run as usize;
        if lenu <= LEN_TAB && runu <= RUN_TAB {
            return self.carry_price[cls][runu][lenu];
        }
        let len_t = lenu.min(LEN_TAB);
        let run_t = runu.min(RUN_TAB);
        let c = self.carry_cmd[cls][run_t][len_t] as usize;
        let entry = ENTROPY_CODEBOOK[c];
        self.cmd[c]
            + self.lit_cmds_price(run - u32::from(entry.lit))
            + self.match_cmds_price(len - u32::from(entry.len))
    }

    #[inline(always)]
    fn run_extra_price(&self, r: u32) -> u32 {
        let ru = r as usize;
        if ru <= RUN_TAB {
            return self.run_extra[ru];
        }
        let q = (r - (MAX_LIT as u32 + 1)) / (MAX_LIT as u32);
        self.run_extra[(r - (MAX_LIT as u32) * q) as usize]
            + q * self.cmd[lit_only_cmd(MAX_LIT) as usize]
    }

    #[inline(always)]
    fn offset_price(&self, kind: u32, dis: u32) -> u32 {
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

fn build_first_prices() -> Box<OptPriceTable> {
    let mut pt = Box::new(OptPriceTable::zeroed());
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
        pt.cmd[c] = (bits.min(13.0) * f64::from(OptPriceTable::UNIT)) as u32
            + time_price(CYC_CMD + CYC_FIRST);
    }

    let raw_byte = 8 * OptPriceTable::UNIT;
    pt.lit.fill(raw_byte);
    pt.o1.fill(raw_byte);
    pt.o2[0].fill(raw_byte);
    pt.o2[1].fill(raw_byte);
    pt.o3[0].fill(raw_byte);
    pt.o3[1].fill(raw_byte);
    pt.o3[2].fill(raw_byte);

    pt.f1 = [OptPriceTable::UNIT; 2];
    pt.f2 = [OptPriceTable::UNIT; 2];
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

#[derive(Clone, Debug)]
struct OptStreamCode {
    hist: [u32; 256],
    len: [u8; 256],
    huffman: bool,
    size: u32,
    cost: f64,
}

impl Default for OptStreamCode {
    fn default() -> Self {
        Self {
            hist: [0; 256],
            len: [0; 256],
            huffman: false,
            size: 0,
            cost: 0.0,
        }
    }
}

#[derive(Debug)]
struct OptStreams {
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
    code: [OptStreamCode; C_CNT],
    sub: bool,
}

impl Default for OptStreams {
    fn default() -> Self {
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
            code: core::array::from_fn(|_| OptStreamCode::default()),
            sub: false,
        }
    }
}

impl OptStreams {
    fn reserve(&mut self, cap: usize) {
        let dis_cap = cap / MIN_NEW_TOK_MATCH_LEN + 16;
        if self.cmd.capacity() < cap {
            self.cmd.reserve(cap - self.cmd.len());
        }
        for b in &mut self.lit {
            if b.capacity() < cap {
                b.reserve(cap - b.len());
            }
        }
        for b in [&mut self.o1, &mut self.f1, &mut self.f2] {
            if b.capacity() < dis_cap {
                b.reserve(dis_cap - b.len());
            }
        }
        for b in &mut self.o2 {
            if b.capacity() < dis_cap {
                b.reserve(dis_cap - b.len());
            }
        }
        for b in &mut self.o3 {
            if b.capacity() < dis_cap {
                b.reserve(dis_cap - b.len());
            }
        }
        let flag_need = dis_cap / 8 + 8;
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

    #[inline(always)]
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

    #[inline(always)]
    fn code_id_of(&self, s: usize) -> usize {
        const ID: [usize; STREAM_CNT] = [
            C_CMD, C_LIT, C_O1, C_O2L, C_O2H, C_O3L, C_O3M, C_O3H, C_F1, C_F2,
        ];
        if s == S_LIT && self.sub {
            C_LIT_SUB
        } else {
            ID[s]
        }
    }

    fn analyse(&mut self) {
        crate::zone!("entropy.encode.huffman");
        pack_flags(&self.f1, &mut self.f1_bits);
        pack_flags(&self.f2, &mut self.f2_bits);

        for id in 0..C_CNT {
            let stream_len = self.coded_stream(id).len();
            if stream_len == 0 {
                let c = &mut self.code[id];
                c.hist.fill(0);
                c.len.fill(0);
                c.huffman = false;
                c.size = 0;
                c.cost = 0.0;
                continue;
            }
            let mut hist = [0u32; 256];
            histogram(self.coded_stream(id), &mut hist);
            let mut len = [0u8; 256];
            let _ = huffman_enc::code_lengths(&hist, &mut len);
            let coded = huffman_enc::coded_size(self.coded_stream(id), &len);

            let n = stream_len as u32;
            let raw_cost = f64::from(n);
            let coded_cost = (coded as f64)
                + f64::from(LAMBDA) * (CYC_HUF * raw_cost + HUF_SETUP) / 1000.0;

            let c = &mut self.code[id];
            c.hist = hist;
            c.len = len;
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

        self.sub = self.code[C_LIT_SUB].cost < self.code[C_LIT].cost;
    }

    fn block_bytes(&self, stride_cnt: usize) -> usize {
        let mut size = BLOCK_HEADER_SIZE + stride_cnt;
        for s in 0..STREAM_CNT {
            let c = &self.code[self.code_id_of(s)];
            size += c.size as usize + if c.huffman { CODED_SIZE_BYTES } else { 0 };
        }
        size
    }

    fn write_block(&self, block_strides: &[u8], wbuf: &mut Vec<u8>, out: &mut [u8]) -> usize {
        crate::zone!("entropy.encode.huffman");
        let size = self.block_bytes(block_strides.len());
        wbuf.clear();
        wbuf.resize(size + huffman_enc::WRITE_SLACK, 0);
        let dst = wbuf.as_mut_slice();
        let mut pos = 0usize;

        let mut coded = 0u32;
        for s in 0..STREAM_CNT {
            if self.code[self.code_id_of(s)].huffman {
                coded |= 1u32 << s;
            }
        }

        let mode = (if self.sub { MODE_SUB } else { MODE_VANILLA })
            | (if block_strides.is_empty() {
                MODE_VANILLA
            } else {
                MODE_DELTA
            });
        write_le(dst, &mut pos, usize::from(mode), 1);
        write_le(dst, &mut pos, self.cmd.len(), CNT_BYTES);
        write_le(dst, &mut pos, self.lit[0].len(), CNT_BYTES);
        write_le(dst, &mut pos, self.o1.len(), CNT_BYTES);
        write_le(dst, &mut pos, self.o2[0].len(), CNT_BYTES);
        write_le(dst, &mut pos, self.o3[0].len(), CNT_BYTES);
        write_le(dst, &mut pos, coded as usize, 2);
        for &stride in block_strides {
            dst[pos] = stride;
            pos += 1;
        }
        for s in 0..STREAM_CNT {
            let c = &self.code[self.code_id_of(s)];
            if c.huffman {
                write_le(dst, &mut pos, c.size as usize, CODED_SIZE_BYTES);
            }
        }
        for s in 0..STREAM_CNT {
            let cid = self.code_id_of(s);
            let b = self.coded_stream(cid);
            let c = &self.code[cid];
            if c.huffman {
                pos += huffman_enc::encode_with_lengths(&mut dst[pos..], b, &c.len);
            } else {
                dst[pos..pos + b.len()].copy_from_slice(b);
                pos += b.len();
            }
        }
        debug_assert_eq!(pos, size);
        out[..size].copy_from_slice(&dst[..size]);
        size
    }
}

#[inline(always)]
fn write_le(dst: &mut [u8], pos: &mut usize, val: usize, bytes: usize) {
    for b in 0..bytes {
        dst[*pos] = (val >> (8 * b)) as u8;
        *pos += 1;
    }
}

fn byte_prices(c: &OptStreamCode, out: &mut [u32; 256]) {
    if !c.huffman {
        out.fill(8 * OptPriceTable::UNIT);
    } else {
        let huf_time = time_price(CYC_HUF);
        for (price, &len) in out.iter_mut().zip(&c.len) {
            let bits = if len != 0 {
                f64::from(len)
            } else {
                UNSEEN_BITS
            };
            *price = (bits * f64::from(OptPriceTable::UNIT)) as u32 + huf_time;
        }
    }
}

fn flag_prices(c: &OptStreamCode, flag_cnt: usize, out: &mut [u32; 2]) {
    let mut bits = 1.0;
    if c.huffman && flag_cnt != 0 {
        bits = (8.0 * f64::from(c.size) / (flag_cnt as f64)).min(1.0);
    }
    let p = (bits * f64::from(OptPriceTable::UNIT)) as u32;
    out[0] = p;
    out[1] = p;
}

fn prices_from_streams(p: &OptStreams, same_block: bool, prices: &mut OptPriceTable) {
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
        } else if same_block {
            UNSEEN_BITS
        } else {
            let cls = entry.kind as usize;
            (log2_f64((total + 1.0) / (class_cnt[cls] + 0.5))
                + log2_f64((class_cnt[cls] + 1.0) / (lit_cnt[cls][entry.lit as usize] + 0.5))
                + log2_f64((class_cnt[cls] + 1.0) / (len_cnt[cls][entry.len as usize] + 0.5))
                + 1.0)
                .clamp(2.0, UNSEEN_BITS)
        };
        prices.cmd[c] = (bits * f64::from(OptPriceTable::UNIT)) as u32 + cmd_time;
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

/// Kernel policy for Level 13 (`entropy_optimal`), combining 32-byte LCP with
/// 8-lane `addltmask8`, `eqmask8`, and `masked_eqmask8` for the DP parser and stride proposer.
trait OptimalKernel: LcpKernel {
    fn addltmask8(&self, a: &[u32; 8], add: u32, b: &[u32; 8]) -> u32;
    fn eqmask8(&self, row: &[u32; 8], val: u32) -> u32;
    fn masked_eqmask8(&self, row: &[u32; 8], mask: u32, val: u32) -> u32;
}

impl OptimalKernel for ScalarLcp {
    #[inline(always)]
    fn addltmask8(&self, a: &[u32; 8], add: u32, b: &[u32; 8]) -> u32 {
        let mut mask = 0u32;
        let mut j = 0usize;
        while j < 8 {
            if a[j].wrapping_add(add) < b[j] {
                mask |= 1u32 << j;
            }
            j += 1;
        }
        mask
    }

    #[inline(always)]
    fn eqmask8(&self, row: &[u32; 8], val: u32) -> u32 {
        let mut mask = 0u32;
        let mut j = 0usize;
        while j < 8 {
            if row[j] == val {
                mask |= 1u32 << j;
            }
            j += 1;
        }
        mask
    }

    #[inline(always)]
    fn masked_eqmask8(&self, row: &[u32; 8], mask: u32, val: u32) -> u32 {
        let mut out = 0u32;
        let mut j = 0usize;
        while j < 8 {
            if (row[j] & mask) == val {
                out |= 1u32 << j;
            }
            j += 1;
        }
        out
    }
}

#[cfg(feature = "simd")]
impl<S: fearless_simd::Simd> OptimalKernel for crate::light::encode::SimdLcp<S> {
    #[inline(always)]
    fn addltmask8(&self, a: &[u32; 8], add: u32, b: &[u32; 8]) -> u32 {
        use fearless_simd::{i32x8, prelude::*, u32x8};
        let simd = self.0;
        let sum = u32x8::from_slice(simd, a) + u32x8::splat(simd, add);
        let bv = u32x8::from_slice(simd, b);
        i32x8::from_bytes(sum.to_bytes())
            .simd_lt(i32x8::from_bytes(bv.to_bytes()))
            .to_bitmask() as u32
    }

    #[inline(always)]
    fn eqmask8(&self, row: &[u32; 8], val: u32) -> u32 {
        use fearless_simd::{prelude::*, u32x8};
        let simd = self.0;
        u32x8::from_slice(simd, row)
            .simd_eq(u32x8::splat(simd, val))
            .to_bitmask() as u32
    }

    #[inline(always)]
    fn masked_eqmask8(&self, row: &[u32; 8], mask: u32, val: u32) -> u32 {
        use fearless_simd::{prelude::*, u32x8};
        let simd = self.0;
        (u32x8::from_slice(simd, row) & u32x8::splat(simd, mask))
            .simd_eq(u32x8::splat(simd, val))
            .to_bitmask() as u32
    }
}

#[inline(always)]
const fn make_link(len: u32, kind: u32, from: u32) -> u32 {
    len | (kind << 24) | (from << 28)
}

#[inline(always)]
const fn link_len(l: u32) -> u32 {
    l & 0x00FF_FFFF
}

#[inline(always)]
const fn link_kind(l: u32) -> u32 {
    (l >> 24) & 15
}

#[inline(always)]
const fn link_from(l: u32) -> usize {
    (l >> 28) as usize
}

#[inline(always)]
const fn run_of(l: u32) -> u32 {
    if link_kind(l) == LINK_LIT {
        link_len(l)
    } else {
        0
    }
}

struct OptDp<'a> {
    key: [&'a mut [u32]; MAX_ARRIVALS],
    rep: [&'a mut [u32]; MAX_ARRIVALS],
    cost: [&'a mut [u32]; MAX_ARRIVALS],
    link: [&'a mut [u32]; MAX_ARRIVALS],
}

impl<'a> OptDp<'a> {
    fn from_lanes(lanes: &'a mut [u32], stride: usize, fill_len: usize) -> Self {
        let (k0, r) = lanes.split_at_mut(stride);
        let (k1, r) = r.split_at_mut(stride);
        let (k2, r) = r.split_at_mut(stride);
        let (r0, r) = r.split_at_mut(stride);
        let (r1, r) = r.split_at_mut(stride);
        let (r2, r) = r.split_at_mut(stride);
        let (c0, r) = r.split_at_mut(stride);
        let (c1, r) = r.split_at_mut(stride);
        let (c2, r) = r.split_at_mut(stride);
        let (l0, r) = r.split_at_mut(stride);
        let (l1, r) = r.split_at_mut(stride);
        let (l2, _) = r.split_at_mut(stride);
        Self {
            key: [&mut k0[..fill_len], &mut k1[..fill_len], &mut k2[..fill_len]],
            rep: [&mut r0[..fill_len], &mut r1[..fill_len], &mut r2[..fill_len]],
            cost: [&mut c0[..fill_len], &mut c1[..fill_len], &mut c2[..fill_len]],
            link: [&mut l0[..fill_len], &mut l1[..fill_len], &mut l2[..fill_len]],
        }
    }

    #[inline(always)]
    fn rival<const K: usize>(&self, q: usize, new_rep: u32) -> usize {
        if K == 1 {
            return 0;
        }
        debug_assert_eq!(K, 3);
        let k0 = self.key[0][q];
        let k1 = self.key[1][q];
        let k2 = self.key[2][q];
        let mut j = usize::from(k1 > k0);
        let kj = if k1 > k0 { k1 } else { k0 };
        if k2 > kj {
            j = 2;
        }
        if self.rep[2][q] == new_rep {
            j = 2;
        }
        if self.rep[1][q] == new_rep {
            j = 1;
        }
        if self.rep[0][q] == new_rep {
            j = 0;
        }
        j
    }

    #[inline(always)]
    fn offer<const K: usize>(
        &mut self,
        q: usize,
        new_key: u32,
        new_cost: u32,
        new_rep: u32,
        new_link: u32,
    ) {
        let j = self.rival::<K>(q, new_rep);
        if K == 1 {
            let old_k = self.key[0][q];
            let win = new_key < old_k;
            self.key[0][q] = if win { new_key } else { old_k };
            self.rep[0][q] = if win { new_rep } else { self.rep[0][q] };
            self.cost[0][q] = if win { new_cost } else { self.cost[0][q] };
            self.link[0][q] = if win { new_link } else { self.link[0][q] };
        } else {
            let (ks, rs, cs, ls) = match j {
                0 => (
                    &mut self.key[0][q],
                    &mut self.rep[0][q],
                    &mut self.cost[0][q],
                    &mut self.link[0][q],
                ),
                1 => (
                    &mut self.key[1][q],
                    &mut self.rep[1][q],
                    &mut self.cost[1][q],
                    &mut self.link[1][q],
                ),
                _ => (
                    &mut self.key[2][q],
                    &mut self.rep[2][q],
                    &mut self.cost[2][q],
                    &mut self.link[2][q],
                ),
            };
            let win = new_key < *ks;
            *ks = if win { new_key } else { *ks };
            *rs = if win { new_rep } else { *rs };
            *cs = if win { new_cost } else { *cs };
            *ls = if win { new_link } else { *ls };
        }
    }

    #[inline(always)]
    #[allow(clippy::too_many_arguments)]
    fn relax<const K: usize, KRN: OptimalKernel>(
        &mut self,
        prices: &OptPriceTable,
        kernel: &KRN,
        i: usize,
        from: u32,
        from_cost: u32,
        run: u32,
        kind: u32,
        dis: u32,
        lo: u32,
        hi: u32,
        dis_price: u32,
    ) {
        if lo > hi {
            return;
        }
        let base = from_cost + dis_price;
        let tag = make_link(0, kind, from);
        let each_end = hi.min(ALL_LENS);

        if (run as usize) <= RUN_TAB {
            let cls = class_of(kind);
            let price_row = &prices.carry_price[cls][run as usize];
            let mut len = lo;
            while len <= each_end {
                let q = i + len as usize;
                let price_chunk: &[u32; 8] = price_row[len as usize..len as usize + 8]
                    .try_into()
                    .unwrap();
                let mut has_rep = 0u32;
                let mut beats_rep = 0u32;
                let mut beats_any = 0u32;
                for k in 0..K {
                    let key_chunk: &[u32; 8] = (&self.key[k][q..q + 8]).try_into().unwrap();
                    let rep_chunk: &[u32; 8] = (&self.rep[k][q..q + 8]).try_into().unwrap();
                    let lower = kernel.addltmask8(price_chunk, base, key_chunk);
                    let same = kernel.eqmask8(rep_chunk, dis);
                    has_rep |= same;
                    beats_rep |= same & lower;
                    beats_any |= lower;
                }
                let mut win = beats_rep | (beats_any & !has_rep);
                if each_end - len < 7 {
                    win &= (2u32 << (each_end - len)) - 1;
                }
                while win != 0 {
                    let l = len + win.trailing_zeros();
                    let ql = i + l as usize;
                    let j = self.rival::<K>(ql, dis);
                    let c = base + price_row[l as usize];
                    self.key[j][ql] = c;
                    self.cost[j][ql] = c;
                    self.rep[j][ql] = dis;
                    self.link[j][ql] = l | tag;
                    win &= win - 1;
                }
                len += 8;
            }
        } else {
            for len in lo..=each_end {
                let c = base + prices.token_price(kind, len, run);
                self.offer::<K>(i + len as usize, c, c, dis, len | tag);
            }
        }

        if hi > ALL_LENS {
            let c = base + prices.token_price(kind, hi, run);
            self.offer::<K>(i + hi as usize, c, c, dis, hi | tag);
        }
    }
}

/// Reusable workspace for Level 13 (`entropy_optimal`), retained lazily inside
/// [`EntropyEncodeScratch`].
#[derive(Debug)]
pub(crate) struct OptimalScratch {
    prices: Box<OptPriceTable>,
    #[cfg(not(feature = "std"))]
    first_prices_cache: Option<Box<OptPriceTable>>,
    tokens: Vec<Token>,
    stream_store: [OptStreams; 5],
    kept_idx: [usize; 2],
    first_parse_idx: [usize; 2],
    spare_idx: usize,
    have_kept: bool,
    have_kept_delta: bool,
    have_kept_plain: bool,
    rep_dis: u32,
    plain_finder: TreeFinder,
    plain_matches: MatchLists,
    proposer: StrideProposer,
    strides: Vec<u8>,
    next_delta: Vec<u32>,
    delta_text: Vec<u8>,
    delta_text_begin: usize,
    local_text: Vec<u8>,
    local_finder: TreeFinder,
    local_matches: MatchLists,
    delta_matches: MatchLists,
    lanes: Vec<u32>,
    lane_stride: usize,
    wbuf: Vec<u8>,
}

impl Default for OptimalScratch {
    fn default() -> Self {
        Self {
            prices: Box::new(OptPriceTable::zeroed()),
            #[cfg(not(feature = "std"))]
            first_prices_cache: None,
            tokens: Vec::new(),
            stream_store: core::array::from_fn(|_| OptStreams::default()),
            kept_idx: [0, 1],
            first_parse_idx: [2, 3],
            spare_idx: 4,
            have_kept: false,
            have_kept_delta: false,
            have_kept_plain: false,
            rep_dis: INITIAL_DIS as u32,
            plain_finder: TreeFinder::default(),
            plain_matches: MatchLists::default(),
            proposer: StrideProposer::default(),
            strides: Vec::new(),
            next_delta: Vec::new(),
            delta_text: Vec::new(),
            delta_text_begin: 0,
            local_text: Vec::new(),
            local_finder: TreeFinder::default(),
            local_matches: MatchLists::default(),
            delta_matches: MatchLists::default(),
            lanes: Vec::new(),
            lane_stride: 0,
            wbuf: Vec::new(),
        }
    }
}

impl OptimalScratch {
    fn reset(&mut self, max_block: usize) {
        for st in &mut self.stream_store {
            st.reserve(max_block);
        }
        let tok_need = max_block / 2 + 16;
        if self.tokens.capacity() < tok_need {
            self.tokens.reserve(tok_need - self.tokens.len());
        }
        self.tokens.clear();
        self.proposer.prepare(max_block);

        let lane_stride = max_block + 1 + LANE_PAD + LANE_STAGGER;
        let lanes_need = 4 * MAX_ARRIVALS * lane_stride;
        if self.lanes.len() < lanes_need {
            self.lanes.resize(lanes_need, 0);
        }
        self.lane_stride = lane_stride;

        self.kept_idx = [0, 1];
        self.first_parse_idx = [2, 3];
        self.spare_idx = 4;
        self.have_kept = false;
        self.have_kept_delta = false;
        self.have_kept_plain = false;
        self.rep_dis = INITIAL_DIS as u32;
        self.strides.clear();
    }

    fn load_first_prices(&mut self) {
        #[cfg(feature = "std")]
        let prior: &OptPriceTable = {
            static FIRST: std::sync::OnceLock<Box<OptPriceTable>> = std::sync::OnceLock::new();
            FIRST.get_or_init(build_first_prices)
        };
        #[cfg(not(feature = "std"))]
        let prior: &OptPriceTable = self
            .first_prices_cache
            .get_or_insert_with(build_first_prices);

        self.prices.as_mut().clone_from(prior);
    }

    #[inline(always)]
    fn parse<const K: usize, KRN: OptimalKernel>(
        &mut self,
        kernel: &KRN,
        buf: &[u8],
        block_start: usize,
        len: usize,
        use_delta_matches: bool,
        start_rep: u32,
    ) {
        crate::zone!("entropy.encode.parse");
        let fill_len = len + 1 + LANE_PAD;
        let mut dp = OptDp::from_lanes(&mut self.lanes, self.lane_stride, fill_len);
        for j in 0..K {
            dp.key[j].fill(EMPTY_KEY);
            dp.rep[j].fill(0);
        }
        dp.key[0][0] = 0;
        dp.cost[0][0] = 0;
        dp.rep[0][0] = start_rep;
        dp.link[0][0] = make_link(0, LINK_LIT, 0);

        let prices = self.prices.as_ref();
        let ml = if use_delta_matches {
            &self.delta_matches
        } else {
            &self.plain_matches
        };
        let ml_first = &ml.first[..=len];
        let ml_all = ml.all.as_slice();
        let mut skip_until = 0usize;

        for i in 0..len {
            if i < skip_until {
                continue;
            }
            let at = block_start + i;
            let max_len = (len - i) as u32;
            let m_start = ml_first[i] as usize;
            let m_end = ml_first[i + 1] as usize;
            let last_match = if m_end > m_start {
                Some(ml_all[m_end - 1])
            } else {
                None
            };

            let mut a_rep = [0u32; MAX_ARRIVALS];
            let mut a_cost = [0u32; MAX_ARRIVALS];
            let mut a_run = [0u32; MAX_ARRIVALS];
            let mut rep_len = [0u32; MAX_ARRIVALS];
            for j in 0..K {
                a_rep[j] = dp.rep[j][i];
                a_cost[j] = dp.cost[j][i];
                a_run[j] = run_of(dp.link[j][i]);
            }
            let mut cnt = 1usize;
            while cnt < K && a_rep[cnt] != 0 {
                cnt += 1;
            }
            let mut best = 0usize;
            let mut longest = last_match.map_or(0, |m| m.len.min(max_len));
            if at + 32 <= buf.len() {
                let head = kernel.load_query(buf[at..at + 32].try_into().unwrap());
                for j in 0..cnt {
                    if dp.key[j][i] < dp.key[best][i] {
                        best = j;
                    }
                    let rl = mlen_loaded(
                        kernel,
                        buf,
                        at,
                        at - a_rep[j] as usize,
                        head,
                        max_len as usize,
                    ) as u32;
                    rep_len[j] = rl;
                    longest = longest.max(rl);
                }
            } else {
                for j in 0..cnt {
                    if dp.key[j][i] < dp.key[best][i] {
                        best = j;
                    }
                    let rl = lcp_bounded(
                        kernel,
                        &buf[at..],
                        &buf[at - a_rep[j] as usize..],
                        max_len as usize,
                    ) as u32;
                    rep_len[j] = rl;
                    longest = longest.max(rl);
                }
            }

            if longest >= NICE_LEN {
                let mut shortest = longest;
                for j in 0..cnt {
                    if rep_len[j] >= NICE_LEN {
                        dp.relax::<K, KRN>(
                            prices,
                            kernel,
                            i,
                            j as u32,
                            a_cost[j],
                            a_run[j],
                            TK_REP,
                            a_rep[j],
                            rep_len[j],
                            rep_len[j],
                            0,
                        );
                        shortest = shortest.min(rep_len[j]);
                    }
                }
                if let Some(m) = last_match {
                    let l = m.len.min(max_len);
                    let dis = m.dis;
                    if l >= NICE_LEN && dis != a_rep[best] {
                        let kind = kind_of(dis);
                        let off_p = prices.offset_price(kind, dis);
                        dp.relax::<K, KRN>(
                            prices,
                            kernel,
                            i,
                            best as u32,
                            a_cost[best],
                            a_run[best],
                            kind,
                            dis,
                            l,
                            l,
                            off_p,
                        );
                        shortest = shortest.min(l);
                    }
                }
                skip_until = i + shortest as usize;
                continue;
            }

            // A literal from every arrival.
            let cur_byte = buf[at];
            for j in 0..cnt {
                let byte = if prices.sub {
                    cur_byte.wrapping_sub(buf[at - a_rep[j] as usize])
                } else {
                    cur_byte
                };
                let c = a_cost[j] + prices.lit[byte as usize];
                let run = a_run[j] + 1;
                let k_val = c + prices.run_extra_price(run);
                dp.offer::<K>(i + 1, k_val, c, a_rep[j], make_link(run, LINK_LIT, j as u32));
            }

            // A repeat match from every arrival.
            for j in 0..cnt {
                dp.relax::<K, KRN>(
                    prices,
                    kernel,
                    i,
                    j as u32,
                    a_cost[j],
                    a_run[j],
                    TK_REP,
                    a_rep[j],
                    1,
                    rep_len[j],
                    0,
                );
            }

            // New distances from the best arrival only.
            let mut reached = 0u32;
            for &m in &ml_all[m_start..m_end] {
                let l = m.len.min(max_len);
                let dis = m.dis;
                if l <= reached {
                    continue;
                }
                let lo = (reached + 1).max(min_len(dis));
                reached = l;
                if dis == a_rep[best] {
                    continue;
                }
                let kind = kind_of(dis);
                let off_p = prices.offset_price(kind, dis);
                dp.relax::<K, KRN>(
                    prices,
                    kernel,
                    i,
                    best as u32,
                    a_cost[best],
                    a_run[best],
                    kind,
                    dis,
                    lo,
                    l,
                    off_p,
                );
            }
        }

        // Cheapest arrival at the block's end.
        let mut j = 0usize;
        let mut end_cost = u32::MAX;
        for k in 0..K {
            if dp.rep[k][len] == 0 {
                break;
            }
            let c = dp.cost[k][len] + prices.lit_cmds_price(run_of(dp.link[k][len]));
            if c < end_cost {
                end_cost = c;
                j = k;
            }
        }

        // Backtrack tokens.
        self.tokens.clear();
        self.tokens.push(Token {
            lits: 0,
            len: 0,
            dist: 0,
            kind: TK_LIT as u8,
        });
        let mut i = len;
        while i > 0 {
            let l = dp.link[j][i];
            if link_kind(l) == LINK_LIT {
                self.tokens.last_mut().unwrap().lits += 1;
                i -= 1;
            } else {
                let mlen = link_len(l);
                self.tokens.push(Token {
                    lits: 0,
                    len: mlen,
                    dist: dp.rep[j][i],
                    kind: link_kind(l) as u8,
                });
                i -= mlen as usize;
            }
            j = link_from(l);
        }
        self.tokens.reverse();
    }

    fn emit(&mut self, buf: &[u8], block_start: usize, start_rep: u32, st_idx: usize) -> u32 {
        crate::zone!("entropy.encode.emit");
        let prices = self.prices.as_ref();
        let tokens = &self.tokens;
        let st = &mut self.stream_store[st_idx];
        st.clear();
        let mut rep_now = start_rep;

        let put_lit_cmds = |cmd_out: &mut Vec<u8>, mut run: u32| {
            while (run as usize) > RUN_TAB {
                cmd_out.push(lit_only_cmd(MAX_LIT));
                run -= MAX_LIT as u32;
            }
            while run > 0 {
                let j = prices.lit_first[run as usize];
                cmd_out.push(lit_only_cmd(j as usize));
                run -= u32::from(j);
            }
        };

        let put_match_cmds = |cmd_out: &mut Vec<u8>, mut rest: u32| {
            while (rest as usize) > LEN_TAB {
                cmd_out.push(match_only_cmd(MAX_MATCH_LEN));
                rest -= MAX_MATCH_LEN as u32;
            }
            while rest > 0 {
                let j = prices.match_first[rest as usize];
                cmd_out.push(match_only_cmd(j as usize));
                rest -= u32::from(j);
            }
        };

        let mut pos = block_start;
        for &t in tokens {
            let lits = t.lits as usize;
            if lits > 0 {
                let r = rep_now as usize;
                let plain_slice = &buf[pos..pos + lits];
                let ref_slice = &buf[pos - r..pos - r + lits];
                st.lit[0].extend_from_slice(plain_slice);
                for (&b, &p) in plain_slice.iter().zip(ref_slice.iter()) {
                    st.lit[1].push(b.wrapping_sub(p));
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
            let c = prices.carry_cmd[class_of(kind)][run_t][len_t];
            let entry = ENTROPY_CODEBOOK[c as usize];

            put_lit_cmds(&mut st.cmd, t.lits - u32::from(entry.lit));
            st.cmd.push(c);

            let off = t.dist - MIN_DIS as u32;
            if kind == TK_MO1 {
                st.o1.push(off as u8);
                st.f1.push(0);
            } else if kind == TK_MO2 {
                st.o2[0].push(off as u8);
                st.o2[1].push((off >> 8) as u8);
                st.f1.push(1);
                st.f2.push(0);
            } else if kind == TK_MO3 {
                st.o3[0].push(off as u8);
                st.o3[1].push((off >> 8) as u8);
                st.o3[2].push((off >> 16) as u8);
                st.f1.push(1);
                st.f2.push(1);
            }

            put_match_cmds(&mut st.cmd, t.len - u32::from(entry.len));

            rep_now = t.dist;
            st.token_cnt[kind as usize][len_t] += 1;
            pos += t.len as usize;
        }
        rep_now
    }

    #[inline(always)]
    fn next_delta_pos(&self, x: usize, bs: usize, be: usize) -> usize {
        let x = x.max(bs);
        if x >= be {
            return be;
        }
        let c = x / CELL_SIZE - bs / CELL_SIZE;
        if self.strides[c] != 0 {
            x
        } else {
            self.next_delta[c + 1] as usize
        }
    }

    fn build_delta_form(&mut self, src: &[u8], bs: usize, be: usize) {
        let n = src.len();
        let first_cell = bs / CELL_SIZE;
        let cell_cnt = self.strides.len();
        let cell_begin = |c: usize| ((first_cell + c) * CELL_SIZE).max(bs);

        self.next_delta.clear();
        self.next_delta.resize(cell_cnt + 1, be as u32);
        for c in (0..cell_cnt).rev() {
            self.next_delta[c] = if self.strides[c] != 0 {
                cell_begin(c) as u32
            } else {
                self.next_delta[c + 1]
            };
        }

        // Build local text (32B plain history + DELTA block + up to 1024B plain lookahead).
        let local_begin = bs.saturating_sub(LOCAL_HISTORY);
        let local_end = n.min(be + LOCAL_LOOKAHEAD);
        let local_len = local_end - local_begin;
        self.local_text.resize(local_len, 0);
        self.local_text.copy_from_slice(&src[local_begin..local_end]);
        for c in 0..cell_cnt {
            let stride = self.strides[c] as usize;
            if stride != 0 {
                let b = cell_begin(c);
                let e = ((first_cell + c + 1) * CELL_SIZE).min(be);
                for i in b..e {
                    self.local_text[i - local_begin] = src[i].wrapping_sub(src[i - stride]);
                }
            }
        }

        // Build delta_text (window of plain bytes before block + DELTA block + slack).
        self.delta_text_begin = bs.saturating_sub(TreeFinder::WINDOW as usize + DELTA_SLACK);
        let text_end = n.min(be + DELTA_SLACK);
        let dt_len = text_end - self.delta_text_begin;
        self.delta_text.resize(dt_len, 0);
        let pre_len = bs - self.delta_text_begin;
        self.delta_text[..pre_len].copy_from_slice(&src[self.delta_text_begin..bs]);
        self.delta_text[pre_len..pre_len + (be - bs)].copy_from_slice(
            &self.local_text[bs - local_begin..be - local_begin],
        );
        self.delta_text[pre_len + (be - bs)..].copy_from_slice(&src[be..text_end]);

        self.local_finder.init(local_len as u32);
        self.local_finder.find_block(
            &self.local_text,
            (bs - local_begin) as u32,
            (be - local_begin) as u32,
            &mut self.local_matches,
        );

        let use_plain = local_begin > 0;
        self.delta_matches.clear();
        let need_first = (be - bs) + 1;
        if self.delta_matches.first.capacity() < need_first {
            self.delta_matches
                .first
                .reserve(need_first - self.delta_matches.first.len());
        }

        let mut from_local = [Match::default(); TreeFinder::MAX_MATCHES];
        let mut from_plain = [Match::default(); TreeFinder::MAX_MATCHES];

        for i in 0..(be - bs) {
            self.delta_matches.first.push(self.delta_matches.all.len() as u32);
            let p = bs + i;

            let mut local_cnt = 0usize;
            let ls = self.local_matches.first[i] as usize;
            let le = self.local_matches.first[i + 1] as usize;
            for k in ls..le {
                let m = self.local_matches.all[k];
                let q = p - m.dis as usize;
                if q < bs && q >= first_cell * CELL_SIZE && self.strides[0] != 0 {
                    continue;
                }
                from_local[local_cnt] = m;
                local_cnt += 1;
            }

            let mut plain_cnt = 0usize;
            if use_plain {
                let target_len = self.next_delta_pos(p, bs, be) - p;
                if target_len >= MIN_NEW_TOK_MATCH_LEN {
                    let ps = self.plain_matches.first[i] as usize;
                    let pe = self.plain_matches.first[i + 1] as usize;
                    for k in ps..pe {
                        let m = self.plain_matches.all[k];
                        let q = p - m.dis as usize;
                        let len = (m.len as usize)
                            .min(target_len)
                            .min(self.next_delta_pos(q, bs, be) - q);
                        if len >= MIN_NEW_TOK_MATCH_LEN {
                            from_plain[plain_cnt] = Match {
                                len: len as u32,
                                dis: m.dis,
                            };
                            plain_cnt += 1;
                        }
                    }
                }
            }

            let mut a = 0usize;
            let mut b = 0usize;
            let mut longest = 0u32;
            while a < local_cnt || b < plain_cnt {
                let take_local =
                    b >= plain_cnt || (a < local_cnt && from_local[a].dis <= from_plain[b].dis);
                let m = if take_local {
                    let m = from_local[a];
                    a += 1;
                    m
                } else {
                    let m = from_plain[b];
                    b += 1;
                    m
                };
                if m.len > longest {
                    self.delta_matches.all.push(m);
                    longest = m.len;
                }
            }
        }
        self.delta_matches.first.push(self.delta_matches.all.len() as u32);
    }

    #[inline(always)]
    fn parse_once<KRN: OptimalKernel>(
        &mut self,
        kernel: &KRN,
        src: &[u8],
        bs: usize,
        len: usize,
        form: usize,
        st_idx: usize,
    ) {
        let rep_dis = self.rep_dis;
        if form == 0 {
            self.parse::<1, KRN>(kernel, src, bs, len, false, rep_dis);
            self.emit(src, bs, rep_dis, st_idx);
        } else {
            let delta_bs = bs - self.delta_text_begin;
            // Temporarily move `delta_text` out so we can pass `&[u8]` while mutating `self`.
            let dt = core::mem::take(&mut self.delta_text);
            self.parse::<1, KRN>(kernel, &dt, delta_bs, len, true, rep_dis);
            self.emit(&dt, delta_bs, rep_dis, st_idx);
            self.delta_text = dt;
        }
        self.stream_store[st_idx].analyse();
    }

    #[inline(always)]
    fn second_parse<KRN: OptimalKernel>(
        &mut self,
        kernel: &KRN,
        src: &[u8],
        bs: usize,
        len: usize,
        form: usize,
    ) -> u32 {
        let fp_idx = self.first_parse_idx[form];
        prices_from_streams(&self.stream_store[fp_idx], true, &mut self.prices);
        let rep_dis = self.rep_dis;
        let spare_idx = self.spare_idx;
        let end_rep = if form == 0 {
            self.parse::<MAX_ARRIVALS, KRN>(kernel, src, bs, len, false, rep_dis);
            self.emit(src, bs, rep_dis, spare_idx)
        } else {
            let delta_bs = bs - self.delta_text_begin;
            let dt = core::mem::take(&mut self.delta_text);
            self.parse::<MAX_ARRIVALS, KRN>(kernel, &dt, delta_bs, len, true, rep_dis);
            let r = self.emit(&dt, delta_bs, rep_dis, spare_idx);
            self.delta_text = dt;
            r
        };
        self.stream_store[spare_idx].analyse();
        end_rep
    }

    #[inline(always)]
    fn encode_block<KRN: OptimalKernel>(
        &mut self,
        kernel: &KRN,
        src: &[u8],
        bs: usize,
        be: usize,
        out: &mut [u8],
    ) -> usize {
        crate::zone!("entropy.encode.block");
        let len = be - bs;
        let delta_proposed = self.proposer.propose(kernel, src, bs, be, &mut self.strides);
        self.plain_finder
            .find_block(src, bs as u32, be as u32, &mut self.plain_matches);
        if delta_proposed {
            self.build_delta_form(src, bs, be);
        }
        let form_cnt = if delta_proposed { 2 } else { 1 };

        // Pass 1 for each form.
        for f in 0..form_cnt {
            let need_prior = if f == 0 {
                !self.have_kept_plain
            } else {
                !self.have_kept
            };
            let learn_idx = if need_prior {
                self.load_first_prices();
                let sp = self.spare_idx;
                self.parse_once(kernel, src, bs, len, f, sp);
                sp
            } else {
                self.kept_idx[usize::from(f == 1 && self.have_kept_delta)]
            };
            prices_from_streams(&self.stream_store[learn_idx], false, &mut self.prices);
            let fp_idx = self.first_parse_idx[f];
            self.parse_once(kernel, src, bs, len, f, fp_idx);
        }

        // Pick form whose pass-1 block is smaller (plain wins ties).
        let stride_cnt = self.strides.len();
        let form = if form_cnt == 2
            && self.stream_store[self.first_parse_idx[1]].block_bytes(stride_cnt)
                < self.stream_store[self.first_parse_idx[0]].block_bytes(0)
        {
            1
        } else {
            0
        };

        // Pass 2 on winning form.
        let end_rep = self.second_parse(kernel, src, bs, len, form);

        core::mem::swap(&mut self.spare_idx, &mut self.kept_idx[form]);
        self.have_kept_delta |= form == 1;
        self.have_kept_plain |= form == 0;
        self.have_kept = true;
        if form == 0 {
            self.strides.clear();
        }

        let kept_idx = self.kept_idx[form];
        let size = self.stream_store[kept_idx].block_bytes(self.strides.len());

        if size > len || (len as f64) + 1.0 - (size as f64) < STORE_GAIN * (len as f64) {
            out[0] = MODE_STORED;
            out[1..1 + len].copy_from_slice(&src[bs..be]);
            return 1 + len;
        }

        self.rep_dis = end_rep;
        self.stream_store[kept_idx].write_block(&self.strides, &mut self.wbuf, out)
    }
}

#[inline(always)]
fn encode_l13_with<K: OptimalKernel>(
    src: &[u8],
    dst: &mut [u8],
    scratch: &mut EntropyEncodeScratch,
    kernel: K,
) -> Result<usize, Error> {
    crate::zone!("entropy.encode");
    let bound_u64 = compress_bound(src.len() as u64, Level::L13)?;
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
    let max_block = BLOCK_SIZE.min(body_end - PREFIX_SIZE);
    let opt = scratch.prepare_optimal();
    opt.reset(max_block);

    let mut out = HEADER_SIZE;
    let mut at = PREFIX_SIZE;
    while at < body_end {
        let span_end = ((at / SPAN_SIZE + 1) * SPAN_SIZE).min(body_end);
        let base = at.saturating_sub(SPAN_HISTORY);
        let text_len = src.len().min(span_end + BLOCK_SIZE) - base;
        let span_slice = &src[base..base + text_len];
        opt.plain_finder.init(text_len as u32);

        let end = span_end - base;
        let mut bs = at - base;
        while bs < end {
            let be = ((bs / BLOCK_SIZE + 1) * BLOCK_SIZE).min(end);
            out += opt.encode_block(&kernel, span_slice, bs, be, &mut dst[out..]);
            bs = be;
        }
        at = span_end;
    }

    dst[out..out + PREFIX_SIZE].copy_from_slice(&src[..PREFIX_SIZE]);
    out += PREFIX_SIZE;
    dst[out..out + SUFFIX_SIZE].copy_from_slice(&src[src.len() - SUFFIX_SIZE..]);
    out += SUFFIX_SIZE;

    Ok(out)
}

/// Encode `src` into `dst` at Level 13 (`entropy_optimal`) using the pure-scalar kernel.
///
/// Kept permanently callable for differential verification against SIMD paths.
pub fn encode_l13_scalar(
    src: &[u8],
    dst: &mut [u8],
    scratch: &mut EntropyEncodeScratch,
) -> Result<usize, Error> {
    encode_l13_with(src, dst, scratch, ScalarLcp)
}

/// Encode `src` into `dst` at Level 13 (`entropy_optimal`), reusing `scratch`.
pub fn encode_l13(
    src: &[u8],
    dst: &mut [u8],
    scratch: &mut EntropyEncodeScratch,
) -> Result<usize, Error> {
    #[cfg(feature = "simd")]
    {
        let level = fearless_simd::Level::new();
        fearless_simd::dispatch!(level, simd => {
            encode_l13_with(src, dst, scratch, crate::light::encode::SimdLcp(simd))
        })
    }
    #[cfg(not(feature = "simd"))]
    {
        encode_l13_scalar(src, dst, scratch)
    }
}

#[cfg(test)]
mod tests {
    use alloc::{vec, vec::Vec};

    use super::*;
    use crate::{
        entropy::{decode_into, decode_scalar, inspect_stream},
        fixtures,
        wire::{Level, compress_bound},
    };

    #[test]
    fn l13_roundtrip_all_edge_sizes_and_reused_scratch() {
        let mut scratch = EntropyEncodeScratch::new();
        for &sz in fixtures::EDGE_SIZES {
            let plain = fixtures::edge_payload(sz, 0x5151_7777);
            let bound = compress_bound(plain.len() as u64, Level::L13).unwrap() as usize;
            let mut dst = vec![0u8; bound];
            let written = encode_l13(&plain, &mut dst, &mut scratch).unwrap();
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
    fn l13_roundtrip_standard_fixtures_delta_walk64k_and_scalar_simd_identity() {
        let mut scratch = EntropyEncodeScratch::new();
        let mut scalar_scratch = EntropyEncodeScratch::new();
        for spec in fixtures::STANDARD_FIXTURES {
            let plain = fixtures::generate_named(spec.name).unwrap();
            let bound = compress_bound(plain.len() as u64, Level::L13).unwrap() as usize;
            let mut dst = vec![0u8; bound];
            let mut dst_s = vec![0u8; bound];
            let written = encode_l13(&plain, &mut dst, &mut scratch).unwrap();
            let written_s = encode_l13_scalar(&plain, &mut dst_s, &mut scalar_scratch).unwrap();
            assert_eq!(
                &dst[..written],
                &dst_s[..written_s],
                "L13 scalar vs dispatched mismatch on {}",
                spec.name
            );

            let stream = &dst[..written];
            if spec.name == "ramp256" {
                assert_eq!(written, 148, "ramp256 L13 size should match upstream 148 B");
            }
            if spec.name == "walk64k" {
                let stats = inspect_stream(stream).unwrap();
                assert_eq!(stats.blocks.len(), 1);
                assert_eq!(
                    stats.blocks[0].mode, MODE_DELTA,
                    "walk64k L13 should select MODE_DELTA"
                );
                assert!(
                    !stats.blocks[0].delta_strides.is_empty()
                        && stats.blocks[0].delta_strides.iter().all(|&s| s == 4),
                    "walk64k L13 should choose stride 4 across all cells, got {:?}",
                    stats.blocks[0].delta_strides
                );
                let ratio_pct = 100.0 * (written as f64) / (plain.len() as f64);
                assert!(
                    ratio_pct < 26.0,
                    "walk64k L13 should reach ~25.1% ratio, got {ratio_pct:.2}% ({written} B)"
                );
            }

            let mut out = vec![0u8; plain.len()];
            assert_eq!(decode_into(stream, &mut out).unwrap(), plain.len());
            assert_eq!(out, plain, "roundtrip mismatch for {}", spec.name);
        }
    }

    #[test]
    fn l13_reused_scratch_matches_fresh_scratch() {
        let mut reused = EntropyEncodeScratch::new();
        let warm = fixtures::generate_named("walk64k").unwrap();
        let mut buf = vec![0u8; compress_bound(warm.len() as u64, Level::L13).unwrap() as usize];
        encode_l13(&warm, &mut buf, &mut reused).unwrap();

        for name in ["ramp256", "walk64k", "rep1m"] {
            let plain = fixtures::generate_named(name).unwrap();
            let bound = compress_bound(plain.len() as u64, Level::L13).unwrap() as usize;
            let mut a = vec![0u8; bound];
            let mut b = vec![0u8; bound];
            let mut fresh = EntropyEncodeScratch::new();
            let wa = encode_l13(&plain, &mut a, &mut reused).unwrap();
            let wb = encode_l13(&plain, &mut b, &mut fresh).unwrap();
            assert_eq!(
                &a[..wa],
                &b[..wb],
                "reused scratch diverged from fresh scratch on {name}"
            );
        }
    }

    #[test]
    fn l13_multiblock_delta_and_sub_delta_roundtrip() {
        // 300 KiB 4-channel random walk spanning 2 blocks so DELTA crosses a block boundary
        // (block 1 matches & SUB see post-restoration bytes of block 0 and pre-restoration bytes of block 1).
        let n = 300_000usize;
        let mut src = Vec::with_capacity(n);
        for i in 0..4 {
            src.push(i as u8);
        }
        let mut state = 0x1337_CAFEu64;
        for i in 4..n {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            let step = ((state >> 61) % 3) as i8 - 1;
            src.push(src[i - 4].wrapping_add(step as u8));
        }

        let mut scratch = EntropyEncodeScratch::new();
        let bound = compress_bound(src.len() as u64, Level::L13).unwrap() as usize;
        let mut dst = vec![0u8; bound];
        let written = encode_l13(&src, &mut dst, &mut scratch).unwrap();
        let stream = &dst[..written];

        let stats = inspect_stream(stream).unwrap();
        assert_eq!(stats.blocks.len(), 2);
        assert!(
            stats
                .blocks
                .iter()
                .all(|b| (b.mode & MODE_DELTA) != 0),
            "both blocks should select DELTA"
        );

        let mut out_s = vec![0u8; src.len()];
        let mut out_f = vec![0u8; src.len()];
        assert_eq!(decode_scalar(stream, &mut out_s).unwrap(), src.len());
        assert_eq!(decode_into(stream, &mut out_f).unwrap(), src.len());
        assert_eq!(out_s, src);
        assert_eq!(out_f, src);
    }
}
