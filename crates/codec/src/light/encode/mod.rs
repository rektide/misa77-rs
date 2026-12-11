//! Light format encoders (levels 1–5) and shared reusable scratch workspace.
//!
//! # Upstream Compatibility
//!
//! All five encoders (`L1` [`encode_l1`], `L2` [`encode_l2`], `L3` [`encode_l3`],
//! `L4` [`encode_l4`], and `L5` [`encode_l5`]) produce **100% byte-for-byte identical**
//! streams to upstream `misa77` `0.9.0` (`8abad1d`, `src/compressor_zoo/light_*_cimpl.h`)
//! across both scalar and `simd` builds.
//!
//! Intentional implementation divergences:
//! - Pure `#![forbid(unsafe_code)]` and `#![no_std]` + `alloc`.
//! - [`EncodeScratch`] retains hash tables and `L5`'s SA-IS/DP workspace across calls
//!   (upstream allocates fresh tables per `misa77::compress` call).
//! - Each level retains a permanent `encode_l*_scalar` entry point for scalar-vs-SIMD
//!   byte-identity verification, with single-entry `fearless_simd` dispatch when
//!   `feature = "simd"` is enabled.

use alloc::{boxed::Box, vec::Vec};

pub mod blitz;
pub mod keen;
pub mod loose;
pub mod optimal;
pub mod swift;

pub use blitz::{encode_l1, encode_l1_scalar};
pub use keen::{encode_l4, encode_l4_scalar};
pub use loose::{encode_l3, encode_l3_scalar, row_mask_scalar};
pub use optimal::{encode_l5, encode_l5_scalar};
pub use swift::{encode_l2, encode_l2_scalar};

use keen::HASHTAB_WID as L4_WID;
use loose::Row;
use optimal::OptimalScratch;

/// Reusable heap workspace for all Light encoders (levels 1–5), eliminating per-call
/// hash-table and scratch allocations across repeated [`crate::Encoder`] calls.
#[derive(Debug, Default)]
pub struct EncodeScratch {
    /// Primary 6-byte hash table for L1 (`light_blitz`) and L2 (`light_swift`).
    pub(crate) hashtab6: Vec<u16>,
    /// Fallback 4-byte hash table for L2 (`light_swift`).
    pub(crate) hashtab4: Vec<u16>,
    /// Cache-line 16-slot bucket rows for L3 (`light_loose`).
    pub(crate) hashtab: Vec<Row>,
    /// 20-slot ring-buffer buckets for L4 (`light_keen`).
    pub(crate) l4_buckets: Vec<[u16; L4_WID]>,
    /// Per-bucket ring-buffer write cursors (shared by L3 and L4).
    pub(crate) hashtab_idx: Vec<u8>,
    /// Lazily allocated SA-IS + DP workspace for L5 (`light_optimal`).
    pub(crate) l5_optimal: Option<Box<OptimalScratch>>,
}

impl EncodeScratch {
    /// Allocate an empty reusable encoder workspace.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            hashtab6: Vec::new(),
            hashtab4: Vec::new(),
            hashtab: Vec::new(),
            l4_buckets: Vec::new(),
            hashtab_idx: Vec::new(),
            l5_optimal: None,
        }
    }

    /// Zero and return a fixed-size `N`-entry `u16` table for L1 (`light_blitz`).
    pub(crate) fn prepare_l1<const N: usize>(&mut self) -> &mut [u16; N] {
        let old_len = self.hashtab6.len();
        let clear_len = old_len.min(N);
        self.hashtab6[..clear_len].fill(0);
        if old_len < N {
            self.hashtab6.resize(N, 0);
        }
        (&mut self.hashtab6[..N]).try_into().unwrap()
    }

    /// Zero and return fixed-size `(hashtab6, hashtab4)` tables for L2 (`light_swift`).
    pub(crate) fn prepare_l2<const N: usize>(&mut self) -> (&mut [u16; N], &mut [u16; N]) {
        let old6 = self.hashtab6.len();
        self.hashtab6[..old6.min(N)].fill(0);
        if old6 < N {
            self.hashtab6.resize(N, 0);
        }
        let old4 = self.hashtab4.len();
        self.hashtab4[..old4.min(N)].fill(0);
        if old4 < N {
            self.hashtab4.resize(N, 0);
        }
        (
            (&mut self.hashtab6[..N]).try_into().unwrap(),
            (&mut self.hashtab4[..N]).try_into().unwrap(),
        )
    }

    /// Zero and return `(rows, idx)` for L3 (`light_loose`).
    pub(crate) fn prepare_l3(&mut self, row_bits: u32) -> (&mut [Row], &mut [u8]) {
        let num_rows = 1usize << row_bits;
        let old_rows = self.hashtab.len();
        self.hashtab[..old_rows.min(num_rows)].fill(Row::ZERO);
        if old_rows < num_rows {
            self.hashtab.resize(num_rows, Row::ZERO);
        }
        let old_idx = self.hashtab_idx.len();
        self.hashtab_idx[..old_idx.min(num_rows)].fill(0);
        if old_idx < num_rows {
            self.hashtab_idx.resize(num_rows, 0);
        }
        (&mut self.hashtab[..num_rows], &mut self.hashtab_idx[..num_rows])
    }

    /// Zero and return fixed-size `(buckets, idx)` tables for L4 (`light_keen`).
    pub(crate) fn prepare_l4<const N: usize>(
        &mut self,
    ) -> (&mut [[u16; L4_WID]; N], &mut [u8; N]) {
        let old_b = self.l4_buckets.len();
        self.l4_buckets[..old_b.min(N)].fill([0u16; L4_WID]);
        if old_b < N {
            self.l4_buckets.resize(N, [0u16; L4_WID]);
        }
        let old_idx = self.hashtab_idx.len();
        self.hashtab_idx[..old_idx.min(N)].fill(0);
        if old_idx < N {
            self.hashtab_idx.resize(N, 0);
        }
        (
            (&mut self.l4_buckets[..N]).try_into().unwrap(),
            (&mut self.hashtab_idx[..N]).try_into().unwrap(),
        )
    }

    /// Return the reusable L5 (`light_optimal`) workspace, allocating it once lazily.
    pub(crate) fn prepare_l5(&mut self) -> &mut OptimalScratch {
        self.l5_optimal.get_or_insert_with(Box::default)
    }
}

#[inline(always)]
pub(crate) fn load_u32_le(src: &[u8], off: usize) -> u32 {
    let bytes: [u8; 4] = src[off..off + 4].try_into().unwrap();
    u32::from_le_bytes(bytes)
}

#[inline(always)]
pub(crate) fn load_u64_le(src: &[u8], off: usize) -> u64 {
    let bytes: [u8; 8] = src[off..off + 8].try_into().unwrap();
    u64::from_le_bytes(bytes)
}

/// First differing byte index in `0..=32` between two 32-byte windows (scalar `u64` XOR + CTZ).
#[inline(always)]
pub(crate) fn lcp32_scalar(a: &[u8; 32], b: &[u8; 32]) -> usize {
    let mut off = 0usize;
    while off < 32 {
        let va = u64::from_le_bytes([
            a[off],
            a[off + 1],
            a[off + 2],
            a[off + 3],
            a[off + 4],
            a[off + 5],
            a[off + 6],
            a[off + 7],
        ]);
        let vb = u64::from_le_bytes([
            b[off],
            b[off + 1],
            b[off + 2],
            b[off + 3],
            b[off + 4],
            b[off + 5],
            b[off + 6],
            b[off + 7],
        ]);
        let x = va ^ vb;
        if x != 0 {
            return off + ((x.trailing_zeros() as usize) >> 3);
        }
        off += 8;
    }
    32
}

/// Kernel policy for 32-byte longest common prefix (dispatched once per stream).
pub(crate) trait LcpKernel {
    type Query: Copy;
    fn load_query(&self, query: &[u8; 32]) -> Self::Query;
    fn lcp32_loaded(&self, query: Self::Query, cand: &[u8; 32]) -> usize;
    fn lcp32(&self, a: &[u8; 32], b: &[u8; 32]) -> usize;
    fn mismatch48(&self, a: &[u8; 48], b: &[u8; 48]) -> u64;
}

/// Scalar SWAR 48-byte mismatch mask: bit `i` (`0..48`) is set iff `a[i] != b[i]`.
#[inline(always)]
pub(crate) fn mismatch48_scalar(a: &[u8; 48], b: &[u8; 48]) -> u64 {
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

pub(crate) struct ScalarLcp;

impl LcpKernel for ScalarLcp {
    type Query = [u8; 32];

    #[inline(always)]
    fn load_query(&self, query: &[u8; 32]) -> Self::Query {
        *query
    }

    #[inline(always)]
    fn lcp32_loaded(&self, query: Self::Query, cand: &[u8; 32]) -> usize {
        lcp32_scalar(&query, cand)
    }

    #[inline(always)]
    fn lcp32(&self, a: &[u8; 32], b: &[u8; 32]) -> usize {
        lcp32_scalar(a, b)
    }

    #[inline(always)]
    fn mismatch48(&self, a: &[u8; 48], b: &[u8; 48]) -> u64 {
        mismatch48_scalar(a, b)
    }
}

#[cfg(feature = "simd")]
pub(crate) struct SimdLcp<S: fearless_simd::Simd>(pub(crate) S);

#[cfg(feature = "simd")]
impl<S: fearless_simd::Simd> LcpKernel for SimdLcp<S> {
    type Query = fearless_simd::u8x32<S>;

    #[inline(always)]
    fn load_query(&self, query: &[u8; 32]) -> Self::Query {
        use fearless_simd::SimdBase;
        fearless_simd::u8x32::from_slice(self.0, query)
    }

    #[inline(always)]
    fn lcp32_loaded(&self, query: Self::Query, cand: &[u8; 32]) -> usize {
        crate::simd::lcp32_loaded(self.0, query, cand)
    }

    #[inline(always)]
    fn lcp32(&self, a: &[u8; 32], b: &[u8; 32]) -> usize {
        crate::simd::lcp32(self.0, a, b)
    }

    #[inline(always)]
    fn mismatch48(&self, a: &[u8; 48], b: &[u8; 48]) -> u64 {
        crate::simd::mismatch48(self.0, a, b)
    }
}
