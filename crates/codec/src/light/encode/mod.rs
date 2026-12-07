//! Light format encoders (levels 1–5) and shared reusable scratch workspace.

use alloc::vec::Vec;

pub mod blitz;
pub mod loose;
pub mod swift;

pub use blitz::{encode_l1, encode_l1_scalar};
pub use loose::{encode_l3, encode_l3_scalar, row_mask_scalar};
pub use swift::{encode_l2, encode_l2_scalar};

use loose::Row;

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
    /// Per-bucket ring-buffer write cursors (shared by L3 and L4).
    pub(crate) hashtab_idx: Vec<u8>,
}

impl EncodeScratch {
    /// Allocate an empty reusable encoder workspace.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            hashtab6: Vec::new(),
            hashtab4: Vec::new(),
            hashtab: Vec::new(),
            hashtab_idx: Vec::new(),
        }
    }

    /// Zero and return a `len`-entry `u16` table for L1 (`light_blitz`).
    pub(crate) fn prepare_l1(&mut self, len: usize) -> &mut [u16] {
        let old_len = self.hashtab6.len();
        let clear_len = old_len.min(len);
        self.hashtab6[..clear_len].fill(0);
        if old_len < len {
            self.hashtab6.resize(len, 0);
        }
        &mut self.hashtab6[..len]
    }

    /// Zero and return `(hashtab6, hashtab4)` for L2 (`light_swift`).
    pub(crate) fn prepare_l2(&mut self, len: usize) -> (&mut [u16], &mut [u16]) {
        let old6 = self.hashtab6.len();
        self.hashtab6[..old6.min(len)].fill(0);
        if old6 < len {
            self.hashtab6.resize(len, 0);
        }
        let old4 = self.hashtab4.len();
        self.hashtab4[..old4.min(len)].fill(0);
        if old4 < len {
            self.hashtab4.resize(len, 0);
        }
        (&mut self.hashtab6[..len], &mut self.hashtab4[..len])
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
    fn lcp32(&self, a: &[u8; 32], b: &[u8; 32]) -> usize;
}

pub(crate) struct ScalarLcp;

impl LcpKernel for ScalarLcp {
    #[inline(always)]
    fn lcp32(&self, a: &[u8; 32], b: &[u8; 32]) -> usize {
        lcp32_scalar(a, b)
    }
}

#[cfg(feature = "simd")]
pub(crate) struct SimdLcp<S: fearless_simd::Simd>(pub(crate) S);

#[cfg(feature = "simd")]
impl<S: fearless_simd::Simd> LcpKernel for SimdLcp<S> {
    #[inline(always)]
    fn lcp32(&self, a: &[u8; 32], b: &[u8; 32]) -> usize {
        crate::simd::lcp32(self.0, a, b)
    }
}
