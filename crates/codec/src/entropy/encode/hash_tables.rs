//! Hash tables, tag-slot helpers, and LCP match-length kernels shared by
//! Entropy Level 11 (`fast`) and Level 12 (`mid`) encoders.
//!
//! Port of upstream `misa77` `src/entropy/hash_tables.h` under
//! `#![forbid(unsafe_code)]` and `#![no_std]` + `alloc`.

use crate::light::encode::LcpKernel;

/// Position mask for 24-bit tagged hash slots (`[tag:8][pos:24]`).
pub const PMASK: u32 = 0x00FF_FFFF;

/// Inputs larger than this get max-size hash tables (`512 KiB`).
pub const MAX_THRESHOLD: usize = 1 << 19;

/// Minimum log2 row count for any shrunk hash table.
pub const MIN_TABLE_BITS: u32 = 6;

/// Slots per row in the 8-byte hash table.
pub const ROW8: usize = 8;

/// Cache-friendly 32-byte-aligned row of 8 tagged hash slots (`[tag:8][pos:24]`).
#[derive(Copy, Clone, Debug, Default)]
#[repr(C, align(32))]
pub struct Row8(pub [u32; ROW8]);

/// Pack `[tag: low 8 bits of hash][low 24 bits of pos]` into one slot.
#[inline(always)]
#[must_use]
pub const fn slot(hash: u32, pos: usize) -> u32 {
    (hash << 24) | ((pos as u32) & PMASK)
}

/// 3-byte prefix hash returning an untagged table index in `0..(1 << bits)`.
#[inline(always)]
#[must_use]
pub const fn hash3(w: u64, bits: u32) -> usize {
    ((((w as u32) & 0x00FF_FFFF).wrapping_mul(0x9E37_79B1)) >> (32 - bits)) as usize
}

/// 4-byte prefix hash returning `[index: bits][tag: 8]`.
#[inline(always)]
#[must_use]
pub const fn hash4(w: u64, bits: u32) -> u32 {
    ((w as u32).wrapping_mul(0x9E37_79B1)) >> (24 - bits)
}

/// 8-byte prefix hash returning `[index: bits][tag: 8]`.
#[inline(always)]
#[must_use]
pub const fn hash8(w: u64, bits: u32) -> u32 {
    (w.wrapping_mul(0x9E37_79B9_7F4A_7C15) >> (56 - bits)) as u32
}

/// 16-byte prefix hash returning `[index: bits][tag: 8]`.
#[inline(always)]
#[must_use]
pub const fn hash16(w: u64, w2: u64, bits: u32) -> u32 {
    let h = w.wrapping_mul(0x9E37_79B9_7F4A_7C15);
    (((h ^ (h >> 29))
        .wrapping_add(w2)
        .wrapping_mul(0xC2B2_AE3D_27D4_EB4F))
        >> (56 - bits)) as u32
}

/// Compute adaptive log2 row count for an input of `n` bytes (shrunk on small inputs
/// so table zeroing does not dominate runtime).
#[inline]
#[must_use]
pub const fn table_bits(max_bits: u32, n: usize) -> u32 {
    let mut halvings = 0u32;
    let n64 = n as u64;
    while halvings < max_bits {
        match n64.checked_shl(halvings) {
            Some(v) if v <= MAX_THRESHOLD as u64 => halvings += 1,
            _ => break,
        }
    }
    let floor_bits = if max_bits < MIN_TABLE_BITS {
        max_bits
    } else {
        MIN_TABLE_BITS
    };
    if max_bits > halvings + floor_bits {
        max_bits - halvings
    } else {
        floor_bits
    }
}

/// Insert `v` at index 0 of a `W`-slot row, shifting older entries up by one.
#[inline(always)]
pub fn push_row<const W: usize>(row: &mut [u32; W], v: u32) {
    row.copy_within(0..W - 1, 1);
    row[0] = v;
}

/// Insert `v` at index 0 of an 8-slot row, shifting older entries up by one.
#[inline(always)]
pub fn push_row8(row: &mut [u32; ROW8], v: u32) {
    push_row(row, v);
}

/// Return an 8-bit mask whose bit `i` is set iff `(row[i] >> 24) == tag`.
#[inline(always)]
#[must_use]
pub fn eqmask8(row: &[u32; ROW8], tag: u32) -> u32 {
    let mut mask = 0u32;
    let mut i = 0usize;
    while i < ROW8 {
        if (row[i] >> 24) == tag {
            mask |= 1u32 << i;
        }
        i += 1;
    }
    mask
}

/// Load a little-endian `u64` from `src[pos..pos + 8]`.
#[inline(always)]
#[must_use]
pub fn load_u64_le(src: &[u8], pos: usize) -> u64 {
    let bytes: [u8; 8] = src[pos..pos + 8].try_into().unwrap();
    u64::from_le_bytes(bytes)
}

/// Longest common prefix length of `a` and `b` up to `max_len`, never reading past `max_len`.
#[inline(always)]
pub(crate) fn lcp_bounded<K: LcpKernel>(kernel: &K, a: &[u8], b: &[u8], max_len: usize) -> usize {
    let mut i = 0usize;
    while i + 32 <= max_len {
        let av: &[u8; 32] = a[i..i + 32].try_into().unwrap();
        let bv: &[u8; 32] = b[i..i + 32].try_into().unwrap();
        let l = kernel.lcp32(av, bv);
        i += l;
        if l < 32 {
            return i;
        }
    }
    while i < max_len && a[i] == b[i] {
        i += 1;
    }
    i
}

/// Match length between `src[at..]` and `src[cand..]`, capped at `max_len`, using a
/// preloaded 32-byte query at `at`.
///
/// Precondition: `at + 32 <= src.len()` and `cand + 32 <= src.len()`.
#[inline(always)]
pub(crate) fn mlen_loaded<K: LcpKernel>(
    kernel: &K,
    src: &[u8],
    at: usize,
    cand: usize,
    head: K::Query,
    max_len: usize,
) -> usize {
    let cand_head: &[u8; 32] = src[cand..cand + 32].try_into().unwrap();
    let mut len = kernel.lcp32_loaded(head, cand_head);
    if len == 32 && max_len > 32 {
        len += lcp_bounded(kernel, &src[at + 32..], &src[cand + 32..], max_len - 32);
    }
    len.min(max_len)
}

/// Match length between `src[at..]` and `src[cand..]`, capped at `max_len`.
///
/// Precondition: `at + 32 <= src.len()` and `cand + 32 <= src.len()`, and `head == src[at..at + 32]`.
#[inline(always)]
pub(crate) fn mlen<K: LcpKernel>(
    kernel: &K,
    src: &[u8],
    at: usize,
    cand: usize,
    head: &[u8; 32],
    max_len: usize,
) -> usize {
    let cand_head: &[u8; 32] = src[cand..cand + 32].try_into().unwrap();
    let mut len = kernel.lcp32(head, cand_head);
    if len == 32 && max_len > 32 {
        len += lcp_bounded(kernel, &src[at + 32..], &src[cand + 32..], max_len - 32);
    }
    len.min(max_len)
}
