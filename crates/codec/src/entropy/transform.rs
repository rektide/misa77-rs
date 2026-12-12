//! SUB literal residual reconstruction and DELTA cell restoration for the Entropy format.
//!
//! # Upstream Compatibility
//!
//! Matches upstream `misa77` `0.9.0` (`8abad1d`, `src/decompressor_zoo/entropy_safe_dimpl.h`
//! and `entropy_safe_kernels`) on SUB wrapping byte addition and per-4 KiB-cell ascending
//! DELTA restoration for strides `0..=32`.
//!
//! Implementation divergences:
//! - Replaces upstream's `.S` assembly DELTA kernels with register-accumulated portable
//!   strided loops ([`delta_restore_cell_portable`]), safe AVX2/SSE2/NEON strided-DELTA
//!   kernels (`simd::delta_restore_block` under `feature = "simd"`), and permanent scalar
//!   semantic oracles ([`sub_copy_scalar`], [`delta_restore_cell_scalar`],
//!   [`delta_restore_block_scalar`]).

use crate::entropy::{CELL_SIZE, MAX_STRIDE};

/// Exact scalar oracle for SUB literal reconstruction:
/// `dst[out + k] = lits[k].wrapping_add(dst[out + k - dist])`.
///
/// Because `lits.len() <= 15` and `dist >= 32`, source and destination never overlap.
#[inline]
pub fn sub_copy_scalar(dst: &mut [u8], out: usize, lits: &[u8], dist: usize) {
    debug_assert!(dist <= out);
    debug_assert!(out + lits.len() <= dst.len());
    let src_start = out - dist;
    for (k, &v) in lits.iter().enumerate() {
        dst[out + k] = v.wrapping_add(dst[src_start + k]);
    }
}

/// Portable fixed-width 16-byte SUB literal reconstruction:
/// `dst[dst_off + k] = lit[k].wrapping_add(dst[src_off + k])` for `k in 0..16`.
///
/// Always bit-for-bit identical to [`sub_copy_scalar`] on the first `lit_len <= 15` bytes
/// (with `dst_off - src_off >= 32 >= 16` guaranteeing non-overlap).
#[inline(always)]
pub fn sub_copy16_portable(lit: &[u8; 16], dst: &mut [u8], src_off: usize, dst_off: usize) {
    let hist: [u8; 16] = dst[src_off..src_off + 16].try_into().unwrap();
    let mut sum = [0u8; 16];
    for i in 0..16 {
        sum[i] = lit[i].wrapping_add(hist[i]);
    }
    dst[dst_off..dst_off + 16].copy_from_slice(&sum);
}

/// Exact scalar oracle for in-place DELTA restoration over `dst[start..end]` with `stride`.
///
/// Computes `dst[i] = dst[i].wrapping_add(dst[i - stride])` in strictly ascending order of `i`.
#[inline]
pub fn delta_restore_cell_scalar(dst: &mut [u8], start: usize, end: usize, stride: usize) {
    debug_assert!((1..=MAX_STRIDE).contains(&stride));
    debug_assert!(start >= stride && end <= dst.len());
    for i in start..end {
        dst[i] = dst[i].wrapping_add(dst[i - stride]);
    }
}

/// Restore all DELTA cells intersecting `[bs, be)` using the scalar oracle.
///
/// `strides` contains one byte per intersected 4 KiB cell (absolute cuts at multiples of
/// `CELL_SIZE`), with `0` leaving a cell untouched.
pub fn delta_restore_block_scalar(dst: &mut [u8], bs: usize, be: usize, strides: &[u8]) {
    if bs >= be {
        return;
    }
    let c0 = bs / CELL_SIZE;
    let mut c = c0;
    while c * CELL_SIZE < be {
        let stride = strides[c - c0] as usize;
        if stride > 0 {
            let b = bs.max(c * CELL_SIZE);
            let e = be.min((c + 1) * CELL_SIZE);
            delta_restore_cell_scalar(dst, b, e, stride);
        }
        c += 1;
    }
}

/// Fast portable (no `fearless_simd`) DELTA cell restoration over `dst[start..end]`.
///
/// Uses fixed-width 16/32-byte blocks and register-held accumulators so the compiler
/// can emit baseline SIMD (e.g., SSE2 `paddb`/`pslldq` on x86-64) without store-to-load
/// forwarding stalls. Always bit-for-bit identical to [`delta_restore_cell_scalar`].
#[inline]
pub fn delta_restore_cell_portable(dst: &mut [u8], start: usize, end: usize, stride: usize) {
    debug_assert!((1..=MAX_STRIDE).contains(&stride));
    debug_assert!(start >= stride && end <= dst.len());

    match stride {
        1 => {
            let mut acc = dst[start - 1];
            for b in &mut dst[start..end] {
                acc = acc.wrapping_add(*b);
                *b = acc;
            }
        }
        2 => {
            let mut c0 = dst[start - 2];
            let mut c1 = dst[start - 1];
            let (chunks, rem) = dst[start..end].as_chunks_mut::<16>();
            let tail_start = end - rem.len();
            for chunk in chunks {
                let mut x = *chunk;
                let mut t = [0u8; 16];
                t[2..16].copy_from_slice(&x[0..14]);
                for k in 0..16 {
                    x[k] = x[k].wrapping_add(t[k]);
                }
                let mut t = [0u8; 16];
                t[4..16].copy_from_slice(&x[0..12]);
                for k in 0..16 {
                    x[k] = x[k].wrapping_add(t[k]);
                }
                let mut t = [0u8; 16];
                t[8..16].copy_from_slice(&x[0..8]);
                for k in 0..16 {
                    x[k] = x[k].wrapping_add(t[k]);
                }
                let carry = [
                    c0, c1, c0, c1, c0, c1, c0, c1, c0, c1, c0, c1, c0, c1, c0, c1,
                ];
                for k in 0..16 {
                    x[k] = x[k].wrapping_add(carry[k]);
                }
                *chunk = x;
                c0 = x[14];
                c1 = x[15];
            }
            if tail_start < end {
                delta_restore_cell_scalar(dst, tail_start, end, 2);
            }
        }
        4 => {
            let mut carry = [
                dst[start - 4],
                dst[start - 3],
                dst[start - 2],
                dst[start - 1],
            ];
            let (chunks, rem) = dst[start..end].as_chunks_mut::<16>();
            let tail_start = end - rem.len();
            for chunk in chunks {
                let mut x = *chunk;
                let mut t = [0u8; 16];
                t[4..16].copy_from_slice(&x[0..12]);
                for k in 0..16 {
                    x[k] = x[k].wrapping_add(t[k]);
                }
                let mut t = [0u8; 16];
                t[8..16].copy_from_slice(&x[0..8]);
                for k in 0..16 {
                    x[k] = x[k].wrapping_add(t[k]);
                }
                let c16 = [
                    carry[0], carry[1], carry[2], carry[3], carry[0], carry[1], carry[2], carry[3],
                    carry[0], carry[1], carry[2], carry[3], carry[0], carry[1], carry[2], carry[3],
                ];
                for k in 0..16 {
                    x[k] = x[k].wrapping_add(c16[k]);
                }
                *chunk = x;
                carry.copy_from_slice(&x[12..16]);
            }
            if tail_start < end {
                delta_restore_cell_scalar(dst, tail_start, end, 4);
            }
        }
        8 => {
            let mut carry: [u8; 8] = dst[start - 8..start].try_into().unwrap();
            let (chunks, rem) = dst[start..end].as_chunks_mut::<16>();
            let tail_start = end - rem.len();
            for chunk in chunks {
                let mut x = *chunk;
                let mut t = [0u8; 16];
                t[8..16].copy_from_slice(&x[0..8]);
                for k in 0..16 {
                    x[k] = x[k].wrapping_add(t[k]);
                }
                let mut c16 = [0u8; 16];
                c16[0..8].copy_from_slice(&carry);
                c16[8..16].copy_from_slice(&carry);
                for k in 0..16 {
                    x[k] = x[k].wrapping_add(c16[k]);
                }
                *chunk = x;
                carry.copy_from_slice(&x[8..16]);
            }
            if tail_start < end {
                delta_restore_cell_scalar(dst, tail_start, end, 8);
            }
        }
        16 => {
            let mut prev: [u8; 16] = dst[start - 16..start].try_into().unwrap();
            let (chunks, rem) = dst[start..end].as_chunks_mut::<16>();
            let tail_start = end - rem.len();
            for chunk in chunks {
                let mut x = *chunk;
                for k in 0..16 {
                    x[k] = x[k].wrapping_add(prev[k]);
                }
                *chunk = x;
                prev = x;
            }
            if tail_start < end {
                delta_restore_cell_scalar(dst, tail_start, end, 16);
            }
        }
        32 => {
            let mut prev: [u8; 32] = dst[start - 32..start].try_into().unwrap();
            let (chunks, rem) = dst[start..end].as_chunks_mut::<32>();
            let tail_start = end - rem.len();
            for chunk in chunks {
                let mut x = *chunk;
                for k in 0..32 {
                    x[k] = x[k].wrapping_add(prev[k]);
                }
                *chunk = x;
                prev = x;
            }
            if tail_start < end {
                delta_restore_cell_scalar(dst, tail_start, end, 32);
            }
        }
        17..=31 => {
            let mut i = start;
            while i + 16 <= end {
                let prev: [u8; 16] = dst[i - stride..i - stride + 16].try_into().unwrap();
                let mut x: [u8; 16] = dst[i..i + 16].try_into().unwrap();
                for k in 0..16 {
                    x[k] = x[k].wrapping_add(prev[k]);
                }
                dst[i..i + 16].copy_from_slice(&x);
                i += 16;
            }
            if i < end {
                delta_restore_cell_scalar(dst, i, end, stride);
            }
        }
        _ => delta_restore_cell_scalar(dst, start, end, stride),
    }
}

/// Fast portable DELTA block restoration over all cells intersecting `[bs, be)`.
pub fn delta_restore_block_portable(dst: &mut [u8], bs: usize, be: usize, strides: &[u8]) {
    restore_portable_at(dst, bs, be, bs % CELL_SIZE, strides);
}

fn restore_portable_at(dst: &mut [u8], mut start: usize, end: usize, phase: usize, strides: &[u8]) {
    let mut cut = start + (CELL_SIZE - phase);
    let mut i = 0;
    while start < end {
        let stride = strides[i] as usize;
        if stride > 0 {
            delta_restore_cell_portable(dst, start, cut.min(end), stride);
        }
        start = cut;
        cut += CELL_SIZE;
        i += 1;
    }
}

/// Fast DELTA block restoration over all cells intersecting `[bs, be)`.
///
/// Dispatches once per block to runtime `fearless_simd` kernels when compiled with
/// `--features simd`, and otherwise uses [`delta_restore_block_portable`].
#[inline]
pub fn delta_restore_block(dst: &mut [u8], bs: usize, be: usize, strides: &[u8]) {
    delta_restore_block_at(dst, bs, bs as u64, be.saturating_sub(bs), strides);
}

/// Restore `len` DELTA bytes at `dst[buf_bs..]`, cutting cells at absolute
/// stream positions rather than offsets in a possibly shifted history window.
///
/// `abs_bs` is the stream position of `dst[buf_bs]`. Supply one stride in
/// `0..=32` per intersected 4 KiB cell and retain the preceding stride bytes.
#[inline]
pub fn delta_restore_block_at(
    dst: &mut [u8],
    buf_bs: usize,
    abs_bs: u64,
    len: usize,
    strides: &[u8],
) {
    if len == 0 {
        return;
    }
    // Rebase the slice so the existing SIMD kernels see the correct cell
    // phase. Only the low bits of the absolute position matter, even on wasm32.
    #[cfg(feature = "simd")]
    {
        let skip = buf_bs.wrapping_sub(abs_bs as usize) % CELL_SIZE;
        if skip == 0 || buf_bs >= skip + MAX_STRIDE {
            let bs = buf_bs - skip;
            return crate::simd::delta_restore_block(&mut dst[skip..], bs, bs + len, strides);
        }
    }
    // Also covers callers retaining too little history to rebase the slice.
    restore_portable_at(
        dst,
        buf_bs,
        buf_bs + len,
        abs_bs as usize % CELL_SIZE,
        strides,
    );
}

#[cfg(test)]
mod tests {
    use alloc::{vec, vec::Vec};

    use super::*;

    #[test]
    fn delta_cell_cuts_follow_stream_position_after_a_slide() {
        let strides = [7, 1, 32, 0, 3];
        for phase in [0, 32, 4095] {
            let bs = 2 * CELL_SIZE + phase;
            let len = 3 * CELL_SIZE + 137;
            let mut full: Vec<_> = (0..bs + len).map(|i| (i ^ (i >> 5)) as u8).collect();
            let original = full.clone();
            delta_restore_block_scalar(&mut full, bs, bs + len, &strides);
            for retained in [32, 97, CELL_SIZE + 17] {
                let mut win = original[bs - retained..].to_vec();
                delta_restore_block_at(&mut win, retained, (1 << 35) + bs as u64, len, &strides);
                assert_eq!(win, full[bs - retained..]);
            }
        }
    }

    #[test]
    fn delta_restore_roundtrips_all_strides_and_edge_cells() {
        for stride in [1usize, 2, 3, 4, 7, 15, 16, 17, 31, 32] {
            let orig: Vec<u8> = (0..5000usize)
                .map(|i| ((i * 73 + 19) ^ (i >> 3)) as u8)
                .collect();
            let bs = 32;
            let be = 4952;
            let mut buf = orig.clone();
            // Encode cells with this stride (skipping cell 1 if stride is odd for variety).
            let c0 = bs / CELL_SIZE;
            let num_cells = (be - 1) / CELL_SIZE - c0 + 1;
            let mut strides = vec![stride as u8; num_cells];
            if num_cells > 1 && stride % 2 == 1 {
                strides[1] = 0;
            }
            for (idx, &s) in strides.iter().enumerate() {
                if s == 0 {
                    continue;
                }
                let c = c0 + idx;
                let b = bs.max(c * CELL_SIZE);
                let e = be.min((c + 1) * CELL_SIZE);
                for i in b..e {
                    buf[i] = orig[i].wrapping_sub(orig[i - s as usize]);
                }
            }
            delta_restore_block_scalar(&mut buf, bs, be, &strides);
            assert_eq!(buf, orig, "stride={stride}");
        }
    }

    #[test]
    fn delta_restore_matches_scalar_oracle_all_strides_and_lengths() {
        let cell_lens = [
            0usize, 1, 2, 3, 4, 7, 15, 16, 17, 31, 32, 33, 63, 64, 127, 4096,
        ];
        for stride in 0..=MAX_STRIDE {
            for &cell_len in &cell_lens {
                // Start at PREFIX_SIZE = 32 (and also at stride itself when stride > 0 for minimal-prefix coverage).
                let starts: &[usize] = if stride > 0 && stride < 32 {
                    &[stride, 32]
                } else {
                    &[32]
                };
                for &bs in starts {
                    if cell_len == 0 {
                        // Empty range: nothing touched.
                        let orig = vec![0x5Au8; bs + 16];
                        let mut got = orig.clone();
                        let mut port = orig.clone();
                        delta_restore_block(&mut got, bs, bs, &[]);
                        delta_restore_block_portable(&mut port, bs, bs, &[]);
                        assert_eq!(got, orig);
                        assert_eq!(port, orig);
                        continue;
                    }
                    let be = bs + cell_len;
                    let total_len = be + 48; // include suffix guard bytes
                    let mut initial: Vec<u8> = (0..total_len)
                        .map(|i| ((i.wrapping_mul(131) ^ (i >> 2)).wrapping_add(stride * 17)) as u8)
                        .collect();
                    // Add an extra cell if [bs, be) straddles CELL_SIZE.
                    let c0 = bs / CELL_SIZE;
                    let num_cells = (be - 1) / CELL_SIZE - c0 + 1;
                    let strides = vec![stride as u8; num_cells];

                    let mut expected = initial.clone();
                    let mut got = initial.clone();
                    let mut portable = initial.clone();
                    // Sentinel check: make sure bytes outside [bs, be) are never modified.
                    delta_restore_block_scalar(&mut expected, bs, be, &strides);
                    delta_restore_block(&mut got, bs, be, &strides);
                    delta_restore_block_portable(&mut portable, bs, be, &strides);

                    assert_eq!(
                        got, expected,
                        "delta_restore_block mismatch: stride={stride} bs={bs} len={cell_len}"
                    );
                    assert_eq!(
                        portable, expected,
                        "delta_restore_block_portable mismatch: stride={stride} bs={bs} len={cell_len}"
                    );
                    assert_eq!(&got[..bs], &initial[..bs]);
                    assert_eq!(&got[be..], &initial[be..]);
                    // Also check direct cell helper for stride > 0.
                    if stride > 0 {
                        let mut cell_exp = initial.clone();
                        let mut cell_port = initial.clone();
                        delta_restore_cell_scalar(&mut cell_exp, bs, be, stride);
                        delta_restore_cell_portable(&mut cell_port, bs, be, stride);
                        assert_eq!(
                            cell_port, cell_exp,
                            "delta_restore_cell_portable mismatch: stride={stride} bs={bs} len={cell_len}"
                        );
                    }
                    initial.clear();
                }
            }
        }
    }

    #[test]
    fn delta_restore_multi_cell_carry_and_clipped_edges() {
        // Exercise clipped first cell (starts at PREFIX_SIZE = 32), full middle cells with
        // varying strides across cell boundaries (including 0 -> 4 -> 1 -> 16 -> 32 -> 3 and
        // every stride 0..=32), and a clipped final cell (ends before SUFFIX_SIZE = 48).
        let mut strides: Vec<u8> = vec![0, 4, 1, 16, 32, 3];
        strides.extend(0u8..=MAX_STRIDE as u8);
        let bs = crate::entropy::PREFIX_SIZE; // 32
        let tail_clip = 137; // arbitrary unaligned last-cell length
        let be = (strides.len() - 1) * CELL_SIZE + tail_clip;
        let total = be + crate::entropy::SUFFIX_SIZE;

        let orig: Vec<u8> = (0..total)
            .map(|i| ((i.wrapping_mul(37) ^ (i >> 5)).wrapping_add(i >> 11)) as u8)
            .collect();

        // Forward-encode with the exact cell cuts, then restore and check both oracle equality
        // and exact original roundtrip.
        let mut encoded = orig.clone();
        let c0 = bs / CELL_SIZE;
        assert_eq!(c0, 0);
        assert_eq!((be - 1) / CELL_SIZE - c0 + 1, strides.len());
        for (idx, &s) in strides.iter().enumerate() {
            if s == 0 {
                continue;
            }
            let c = c0 + idx;
            let b = bs.max(c * CELL_SIZE);
            let e = be.min((c + 1) * CELL_SIZE);
            for i in b..e {
                encoded[i] = orig[i].wrapping_sub(orig[i - s as usize]);
            }
        }

        let mut dec_scalar = encoded.clone();
        let mut dec_fast = encoded.clone();
        let mut dec_portable = encoded.clone();
        delta_restore_block_scalar(&mut dec_scalar, bs, be, &strides);
        delta_restore_block(&mut dec_fast, bs, be, &strides);
        delta_restore_block_portable(&mut dec_portable, bs, be, &strides);

        assert_eq!(dec_scalar, orig);
        assert_eq!(dec_fast, orig);
        assert_eq!(dec_portable, orig);
    }

    #[test]
    fn sub_copy16_portable_matches_scalar_oracle_across_lengths_and_distances() {
        for &dist in &[32usize, 33, 47, 64, 255, 1024] {
            let out = dist + 19;
            let base: Vec<u8> = (0..out + 64)
                .map(|i| ((i.wrapping_mul(173) ^ (i >> 2)).wrapping_add(0xC5)) as u8)
                .collect();
            let lit16: [u8; 16] = core::array::from_fn(|k| (0xF0u8).wrapping_add((k * 23) as u8));

            for lit_len in 0..=15usize {
                let mut exp = base.clone();
                sub_copy_scalar(&mut exp, out, &lit16[..lit_len], dist);

                let mut got = base.clone();
                sub_copy16_portable(&lit16, &mut got, out - dist, out);

                assert_eq!(
                    &got[..out + lit_len],
                    &exp[..out + lit_len],
                    "sub_copy16_portable mismatch dist={dist} lit_len={lit_len}"
                );
            }
        }
    }
}
