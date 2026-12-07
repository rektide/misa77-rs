//! Safe `fearless_simd` kernels (`#![forbid(unsafe_code)]`, `#![no_std]` compatible).
//!
//! Runtime ISA dispatch happens ONCE at the encoder entry point via
//! `fearless_simd::dispatch!`, never per row or per candidate.

#[cfg(feature = "alloc")]
use fearless_simd::{Level, dispatch, u8x16};
use fearless_simd::{prelude::*, u8x32, u32x8};

#[cfg(feature = "alloc")]
use crate::entropy::{CELL_SIZE, transform::delta_restore_cell_scalar};

/// Number of 32-bit slots in a Level-3 cache-line bucket row.
pub const ROW_WID: usize = 16;

/// Vectorized Level-3 16-slot row filter predicate.
///
/// Bit `j` (`0..16`) is set iff `((key.wrapping_sub(row[j])) & keep) == 0`.
/// Must remain bit-for-bit identical to [`crate::light::row_mask_scalar`].
#[inline(always)]
pub fn row_mask<S: Simd>(simd: S, row: &[u32; ROW_WID], key: u32, keep: u32) -> u16 {
    let key_v = u32x8::splat(simd, key);
    let keep_v = u32x8::splat(simd, keep);
    let zero_v = u32x8::splat(simd, 0);
    let lo = ((key_v - u32x8::from_slice(simd, &row[..8])) & keep_v)
        .simd_eq(zero_v)
        .to_bitmask() as u16;
    let hi = ((key_v - u32x8::from_slice(simd, &row[8..])) & keep_v)
        .simd_eq(zero_v)
        .to_bitmask() as u16;
    lo | (hi << 8)
}

/// Vectorized 32-byte longest common prefix (`0..=32`) via `u8x32` compare + bitmask.
///
/// Must remain identical to scalar `u64` XOR + `trailing_zeros` on all inputs.
#[inline(always)]
pub fn lcp32<S: Simd>(simd: S, a: &[u8; 32], b: &[u8; 32]) -> usize {
    let va = u8x32::from_slice(simd, a);
    let vb = u8x32::from_slice(simd, b);
    let eq_mask = va.simd_eq(vb).to_bitmask() as u32;
    (!eq_mask).trailing_zeros() as usize
}

/// Preloaded 32-byte query vector for comparing one query against multiple candidates.
#[inline(always)]
pub fn lcp32_loaded<S: Simd>(simd: S, query: u8x32<S>, cand: &[u8; 32]) -> usize {
    let vb = u8x32::from_slice(simd, cand);
    let eq_mask = query.simd_eq(vb).to_bitmask() as u32;
    (!eq_mask).trailing_zeros() as usize
}

#[cfg(feature = "alloc")]
mod delta {
    use super::*;

    /// Precomputed byte-shuffle masks repeating the last `s` bytes of a 16-byte vector
    /// across all 16 lanes: `DELTA_REP_MASK[s][j] = 16 - s + (j % s)` for `s in 1..=15`.
    const DELTA_REP_MASK: [[u8; 16]; 16] = {
    let mut table = [[0u8; 16]; 16];
    let mut s = 1usize;
    while s < 16 {
        let mut j = 0usize;
        while j < 16 {
            table[s][j] = (16 - s + (j % s)) as u8;
            j += 1;
        }
        s += 1;
    }
    table
};

/// Precomputed byte-shuffle masks for left-shifting a 16-byte vector by `k` bytes
/// with zero fill (`0x80` marks zeroed lanes for `pshufb` / `swizzle_dyn_precise_u8x16`).
const DELTA_SHL_MASK: [[u8; 16]; 16] = {
    let mut table = [[0x80u8; 16]; 16];
    let mut k = 1usize;
    while k < 16 {
        let mut j = k;
        while j < 16 {
            table[k][j] = (j - k) as u8;
            j += 1;
        }
        k += 1;
    }
    table
};

/// Restore all DELTA cells intersecting `[bs, be)` using runtime-dispatched SIMD.
///
/// Dispatches once per DELTA block (never per cell or per vector chunk).
/// Must remain bit-for-bit identical to [`crate::entropy::transform::delta_restore_block_scalar`].
pub fn delta_restore_block(dst: &mut [u8], bs: usize, be: usize, strides: &[u8]) {
    if bs >= be {
        return;
    }
    let level = Level::new();

    #[cfg(target_arch = "x86_64")]
    if let Some(avx2) = level.as_avx2() {
        delta_restore_block_avx2(avx2, dst, bs, be, strides);
        return;
    }

    if is_sse2_or_fallback(level) {
        crate::entropy::transform::delta_restore_block_portable(dst, bs, be, strides);
        return;
    }

    dispatch!(level, simd => delta_restore_block_generic(simd, dst, bs, be, strides));
}

#[inline(always)]
fn is_sse2_or_fallback(level: Level) -> bool {
    if level.is_fallback() {
        return true;
    }
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    {
        matches!(level, Level::Sse2(_))
    }
    #[cfg(not(any(target_arch = "x86", target_arch = "x86_64")))]
    {
        false
    }
}

/// Generic `S: Simd` DELTA block restoration for SSE4.2, NEON, and WASM SIMD128 tiers.
#[inline(always)]
pub(super) fn delta_restore_block_generic<S: Simd>(
    simd: S,
    dst: &mut [u8],
    bs: usize,
    be: usize,
    strides: &[u8],
) {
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
            delta_restore_cell_generic(simd, dst, b, e, stride);
        }
        c += 1;
    }
}

#[inline(always)]
fn delta_restore_cell_generic<S: Simd>(
    simd: S,
    dst: &mut [u8],
    start: usize,
    end: usize,
    stride: usize,
) {
    debug_assert!((1..=crate::entropy::MAX_STRIDE).contains(&stride));
    debug_assert!(start >= stride && end <= dst.len());

    if end - start < 16 {
        delta_restore_cell_scalar(dst, start, end, stride);
        return;
    }

    match stride {
        32 => {
            let mut prev = u8x32::from_slice(simd, &dst[start - 32..start]);
            let (chunks, rem) = dst[start..end].as_chunks_mut::<32>();
            let tail_start = end - rem.len();
            for chunk in chunks {
                let v = u8x32::from_slice(simd, chunk);
                prev += v;
                *chunk = prev.into();
            }
            if tail_start < end {
                delta_restore_cell_scalar(dst, tail_start, end, 32);
            }
        }
        16 => {
            let mut prev = u8x16::from_slice(simd, &dst[start - 16..start]);
            let (chunks, rem) = dst[start..end].as_chunks_mut::<16>();
            let tail_start = end - rem.len();
            for chunk in chunks {
                let v = u8x16::from_slice(simd, chunk);
                prev += v;
                *chunk = prev.into();
            }
            if tail_start < end {
                delta_restore_cell_scalar(dst, tail_start, end, 16);
            }
        }
        17..=31 => {
            let mut i = start;
            while i + 16 <= end {
                let prev = u8x16::from_slice(simd, &dst[i - stride..i - stride + 16]);
                let cur = u8x16::from_slice(simd, &dst[i..i + 16]);
                let out = cur + prev;
                out.store_slice(&mut dst[i..i + 16]);
                i += 16;
            }
            if i < end {
                delta_restore_cell_scalar(dst, i, end, stride);
            }
        }
        1..=15 => {
            let mut carry_buf = [0u8; 16];
            carry_buf[16 - stride..16].copy_from_slice(&dst[start - stride..start]);
            let mut prev = u8x16::from_slice(simd, &carry_buf);
            let rep_mask = u8x16::from_slice(simd, &DELTA_REP_MASK[stride]);
            let shl1 = u8x16::from_slice(simd, &DELTA_SHL_MASK[stride]);
            let shl2 = if 2 * stride < 16 {
                Some(u8x16::from_slice(simd, &DELTA_SHL_MASK[2 * stride]))
            } else {
                None
            };
            let shl4 = if 4 * stride < 16 {
                Some(u8x16::from_slice(simd, &DELTA_SHL_MASK[4 * stride]))
            } else {
                None
            };
            let shl8 = if 8 * stride < 16 {
                Some(u8x16::from_slice(simd, &DELTA_SHL_MASK[8 * stride]))
            } else {
                None
            };

            let (chunks, rem) = dst[start..end].as_chunks_mut::<16>();
            let tail_start = end - rem.len();
            for chunk in chunks {
                let mut v = u8x16::from_slice(simd, chunk);
                v = v + simd.swizzle_dyn_precise_u8x16(v, shl1);
                if let Some(m) = shl2 {
                    v = v + simd.swizzle_dyn_precise_u8x16(v, m);
                }
                if let Some(m) = shl4 {
                    v = v + simd.swizzle_dyn_precise_u8x16(v, m);
                }
                if let Some(m) = shl8 {
                    v = v + simd.swizzle_dyn_precise_u8x16(v, m);
                }
                let carry = simd.swizzle_dyn_u8x16(prev, rep_mask);
                v += carry;
                *chunk = v.into();
                prev = v;
            }
            if tail_start < end {
                delta_restore_cell_scalar(dst, tail_start, end, stride);
            }
        }
        _ => unreachable!(),
    }
}

#[cfg(target_arch = "x86_64")]
fearless_simd::kernel!(
    /// AVX2 DELTA block restoration: 32-byte 1-cycle-carry prefix-sum for power-of-2
    /// strides (`1, 2, 4, 8, 16, 32`) and zero-STLF 16-byte `pshufb`/`palignr` loops
    /// for all other strides (`3, 5..=7, 9..=15, 17..=31`).
    fn delta_restore_block_avx2(
        simd: Avx2,
        dst: &mut [u8],
        bs: usize,
        be: usize,
        strides: &[u8],
    ) {
        use core::arch::x86_64::{
            __m128i, __m256i, _mm_add_epi8, _mm_alignr_epi8, _mm_bslli_si128, _mm_bsrli_si128,
            _mm_set1_epi8, _mm_shuffle_epi8, _mm256_add_epi8, _mm256_broadcastb_epi8,
            _mm256_broadcastw_epi16, _mm256_bslli_epi128, _mm256_castsi256_si128,
            _mm256_extracti128_si256, _mm256_inserti128_si256, _mm256_permute2x128_si256,
            _mm256_permute4x64_epi64, _mm256_permutevar8x32_epi32, _mm256_set1_epi8,
            _mm256_set1_epi16, _mm256_set1_epi32, _mm256_setzero_si256, _mm256_shuffle_epi32,
        };

        macro_rules! delta_small_16 {
            ($b:expr, $e:expr, $s:literal $(, $shift:literal)*) => {{
                let b = $b;
                let e = $e;
                let s: usize = $s;
                let body_len = (e - b) & !15;
                if body_len > 0 {
                    let mut carry_buf = [0u8; 16];
                    carry_buf[16 - s..16].copy_from_slice(&dst[b - s..b]);
                    let mut prev: __m128i = u8x16::from_slice(simd, &carry_buf).into();
                    let rep_mask: __m128i = u8x16::from_slice(simd, &DELTA_REP_MASK[s]).into();
                    let (chunks, rem) = dst[b..e].as_chunks_mut::<16>();
                    let tail_start = e - rem.len();
                    for chunk in chunks {
                        let mut v: __m128i = u8x16::from_slice(simd, chunk).into();
                        $(
                            v = _mm_add_epi8(v, _mm_bslli_si128::<$shift>(v));
                        )*
                        let carry = _mm_shuffle_epi8(prev, rep_mask);
                        v = _mm_add_epi8(v, carry);
                        let out: u8x16<_> = v.simd_into(simd);
                        *chunk = out.into();
                        prev = v;
                    }
                    if tail_start < e {
                        delta_restore_cell_scalar(dst, tail_start, e, s);
                    }
                } else {
                    delta_restore_cell_scalar(dst, b, e, s);
                }
            }};
        }

        macro_rules! delta_mid_16 {
            ($b:expr, $e:expr, $s:literal, $align:literal) => {{
                let b = $b;
                let e = $e;
                let s: usize = $s;
                let body_len = (e - b) & !15;
                if body_len > 0 {
                    let mut prev1: __m128i = u8x16::from_slice(simd, &dst[b - 16..b]).into();
                    let mut prev2: __m128i = if b >= 32 {
                        u8x16::from_slice(simd, &dst[b - 32..b - 16]).into()
                    } else {
                        let mut tmp = [0u8; 16];
                        tmp[32 - s..16].copy_from_slice(&dst[b - s..b - 16]);
                        u8x16::from_slice(simd, &tmp).into()
                    };
                    let (chunks, rem) = dst[b..e].as_chunks_mut::<16>();
                    let tail_start = e - rem.len();
                    for chunk in chunks {
                        let v: __m128i = u8x16::from_slice(simd, chunk).into();
                        let shifted = _mm_alignr_epi8::<$align>(prev1, prev2);
                        let out_v = _mm_add_epi8(v, shifted);
                        let out: u8x16<_> = out_v.simd_into(simd);
                        *chunk = out.into();
                        prev2 = prev1;
                        prev1 = out_v;
                    }
                    if tail_start < e {
                        delta_restore_cell_scalar(dst, tail_start, e, s);
                    }
                } else {
                    delta_restore_cell_scalar(dst, b, e, s);
                }
            }};
        }

        let c0 = bs / CELL_SIZE;
        let mut c = c0;
        while c * CELL_SIZE < be {
            let stride = strides[c - c0] as usize;
            if stride > 0 {
                let b = bs.max(c * CELL_SIZE);
                let e = be.min((c + 1) * CELL_SIZE);
                match stride {
                    // Power-of-2 strides: 32 bytes/iter with 1-cycle loop-carried carry latency.
                    1 => {
                        let body_len = (e - b) & !31;
                        if body_len > 0 {
                            let mut carry = _mm256_set1_epi8(dst[b - 1] as i8);
                            let shuf15 = _mm_set1_epi8(15);
                            let zero256 = _mm256_setzero_si256();
                            let (chunks, rem) = dst[b..e].as_chunks_mut::<32>();
                            let tail_start = e - rem.len();
                            for chunk in chunks {
                                let mut v: __m256i = u8x32::from_slice(simd, chunk).into();
                                v = _mm256_add_epi8(v, _mm256_bslli_epi128::<1>(v));
                                v = _mm256_add_epi8(v, _mm256_bslli_epi128::<2>(v));
                                v = _mm256_add_epi8(v, _mm256_bslli_epi128::<4>(v));
                                v = _mm256_add_epi8(v, _mm256_bslli_epi128::<8>(v));
                                let lo15 = _mm_shuffle_epi8(_mm256_castsi256_si128(v), shuf15);
                                let cross = _mm256_inserti128_si256::<1>(zero256, lo15);
                                v = _mm256_add_epi8(v, cross);
                                let out: u8x32<_> = _mm256_add_epi8(v, carry).simd_into(simd);
                                *chunk = out.into();
                                let hi = _mm256_extracti128_si256::<1>(v);
                                let end_carry = _mm256_broadcastb_epi8(_mm_bsrli_si128::<15>(hi));
                                carry = _mm256_add_epi8(carry, end_carry);
                            }
                            if tail_start < e {
                                delta_restore_cell_scalar(dst, tail_start, e, 1);
                            }
                        } else {
                            delta_restore_cell_scalar(dst, b, e, 1);
                        }
                    }
                    2 => {
                        let body_len = (e - b) & !31;
                        if body_len > 0 {
                            let c2 = i16::from_le_bytes([dst[b - 2], dst[b - 1]]);
                            let mut carry = _mm256_set1_epi16(c2);
                            let rep2_mask: __m128i = u8x16::from_slice(simd, &DELTA_REP_MASK[2]).into();
                            let zero256 = _mm256_setzero_si256();
                            let (chunks, rem) = dst[b..e].as_chunks_mut::<32>();
                            let tail_start = e - rem.len();
                            for chunk in chunks {
                                let mut v: __m256i = u8x32::from_slice(simd, chunk).into();
                                v = _mm256_add_epi8(v, _mm256_bslli_epi128::<2>(v));
                                v = _mm256_add_epi8(v, _mm256_bslli_epi128::<4>(v));
                                v = _mm256_add_epi8(v, _mm256_bslli_epi128::<8>(v));
                                let lo2 = _mm_shuffle_epi8(_mm256_castsi256_si128(v), rep2_mask);
                                let cross = _mm256_inserti128_si256::<1>(zero256, lo2);
                                v = _mm256_add_epi8(v, cross);
                                let out: u8x32<_> = _mm256_add_epi8(v, carry).simd_into(simd);
                                *chunk = out.into();
                                let hi = _mm256_extracti128_si256::<1>(v);
                                let end_carry = _mm256_broadcastw_epi16(_mm_bsrli_si128::<14>(hi));
                                carry = _mm256_add_epi8(carry, end_carry);
                            }
                            if tail_start < e {
                                delta_restore_cell_scalar(dst, tail_start, e, 2);
                            }
                        } else {
                            delta_restore_cell_scalar(dst, b, e, 2);
                        }
                    }
                    4 => {
                        let body_len = (e - b) & !31;
                        if body_len > 0 {
                            let c4 = i32::from_le_bytes([
                                dst[b - 4],
                                dst[b - 3],
                                dst[b - 2],
                                dst[b - 1],
                            ]);
                            let mut carry = _mm256_set1_epi32(c4);
                            let idx7 = _mm256_set1_epi32(7);
                            let (chunks, rem) = dst[b..e].as_chunks_mut::<32>();
                            let tail_start = e - rem.len();
                            for chunk in chunks {
                                let mut v: __m256i = u8x32::from_slice(simd, chunk).into();
                                v = _mm256_add_epi8(v, _mm256_bslli_epi128::<4>(v));
                                v = _mm256_add_epi8(v, _mm256_bslli_epi128::<8>(v));
                                let lo_to_hi = _mm256_permute2x128_si256::<0x08>(v, v);
                                let cross = _mm256_shuffle_epi32::<0xFF>(lo_to_hi);
                                v = _mm256_add_epi8(v, cross);
                                let out: u8x32<_> = _mm256_add_epi8(v, carry).simd_into(simd);
                                *chunk = out.into();
                                let end_carry = _mm256_permutevar8x32_epi32(v, idx7);
                                carry = _mm256_add_epi8(carry, end_carry);
                            }
                            if tail_start < e {
                                delta_restore_cell_scalar(dst, tail_start, e, 4);
                            }
                        } else {
                            delta_restore_cell_scalar(dst, b, e, 4);
                        }
                    }
                    8 => {
                        let body_len = (e - b) & !31;
                        if body_len > 0 {
                            let mut c8 = [0u8; 32];
                            c8[0..8].copy_from_slice(&dst[b - 8..b]);
                            c8[8..16].copy_from_slice(&dst[b - 8..b]);
                            c8[16..24].copy_from_slice(&dst[b - 8..b]);
                            c8[24..32].copy_from_slice(&dst[b - 8..b]);
                            let mut carry: __m256i = u8x32::from_slice(simd, &c8).into();
                            let (chunks, rem) = dst[b..e].as_chunks_mut::<32>();
                            let tail_start = e - rem.len();
                            for chunk in chunks {
                                let mut v: __m256i = u8x32::from_slice(simd, chunk).into();
                                v = _mm256_add_epi8(v, _mm256_bslli_epi128::<8>(v));
                                let lo_to_hi = _mm256_permute2x128_si256::<0x08>(v, v);
                                let cross = _mm256_shuffle_epi32::<0xEE>(lo_to_hi);
                                v = _mm256_add_epi8(v, cross);
                                let out: u8x32<_> = _mm256_add_epi8(v, carry).simd_into(simd);
                                *chunk = out.into();
                                let end_carry = _mm256_permute4x64_epi64::<0xFF>(v);
                                carry = _mm256_add_epi8(carry, end_carry);
                            }
                            if tail_start < e {
                                delta_restore_cell_scalar(dst, tail_start, e, 8);
                            }
                        } else {
                            delta_restore_cell_scalar(dst, b, e, 8);
                        }
                    }
                    16 => {
                        let body_len = (e - b) & !31;
                        if body_len > 0 {
                            let mut c16 = [0u8; 32];
                            c16[0..16].copy_from_slice(&dst[b - 16..b]);
                            c16[16..32].copy_from_slice(&dst[b - 16..b]);
                            let mut carry: __m256i = u8x32::from_slice(simd, &c16).into();
                            let (chunks, rem) = dst[b..e].as_chunks_mut::<32>();
                            let tail_start = e - rem.len();
                            for chunk in chunks {
                                let mut v: __m256i = u8x32::from_slice(simd, chunk).into();
                                let cross = _mm256_permute2x128_si256::<0x08>(v, v);
                                v = _mm256_add_epi8(v, cross);
                                let out: u8x32<_> = _mm256_add_epi8(v, carry).simd_into(simd);
                                *chunk = out.into();
                                let end_carry = _mm256_permute2x128_si256::<0x11>(v, v);
                                carry = _mm256_add_epi8(carry, end_carry);
                            }
                            if tail_start < e {
                                delta_restore_cell_scalar(dst, tail_start, e, 16);
                            }
                        } else {
                            delta_restore_cell_scalar(dst, b, e, 16);
                        }
                    }
                    32 => {
                        let body_len = (e - b) & !31;
                        if body_len > 0 {
                            let mut carry: __m256i = u8x32::from_slice(simd, &dst[b - 32..b]).into();
                            let (chunks, rem) = dst[b..e].as_chunks_mut::<32>();
                            let tail_start = e - rem.len();
                            for chunk in chunks {
                                let v: __m256i = u8x32::from_slice(simd, chunk).into();
                                carry = _mm256_add_epi8(carry, v);
                                let out: u8x32<_> = carry.simd_into(simd);
                                *chunk = out.into();
                            }
                            if tail_start < e {
                                delta_restore_cell_scalar(dst, tail_start, e, 32);
                            }
                        } else {
                            delta_restore_cell_scalar(dst, b, e, 32);
                        }
                    }
                    // Non-power-of-2 strides < 16: 16B doubling prefix-sum + pshufb carry.
                    3 => delta_small_16!(b, e, 3, 3, 6, 12),
                    5 => delta_small_16!(b, e, 5, 5, 10),
                    6 => delta_small_16!(b, e, 6, 6, 12),
                    7 => delta_small_16!(b, e, 7, 7, 14),
                    9 => delta_small_16!(b, e, 9, 9),
                    10 => delta_small_16!(b, e, 10, 10),
                    11 => delta_small_16!(b, e, 11, 11),
                    12 => delta_small_16!(b, e, 12, 12),
                    13 => delta_small_16!(b, e, 13, 13),
                    14 => delta_small_16!(b, e, 14, 14),
                    15 => delta_small_16!(b, e, 15, 15),
                    // Strides 17..=31: 16B zero-STLF palignr against register-held prev2/prev1.
                    17 => delta_mid_16!(b, e, 17, 15),
                    18 => delta_mid_16!(b, e, 18, 14),
                    19 => delta_mid_16!(b, e, 19, 13),
                    20 => delta_mid_16!(b, e, 20, 12),
                    21 => delta_mid_16!(b, e, 21, 11),
                    22 => delta_mid_16!(b, e, 22, 10),
                    23 => delta_mid_16!(b, e, 23, 9),
                    24 => delta_mid_16!(b, e, 24, 8),
                    25 => delta_mid_16!(b, e, 25, 7),
                    26 => delta_mid_16!(b, e, 26, 6),
                    27 => delta_mid_16!(b, e, 27, 5),
                    28 => delta_mid_16!(b, e, 28, 4),
                    29 => delta_mid_16!(b, e, 29, 3),
                    30 => delta_mid_16!(b, e, 30, 2),
                    31 => delta_mid_16!(b, e, 31, 1),
                    _ => unreachable!(),
                }
            }
            c += 1;
        }
    }
);
}

#[cfg(feature = "alloc")]
pub use delta::delta_restore_block;

#[cfg(all(test, feature = "alloc"))]
mod tests {
    use fearless_simd::{Level, dispatch};

    use super::*;
    use crate::light::encode::{
        lcp32_scalar,
        loose::{KEEP4, KEEP5, KEEP7, row_mask_scalar},
    };

    struct Rng(u64);
    impl Rng {
        fn next_u32(&mut self) -> u32 {
            let mut x = self.0;
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            self.0 = x;
            (x >> 16) as u32
        }
    }

    #[test]
    fn row_mask_matches_scalar_oracle_on_4096_rows_and_masks() {
        let masks = [
            KEEP4,
            KEEP5,
            KEEP7,
            u32::MAX,
            0u32,
            0xF000_0000,
            0x0000_0FFF,
        ];
        let mut rng = Rng(0x77_2026_1207_CAFE);

        let level = Level::new();
        dispatch!(level, simd => {
            // Structured edge cases: exact match, wrap-around, borrow boundaries, all-zeros/all-ones.
            let edge_rows: [[u32; 16]; 4] = [
                [0u32; 16],
                [u32::MAX; 16],
                core::array::from_fn(|i| (i as u32) << 12 | (i as u32)),
                core::array::from_fn(|i| 0xFFFF_F000u32.wrapping_add((i as u32) << 12) | 0xFFF),
            ];
            let edge_keys = [0u32, 1, 0xFF, 0xFFF, 0x1000, 0x0001_0000, 0xF000_0000, u32::MAX];
            for row in &edge_rows {
                for &key in &edge_keys {
                    for &keep in &masks {
                        assert_eq!(
                            row_mask(simd, row, key, keep),
                            row_mask_scalar(row, key, keep),
                            "edge mismatch key={key:#x} keep={keep:#x}"
                        );
                    }
                }
            }

            // 4,096 randomized rows mixing exact hits, near-window positions, and random tags.
            for row_idx in 0..4096u32 {
                let base_pos = (rng.next_u32() & 0x000F_FFFF) << 12;
                let base_tags = rng.next_u32() & 0xFFF;
                let key_exact = base_pos | base_tags;
                let mut row = [0u32; 16];
                for slot in &mut row {
                    let mode = rng.next_u32() & 7;
                    *slot = match mode {
                        0 => key_exact, // exact hit
                        1 => base_pos.wrapping_sub((rng.next_u32() & 0xFFFF) << 12) | base_tags, // in window, all tags match
                        2 => base_pos.wrapping_sub((rng.next_u32() & 0xFFFF) << 12) | (base_tags & 0xFF0) | (rng.next_u32() & 0xF), // tag4+tag5
                        3 => base_pos.wrapping_sub((rng.next_u32() & 0xFFFF) << 12) | (base_tags & 0xF00) | (rng.next_u32() & 0xFF), // tag4
                        4 => base_pos.wrapping_sub((0x1_0000 + (rng.next_u32() & 0xFFFF)) << 12) | base_tags, // outside window
                        _ => rng.next_u32(),
                    };
                }

                for (key_variant, keep) in [
                    (key_exact | 0xFF, KEEP4),
                    (key_exact | 0xF, KEEP5),
                    (key_exact, KEEP7),
                    (key_exact, u32::MAX),
                    (rng.next_u32(), KEEP7),
                ] {
                    let got = row_mask(simd, &row, key_variant, keep);
                    let expected = row_mask_scalar(&row, key_variant, keep);
                    assert_eq!(
                        got, expected,
                        "row {row_idx} key={key_variant:#x} keep={keep:#x}"
                    );
                }
            }
        });
    }

    #[test]
    fn lcp32_simd_matches_scalar_on_every_diff_position() {
        let level = Level::new();
        dispatch!(level, simd => {
            let a = [0x5Au8; 32];
            assert_eq!(lcp32(simd, &a, &a), 32);
            for diff_at in 0..32 {
                let mut b = a;
                b[diff_at] ^= 0x01;
                assert_eq!(lcp32(simd, &a, &b), lcp32_scalar(&a, &b));
                let mut c = a;
                c[diff_at] ^= 0x80;
                assert_eq!(lcp32(simd, &a, &c), lcp32_scalar(&a, &c));
            }
        });
    }

    #[test]
    fn delta_generic_and_dispatched_match_scalar_all_strides() {
        use alloc::vec;
        use crate::entropy::{MAX_STRIDE, transform::delta_restore_block_scalar};

        let level = Level::new();
        for stride in 0..=MAX_STRIDE {
            for &cell_len in &[1usize, 15, 16, 17, 31, 32, 33, 65, 4096] {
                let bs = 32;
                let be = bs + cell_len;
                let base: alloc::vec::Vec<u8> = (0..be + 48)
                    .map(|i| (i.wrapping_mul(53).wrapping_add(stride * 29) ^ (i >> 3)) as u8)
                    .collect();
                let c0 = bs / CELL_SIZE;
                let cells = (be - 1) / CELL_SIZE - c0 + 1;
                let strides = vec![stride as u8; cells];

                let mut expected = base.clone();
                delta_restore_block_scalar(&mut expected, bs, be, &strides);

                let mut dispatched = base.clone();
                delta_restore_block(&mut dispatched, bs, be, &strides);
                assert_eq!(
                    dispatched, expected,
                    "dispatched mismatch stride={stride} len={cell_len}"
                );

                let mut generic = base.clone();
                dispatch!(level, simd => delta::delta_restore_block_generic(simd, &mut generic, bs, be, &strides));
                assert_eq!(
                    generic, expected,
                    "generic mismatch stride={stride} len={cell_len}"
                );
            }
        }
    }
}
