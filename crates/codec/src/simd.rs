//! Safe `fearless_simd` kernels (`#![forbid(unsafe_code)]`, `#![no_std]` compatible).
//!
//! Runtime ISA dispatch happens ONCE at the encoder/decoder entry point via
//! `fearless_simd::dispatch!`, never per row or per candidate.
//!
//! # Upstream Compatibility
//!
//! Replaces upstream `misa77` `0.9.0` (`8abad1d`) multi-TU C++ ISA dispatch
//! (`src/isa/target_{avx2,sse2,neon,portable}.cpp`, link-order-sensitive `-mavx2`
//! compilation units, and hand-written x86-64/AArch64 `.S` decode kernels) with a
//! single `#![forbid(unsafe_code)]` Rust crate using `fearless_simd` runtime dispatch
//! (`Avx2` / `Sse4_2` / `Neon` / fallback):
//! - **Parity:** Every SIMD kernel is verified bit-for-bit identical against its
//!   permanent scalar oracle (`light::row_mask_scalar`, `entropy::offset::merge_offsets_scalar`,
//!   `entropy::transform::delta_restore_block_scalar`, `entropy::huffman::decode_scalar`,
//!   and scalar `encode_l*_scalar` entry points).
//! - **Build & portability divergence:** Safe to compile with LTO and requires no
//!   assembler or platform-specific link ordering; works across x86-64, AArch64, and
//!   portable fallback targets (paired with `std` for runtime CPU detection, or
//!   `fearless_simd/libm` in `#![no_std]` builds).

#[cfg(feature = "alloc")]
use fearless_simd::{Level, dispatch, u32x4};
use fearless_simd::{prelude::*, u8x16, u8x32, u32x8};

#[cfg(feature = "alloc")]
use crate::entropy::{CELL_SIZE, MIN_DIS, transform::delta_restore_cell_scalar};

/// Use runtime detection when available, otherwise the compile-time ISA.
#[inline]
pub(crate) fn level() -> fearless_simd::Level {
    fearless_simd::Level::try_detect().unwrap_or_else(fearless_simd::Level::baseline)
}

/// Copy 16 bytes using `u8x16` load/store in the active SIMD feature context.
#[inline(always)]
pub fn copy16<S: Simd>(simd: S, src: &[u8; 16], dst: &mut [u8; 16]) {
    let v = u8x16::from_slice(simd, src);
    v.store_slice(dst);
}

/// Copy 32 bytes using `u8x32` load/store in the active SIMD feature context.
#[inline(always)]
pub fn copy32<S: Simd>(simd: S, src: &[u8; 32], dst: &mut [u8; 32]) {
    let v = u8x32::from_slice(simd, src);
    v.store_slice(dst);
}

/// Copy 32 non-overlapping bytes within `buf` from `src_off` to `dst_off` using `u8x32`.
#[inline(always)]
pub fn copy32_within<S: Simd>(simd: S, buf: &mut [u8], src_off: usize, dst_off: usize) {
    let v = u8x32::from_slice(simd, &buf[src_off..src_off + 32]);
    v.store_slice(&mut buf[dst_off..dst_off + 32]);
}

/// Add 16 SUB literal residual bytes to 16 prior history bytes at `buf[src_off..src_off + 16]`
/// and store the result at `buf[dst_off..dst_off + 16]` using `u8x16`.
///
/// Safe because Entropy's minimum match distance is `32 >= 16`, so source and destination
/// never overlap.
#[inline(always)]
pub fn sub_copy16_within<S: Simd>(
    simd: S,
    lit: &[u8; 16],
    buf: &mut [u8],
    src_off: usize,
    dst_off: usize,
) {
    let lv = u8x16::from_slice(simd, lit);
    let hv = u8x16::from_slice(simd, &buf[src_off..src_off + 16]);
    (lv + hv).store_slice(&mut buf[dst_off..dst_off + 16]);
}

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

#[cfg(target_arch = "x86_64")]
fearless_simd::kernel!(
    /// AVX2 Level-3 16-slot row filter predicate using `vmovmskps` (`_mm256_movemask_ps`)
    /// directly on 32-bit equality masks instead of narrowing packs.
    pub fn row_mask_avx2(simd: Avx2, row: &[u32; ROW_WID], key: u32, keep: u32) -> u16 {
        use core::arch::x86_64::{
            __m256i, _mm256_and_si256, _mm256_castsi256_ps, _mm256_cmpeq_epi32, _mm256_movemask_ps,
            _mm256_set1_epi32, _mm256_setzero_si256, _mm256_sub_epi32,
        };
        let key_v = _mm256_set1_epi32(key as i32);
        let keep_v = _mm256_set1_epi32(keep as i32);
        let zero_v = _mm256_setzero_si256();
        let r_lo: __m256i = u32x8::from_slice(simd, &row[..8]).into();
        let r_hi: __m256i = u32x8::from_slice(simd, &row[8..]).into();
        let eq_lo = _mm256_cmpeq_epi32(
            _mm256_and_si256(_mm256_sub_epi32(key_v, r_lo), keep_v),
            zero_v,
        );
        let eq_hi = _mm256_cmpeq_epi32(
            _mm256_and_si256(_mm256_sub_epi32(key_v, r_hi), keep_v),
            zero_v,
        );
        let lo = _mm256_movemask_ps(_mm256_castsi256_ps(eq_lo)) as u16;
        let hi = _mm256_movemask_ps(_mm256_castsi256_ps(eq_hi)) as u16;
        lo | (hi << 8)
    }
);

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

/// Vectorized 48-byte mismatch bitmask: bit `i` (`0..48`) is set iff `a[i] != b[i]`.
///
/// Upper 16 bits (`48..64`) are always zero.
/// Must remain bit-for-bit identical to scalar `mismatch48`.
#[inline(always)]
pub fn mismatch48<S: Simd>(simd: S, a: &[u8; 48], b: &[u8; 48]) -> u64 {
    let a0 = u8x32::from_slice(simd, &a[..32]);
    let b0 = u8x32::from_slice(simd, &b[..32]);
    let eq0 = a0.simd_eq(b0).to_bitmask() as u32;
    let a1 = u8x16::from_slice(simd, &a[32..48]);
    let b1 = u8x16::from_slice(simd, &b[32..48]);
    let eq1 = a1.simd_eq(b1).to_bitmask() as u16;
    u64::from(!eq0) | (u64::from(!eq1) << 32)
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
    let level = crate::simd::level();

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

#[cfg(feature = "alloc")]
mod offset_merge {
    use super::*;

    /// Compact 2.25 KiB AVX2 expand table: for each flag byte `f`, `mask64[f]` holds 8 byte
    /// indices where byte `k` is the rank of set bit `k` (or `0x80` if bit `k` is clear),
    /// and `cnt[f]` is the popcount of `f`.
    #[repr(align(64))]
    struct ExpandAvx2 {
        mask64: [u64; 256],
        cnt: [u8; 256],
    }

    static EXPAND_AVX2: ExpandAvx2 = {
        let mut mask64 = [0u64; 256];
        let mut cnt = [0u8; 256];
        let mut f = 0usize;
        while f < 256 {
            let mut rank = 0u8;
            let mut packed = 0u64;
            let mut k = 0usize;
            while k < 8 {
                let lane = if ((f >> k) & 1) != 0 {
                    let r = rank;
                    rank += 1;
                    r
                } else {
                    0x80
                };
                packed |= (lane as u64) << (8 * k);
                k += 1;
            }
            mask64[f] = packed;
            cnt[f] = rank;
            f += 1;
        }
        ExpandAvx2 { mask64, cnt }
    };

    /// 16-byte expand masks (upper 8 bytes = `0x80`) for portable `swizzle_dyn_precise_u8x16`.
    static EXPAND_MASK16: [[u8; 16]; 256] = {
        let mut table = [[0x80u8; 16]; 256];
        let mut f = 0usize;
        while f < 256 {
            let mut rank = 0u8;
            let mut k = 0usize;
            while k < 8 {
                if ((f >> k) & 1) != 0 {
                    table[f][k] = rank;
                    rank += 1;
                }
                k += 1;
            }
            f += 1;
        }
        table
    };

    #[inline(always)]
    fn load8_safe(slice: &[u8], pos: usize) -> u64 {
        if pos + 8 <= slice.len() {
            u64::from_le_bytes(slice[pos..pos + 8].try_into().unwrap())
        } else {
            let mut buf = [0u8; 8];
            let rem = slice.len() - pos;
            buf[..rem].copy_from_slice(&slice[pos..]);
            u64::from_le_bytes(buf)
        }
    }

    #[inline(always)]
    fn load16_low8_safe(slice: &[u8], pos: usize) -> [u8; 16] {
        let mut buf = [0u8; 16];
        let rem = (slice.len() - pos).min(8);
        buf[..rem].copy_from_slice(&slice[pos..pos + rem]);
        buf
    }

    /// Merge split 1/2/3-byte Entropy offset planes using runtime-dispatched SIMD.
    ///
    /// Dispatches ONCE per block (never per flag byte or per offset).
    /// Must remain bit-for-bit identical to [`crate::entropy::offset::merge_offsets_scalar`].
    #[allow(clippy::too_many_arguments)]
    pub fn merge_offsets_with_scratch(
        o1: &[u8],
        o2l: &[u8],
        o2h: &[u8],
        o3l: &[u8],
        o3m: &[u8],
        o3h: &[u8],
        f1: &[u8],
        f2: &[u8],
        tmp: &mut [u8],
        out: &mut [u32],
    ) -> u32 {
        let off_cnt = o1.len() + o2l.len() + o3l.len();
        if off_cnt == 0 {
            return 0;
        }
        let level = crate::simd::level();

        #[cfg(target_arch = "x86_64")]
        if let Some(avx2) = level.as_avx2() {
            return merge_offsets_avx2(avx2, o1, o2l, o2h, o3l, o3m, o3h, f1, f2, tmp, out);
        }

        if is_sse2_or_fallback(level) {
            return crate::entropy::offset::merge_offsets_portable_with_scratch(
                o1, o2l, o2h, o3l, o3m, o3h, f1, f2, tmp, out,
            );
        }

        dispatch!(
            level,
            simd => merge_offsets_generic(simd, o1, o2l, o2h, o3l, o3m, o3h, f1, f2, tmp, out)
        )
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

    /// Generic `S: Simd` offset merge for SSE4.2, NEON, and WASM SIMD128 tiers.
    #[inline(always)]
    #[allow(clippy::too_many_arguments)]
    pub(super) fn merge_offsets_generic<S: Simd>(
        simd: S,
        o1: &[u8],
        o2l: &[u8],
        o2h: &[u8],
        o3l: &[u8],
        o3m: &[u8],
        o3h: &[u8],
        f1: &[u8],
        f2: &[u8],
        tmp: &mut [u8],
        out: &mut [u32],
    ) -> u32 {
        let o1_cnt = o1.len();
        let o2_cnt = o2l.len();
        let o3_cnt = o3l.len();
        let wide_cnt = o2_cnt + o3_cnt;
        let off_cnt = o1_cnt + wide_cnt;
        if off_cnt == 0 {
            return 0;
        }

        // Pure 1-byte fast path.
        if wide_cnt == 0 {
            return widen1_generic(simd, o1, &mut out[..off_cnt]);
        }
        // Pure 2-byte fast path.
        if o1_cnt == 0 && o3_cnt == 0 {
            return widen2_generic(simd, o2l, o2h, &mut out[..off_cnt]);
        }
        // Pure 3-byte fast path.
        if o1_cnt == 0 && o2_cnt == 0 {
            return widen3_generic(simd, o3l, o3m, o3h, &mut out[..off_cnt]);
        }

        if o3_cnt == 0 {
            return merge_1_2_generic(simd, o1, o2l, o2h, f1, &mut out[..off_cnt]);
        }

        let (wide_l, wide_m, wide_h): (&[u8], &[u8], &[u8]) = if o2_cnt == 0 {
            (o3l, o3m, o3h)
        } else {
            let (tmp_l, rest) = tmp.split_at_mut(wide_cnt);
            let (tmp_m, rest) = rest.split_at_mut(wide_cnt);
            let tmp_h = &mut rest[..wide_cnt];
            merge_2_3_planes_generic(simd, o2l, o2h, o3l, o3m, o3h, f2, tmp_l, tmp_m, tmp_h);
            (tmp_l, tmp_m, tmp_h)
        };

        if o1_cnt == 0 {
            widen3_generic(simd, wide_l, wide_m, wide_h, &mut out[..off_cnt])
        } else {
            merge_1_wide3_generic(simd, o1, wide_l, wide_m, wide_h, f1, &mut out[..off_cnt])
        }
    }

    #[inline(always)]
    fn hmax_u32x4<S: Simd>(v: u32x4<S>) -> u32 {
        let arr: [u32; 4] = v.into();
        arr[0].max(arr[1]).max(arr[2]).max(arr[3])
    }

    #[inline(always)]
    fn widen1_generic<S: Simd>(simd: S, o1: &[u8], out: &mut [u32]) -> u32 {
        let min_dis_v = u32x4::splat(simd, MIN_DIS as u32);
        let mut max0 = u32x4::splat(simd, 0);
        let mut max1 = u32x4::splat(simd, 0);
        let mut i = 0usize;
        let len = o1.len();
        while i + 8 <= len {
            let v8 = u8x16::from_slice(simd, &load16_low8_safe(o1, i));
            let (lo16, _) = simd.widen_u8x16(v8);
            let (d0, d1) = simd.widen_u16x8(lo16);
            let d0 = d0 + min_dis_v;
            let d1 = d1 + min_dis_v;
            max0 = max0.max(d0);
            max1 = max1.max(d1);
            d0.store_slice(&mut out[i..i + 4]);
            d1.store_slice(&mut out[i + 4..i + 8]);
            i += 8;
        }
        let mut max_dist = hmax_u32x4(max0.max(max1));
        while i < len {
            let d = o1[i] as u32 + MIN_DIS as u32;
            out[i] = d;
            max_dist = max_dist.max(d);
            i += 1;
        }
        max_dist
    }

    #[inline(always)]
    fn widen2_generic<S: Simd>(simd: S, o2l: &[u8], o2h: &[u8], out: &mut [u32]) -> u32 {
        let min_dis_v = u32x4::splat(simd, MIN_DIS as u32);
        let mut max0 = u32x4::splat(simd, 0);
        let mut max1 = u32x4::splat(simd, 0);
        let mut i = 0usize;
        let len = o2l.len();
        while i + 8 <= len {
            let vl = u8x16::from_slice(simd, &load16_low8_safe(o2l, i));
            let vh = u8x16::from_slice(simd, &load16_low8_safe(o2h, i));
            let (l16, _) = simd.widen_u8x16(vl);
            let (h16, _) = simd.widen_u8x16(vh);
            let v16 = l16 | simd.shl_u16x8(h16, 8);
            let (d0, d1) = simd.widen_u16x8(v16);
            let d0 = d0 + min_dis_v;
            let d1 = d1 + min_dis_v;
            max0 = max0.max(d0);
            max1 = max1.max(d1);
            d0.store_slice(&mut out[i..i + 4]);
            d1.store_slice(&mut out[i + 4..i + 8]);
            i += 8;
        }
        let mut max_dist = hmax_u32x4(max0.max(max1));
        while i < len {
            let d = ((o2l[i] as u32) | ((o2h[i] as u32) << 8)) + MIN_DIS as u32;
            out[i] = d;
            max_dist = max_dist.max(d);
            i += 1;
        }
        max_dist
    }

    #[inline(always)]
    fn widen3_generic<S: Simd>(
        simd: S,
        l: &[u8],
        m: &[u8],
        h: &[u8],
        out: &mut [u32],
    ) -> u32 {
        let min_dis_v = u32x4::splat(simd, MIN_DIS as u32);
        let mut max0 = u32x4::splat(simd, 0);
        let mut max1 = u32x4::splat(simd, 0);
        let mut i = 0usize;
        let len = l.len();
        while i + 8 <= len {
            let vl = u8x16::from_slice(simd, &load16_low8_safe(l, i));
            let vm = u8x16::from_slice(simd, &load16_low8_safe(m, i));
            let vh = u8x16::from_slice(simd, &load16_low8_safe(h, i));
            let (l16, _) = simd.widen_u8x16(vl);
            let (m16, _) = simd.widen_u8x16(vm);
            let (h16, _) = simd.widen_u8x16(vh);
            let lm16 = l16 | simd.shl_u16x8(m16, 8);
            let (lm0, lm1) = simd.widen_u16x8(lm16);
            let (h0, h1) = simd.widen_u16x8(h16);
            let d0 = (lm0 | simd.shl_u32x4(h0, 16)) + min_dis_v;
            let d1 = (lm1 | simd.shl_u32x4(h1, 16)) + min_dis_v;
            max0 = max0.max(d0);
            max1 = max1.max(d1);
            d0.store_slice(&mut out[i..i + 4]);
            d1.store_slice(&mut out[i + 4..i + 8]);
            i += 8;
        }
        let mut max_dist = hmax_u32x4(max0.max(max1));
        while i < len {
            let d =
                ((l[i] as u32) | ((m[i] as u32) << 8) | ((h[i] as u32) << 16)) + MIN_DIS as u32;
            out[i] = d;
            max_dist = max_dist.max(d);
            i += 1;
        }
        max_dist
    }

    #[inline(always)]
    fn merge_1_2_generic<S: Simd>(
        simd: S,
        o1: &[u8],
        o2l: &[u8],
        o2h: &[u8],
        f1: &[u8],
        out: &mut [u32],
    ) -> u32 {
        let off_cnt = out.len();
        let min_dis_v = u32x4::splat(simd, MIN_DIS as u32);
        let mut max0 = u32x4::splat(simd, 0);
        let mut max1 = u32x4::splat(simd, 0);
        let mut i = 0usize;
        let mut i1 = 0usize;
        let mut i2 = 0usize;

        while i + 8 <= off_cnt && i1 < o1.len() && i2 < o2l.len() {
            let f = f1[i >> 3] as usize;
            let ones = EXPAND_AVX2.cnt[f] as usize;
            let m_wide = u8x16::from_slice(simd, &EXPAND_MASK16[f]);
            let m_o1 = u8x16::from_slice(simd, &EXPAND_MASK16[f ^ 0xFF]);
            let v_o1 = u8x16::from_slice(simd, &load16_low8_safe(o1, i1));
            let v_o2l = u8x16::from_slice(simd, &load16_low8_safe(o2l, i2));
            let v_o2h = u8x16::from_slice(simd, &load16_low8_safe(o2h, i2));

            let lo_b = simd.swizzle_dyn_precise_u8x16(v_o1, m_o1)
                | simd.swizzle_dyn_precise_u8x16(v_o2l, m_wide);
            let hi_b = simd.swizzle_dyn_precise_u8x16(v_o2h, m_wide);
            let (l16, _) = simd.widen_u8x16(lo_b);
            let (h16, _) = simd.widen_u8x16(hi_b);
            let v16 = l16 | simd.shl_u16x8(h16, 8);
            let (d0, d1) = simd.widen_u16x8(v16);
            let d0 = d0 + min_dis_v;
            let d1 = d1 + min_dis_v;
            max0 = max0.max(d0);
            max1 = max1.max(d1);
            d0.store_slice(&mut out[i..i + 4]);
            d1.store_slice(&mut out[i + 4..i + 8]);
            i1 += 8 - ones;
            i2 += ones;
            i += 8;
        }

        let mut max_dist = hmax_u32x4(max0.max(max1));
        if i < off_cnt {
            if i1 == o1.len() {
                max_dist = max_dist.max(widen2_generic(simd, &o2l[i2..], &o2h[i2..], &mut out[i..]));
            } else if i2 == o2l.len() {
                max_dist = max_dist.max(widen1_generic(simd, &o1[i1..], &mut out[i..]));
            } else {
                while i < off_cnt {
                    let b1 = (f1[i >> 3] >> (i & 7)) & 1;
                    let v = if b1 == 0 {
                        let val = o1[i1] as u32;
                        i1 += 1;
                        val
                    } else {
                        let val = (o2l[i2] as u32) | ((o2h[i2] as u32) << 8);
                        i2 += 1;
                        val
                    };
                    let d = v + MIN_DIS as u32;
                    out[i] = d;
                    max_dist = max_dist.max(d);
                    i += 1;
                }
            }
        }
        max_dist
    }

    #[inline(always)]
    #[allow(clippy::too_many_arguments)]
    fn merge_2_3_planes_generic<S: Simd>(
        simd: S,
        o2l: &[u8],
        o2h: &[u8],
        o3l: &[u8],
        o3m: &[u8],
        o3h: &[u8],
        f2: &[u8],
        tmp_l: &mut [u8],
        tmp_m: &mut [u8],
        tmp_h: &mut [u8],
    ) {
        let wide_cnt = tmp_l.len();
        let mut w = 0usize;
        let mut i2 = 0usize;
        let mut i3 = 0usize;

        while w + 8 <= wide_cnt && i2 < o2l.len() && i3 < o3l.len() {
            let f = f2[w >> 3] as usize;
            let ones = EXPAND_AVX2.cnt[f] as usize;
            let m3 = u8x16::from_slice(simd, &EXPAND_MASK16[f]);
            let m2 = u8x16::from_slice(simd, &EXPAND_MASK16[f ^ 0xFF]);

            let v2l = u8x16::from_slice(simd, &load16_low8_safe(o2l, i2));
            let v2h = u8x16::from_slice(simd, &load16_low8_safe(o2h, i2));
            let v3l = u8x16::from_slice(simd, &load16_low8_safe(o3l, i3));
            let v3m = u8x16::from_slice(simd, &load16_low8_safe(o3m, i3));
            let v3h = u8x16::from_slice(simd, &load16_low8_safe(o3h, i3));

            let bl = simd.swizzle_dyn_precise_u8x16(v2l, m2)
                | simd.swizzle_dyn_precise_u8x16(v3l, m3);
            let bm = simd.swizzle_dyn_precise_u8x16(v2h, m2)
                | simd.swizzle_dyn_precise_u8x16(v3m, m3);
            let bh = simd.swizzle_dyn_precise_u8x16(v3h, m3);

            tmp_l[w..w + 8].copy_from_slice(&bl.as_slice()[..8]);
            tmp_m[w..w + 8].copy_from_slice(&bm.as_slice()[..8]);
            tmp_h[w..w + 8].copy_from_slice(&bh.as_slice()[..8]);

            i2 += 8 - ones;
            i3 += ones;
            w += 8;
        }

        if w < wide_cnt {
            if i3 == o3l.len() {
                let rem = wide_cnt - w;
                tmp_l[w..wide_cnt].copy_from_slice(&o2l[i2..i2 + rem]);
                tmp_m[w..wide_cnt].copy_from_slice(&o2h[i2..i2 + rem]);
                tmp_h[w..wide_cnt].fill(0);
            } else if i2 == o2l.len() {
                let rem = wide_cnt - w;
                tmp_l[w..wide_cnt].copy_from_slice(&o3l[i3..i3 + rem]);
                tmp_m[w..wide_cnt].copy_from_slice(&o3m[i3..i3 + rem]);
                tmp_h[w..wide_cnt].copy_from_slice(&o3h[i3..i3 + rem]);
            } else {
                while w < wide_cnt {
                    let b2 = (f2[w >> 3] >> (w & 7)) & 1;
                    if b2 == 0 {
                        tmp_l[w] = o2l[i2];
                        tmp_m[w] = o2h[i2];
                        tmp_h[w] = 0;
                        i2 += 1;
                    } else {
                        tmp_l[w] = o3l[i3];
                        tmp_m[w] = o3m[i3];
                        tmp_h[w] = o3h[i3];
                        i3 += 1;
                    }
                    w += 1;
                }
            }
        }
    }

    #[inline(always)]
    fn merge_1_wide3_generic<S: Simd>(
        simd: S,
        o1: &[u8],
        wl: &[u8],
        wm: &[u8],
        wh: &[u8],
        f1: &[u8],
        out: &mut [u32],
    ) -> u32 {
        let off_cnt = out.len();
        let min_dis_v = u32x4::splat(simd, MIN_DIS as u32);
        let mut max0 = u32x4::splat(simd, 0);
        let mut max1 = u32x4::splat(simd, 0);
        let mut i = 0usize;
        let mut i1 = 0usize;
        let mut iw = 0usize;

        while i + 8 <= off_cnt && i1 < o1.len() && iw < wl.len() {
            let f = f1[i >> 3] as usize;
            let ones = EXPAND_AVX2.cnt[f] as usize;
            let m_w = u8x16::from_slice(simd, &EXPAND_MASK16[f]);
            let m_o1 = u8x16::from_slice(simd, &EXPAND_MASK16[f ^ 0xFF]);

            let v_o1 = u8x16::from_slice(simd, &load16_low8_safe(o1, i1));
            let v_wl = u8x16::from_slice(simd, &load16_low8_safe(wl, iw));
            let v_wm = u8x16::from_slice(simd, &load16_low8_safe(wm, iw));
            let v_wh = u8x16::from_slice(simd, &load16_low8_safe(wh, iw));

            let b0 = simd.swizzle_dyn_precise_u8x16(v_o1, m_o1)
                | simd.swizzle_dyn_precise_u8x16(v_wl, m_w);
            let b1 = simd.swizzle_dyn_precise_u8x16(v_wm, m_w);
            let b2 = simd.swizzle_dyn_precise_u8x16(v_wh, m_w);

            let (l16, _) = simd.widen_u8x16(b0);
            let (m16, _) = simd.widen_u8x16(b1);
            let (h16, _) = simd.widen_u8x16(b2);
            let lm16 = l16 | simd.shl_u16x8(m16, 8);
            let (lm0, lm1) = simd.widen_u16x8(lm16);
            let (h0, h1) = simd.widen_u16x8(h16);
            let d0 = (lm0 | simd.shl_u32x4(h0, 16)) + min_dis_v;
            let d1 = (lm1 | simd.shl_u32x4(h1, 16)) + min_dis_v;
            max0 = max0.max(d0);
            max1 = max1.max(d1);
            d0.store_slice(&mut out[i..i + 4]);
            d1.store_slice(&mut out[i + 4..i + 8]);

            i1 += 8 - ones;
            iw += ones;
            i += 8;
        }

        let mut max_dist = hmax_u32x4(max0.max(max1));
        if i < off_cnt {
            if i1 == o1.len() {
                max_dist = max_dist.max(widen3_generic(
                    simd,
                    &wl[iw..],
                    &wm[iw..],
                    &wh[iw..],
                    &mut out[i..],
                ));
            } else if iw == wl.len() {
                max_dist = max_dist.max(widen1_generic(simd, &o1[i1..], &mut out[i..]));
            } else {
                while i < off_cnt {
                    let b1 = (f1[i >> 3] >> (i & 7)) & 1;
                    let v = if b1 == 0 {
                        let val = o1[i1] as u32;
                        i1 += 1;
                        val
                    } else {
                        let val = (wl[iw] as u32)
                            | ((wm[iw] as u32) << 8)
                            | ((wh[iw] as u32) << 16);
                        iw += 1;
                        val
                    };
                    let d = v + MIN_DIS as u32;
                    out[i] = d;
                    max_dist = max_dist.max(d);
                    i += 1;
                }
            }
        }
        max_dist
    }

    #[cfg(target_arch = "x86_64")]
    fearless_simd::kernel!(
        /// AVX2 Pass 1 helper: weave 2B and 3B offset planes into 3 contiguous wide byte planes.
        #[allow(clippy::too_many_arguments)]
        #[inline(never)]
        fn merge_wide_planes_avx2(
            _simd: Avx2,
            o2l: &[u8],
            o2h: &[u8],
            o3l: &[u8],
            o3m: &[u8],
            o3h: &[u8],
            f2: &[u8],
            tmp_l: &mut [u8],
            tmp_m: &mut [u8],
            tmp_h: &mut [u8],
        ) -> (usize, usize, usize) {
            use core::arch::x86_64::{
                _mm_cvtsi64_si128, _mm_cvtsi128_si64, _mm_or_si128, _mm_shuffle_epi8,
            };

            let mut w = 0usize;
            let mut i2 = 0usize;
            let mut i3 = 0usize;
            if o2l.len() >= 8
                && o2h.len() == o2l.len()
                && o3l.len() >= 8
                && o3m.len() == o3l.len()
                && o3h.len() == o3l.len()
            {
                let o2_lim = o2l.len() - 8;
                let o3_lim = o3l.len() - 8;
                let n8 = (tmp_l.len() / 8).min(f2.len());
                for (((&fb, tl), tm), th) in f2[..n8]
                    .iter()
                    .zip(tmp_l.as_chunks_mut::<8>().0.iter_mut())
                    .zip(tmp_m.as_chunks_mut::<8>().0.iter_mut())
                    .zip(tmp_h.as_chunks_mut::<8>().0.iter_mut())
                {
                    if i2 > o2_lim || i3 > o3_lim {
                        break;
                    }
                    let f = fb as usize;
                    let ones = EXPAND_AVX2.cnt[f] as usize;
                    let m3 = _mm_cvtsi64_si128(EXPAND_AVX2.mask64[f] as i64);
                    let m2 = _mm_cvtsi64_si128(EXPAND_AVX2.mask64[f ^ 0xFF] as i64);

                    let v2l = _mm_cvtsi64_si128(
                        u64::from_le_bytes(o2l[i2..i2 + 8].try_into().unwrap()) as i64,
                    );
                    let v2h = _mm_cvtsi64_si128(
                        u64::from_le_bytes(o2h[i2..i2 + 8].try_into().unwrap()) as i64,
                    );
                    let v3l = _mm_cvtsi64_si128(
                        u64::from_le_bytes(o3l[i3..i3 + 8].try_into().unwrap()) as i64,
                    );
                    let v3m = _mm_cvtsi64_si128(
                        u64::from_le_bytes(o3m[i3..i3 + 8].try_into().unwrap()) as i64,
                    );
                    let v3h = _mm_cvtsi64_si128(
                        u64::from_le_bytes(o3h[i3..i3 + 8].try_into().unwrap()) as i64,
                    );

                    let bl = _mm_or_si128(_mm_shuffle_epi8(v2l, m2), _mm_shuffle_epi8(v3l, m3));
                    let bm = _mm_or_si128(_mm_shuffle_epi8(v2h, m2), _mm_shuffle_epi8(v3m, m3));
                    let bh = _mm_shuffle_epi8(v3h, m3);

                    *tl = (_mm_cvtsi128_si64(bl) as u64).to_le_bytes();
                    *tm = (_mm_cvtsi128_si64(bm) as u64).to_le_bytes();
                    *th = (_mm_cvtsi128_si64(bh) as u64).to_le_bytes();

                    i2 += 8 - ones;
                    i3 += ones;
                    w += 8;
                }
            }
            (w, i2, i3)
        }
    );

    #[cfg(target_arch = "x86_64")]
    fearless_simd::kernel!(
        /// AVX2 Pass 2 helper: weave 1B plane with wide 3-byte planes directly into `out`.
        ///
        /// Isolated from cold safe-load tail loops so `mv` (running max `ymm`) never spills.
        #[allow(clippy::too_many_arguments)]
        #[inline(never)]
        fn merge_1_wide3_avx2(
            simd: Avx2,
            o1: &[u8],
            wl: &[u8],
            wm: &[u8],
            wh: &[u8],
            f1: &[u8],
            out: &mut [u32],
        ) -> (usize, usize, usize, u32) {
            use core::arch::x86_64::{
                _mm_cvtsi64_si128, _mm_cvtsi128_si32, _mm_max_epu32, _mm_or_si128,
                _mm_shuffle_epi8, _mm_shuffle_epi32, _mm256_add_epi32, _mm256_castsi256_si128,
                _mm256_cvtepu8_epi32, _mm256_extracti128_si256, _mm256_max_epu32, _mm256_or_si256,
                _mm256_set1_epi32, _mm256_setzero_si256, _mm256_slli_epi32,
            };

            let mut i = 0usize;
            let mut i1 = 0usize;
            let mut iw = 0usize;
            let mut mv = _mm256_setzero_si256();
            if o1.len() >= 8 && wl.len() >= 8 && wm.len() == wl.len() && wh.len() == wl.len() {
                let o1_lim = o1.len() - 8;
                let w_lim = wl.len() - 8;
                let n8 = (out.len() / 8).min(f1.len());
                let min_dis_v = _mm256_set1_epi32(MIN_DIS as i32);
                for (&fb, dst8) in f1[..n8].iter().zip(out.as_chunks_mut::<8>().0.iter_mut()) {
                    if i1 > o1_lim || iw > w_lim {
                        break;
                    }
                    let f = fb as usize;
                    let ones = EXPAND_AVX2.cnt[f] as usize;
                    let m_w = _mm_cvtsi64_si128(EXPAND_AVX2.mask64[f] as i64);
                    let m_o1 = _mm_cvtsi64_si128(EXPAND_AVX2.mask64[f ^ 0xFF] as i64);

                    let v_o1 = _mm_cvtsi64_si128(
                        u64::from_le_bytes(o1[i1..i1 + 8].try_into().unwrap()) as i64,
                    );
                    let v_wl = _mm_cvtsi64_si128(
                        u64::from_le_bytes(wl[iw..iw + 8].try_into().unwrap()) as i64,
                    );
                    let v_wm = _mm_cvtsi64_si128(
                        u64::from_le_bytes(wm[iw..iw + 8].try_into().unwrap()) as i64,
                    );
                    let v_wh = _mm_cvtsi64_si128(
                        u64::from_le_bytes(wh[iw..iw + 8].try_into().unwrap()) as i64,
                    );

                    let b0 =
                        _mm_or_si128(_mm_shuffle_epi8(v_o1, m_o1), _mm_shuffle_epi8(v_wl, m_w));
                    let b1 = _mm_shuffle_epi8(v_wm, m_w);
                    let b2 = _mm_shuffle_epi8(v_wh, m_w);

                    let d0 = _mm256_cvtepu8_epi32(b0);
                    let d1 = _mm256_slli_epi32::<8>(_mm256_cvtepu8_epi32(b1));
                    let d2 = _mm256_slli_epi32::<16>(_mm256_cvtepu8_epi32(b2));
                    let dist =
                        _mm256_add_epi32(_mm256_or_si256(_mm256_or_si256(d0, d1), d2), min_dis_v);
                    mv = _mm256_max_epu32(mv, dist);
                    let out_v: u32x8<_> = dist.simd_into(simd);
                    *dst8 = out_v.into();

                    i1 += 8 - ones;
                    iw += ones;
                    i += 8;
                }
            }
            let hi = _mm256_extracti128_si256::<1>(mv);
            let m = _mm_max_epu32(_mm256_castsi256_si128(mv), hi);
            let m = _mm_max_epu32(m, _mm_shuffle_epi32::<0x4E>(m));
            let m = _mm_max_epu32(m, _mm_shuffle_epi32::<0xB1>(m));
            (i, i1, iw, _mm_cvtsi128_si32(m) as u32)
        }
    );

    #[cfg(target_arch = "x86_64")]
    fearless_simd::kernel!(
        /// AVX2 1B+2B fast helper: weave 1B and 2B planes directly into `out`.
        #[allow(clippy::too_many_arguments)]
        #[inline(never)]
        fn merge_1_wide2_avx2(
            simd: Avx2,
            o1: &[u8],
            o2l: &[u8],
            o2h: &[u8],
            f1: &[u8],
            out: &mut [u32],
        ) -> (usize, usize, usize, u32) {
            use core::arch::x86_64::{
                _mm_cvtsi64_si128, _mm_cvtsi128_si32, _mm_max_epu32, _mm_or_si128,
                _mm_shuffle_epi8, _mm_shuffle_epi32, _mm256_add_epi32, _mm256_castsi256_si128,
                _mm256_cvtepu8_epi32, _mm256_extracti128_si256, _mm256_max_epu32, _mm256_or_si256,
                _mm256_set1_epi32, _mm256_setzero_si256, _mm256_slli_epi32,
            };

            let mut i = 0usize;
            let mut i1 = 0usize;
            let mut i2 = 0usize;
            let mut mv = _mm256_setzero_si256();
            if o1.len() >= 8 && o2l.len() >= 8 && o2h.len() == o2l.len() {
                let o1_lim = o1.len() - 8;
                let o2_lim = o2l.len() - 8;
                let n8 = (out.len() / 8).min(f1.len());
                let min_dis_v = _mm256_set1_epi32(MIN_DIS as i32);
                for (&fb, dst8) in f1[..n8].iter().zip(out.as_chunks_mut::<8>().0.iter_mut()) {
                    if i1 > o1_lim || i2 > o2_lim {
                        break;
                    }
                    let f = fb as usize;
                    let ones = EXPAND_AVX2.cnt[f] as usize;
                    let m_wide = _mm_cvtsi64_si128(EXPAND_AVX2.mask64[f] as i64);
                    let m_o1 = _mm_cvtsi64_si128(EXPAND_AVX2.mask64[f ^ 0xFF] as i64);

                    let v_o1 = _mm_cvtsi64_si128(
                        u64::from_le_bytes(o1[i1..i1 + 8].try_into().unwrap()) as i64,
                    );
                    let v_o2l = _mm_cvtsi64_si128(
                        u64::from_le_bytes(o2l[i2..i2 + 8].try_into().unwrap()) as i64,
                    );
                    let v_o2h = _mm_cvtsi64_si128(
                        u64::from_le_bytes(o2h[i2..i2 + 8].try_into().unwrap()) as i64,
                    );

                    let lo_b = _mm_or_si128(
                        _mm_shuffle_epi8(v_o1, m_o1),
                        _mm_shuffle_epi8(v_o2l, m_wide),
                    );
                    let hi_b = _mm_shuffle_epi8(v_o2h, m_wide);
                    let lo32 = _mm256_cvtepu8_epi32(lo_b);
                    let hi32 = _mm256_slli_epi32::<8>(_mm256_cvtepu8_epi32(hi_b));
                    let dist = _mm256_add_epi32(_mm256_or_si256(lo32, hi32), min_dis_v);
                    mv = _mm256_max_epu32(mv, dist);
                    let out_v: u32x8<_> = dist.simd_into(simd);
                    *dst8 = out_v.into();

                    i1 += 8 - ones;
                    i2 += ones;
                    i += 8;
                }
            }
            let hi = _mm256_extracti128_si256::<1>(mv);
            let m = _mm_max_epu32(_mm256_castsi256_si128(mv), hi);
            let m = _mm_max_epu32(m, _mm_shuffle_epi32::<0x4E>(m));
            let m = _mm_max_epu32(m, _mm_shuffle_epi32::<0xB1>(m));
            (i, i1, i2, _mm_cvtsi128_si32(m) as u32)
        }
    );

    #[cfg(target_arch = "x86_64")]
    fearless_simd::kernel!(
        /// AVX2 offset-width flag merge: 8 offsets/iter via 256-entry `pshufb` expand LUT
        /// and `vpmovzxbd` widening, plus direct 1B/2B/3B widen fast paths.
        #[allow(clippy::too_many_arguments)]
        fn merge_offsets_avx2(
            simd: Avx2,
            o1: &[u8],
            o2l: &[u8],
            o2h: &[u8],
            o3l: &[u8],
            o3m: &[u8],
            o3h: &[u8],
            f1: &[u8],
            f2: &[u8],
            tmp: &mut [u8],
            out: &mut [u32],
        ) -> u32 {
            use core::arch::x86_64::{
                __m256i, _mm_cvtsi64_si128, _mm_cvtsi128_si32, _mm_cvtsi128_si64, _mm_max_epu32,
                _mm_or_si128, _mm_shuffle_epi8, _mm_shuffle_epi32, _mm256_add_epi32,
                _mm256_castsi256_si128, _mm256_cvtepu8_epi32, _mm256_extracti128_si256,
                _mm256_max_epu32, _mm256_or_si256, _mm256_set1_epi32, _mm256_setzero_si256,
                _mm256_slli_epi32,
            };

            let o1_cnt = o1.len();
            let o2_cnt = o2l.len();
            let o3_cnt = o3l.len();
            let wide_cnt = o2_cnt + o3_cnt;
            let off_cnt = o1_cnt + wide_cnt;
            if off_cnt == 0 {
                return 0;
            }
            let out = &mut out[..off_cnt];
            let min_dis_v = _mm256_set1_epi32(MIN_DIS as i32);

            macro_rules! hmax_ymm {
                ($v:expr) => {{
                    let hi = _mm256_extracti128_si256::<1>($v);
                    let m = _mm_max_epu32(_mm256_castsi256_si128($v), hi);
                    let m = _mm_max_epu32(m, _mm_shuffle_epi32::<0x4E>(m));
                    let m = _mm_max_epu32(m, _mm_shuffle_epi32::<0xB1>(m));
                    _mm_cvtsi128_si32(m) as u32
                }};
            }

            macro_rules! widen1_avx2 {
                ($src:expr, $dst:expr) => {{
                    let src: &[u8] = $src;
                    let dst: &mut [u32] = $dst;
                    let mut max_v = _mm256_setzero_si256();
                    let (src_chunks, src_rem) = src.as_chunks::<8>();
                    let (dst_chunks, dst_rem) = dst.as_chunks_mut::<8>();
                    for (sc, dc) in src_chunks.iter().zip(dst_chunks.iter_mut()) {
                        let raw = _mm_cvtsi64_si128(u64::from_le_bytes(*sc) as i64);
                        let dist = _mm256_add_epi32(_mm256_cvtepu8_epi32(raw), min_dis_v);
                        max_v = _mm256_max_epu32(max_v, dist);
                        let v: u32x8<_> = dist.simd_into(simd);
                        *dc = v.into();
                    }
                    let mut max_d = hmax_ymm!(max_v);
                    for (&b, slot) in src_rem.iter().zip(dst_rem.iter_mut()) {
                        let d = b as u32 + MIN_DIS as u32;
                        *slot = d;
                        max_d = max_d.max(d);
                    }
                    max_d
                }};
            }

            macro_rules! widen2_avx2 {
                ($sl:expr, $sh:expr, $dst:expr) => {{
                    let sl: &[u8] = $sl;
                    let sh: &[u8] = $sh;
                    let dst: &mut [u32] = $dst;
                    let mut max_v = _mm256_setzero_si256();
                    let (cl, rl) = sl.as_chunks::<8>();
                    let (ch, rh) = sh.as_chunks::<8>();
                    let (dc, dr) = dst.as_chunks_mut::<8>();
                    for ((al, ah), out_c) in cl.iter().zip(ch.iter()).zip(dc.iter_mut()) {
                        let vl = _mm_cvtsi64_si128(u64::from_le_bytes(*al) as i64);
                        let vh = _mm_cvtsi64_si128(u64::from_le_bytes(*ah) as i64);
                        let lo = _mm256_cvtepu8_epi32(vl);
                        let hi = _mm256_slli_epi32::<8>(_mm256_cvtepu8_epi32(vh));
                        let dist = _mm256_add_epi32(_mm256_or_si256(lo, hi), min_dis_v);
                        max_v = _mm256_max_epu32(max_v, dist);
                        let v: u32x8<_> = dist.simd_into(simd);
                        *out_c = v.into();
                    }
                    let mut max_d = hmax_ymm!(max_v);
                    for ((&bl, &bh), slot) in rl.iter().zip(rh.iter()).zip(dr.iter_mut()) {
                        let d = ((bl as u32) | ((bh as u32) << 8)) + MIN_DIS as u32;
                        *slot = d;
                        max_d = max_d.max(d);
                    }
                    max_d
                }};
            }

            macro_rules! widen3_avx2 {
                ($sl:expr, $sm:expr, $sh:expr, $dst:expr) => {{
                    let sl: &[u8] = $sl;
                    let sm: &[u8] = $sm;
                    let sh: &[u8] = $sh;
                    let dst: &mut [u32] = $dst;
                    let mut max_v = _mm256_setzero_si256();
                    let (cl, rl) = sl.as_chunks::<8>();
                    let (cm, rm) = sm.as_chunks::<8>();
                    let (ch, rh) = sh.as_chunks::<8>();
                    let (dc, dr) = dst.as_chunks_mut::<8>();
                    for (((al, am), ah), out_c) in
                        cl.iter().zip(cm.iter()).zip(ch.iter()).zip(dc.iter_mut())
                    {
                        let vl = _mm_cvtsi64_si128(u64::from_le_bytes(*al) as i64);
                        let vm = _mm_cvtsi64_si128(u64::from_le_bytes(*am) as i64);
                        let vh = _mm_cvtsi64_si128(u64::from_le_bytes(*ah) as i64);
                        let b0 = _mm256_cvtepu8_epi32(vl);
                        let b1 = _mm256_slli_epi32::<8>(_mm256_cvtepu8_epi32(vm));
                        let b2 = _mm256_slli_epi32::<16>(_mm256_cvtepu8_epi32(vh));
                        let dist =
                            _mm256_add_epi32(_mm256_or_si256(_mm256_or_si256(b0, b1), b2), min_dis_v);
                        max_v = _mm256_max_epu32(max_v, dist);
                        let v: u32x8<_> = dist.simd_into(simd);
                        *out_c = v.into();
                    }
                    let mut max_d = hmax_ymm!(max_v);
                    for (((&bl, &bm), &bh), slot) in
                        rl.iter().zip(rm.iter()).zip(rh.iter()).zip(dr.iter_mut())
                    {
                        let d = ((bl as u32) | ((bm as u32) << 8) | ((bh as u32) << 16))
                            + MIN_DIS as u32;
                        *slot = d;
                        max_d = max_d.max(d);
                    }
                    max_d
                }};
            }

            // Pure single-width fast paths.
            if wide_cnt == 0 {
                return widen1_avx2!(o1, out);
            }
            if o1_cnt == 0 && o3_cnt == 0 {
                return widen2_avx2!(o2l, o2h, out);
            }
            if o1_cnt == 0 && o2_cnt == 0 {
                return widen3_avx2!(o3l, o3m, o3h, out);
            }

            // 1B + 2B fast path (no 3-byte offsets; single pass, zero tmp memory).
            if o3_cnt == 0 {
                let (mut i, mut i1, mut i2, max_fast) =
                    merge_1_wide2_avx2(simd, o1, o2l, o2h, f1, out);
                let mut max_v: __m256i = _mm256_setzero_si256();

                // Safe-load SIMD transition when one plane has 1..=7 bytes left.
                while i + 8 <= off_cnt && i1 < o1_cnt && i2 < o2_cnt {
                    let f = f1[i >> 3] as usize;
                    let ones = EXPAND_AVX2.cnt[f] as usize;
                    let m_wide = _mm_cvtsi64_si128(EXPAND_AVX2.mask64[f] as i64);
                    let m_o1 = _mm_cvtsi64_si128(EXPAND_AVX2.mask64[f ^ 0xFF] as i64);
                    let v_o1 = _mm_cvtsi64_si128(load8_safe(o1, i1) as i64);
                    let v_o2l = _mm_cvtsi64_si128(load8_safe(o2l, i2) as i64);
                    let v_o2h = _mm_cvtsi64_si128(load8_safe(o2h, i2) as i64);

                    let lo_b = _mm_or_si128(
                        _mm_shuffle_epi8(v_o1, m_o1),
                        _mm_shuffle_epi8(v_o2l, m_wide),
                    );
                    let hi_b = _mm_shuffle_epi8(v_o2h, m_wide);
                    let lo32 = _mm256_cvtepu8_epi32(lo_b);
                    let hi32 = _mm256_slli_epi32::<8>(_mm256_cvtepu8_epi32(hi_b));
                    let dist = _mm256_add_epi32(_mm256_or_si256(lo32, hi32), min_dis_v);
                    max_v = _mm256_max_epu32(max_v, dist);
                    let out_v: u32x8<_> = dist.simd_into(simd);
                    out_v.store_slice(&mut out[i..i + 8]);

                    i1 += 8 - ones;
                    i2 += ones;
                    i += 8;
                }

                let mut max_dist = max_fast.max(hmax_ymm!(max_v));
                if i < off_cnt {
                    if i1 == o1_cnt {
                        max_dist = max_dist.max(widen2_avx2!(&o2l[i2..], &o2h[i2..], &mut out[i..]));
                    } else if i2 == o2_cnt {
                        max_dist = max_dist.max(widen1_avx2!(&o1[i1..], &mut out[i..]));
                    } else {
                        while i < off_cnt {
                            let b1 = (f1[i >> 3] >> (i & 7)) & 1;
                            let v = if b1 == 0 {
                                let val = o1[i1] as u32;
                                i1 += 1;
                                val
                            } else {
                                let val = (o2l[i2] as u32) | ((o2h[i2] as u32) << 8);
                                i2 += 1;
                                val
                            };
                            let d = v + MIN_DIS as u32;
                            out[i] = d;
                            max_dist = max_dist.max(d);
                            i += 1;
                        }
                    }
                }
                return max_dist;
            }

            // General 3-byte path (`o3_cnt > 0`):
            // Pass 1: weave 2B and 3B planes into 3 contiguous wide planes (skipped if o2_cnt == 0).
            let (wl, wm, wh): (&[u8], &[u8], &[u8]) = if o2_cnt == 0 {
                (o3l, o3m, o3h)
            } else {
                let (tmp_l, rest) = tmp.split_at_mut(wide_cnt);
                let (tmp_m, rest) = rest.split_at_mut(wide_cnt);
                let tmp_h = &mut rest[..wide_cnt];

                let (mut w, mut i2, mut i3) = merge_wide_planes_avx2(
                    simd, o2l, o2h, o3l, o3m, o3h, f2, tmp_l, tmp_m, tmp_h,
                );

                while w + 8 <= wide_cnt && i2 < o2_cnt && i3 < o3_cnt {
                    let f = f2[w >> 3] as usize;
                    let ones = EXPAND_AVX2.cnt[f] as usize;
                    let m3 = _mm_cvtsi64_si128(EXPAND_AVX2.mask64[f] as i64);
                    let m2 = _mm_cvtsi64_si128(EXPAND_AVX2.mask64[f ^ 0xFF] as i64);

                    let v2l = _mm_cvtsi64_si128(load8_safe(o2l, i2) as i64);
                    let v2h = _mm_cvtsi64_si128(load8_safe(o2h, i2) as i64);
                    let v3l = _mm_cvtsi64_si128(load8_safe(o3l, i3) as i64);
                    let v3m = _mm_cvtsi64_si128(load8_safe(o3m, i3) as i64);
                    let v3h = _mm_cvtsi64_si128(load8_safe(o3h, i3) as i64);

                    let bl = _mm_or_si128(_mm_shuffle_epi8(v2l, m2), _mm_shuffle_epi8(v3l, m3));
                    let bm = _mm_or_si128(_mm_shuffle_epi8(v2h, m2), _mm_shuffle_epi8(v3m, m3));
                    let bh = _mm_shuffle_epi8(v3h, m3);

                    tmp_l[w..w + 8].copy_from_slice(&(_mm_cvtsi128_si64(bl) as u64).to_le_bytes());
                    tmp_m[w..w + 8].copy_from_slice(&(_mm_cvtsi128_si64(bm) as u64).to_le_bytes());
                    tmp_h[w..w + 8].copy_from_slice(&(_mm_cvtsi128_si64(bh) as u64).to_le_bytes());

                    i2 += 8 - ones;
                    i3 += ones;
                    w += 8;
                }

                if w < wide_cnt {
                    if i3 == o3_cnt {
                        let rem = wide_cnt - w;
                        tmp_l[w..wide_cnt].copy_from_slice(&o2l[i2..i2 + rem]);
                        tmp_m[w..wide_cnt].copy_from_slice(&o2h[i2..i2 + rem]);
                        tmp_h[w..wide_cnt].fill(0);
                    } else if i2 == o2_cnt {
                        let rem = wide_cnt - w;
                        tmp_l[w..wide_cnt].copy_from_slice(&o3l[i3..i3 + rem]);
                        tmp_m[w..wide_cnt].copy_from_slice(&o3m[i3..i3 + rem]);
                        tmp_h[w..wide_cnt].copy_from_slice(&o3h[i3..i3 + rem]);
                    } else {
                        while w < wide_cnt {
                            let b2 = (f2[w >> 3] >> (w & 7)) & 1;
                            if b2 == 0 {
                                tmp_l[w] = o2l[i2];
                                tmp_m[w] = o2h[i2];
                                tmp_h[w] = 0;
                                i2 += 1;
                            } else {
                                tmp_l[w] = o3l[i3];
                                tmp_m[w] = o3m[i3];
                                tmp_h[w] = o3h[i3];
                                i3 += 1;
                            }
                            w += 1;
                        }
                    }
                }
                (tmp_l, tmp_m, tmp_h)
            };

            if o1_cnt == 0 {
                return widen3_avx2!(wl, wm, wh, out);
            }

            // Pass 2: weave 1B plane with wide 3-byte planes directly into `out`.
            let (mut i, mut i1, mut iw, max_fast) =
                merge_1_wide3_avx2(simd, o1, wl, wm, wh, f1, out);
            let mut max_v: __m256i = _mm256_setzero_si256();

            while i + 8 <= off_cnt && i1 < o1_cnt && iw < wide_cnt {
                let f = f1[i >> 3] as usize;
                let ones = EXPAND_AVX2.cnt[f] as usize;
                let m_w = _mm_cvtsi64_si128(EXPAND_AVX2.mask64[f] as i64);
                let m_o1 = _mm_cvtsi64_si128(EXPAND_AVX2.mask64[f ^ 0xFF] as i64);

                let v_o1 = _mm_cvtsi64_si128(load8_safe(o1, i1) as i64);
                let v_wl = _mm_cvtsi64_si128(load8_safe(wl, iw) as i64);
                let v_wm = _mm_cvtsi64_si128(load8_safe(wm, iw) as i64);
                let v_wh = _mm_cvtsi64_si128(load8_safe(wh, iw) as i64);

                let b0 = _mm_or_si128(_mm_shuffle_epi8(v_o1, m_o1), _mm_shuffle_epi8(v_wl, m_w));
                let b1 = _mm_shuffle_epi8(v_wm, m_w);
                let b2 = _mm_shuffle_epi8(v_wh, m_w);

                let d0 = _mm256_cvtepu8_epi32(b0);
                let d1 = _mm256_slli_epi32::<8>(_mm256_cvtepu8_epi32(b1));
                let d2 = _mm256_slli_epi32::<16>(_mm256_cvtepu8_epi32(b2));
                let dist = _mm256_add_epi32(_mm256_or_si256(_mm256_or_si256(d0, d1), d2), min_dis_v);
                max_v = _mm256_max_epu32(max_v, dist);
                let out_v: u32x8<_> = dist.simd_into(simd);
                out_v.store_slice(&mut out[i..i + 8]);

                i1 += 8 - ones;
                iw += ones;
                i += 8;
            }

            let mut max_dist = max_fast.max(hmax_ymm!(max_v));
            if i < off_cnt {
                if i1 == o1_cnt {
                    max_dist =
                        max_dist.max(widen3_avx2!(&wl[iw..], &wm[iw..], &wh[iw..], &mut out[i..]));
                } else if iw == wide_cnt {
                    max_dist = max_dist.max(widen1_avx2!(&o1[i1..], &mut out[i..]));
                } else {
                    while i < off_cnt {
                        let b1 = (f1[i >> 3] >> (i & 7)) & 1;
                        let v = if b1 == 0 {
                            let val = o1[i1] as u32;
                            i1 += 1;
                            val
                        } else {
                            let val = (wl[iw] as u32)
                                | ((wm[iw] as u32) << 8)
                                | ((wh[iw] as u32) << 16);
                            iw += 1;
                            val
                        };
                        let d = v + MIN_DIS as u32;
                        out[i] = d;
                        max_dist = max_dist.max(d);
                        i += 1;
                    }
                }
            }
            max_dist
        }
    );
}

#[cfg(feature = "alloc")]
pub use offset_merge::merge_offsets_with_scratch;

#[cfg(all(feature = "alloc", target_arch = "x86_64"))]
mod huffman_x86 {

    use crate::entropy::huffman::{
        MARKER, PAYLOAD_SPLIT, TABLE_MASK, TABLE_SIZE, decode_rounds_interleaved_body,
    };

    fearless_simd::kernel!(
        /// AVX2/BMI1/BMI2/LZCNT-enabled 12-way interleaved Huffman round decoder.
        ///
        /// Running under `Avx2` compiles `b & !not_mask` to 1-uop `andn`, `b >>= e & 0x3F`
        /// to 1-uop `shrx`, and `leading_zeros` to `lzcnt`. Passing `not_mask` and `marker`
        /// as non-inline arguments keeps both in registers/stack without `movabs` bloat.
        #[allow(clippy::too_many_arguments)]
        #[inline(never)]
        fn huffman_decode_rounds_avx2(
            _simd: Avx2,
            work: &mut [u8],
            payload: &[u8],
            entries: &[u16; TABLE_SIZE],
            p: &mut [usize; PAYLOAD_SPLIT],
            bits: &mut [u64; PAYLOAD_SPLIT],
            not_mask: u64,
            marker: u64,
        ) {
            decode_rounds_interleaved_body::<true>(
                work, payload, entries, p, bits, not_mask, marker,
            );
        }
    );

    #[inline(never)]
    fn huffman_decode_rounds_fallback(
        work: &mut [u8],
        payload: &[u8],
        entries: &[u16; TABLE_SIZE],
        p: &mut [usize; PAYLOAD_SPLIT],
        bits: &mut [u64; PAYLOAD_SPLIT],
    ) {
        decode_rounds_interleaved_body::<false>(
            work,
            payload,
            entries,
            p,
            bits,
            !TABLE_MASK,
            MARKER,
        );
    }

    /// Decode whole 60-symbol Huffman rounds using runtime-dispatched AVX2/BMI1/BMI2/LZCNT
    /// kernels when available, falling back to the portable interleaved kernel otherwise.
    #[inline]
    pub fn huffman_decode_rounds(
        work: &mut [u8],
        payload: &[u8],
        entries: &[u16; TABLE_SIZE],
        p: &mut [usize; PAYLOAD_SPLIT],
        bits: &mut [u64; PAYLOAD_SPLIT],
    ) {
        let level = crate::simd::level();
        if let Some(avx2) = level.as_avx2() {
            huffman_decode_rounds_avx2(avx2, work, payload, entries, p, bits, !TABLE_MASK, MARKER);
        } else {
            huffman_decode_rounds_fallback(work, payload, entries, p, bits);
        }
    }

    fearless_simd::kernel!(
        /// Hardware `popcnt` byte-slice bit count under x86-64 `Avx2`.
        fn popcount_bytes_avx2(_simd: Avx2, bytes: &[u8]) -> usize {
            let mut total = 0usize;
            let (chunks, rem) = bytes.as_chunks::<8>();
            for chunk in chunks {
                total += u64::from_le_bytes(*chunk).count_ones() as usize;
            }
            for &b in rem {
                total += b.count_ones() as usize;
            }
            total
        }
    );

    /// Count set bits in `bytes`, using hardware `popcnt` when AVX2 is available.
    #[inline]
    pub fn popcount_bytes(bytes: &[u8]) -> usize {
        let level = crate::simd::level();
        if let Some(avx2) = level.as_avx2() {
            popcount_bytes_avx2(avx2, bytes)
        } else {
            crate::entropy::offset::popcount_bytes_portable(bytes)
        }
    }

    fearless_simd::kernel!(
        /// AVX2 32-byte/iter counter of Entropy `N` commands (`cmd >= ENTROPY_FIRST_NEW`).
        fn count_new_commands_avx2(simd: Avx2, cmds: &[u8]) -> usize {
            use core::arch::x86_64::{
                __m256i, _mm_cvtsi128_si64, _mm_extract_epi64, _mm256_castsi256_si128,
                _mm256_cmpgt_epi8, _mm256_extracti128_si256, _mm256_sad_epu8, _mm256_set1_epi8,
                _mm256_setzero_si256, _mm256_sub_epi8, _mm256_xor_si256,
            };
            use fearless_simd::{SimdBase, u8x32};

            let threshold = crate::codebook::ENTROPY_FIRST_NEW as u8;
            let bias = _mm256_set1_epi8(0x80u8 as i8);
            // Unsigned `c >= threshold` iff `(c ^ 0x80) as i8 > ((threshold - 1) ^ 0x80) as i8`.
            let thresh_v = _mm256_set1_epi8(((threshold - 1) ^ 0x80) as i8);
            let zero = _mm256_setzero_si256();

            let (chunks, rem) = cmds.as_chunks::<32>();
            let mut total = 0usize;
            for block in chunks.chunks(255) {
                let mut acc = zero;
                for c in block {
                    let v: __m256i = u8x32::from_slice(simd, c).into();
                    let gt = _mm256_cmpgt_epi8(_mm256_xor_si256(v, bias), thresh_v);
                    acc = _mm256_sub_epi8(acc, gt);
                }
                let sad = _mm256_sad_epu8(acc, zero);
                let lo = _mm256_castsi256_si128(sad);
                let hi = _mm256_extracti128_si256::<1>(sad);
                total += _mm_cvtsi128_si64(lo) as usize
                    + _mm_extract_epi64::<1>(lo) as usize
                    + _mm_cvtsi128_si64(hi) as usize
                    + _mm_extract_epi64::<1>(hi) as usize;
            }
            for &c in rem {
                total += usize::from(c >= threshold);
            }
            total
        }
    );

    /// Count Entropy `N` commands (`cmd >= ENTROPY_FIRST_NEW`), using AVX2 when available.
    #[inline]
    pub fn count_new_commands(cmds: &[u8]) -> usize {
        let level = crate::simd::level();
        if let Some(avx2) = level.as_avx2() {
            count_new_commands_avx2(avx2, cmds)
        } else {
            crate::entropy::offset::count_new_commands_portable(cmds)
        }
    }
}

#[cfg(all(feature = "alloc", target_arch = "x86_64"))]
pub use huffman_x86::{count_new_commands, huffman_decode_rounds, popcount_bytes};

#[cfg(all(test, feature = "alloc"))]
mod tests {
    use fearless_simd::dispatch;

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

        let level = crate::simd::level();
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
        let level = crate::simd::level();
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

        let level = crate::simd::level();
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

    #[test]
    fn offset_merge_generic_and_dispatched_match_scalar() {
        use alloc::{vec, vec::Vec};
        use crate::entropy::offset::{merge_offsets_scalar, merge_tmp_len};

        let level = crate::simd::level();
        let cases: &[Vec<u8>] = &[
            vec![],
            vec![1; 19],
            vec![2; 19],
            vec![3; 19],
            (0..256u16)
                .flat_map(|f| (0..8).map(move |k| if ((f >> k) & 1) == 0 { 1u8 } else { 2u8 }))
                .collect(),
            (0..256u16)
                .flat_map(|f| {
                    (0..8).map(move |k| {
                        if ((f >> k) & 1) == 0 {
                            1u8
                        } else if (f + k) & 1 == 0 {
                            2u8
                        } else {
                            3u8
                        }
                    })
                })
                .take(2045)
                .collect(),
        ];

        for widths in cases {
            let mut o1 = vec![];
            let mut o2l = vec![];
            let mut o2h = vec![];
            let mut o3l = vec![];
            let mut o3m = vec![];
            let mut o3h = vec![];
            let mut f1 = vec![0u8; widths.len().div_ceil(8)];
            let wide_cnt = widths.iter().filter(|&&w| w > 1).count();
            let mut f2 = vec![0u8; wide_cnt.div_ceil(8)];
            let mut w_idx = 0usize;
            for (j, &w) in widths.iter().enumerate() {
                match w {
                    1 => o1.push((j * 31 + 7) as u8),
                    2 => {
                        f1[j >> 3] |= 1 << (j & 7);
                        o2l.push((j * 17 + 3) as u8);
                        o2h.push((j * 13 + 11) as u8);
                        w_idx += 1;
                    }
                    3 => {
                        f1[j >> 3] |= 1 << (j & 7);
                        f2[w_idx >> 3] |= 1 << (w_idx & 7);
                        o3l.push((j * 23 + 5) as u8);
                        o3m.push((j * 19 + 1) as u8);
                        o3h.push((j * 7 + 2) as u8);
                        w_idx += 1;
                    }
                    _ => unreachable!(),
                }
            }
            let off_cnt = widths.len();
            let mut exp = vec![0u32; off_cnt];
            let exp_max =
                merge_offsets_scalar(&o1, &o2l, &o2h, &o3l, &o3m, &o3h, &f1, &f2, &mut exp);

            let mut tmp = vec![0u8; merge_tmp_len(wide_cnt)];
            let mut disp = vec![0u32; off_cnt];
            let disp_max = merge_offsets_with_scratch(
                &o1, &o2l, &o2h, &o3l, &o3m, &o3h, &f1, &f2, &mut tmp, &mut disp,
            );
            assert_eq!(disp_max, exp_max);
            assert_eq!(disp, exp);

            let mut tmp_g = vec![0u8; merge_tmp_len(wide_cnt)];
            let mut gen_out = vec![0u32; off_cnt];
            let gen_max = dispatch!(level, simd => offset_merge::merge_offsets_generic(
                simd, &o1, &o2l, &o2h, &o3l, &o3m, &o3h, &f1, &f2, &mut tmp_g, &mut gen_out
            ));
            assert_eq!(gen_max, exp_max);
            assert_eq!(gen_out, exp);
        }
    }

    #[test]
    fn sub_copy16_within_simd_matches_scalar_oracle() {
        use alloc::vec::Vec;
        use crate::entropy::transform::sub_copy_scalar;

        let level = crate::simd::level();
        dispatch!(level, simd => {
            for &dist in &[32usize, 33, 48, 64, 512] {
                let out = dist + 27;
                let base: Vec<u8> = (0..out + 64)
                    .map(|i| (i.wrapping_mul(97).wrapping_add(0x81) ^ (i >> 3)) as u8)
                    .collect();
                let lit16: [u8; 16] = core::array::from_fn(|k| 0xFFu8.wrapping_sub((k * 19) as u8));

                for lit_len in 0..=15usize {
                    let mut exp = base.clone();
                    sub_copy_scalar(&mut exp, out, &lit16[..lit_len], dist);

                    let mut got = base.clone();
                    sub_copy16_within(simd, &lit16, &mut got, out - dist, out);

                    assert_eq!(
                        &got[..out + lit_len],
                        &exp[..out + lit_len],
                        "simd sub_copy16_within mismatch dist={dist} lit_len={lit_len}"
                    );
                }
            }
        });
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn popcount_and_count_new_commands_match_portable_across_boundaries() {
        use alloc::vec::Vec;
        use crate::entropy::offset::{count_new_commands_portable, popcount_bytes_portable};

        for &len in &[0usize, 1, 7, 8, 9, 31, 32, 33, 64, 127, 128, 129, 255, 256, 8159, 8160, 8161, 8200] {
            let buf: Vec<u8> = (0..len)
                .map(|i| (i.wrapping_mul(131).wrapping_add(17) ^ (i >> 3)) as u8)
                .collect();
            assert_eq!(
                popcount_bytes(&buf),
                popcount_bytes_portable(&buf),
                "popcount_bytes mismatch len={len}"
            );
            assert_eq!(
                count_new_commands(&buf),
                count_new_commands_portable(&buf),
                "count_new_commands mismatch len={len}"
            );
        }

        // Verify boundary bytes around ENTROPY_FIRST_NEW (130 vs 131) and 255*32 saturation.
        let all_new = alloc::vec![crate::codebook::ENTROPY_FIRST_NEW as u8; 8200];
        assert_eq!(count_new_commands(&all_new), 8200);
        let all_rep = alloc::vec![(crate::codebook::ENTROPY_FIRST_NEW - 1) as u8; 8200];
        assert_eq!(count_new_commands(&all_rep), 0);
        let all_255 = alloc::vec![0xFFu8; 8200];
        assert_eq!(count_new_commands(&all_255), 8200);
        let all_zero = alloc::vec![0x00u8; 8200];
        assert_eq!(count_new_commands(&all_zero), 0);
    }
}
