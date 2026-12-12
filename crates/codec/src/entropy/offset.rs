//! Offset-width flag validation and multi-plane offset merging for the Entropy format.
//!
//! # Upstream Compatibility
//!
//! Matches upstream `misa77` `0.9.0` (`8abad1d`, `src/decompressor_zoo/entropy_safe_dimpl.h`
//! and `entropy_safe_kernels`) on `f1`/`f2` padding-bit and popcount validation, `N`-command
//! counting (`cmd >= 131`), and exact 1/2/3-byte offset plane reconstruction.
//!
//! Implementation divergences:
//! - Stores positive distances `v + MIN_DIS` as `u32` (upstream stores negated `int32_t`
//!   offsets `-(v + min_dis)` for pointer arithmetic in C++/`.S`).
//! - Replaces upstream's `.S` assembly offset-merge kernels with a portable expand-table
//!   fast path ([`merge_offsets_portable_with_scratch`]), a safe x86-64 AVX2 kernel
//!   (`simd::merge_offsets_with_scratch` under `feature = "simd"`), and the permanent
//!   [`merge_offsets_scalar`] semantic oracle.

use crate::{
    codebook::ENTROPY_FIRST_NEW,
    entropy::MIN_DIS,
    error::{CorruptKind, Error},
};

/// Verify a packed LSB-first flag stream of `bits` flags has:
/// - exact byte length `ceil(bits / 8)`
/// - zero padding bits past bit `bits - 1`
/// - exact popcount equal to `ones`.
#[must_use]
pub fn flags_ok(flags: &[u8], bits: usize, ones: usize) -> bool {
    let expected_bytes = bits.div_ceil(8);
    if flags.len() != expected_bytes {
        return false;
    }
    if (bits & 7) != 0 && (flags[expected_bytes - 1] >> (bits & 7)) != 0 {
        return false;
    }
    #[cfg(all(feature = "simd", target_arch = "x86_64"))]
    let total = crate::simd::popcount_bytes(flags);
    #[cfg(not(all(feature = "simd", target_arch = "x86_64")))]
    let total = popcount_bytes_portable(flags);
    total == ones
}

/// Portable byte-slice popcount using 8-byte chunks.
#[inline]
pub(crate) fn popcount_bytes_portable(bytes: &[u8]) -> usize {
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

/// Portable command count of kind `N` (`cmd >= ENTROPY_FIRST_NEW`) in `cmds`.
#[inline]
pub(crate) fn count_new_commands_portable(cmds: &[u8]) -> usize {
    let threshold = ENTROPY_FIRST_NEW as u8;
    let mut total = 0usize;
    for chunk in cmds.chunks(128) {
        let mut part = 0u8;
        for &c in chunk {
            part += u8::from(c >= threshold);
        }
        total += part as usize;
    }
    total
}

/// Count commands of kind `N` (`cmd >= ENTROPY_FIRST_NEW`) in `cmds`.
#[must_use]
pub fn count_new_commands(cmds: &[u8]) -> usize {
    #[cfg(all(feature = "simd", target_arch = "x86_64"))]
    {
        crate::simd::count_new_commands(cmds)
    }
    #[cfg(not(all(feature = "simd", target_arch = "x86_64")))]
    {
        count_new_commands_portable(cmds)
    }
}

/// Exact scalar oracle merging split 1/2/3-byte offset planes using LSB-first `f1`/`f2` flags.
///
/// Writes positive distances `v + MIN_DIS` into `out[..off_cnt]` in command order,
/// and returns the maximum distance produced (`0` if `off_cnt == 0`).
///
/// Precondition: `flags_ok(f1, off_cnt, o2.len() + o3.len())` and
/// `flags_ok(f2, o2.len() + o3.len(), o3.len())` hold, and `out.len() >= off_cnt`.
#[allow(clippy::too_many_arguments)]
pub fn merge_offsets_scalar(
    o1: &[u8],
    o2l: &[u8],
    o2h: &[u8],
    o3l: &[u8],
    o3m: &[u8],
    o3h: &[u8],
    f1: &[u8],
    f2: &[u8],
    out: &mut [u32],
) -> u32 {
    let o1_cnt = o1.len();
    let o2_cnt = o2l.len();
    let o3_cnt = o3l.len();
    debug_assert_eq!(o2h.len(), o2_cnt);
    debug_assert_eq!(o3m.len(), o3_cnt);
    debug_assert_eq!(o3h.len(), o3_cnt);

    let off_cnt = o1_cnt + o2_cnt + o3_cnt;
    debug_assert!(out.len() >= off_cnt);

    let mut i1 = 0usize;
    let mut i2 = 0usize;
    let mut i3 = 0usize;
    let mut w = 0usize;
    let mut max_dist = 0u32;

    for (j, slot) in out.iter_mut().take(off_cnt).enumerate() {
        let b1 = (f1[j >> 3] >> (j & 7)) & 1;
        let v = if b1 == 0 {
            let val = o1[i1] as u32;
            i1 += 1;
            val
        } else {
            let b2 = (f2[w >> 3] >> (w & 7)) & 1;
            w += 1;
            if b2 == 0 {
                let val = (o2l[i2] as u32) | ((o2h[i2] as u32) << 8);
                i2 += 1;
                val
            } else {
                let val =
                    (o3l[i3] as u32) | ((o3m[i3] as u32) << 8) | ((o3h[i3] as u32) << 16);
                i3 += 1;
                val
            }
        };
        let dist = v + MIN_DIS as u32;
        *slot = dist;
        if dist > max_dist {
            max_dist = dist;
        }
    }

    debug_assert_eq!(i1, o1_cnt);
    debug_assert_eq!(i2, o2_cnt);
    debug_assert_eq!(i3, o3_cnt);
    debug_assert_eq!(w, o2_cnt + o3_cnt);
    max_dist
}

/// Scratch byte length required by [`merge_offsets_with_scratch`] when `o3_cnt > 0 && o2_cnt > 0`.
#[inline]
#[must_use]
pub const fn merge_tmp_len(wide_cnt: usize) -> usize {
    3 * wide_cnt
}

/// Validate plane lengths, output buffer capacity, and `f1`/`f2` flag streams up front.
#[allow(clippy::too_many_arguments)]
#[inline]
fn validate_merge_inputs(
    o1: &[u8],
    o2l: &[u8],
    o2h: &[u8],
    o3l: &[u8],
    o3m: &[u8],
    o3h: &[u8],
    f1: &[u8],
    f2: &[u8],
    out: &[u32],
) -> Result<(), Error> {
    let o1_cnt = o1.len();
    let o2_cnt = o2l.len();
    let o3_cnt = o3l.len();
    if o2h.len() != o2_cnt || o3m.len() != o3_cnt || o3h.len() != o3_cnt {
        return Err(Error::Corrupt(CorruptKind::InvalidBlockCounts));
    }
    let wide_cnt = o2_cnt + o3_cnt;
    let off_cnt = o1_cnt + wide_cnt;
    if out.len() < off_cnt {
        return Err(Error::OutputBufferTooSmall {
            needed: off_cnt,
            available: out.len(),
        });
    }
    if !flags_ok(f1, off_cnt, wide_cnt) || !flags_ok(f2, wide_cnt, o3_cnt) {
        return Err(Error::Corrupt(CorruptKind::InvalidFlagBits));
    }
    Ok(())
}

/// Checked wrapper around [`merge_offsets_scalar`] validating plane lengths and flag bitstreams.
#[allow(clippy::too_many_arguments)]
pub fn merge_offsets_scalar_checked(
    o1: &[u8],
    o2l: &[u8],
    o2h: &[u8],
    o3l: &[u8],
    o3m: &[u8],
    o3h: &[u8],
    f1: &[u8],
    f2: &[u8],
    out: &mut [u32],
) -> Result<u32, Error> {
    validate_merge_inputs(o1, o2l, o2h, o3l, o3m, o3h, f1, f2, out)?;
    Ok(merge_offsets_scalar(o1, o2l, o2h, o3l, o3m, o3h, f1, f2, out))
}

/// Checked wrapper around [`merge_offsets_with_scratch`] validating plane lengths and flag bitstreams.
#[allow(clippy::too_many_arguments)]
pub fn merge_offsets_checked(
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
) -> Result<u32, Error> {
    validate_merge_inputs(o1, o2l, o2h, o3l, o3m, o3h, f1, f2, out)?;
    Ok(merge_offsets_with_scratch(
        o1, o2l, o2h, o3l, o3m, o3h, f1, f2, tmp, out,
    ))
}

/// Compile-time 256-entry LUT for branchless portable 8-offset-per-flag-byte merging.
#[repr(align(64))]
struct ScalarMergeLut {
    /// Index into a 16-byte `[a0..a7, b0..b7]` window: `0..8` for bit=0, `8..16` for bit=1.
    lo_idx: [[u8; 8]; 256],
    /// Index into a 16-byte `[b0..b7, 0..0]` window: `8` (zero) for bit=0, `0..8` for bit=1.
    hi_idx: [[u8; 8]; 256],
    /// Set-bit count of each flag byte (`0..=8`).
    ones: [u8; 256],
}

static SCALAR_MERGE_LUT: ScalarMergeLut = {
    let mut lo_idx = [[0u8; 8]; 256];
    let mut hi_idx = [[8u8; 8]; 256];
    let mut ones = [0u8; 256];
    let mut f = 0usize;
    while f < 256 {
        let mut r0 = 0u8;
        let mut r1 = 0u8;
        let mut k = 0usize;
        while k < 8 {
            if ((f >> k) & 1) == 0 {
                lo_idx[f][k] = r0;
                hi_idx[f][k] = 8;
                r0 += 1;
            } else {
                lo_idx[f][k] = 8 + r1;
                hi_idx[f][k] = r1;
                r1 += 1;
            }
            k += 1;
        }
        ones[f] = r1;
        f += 1;
    }
    ScalarMergeLut {
        lo_idx,
        hi_idx,
        ones,
    }
};

#[inline(always)]
fn copy_window8(dst: &mut [u8], src: &[u8], pos: usize) {
    let rem = (src.len() - pos).min(8);
    dst[..rem].copy_from_slice(&src[pos..pos + rem]);
}

#[inline]
fn widen1_portable(o1: &[u8], out: &mut [u32]) -> u32 {
    let mut max_dist = 0u32;
    let (sc, sr) = o1.as_chunks::<8>();
    let (dc, dr) = out.as_chunks_mut::<8>();
    for (src8, dst8) in sc.iter().zip(dc.iter_mut()) {
        for k in 0..8 {
            let d = src8[k] as u32 + MIN_DIS as u32;
            dst8[k] = d;
            max_dist = max_dist.max(d);
        }
    }
    for (&b, slot) in sr.iter().zip(dr.iter_mut()) {
        let d = b as u32 + MIN_DIS as u32;
        *slot = d;
        max_dist = max_dist.max(d);
    }
    max_dist
}

#[inline]
fn widen2_portable(o2l: &[u8], o2h: &[u8], out: &mut [u32]) -> u32 {
    let mut max_dist = 0u32;
    let (cl, rl) = o2l.as_chunks::<8>();
    let (ch, rh) = o2h.as_chunks::<8>();
    let (dc, dr) = out.as_chunks_mut::<8>();
    for ((al, ah), dst8) in cl.iter().zip(ch.iter()).zip(dc.iter_mut()) {
        for k in 0..8 {
            let d = ((al[k] as u32) | ((ah[k] as u32) << 8)) + MIN_DIS as u32;
            dst8[k] = d;
            max_dist = max_dist.max(d);
        }
    }
    for ((&bl, &bh), slot) in rl.iter().zip(rh.iter()).zip(dr.iter_mut()) {
        let d = ((bl as u32) | ((bh as u32) << 8)) + MIN_DIS as u32;
        *slot = d;
        max_dist = max_dist.max(d);
    }
    max_dist
}

#[inline]
fn widen3_portable(l: &[u8], m: &[u8], h: &[u8], out: &mut [u32]) -> u32 {
    let mut max_dist = 0u32;
    let (cl, rl) = l.as_chunks::<8>();
    let (cm, rm) = m.as_chunks::<8>();
    let (ch, rh) = h.as_chunks::<8>();
    let (dc, dr) = out.as_chunks_mut::<8>();
    for (((al, am), ah), dst8) in cl.iter().zip(cm.iter()).zip(ch.iter()).zip(dc.iter_mut()) {
        for k in 0..8 {
            let d = ((al[k] as u32) | ((am[k] as u32) << 8) | ((ah[k] as u32) << 16))
                + MIN_DIS as u32;
            dst8[k] = d;
            max_dist = max_dist.max(d);
        }
    }
    for (((&bl, &bm), &bh), slot) in rl.iter().zip(rm.iter()).zip(rh.iter()).zip(dr.iter_mut()) {
        let d = ((bl as u32) | ((bm as u32) << 8) | ((bh as u32) << 16)) + MIN_DIS as u32;
        *slot = d;
        max_dist = max_dist.max(d);
    }
    max_dist
}

/// Fast portable (no `fearless_simd`) branchless offset-width merge using 256-entry LUT
/// and single-width widen fast paths. Always bit-for-bit identical to [`merge_offsets_scalar`].
#[allow(clippy::too_many_arguments)]
pub fn merge_offsets_portable_with_scratch(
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
    let out = &mut out[..off_cnt];

    // Pure single-width fast paths (no per-offset flag branching).
    if wide_cnt == 0 {
        return widen1_portable(o1, out);
    }
    if o1_cnt == 0 && o3_cnt == 0 {
        return widen2_portable(o2l, o2h, out);
    }
    if o1_cnt == 0 && o2_cnt == 0 {
        return widen3_portable(o3l, o3m, o3h, out);
    }

    // 1B + 2B fast path (single pass, zero tmp memory).
    if o3_cnt == 0 {
        let mut max_dist = 0u32;
        let mut i = 0usize;
        let mut i1 = 0usize;
        let mut i2 = 0usize;

        while i + 8 <= off_cnt && i1 + 8 <= o1_cnt && i2 + 8 <= o2_cnt {
            let f = f1[i >> 3] as usize;
            let ones = SCALAR_MERGE_LUT.ones[f] as usize;
            let lo_idx = &SCALAR_MERGE_LUT.lo_idx[f];
            let hi_idx = &SCALAR_MERGE_LUT.hi_idx[f];

            let mut w_lo = [0u8; 16];
            w_lo[..8].copy_from_slice(&o1[i1..i1 + 8]);
            w_lo[8..16].copy_from_slice(&o2l[i2..i2 + 8]);
            let mut w_hi = [0u8; 16];
            w_hi[..8].copy_from_slice(&o2h[i2..i2 + 8]);

            let dst8: &mut [u32; 8] = (&mut out[i..i + 8]).try_into().unwrap();
            for k in 0..8 {
                let lo = w_lo[(lo_idx[k] & 15) as usize] as u32;
                let hi = w_hi[(hi_idx[k] & 15) as usize] as u32;
                let d = (lo | (hi << 8)) + MIN_DIS as u32;
                dst8[k] = d;
                max_dist = max_dist.max(d);
            }
            i1 += 8 - ones;
            i2 += ones;
            i += 8;
        }

        while i + 8 <= off_cnt && i1 < o1_cnt && i2 < o2_cnt {
            let f = f1[i >> 3] as usize;
            let ones = SCALAR_MERGE_LUT.ones[f] as usize;
            let lo_idx = &SCALAR_MERGE_LUT.lo_idx[f];
            let hi_idx = &SCALAR_MERGE_LUT.hi_idx[f];

            let mut w_lo = [0u8; 16];
            copy_window8(&mut w_lo[..8], o1, i1);
            copy_window8(&mut w_lo[8..16], o2l, i2);
            let mut w_hi = [0u8; 16];
            copy_window8(&mut w_hi[..8], o2h, i2);

            let dst8: &mut [u32; 8] = (&mut out[i..i + 8]).try_into().unwrap();
            for k in 0..8 {
                let lo = w_lo[(lo_idx[k] & 15) as usize] as u32;
                let hi = w_hi[(hi_idx[k] & 15) as usize] as u32;
                let d = (lo | (hi << 8)) + MIN_DIS as u32;
                dst8[k] = d;
                max_dist = max_dist.max(d);
            }
            i1 += 8 - ones;
            i2 += ones;
            i += 8;
        }

        if i < off_cnt {
            if i1 == o1_cnt {
                max_dist = max_dist.max(widen2_portable(&o2l[i2..], &o2h[i2..], &mut out[i..]));
            } else if i2 == o2_cnt {
                max_dist = max_dist.max(widen1_portable(&o1[i1..], &mut out[i..]));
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

    // General 3-byte path (`o3_cnt > 0`).
    let (wl, wm, wh): (&[u8], &[u8], &[u8]) = if o2_cnt == 0 {
        (o3l, o3m, o3h)
    } else {
        let (tmp_l, rest) = tmp.split_at_mut(wide_cnt);
        let (tmp_m, rest) = rest.split_at_mut(wide_cnt);
        let tmp_h = &mut rest[..wide_cnt];

        let mut w = 0usize;
        let mut i2 = 0usize;
        let mut i3 = 0usize;

        while w + 8 <= wide_cnt && i2 + 8 <= o2_cnt && i3 + 8 <= o3_cnt {
            let f = f2[w >> 3] as usize;
            let ones = SCALAR_MERGE_LUT.ones[f] as usize;
            let lo_idx = &SCALAR_MERGE_LUT.lo_idx[f];
            let hi_idx = &SCALAR_MERGE_LUT.hi_idx[f];

            let mut w_l = [0u8; 16];
            w_l[..8].copy_from_slice(&o2l[i2..i2 + 8]);
            w_l[8..16].copy_from_slice(&o3l[i3..i3 + 8]);
            let mut w_m = [0u8; 16];
            w_m[..8].copy_from_slice(&o2h[i2..i2 + 8]);
            w_m[8..16].copy_from_slice(&o3m[i3..i3 + 8]);
            let mut w_h = [0u8; 16];
            w_h[..8].copy_from_slice(&o3h[i3..i3 + 8]);

            for k in 0..8 {
                let li = (lo_idx[k] & 15) as usize;
                let hi = (hi_idx[k] & 15) as usize;
                tmp_l[w + k] = w_l[li];
                tmp_m[w + k] = w_m[li];
                tmp_h[w + k] = w_h[hi];
            }
            i2 += 8 - ones;
            i3 += ones;
            w += 8;
        }

        while w + 8 <= wide_cnt && i2 < o2_cnt && i3 < o3_cnt {
            let f = f2[w >> 3] as usize;
            let ones = SCALAR_MERGE_LUT.ones[f] as usize;
            let lo_idx = &SCALAR_MERGE_LUT.lo_idx[f];
            let hi_idx = &SCALAR_MERGE_LUT.hi_idx[f];

            let mut w_l = [0u8; 16];
            copy_window8(&mut w_l[..8], o2l, i2);
            copy_window8(&mut w_l[8..16], o3l, i3);
            let mut w_m = [0u8; 16];
            copy_window8(&mut w_m[..8], o2h, i2);
            copy_window8(&mut w_m[8..16], o3m, i3);
            let mut w_h = [0u8; 16];
            copy_window8(&mut w_h[..8], o3h, i3);

            for k in 0..8 {
                let li = (lo_idx[k] & 15) as usize;
                let hi = (hi_idx[k] & 15) as usize;
                tmp_l[w + k] = w_l[li];
                tmp_m[w + k] = w_m[li];
                tmp_h[w + k] = w_h[hi];
            }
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
        return widen3_portable(wl, wm, wh, out);
    }

    let mut max_dist = 0u32;
    let mut i = 0usize;
    let mut i1 = 0usize;
    let mut iw = 0usize;

    while i + 8 <= off_cnt && i1 + 8 <= o1_cnt && iw + 8 <= wide_cnt {
        let f = f1[i >> 3] as usize;
        let ones = SCALAR_MERGE_LUT.ones[f] as usize;
        let lo_idx = &SCALAR_MERGE_LUT.lo_idx[f];
        let hi_idx = &SCALAR_MERGE_LUT.hi_idx[f];

        let mut w_l = [0u8; 16];
        w_l[..8].copy_from_slice(&o1[i1..i1 + 8]);
        w_l[8..16].copy_from_slice(&wl[iw..iw + 8]);
        let mut w_m = [0u8; 16];
        w_m[..8].copy_from_slice(&wm[iw..iw + 8]);
        let mut w_h = [0u8; 16];
        w_h[..8].copy_from_slice(&wh[iw..iw + 8]);

        let dst8: &mut [u32; 8] = (&mut out[i..i + 8]).try_into().unwrap();
        for k in 0..8 {
            let li = (lo_idx[k] & 15) as usize;
            let hi = (hi_idx[k] & 15) as usize;
            let d = ((w_l[li] as u32) | ((w_m[hi] as u32) << 8) | ((w_h[hi] as u32) << 16))
                + MIN_DIS as u32;
            dst8[k] = d;
            max_dist = max_dist.max(d);
        }
        i1 += 8 - ones;
        iw += ones;
        i += 8;
    }

    while i + 8 <= off_cnt && i1 < o1_cnt && iw < wide_cnt {
        let f = f1[i >> 3] as usize;
        let ones = SCALAR_MERGE_LUT.ones[f] as usize;
        let lo_idx = &SCALAR_MERGE_LUT.lo_idx[f];
        let hi_idx = &SCALAR_MERGE_LUT.hi_idx[f];

        let mut w_l = [0u8; 16];
        copy_window8(&mut w_l[..8], o1, i1);
        copy_window8(&mut w_l[8..16], wl, iw);
        let mut w_m = [0u8; 16];
        copy_window8(&mut w_m[..8], wm, iw);
        let mut w_h = [0u8; 16];
        copy_window8(&mut w_h[..8], wh, iw);

        let dst8: &mut [u32; 8] = (&mut out[i..i + 8]).try_into().unwrap();
        for k in 0..8 {
            let li = (lo_idx[k] & 15) as usize;
            let hi = (hi_idx[k] & 15) as usize;
            let d = ((w_l[li] as u32) | ((w_m[hi] as u32) << 8) | ((w_h[hi] as u32) << 16))
                + MIN_DIS as u32;
            dst8[k] = d;
            max_dist = max_dist.max(d);
        }
        i1 += 8 - ones;
        iw += ones;
        i += 8;
    }

    if i < off_cnt {
        if i1 == o1_cnt {
            max_dist =
                max_dist.max(widen3_portable(&wl[iw..], &wm[iw..], &wh[iw..], &mut out[i..]));
        } else if iw == wide_cnt {
            max_dist = max_dist.max(widen1_portable(&o1[i1..], &mut out[i..]));
        } else {
            while i < off_cnt {
                let b1 = (f1[i >> 3] >> (i & 7)) & 1;
                let v = if b1 == 0 {
                    let val = o1[i1] as u32;
                    i1 += 1;
                    val
                } else {
                    let val = (wl[iw] as u32) | ((wm[iw] as u32) << 8) | ((wh[iw] as u32) << 16);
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

/// Fast offset-width flag merge using reusable `tmp` scratch (`merge_tmp_len(o2.len() + o3.len())`
/// bytes required only when both `o2.len() > 0` and `o3.len() > 0`).
///
/// Dispatches once per block to runtime `fearless_simd` kernels when compiled with
/// `--features simd`, and otherwise uses [`merge_offsets_portable_with_scratch`].
#[inline]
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
    #[cfg(feature = "simd")]
    {
        crate::simd::merge_offsets_with_scratch(o1, o2l, o2h, o3l, o3m, o3h, f1, f2, tmp, out)
    }
    #[cfg(not(feature = "simd"))]
    {
        merge_offsets_portable_with_scratch(o1, o2l, o2h, o3l, o3m, o3h, f1, f2, tmp, out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn flags_validation_checks_padding_and_popcount() {
        assert!(flags_ok(&[], 0, 0));
        assert!(flags_ok(&[0b0000_0101], 3, 2));
        // Padding bit 3 set in 3-bit stream -> rejected
        assert!(!flags_ok(&[0b0000_1101], 3, 3));
        // Wrong popcount -> rejected
        assert!(!flags_ok(&[0b0000_0101], 3, 1));
        // Full 8 bits
        assert!(flags_ok(&[0xFF], 8, 8));
        // Multi-byte (> 8 bytes) exercising u64 word popcount loop
        assert!(flags_ok(&[0xAA; 10], 80, 40));
        assert!(!flags_ok(&[0xAA; 10], 79, 40)); // bit 79 is set in 0xAA (MSB=1)
    }

    #[test]
    fn merge_offsets_scalar_mixed_widths_and_partial_flag_byte() {
        // Sequence of 5 offsets:
        // 0: 1-byte (0x00 -> dist 32)
        // 1: 2-byte (0x0100 -> dist 288)
        // 2: 3-byte (0x010000 -> dist 65568)
        // 3: 1-byte (0xFF -> dist 287)
        // 4: 2-byte (0x1234 -> dist 4692)
        // f1 bits (LSB first): [0, 1, 1, 0, 1] = 0b0001_0110 = 0x16
        // f2 bits (LSB first): [0, 1, 0]       = 0b0000_0010 = 0x02
        let o1 = [0x00u8, 0xFF];
        let o2l = [0x00u8, 0x34];
        let o2h = [0x01u8, 0x12];
        let o3l = [0x00u8];
        let o3m = [0x00u8];
        let o3h = [0x01u8];
        let f1 = [0x16u8];
        let f2 = [0x02u8];
        assert!(flags_ok(&f1, 5, 3));
        assert!(flags_ok(&f2, 3, 1));

        let mut out = [0u32; 5];
        let max_d = merge_offsets_scalar(&o1, &o2l, &o2h, &o3l, &o3m, &o3h, &f1, &f2, &mut out);
        assert_eq!(out, [32, 288, 65_568, 287, 0x1234 + 32]);
        assert_eq!(max_d, 65_568);
    }

    struct OffsetPlanes {
        o1: alloc::vec::Vec<u8>,
        o2l: alloc::vec::Vec<u8>,
        o2h: alloc::vec::Vec<u8>,
        o3l: alloc::vec::Vec<u8>,
        o3m: alloc::vec::Vec<u8>,
        o3h: alloc::vec::Vec<u8>,
        f1: alloc::vec::Vec<u8>,
        f2: alloc::vec::Vec<u8>,
    }

    fn build_from_widths(widths: &[u8]) -> OffsetPlanes {
        use alloc::vec;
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
            let seed = (j.wrapping_mul(73).wrapping_add(19) ^ (j >> 2)) as u32;
            match w {
                1 => {
                    o1.push((seed & 0xFF) as u8);
                }
                2 => {
                    f1[j >> 3] |= 1 << (j & 7);
                    o2l.push((seed & 0xFF) as u8);
                    o2h.push(((seed >> 3).wrapping_add(1) & 0xFF) as u8);
                    w_idx += 1;
                }
                3 => {
                    f1[j >> 3] |= 1 << (j & 7);
                    f2[w_idx >> 3] |= 1 << (w_idx & 7);
                    o3l.push((seed & 0xFF) as u8);
                    o3m.push(((seed >> 2).wrapping_add(5) & 0xFF) as u8);
                    o3h.push(((seed >> 4).wrapping_add(1) & 0xFF) as u8);
                    w_idx += 1;
                }
                _ => unreachable!(),
            }
        }
        OffsetPlanes {
            o1,
            o2l,
            o2h,
            o3l,
            o3m,
            o3h,
            f1,
            f2,
        }
    }

    fn assert_merge_matches_oracle(widths: &[u8], label: &str) {
        use alloc::vec;
        let OffsetPlanes {
            o1,
            o2l,
            o2h,
            o3l,
            o3m,
            o3h,
            f1,
            f2,
        } = build_from_widths(widths);
        let off_cnt = widths.len();
        let wide_cnt = o2l.len() + o3l.len();

        let mut exp = vec![0xDEAD_BEEFu32; off_cnt];
        let mut got = vec![0xDEAD_BEEFu32; off_cnt];
        let mut port = vec![0xDEAD_BEEFu32; off_cnt];
        let mut tmp_fast = vec![0xA5u8; merge_tmp_len(wide_cnt)];
        let mut tmp_port = vec![0x5Au8; merge_tmp_len(wide_cnt)];

        let exp_max =
            merge_offsets_scalar_checked(&o1, &o2l, &o2h, &o3l, &o3m, &o3h, &f1, &f2, &mut exp);
        let got_max = merge_offsets_checked(
            &o1,
            &o2l,
            &o2h,
            &o3l,
            &o3m,
            &o3h,
            &f1,
            &f2,
            &mut tmp_fast,
            &mut got,
        );
        let port_max = merge_offsets_portable_with_scratch(
            &o1,
            &o2l,
            &o2h,
            &o3l,
            &o3m,
            &o3h,
            &f1,
            &f2,
            &mut tmp_port,
            &mut port,
        );

        assert_eq!(got_max, exp_max, "{label}: max mismatch (fast)");
        assert_eq!(got, exp, "{label}: offsets mismatch (fast)");
        assert_eq!(Ok(port_max), exp_max, "{label}: max mismatch (portable)");
        assert_eq!(port, exp, "{label}: offsets mismatch (portable)");
    }

    #[test]
    fn merge_offsets_matches_oracle_single_width_and_empty() {
        use alloc::vec;
        assert_merge_matches_oracle(&[], "empty");
        for &n in &[1usize, 2, 7, 8, 9, 15, 16, 17, 31, 32, 33, 65, 130] {
            assert_merge_matches_oracle(&vec![1u8; n], "1B-only");
            assert_merge_matches_oracle(&vec![2u8; n], "2B-only");
            assert_merge_matches_oracle(&vec![3u8; n], "3B-only");
        }
    }

    #[test]
    fn merge_offsets_matches_oracle_all_256_f1_patterns_and_tails() {
        use alloc::vec::Vec;

        // Every single 8-bit f1 pattern in 1B+2B, 1B+3B, and 1B+2B+3B, both standalone
        // and embedded inside longer multi-byte streams with all tail lengths 0..8.
        for f in 0u16..256 {
            let mut w12 = Vec::with_capacity(8);
            let mut w13 = Vec::with_capacity(8);
            let mut w123 = Vec::with_capacity(8);
            let mut toggle = false;
            for k in 0..8 {
                if ((f >> k) & 1) == 0 {
                    w12.push(1);
                    w13.push(1);
                    w123.push(1);
                } else {
                    w12.push(2);
                    w13.push(3);
                    w123.push(if toggle { 3 } else { 2 });
                    toggle = !toggle;
                }
            }
            assert_merge_matches_oracle(&w12, "single-byte 1B+2B");
            assert_merge_matches_oracle(&w13, "single-byte 1B+3B");
            assert_merge_matches_oracle(&w123, "single-byte 1B+2B+3B");
        }

        // All 256 patterns concatenated into one long stream + every partial final byte 0..8.
        let mut all_12 = Vec::new();
        let mut all_123 = Vec::new();
        let mut all_23 = Vec::new();
        for f in 0u16..256 {
            for k in 0..8 {
                let bit = ((f >> k) & 1) != 0;
                all_12.push(if bit { 2 } else { 1 });
                all_23.push(if bit { 3 } else { 2 });
                all_123.push(if !bit {
                    1
                } else if (f.wrapping_add(k as u16) & 1) == 0 {
                    2
                } else {
                    3
                });
            }
        }
        for rem in 0..8 {
            let cut = all_12.len() - rem;
            assert_merge_matches_oracle(&all_12[..cut], "all-256 1B+2B");
            assert_merge_matches_oracle(&all_23[..cut], "all-256 2B+3B");
            assert_merge_matches_oracle(&all_123[..cut], "all-256 1B+2B+3B");
        }
    }

    #[test]
    fn merge_offsets_matches_oracle_skewed_plane_exhaustion() {
        use alloc::vec;
        // Mirrors rep1m L13 (tiny o3_cnt = 1..=3 inside huge o2_cnt) and opposite skews
        // where one plane runs out early or has < 8 bytes total.
        for &(c1, c2, c3) in &[
            (1, 200, 0),
            (200, 1, 0),
            (3, 150, 1),
            (550, 1750, 1),
            (1, 1, 200),
            (200, 2, 1),
            (0, 180, 2),
            (7, 7, 7),
            (8, 8, 8),
            (9, 9, 9),
        ] {
            // Front-loaded skew
            let mut front = vec![];
            front.extend(core::iter::repeat_n(1u8, c1));
            front.extend(core::iter::repeat_n(2u8, c2));
            front.extend(core::iter::repeat_n(3u8, c3));
            assert_merge_matches_oracle(&front, "skew-front");

            // Back-loaded skew
            let mut back = front.clone();
            back.reverse();
            assert_merge_matches_oracle(&back, "skew-back");

            // Rare elements placed near the middle
            let mut mid = vec![];
            let mut r1 = c1;
            let mut r2 = c2;
            let mut r3 = c3;
            let mut step = 0usize;
            while r1 + r2 + r3 > 0 {
                if r1 > 0 && (step.is_multiple_of(3) || (r2 == 0 && r3 == 0)) {
                    mid.push(1);
                    r1 -= 1;
                } else if r2 > 0 && (step % 3 == 1 || r3 == 0) {
                    mid.push(2);
                    r2 -= 1;
                } else if r3 > 0 {
                    mid.push(3);
                    r3 -= 1;
                }
                step += 1;
            }
            assert_merge_matches_oracle(&mid, "skew-interleaved");
        }
    }

    #[test]
    fn merge_offsets_checked_rejects_malformed_inputs_identically_to_scalar() {
        let o1 = [0x10u8, 0x20];
        let o2l = [0x01u8, 0x02];
        let o2h = [0x03u8, 0x04];
        let o3l = [0x05u8];
        let o3m = [0x06u8];
        let o3h = [0x07u8];
        let f1_ok = [0b0001_0110u8]; // 5 bits, 3 ones
        let f2_ok = [0b0000_0010u8]; // 3 bits, 1 one
        let mut tmp = [0u8; 32];

        let mut check_case = |o1: &[u8],
                              o2l: &[u8],
                              o2h: &[u8],
                              o3l: &[u8],
                              o3m: &[u8],
                              o3h: &[u8],
                              f1: &[u8],
                              f2: &[u8],
                              out_len: usize,
                              label: &str| {
            let mut out_a = alloc::vec![0u32; out_len];
            let mut out_b = alloc::vec![0u32; out_len];
            let res_scalar =
                merge_offsets_scalar_checked(o1, o2l, o2h, o3l, o3m, o3h, f1, f2, &mut out_a);
            let res_fast = merge_offsets_checked(
                o1,
                o2l,
                o2h,
                o3l,
                o3m,
                o3h,
                f1,
                f2,
                &mut tmp,
                &mut out_b,
            );
            assert!(res_scalar.is_err(), "{label}: expected error");
            assert_eq!(res_fast, res_scalar, "{label}: error mismatch");
        };

        // Wrong f1 popcount
        check_case(&o1, &o2l, &o2h, &o3l, &o3m, &o3h, &[0b0001_0100], &f2_ok, 5, "f1 popcnt");
        // Non-zero trailing padding bit in f1 (bit 5 set for 5-bit stream)
        check_case(&o1, &o2l, &o2h, &o3l, &o3m, &o3h, &[0b0011_0110], &f2_ok, 5, "f1 padding");
        // Wrong f2 popcount
        check_case(&o1, &o2l, &o2h, &o3l, &o3m, &o3h, &f1_ok, &[0b0000_0011], 5, "f2 popcnt");
        // Non-zero trailing padding bit in f2 (bit 3 set for 3-bit stream)
        check_case(&o1, &o2l, &o2h, &o3l, &o3m, &o3h, &f1_ok, &[0b0000_1010], 5, "f2 padding");
        // Short f1
        check_case(&o1, &o2l, &o2h, &o3l, &o3m, &o3h, &[], &f2_ok, 5, "short f1");
        // Short f2
        check_case(&o1, &o2l, &o2h, &o3l, &o3m, &o3h, &f1_ok, &[], 5, "short f2");
        // Mismatched o2h plane length
        check_case(&o1, &o2l, &o2h[..1], &o3l, &o3m, &o3h, &f1_ok, &f2_ok, 5, "short o2h");
        // Mismatched o3m plane length
        check_case(&o1, &o2l, &o2h, &o3l, &[], &o3h, &f1_ok, &f2_ok, 5, "short o3m");
        // Mismatched o3h plane length
        check_case(&o1, &o2l, &o2h, &o3l, &o3m, &[], &f1_ok, &f2_ok, 5, "short o3h");
        // Output buffer too small
        check_case(&o1, &o2l, &o2h, &o3l, &o3m, &o3h, &f1_ok, &f2_ok, 4, "short out");
        // 1B-only with non-zero f1 flag bit must be rejected!
        check_case(&o1, &[], &[], &[], &[], &[], &[0b0000_0001], &[], 2, "1B-only nonzero f1");
    }
}
