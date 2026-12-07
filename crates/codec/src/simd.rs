//! Safe `fearless_simd` kernels (`#![forbid(unsafe_code)]`, `#![no_std]` compatible).
//!
//! Runtime ISA dispatch happens ONCE at the encoder entry point via
//! `fearless_simd::dispatch!`, never per row or per candidate.

use fearless_simd::{prelude::*, u8x32, u32x8};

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
}
