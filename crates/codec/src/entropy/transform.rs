//! SUB literal residual reconstruction and DELTA cell restoration for the Entropy format.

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

#[cfg(test)]
mod tests {
    use alloc::{vec, vec::Vec};

    use super::*;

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
}
