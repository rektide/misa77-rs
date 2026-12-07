//! Match-copy primitives under `#![forbid(unsafe_code)]`.

/// Copy `len` bytes from `dst[out - dist ..]` to `dst[out .. out + len]` when
/// `dist >= len` (strictly non-overlapping, as guaranteed by light and entropy).
#[inline(always)]
pub(crate) fn copy_match_non_overlapping(dst: &mut [u8], out: usize, dist: usize, len: usize) {
    debug_assert!(dist >= len);
    debug_assert!(dist <= out);
    debug_assert!(out + len <= dst.len());
    let src_start = out - dist;
    dst.copy_within(src_start..src_start + len, out);
}

/// Forward-expanding match copy allowing `len > dist` (required by heavy format).
///
/// Semantically identical to `for i in 0..len { dst[out + i] = dst[out + i - dist]; }`,
/// using chunked `copy_within` of at most `dist` bytes per step.
#[allow(dead_code)]
#[inline]
pub(crate) fn copy_match_overlap(dst: &mut [u8], mut out: usize, dist: usize, mut len: usize) {
    debug_assert!(dist > 0 && dist <= out);
    debug_assert!(out + len <= dst.len());
    while len > 0 {
        let chunk = len.min(dist);
        let src_start = out - dist;
        dst.copy_within(src_start..src_start + chunk, out);
        out += chunk;
        len -= chunk;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn overlap_copy_matches_bytewise_oracle() {
        for dist in [1usize, 2, 3, 7, 33, 64] {
            for len in [1usize, 4, 15, 32, 64, 128, 200] {
                let mut a = [0u8; 300];
                let mut b = [0u8; 300];
                for i in 0..80 {
                    let v = (i as u8).wrapping_mul(37).wrapping_add(11);
                    a[i] = v;
                    b[i] = v;
                }
                let out = 80;
                for i in 0..len {
                    a[out + i] = a[out + i - dist];
                }
                copy_match_overlap(&mut b, out, dist, len);
                assert_eq!(a, b, "dist={dist} len={len}");
            }
        }
    }
}
