//! Offset-width flag validation and multi-plane offset merging for the Entropy format.

use crate::{
    codebook::ENTROPY_FIRST_NEW,
    entropy::MIN_DIS,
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
    let mut total = 0usize;
    let mut i = 0usize;
    while i + 8 <= flags.len() {
        let word = u64::from_le_bytes([
            flags[i],
            flags[i + 1],
            flags[i + 2],
            flags[i + 3],
            flags[i + 4],
            flags[i + 5],
            flags[i + 6],
            flags[i + 7],
        ]);
        total += word.count_ones() as usize;
        i += 8;
    }
    for &b in &flags[i..] {
        total += b.count_ones() as usize;
    }
    total == ones
}

/// Count commands of kind `N` (`cmd >= ENTROPY_FIRST_NEW`) in `cmds`.
#[must_use]
pub fn count_new_commands(cmds: &[u8]) -> usize {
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
}
