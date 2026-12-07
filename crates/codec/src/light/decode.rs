//! Light format decoder (exact scalar semantic oracle + stream inspection).

use crate::{
    copy::copy_match_non_overlapping,
    error::{CorruptKind, Error},
    wire::{Format, HEADER_SIZE, Header, LIGHT_SMALL_LIM},
};

/// Minimum distance encoded by light offset `0`.
pub const MIN_DIS: usize = 33;
/// Maximum distance encoded by light offset `65535`.
pub const MAX_DIS: usize = 65_568;
/// Minimum match length (`low5 = 1`).
pub const MIN_MATCH_LEN: usize = 4;
/// Maximum match length (`low5 = 29`).
pub const MAX_MATCH_LEN: usize = 32;
/// Minimum raw trailing literal suffix length.
pub const LITERAL_SUFFIX_MIN: usize = 32;

/// Non-timed structural statistics for a valid Light stream (`misa77 inspect`).
#[derive(Copy, Clone, Debug, Default, Eq, PartialEq)]
pub struct LightStats {
    pub uncompressed_len: usize,
    pub compressed_len: usize,
    pub is_small: bool,
    pub suffix_len: usize,
    pub sequences: u64,
    pub extended_literal_sequences: u64,
    pub total_seq_literals: u64,
    pub total_match_bytes: u64,
    pub min_distance: usize,
    pub max_distance: usize,
    pub control_bytes: usize,
    pub literal_bytes: usize,
}

/// Decode a complete Light stream (`flags = 0x00`) into `dst`, returning the
/// exact number of bytes written (`header.uncompressed_len`).
///
/// Zero heap allocation (`#![no_std]` compatible).
pub fn decode_into(src: &[u8], dst: &mut [u8]) -> Result<usize, Error> {
    decode_scalar(src, dst)
}

/// Exact scalar semantic oracle for Light decoding.
///
/// Kept permanently as the reference specification for differential testing
/// against future fixed-width/batched fast paths.
pub fn decode_scalar(src: &[u8], dst: &mut [u8]) -> Result<usize, Error> {
    crate::zone!("light.decode");
    let hdr = Header::parse(src)?;
    if hdr.format != Format::Light {
        return Err(Error::InvalidFlags(hdr.format.flags()));
    }
    decode_scalar_with_header(src, dst, hdr)
}

pub(crate) fn decode_scalar_with_header(
    src: &[u8],
    dst: &mut [u8],
    hdr: Header,
) -> Result<usize, Error> {
    let n = hdr.uncompressed_len_usize()?;
    if dst.len() < n {
        return Err(Error::OutputBufferTooSmall {
            needed: n,
            available: dst.len(),
        });
    }

    if hdr.uncompressed_len <= LIGHT_SMALL_LIM {
        let needed = HEADER_SIZE + n;
        if src.len() < needed {
            return Err(Error::InputTooShort {
                needed,
                actual: src.len(),
            });
        }
        if src.len() > needed {
            return Err(Error::TrailingInput {
                consumed: needed,
                total: src.len(),
            });
        }
        dst[..n].copy_from_slice(&src[HEADER_SIZE..needed]);
        return Ok(n);
    }

    if src.len() < 16 {
        return Err(Error::InputTooShort {
            needed: 16,
            actual: src.len(),
        });
    }

    let suffix_u64 = u64::from_le_bytes([
        src[8], src[9], src[10], src[11], src[12], src[13], src[14], src[15],
    ]);
    let payload_len = (src.len() - 16) as u64;
    if suffix_u64 < LITERAL_SUFFIX_MIN as u64
        || suffix_u64 > hdr.uncompressed_len
        || suffix_u64 > payload_len
    {
        return Err(Error::Corrupt(CorruptKind::InvalidSuffixLength));
    }
    let suffix_len = suffix_u64 as usize;
    let loop_limit = n - suffix_len;

    let mut front = 16usize;
    let mut back = src.len() - suffix_len;
    let mut out = 0usize;

    {
        crate::zone!("light.decode.sequences");
        while front < back {
            if back - front < 3 {
                return Err(Error::Corrupt(CorruptKind::CursorOverlap));
            }
            let token = src[front];
            let raw_lit = (token >> 5) as usize;
            let raw_match = (token & 0x1F) as usize;
            if raw_match == 0 || raw_match > (MAX_MATCH_LEN - MIN_MATCH_LEN + 1) {
                return Err(Error::Corrupt(CorruptKind::InvalidMatchLength));
            }
            let match_len = raw_match + (MIN_MATCH_LEN - 1);
            let offset = u16::from_le_bytes([src[front + 1], src[front + 2]]) as usize;
            let dist = MIN_DIS + offset;
            front += 3;

            let mut lit_len = raw_lit;
            if raw_lit == 7 {
                loop {
                    if front >= back {
                        return Err(Error::Corrupt(CorruptKind::CursorOverlap));
                    }
                    let ext = src[front] as usize;
                    front += 1;
                    lit_len = lit_len
                        .checked_add(ext)
                        .ok_or(Error::Corrupt(CorruptKind::CursorOverlap))?;
                    if ext < 255 {
                        break;
                    }
                }
            }

            if lit_len > back - front {
                return Err(Error::Corrupt(CorruptKind::CursorOverlap));
            }

            let after_lit = out
                .checked_add(lit_len)
                .ok_or(Error::Corrupt(CorruptKind::TokenPastSuffixBoundary))?;
            let after_match = after_lit
                .checked_add(match_len)
                .ok_or(Error::Corrupt(CorruptKind::TokenPastSuffixBoundary))?;
            if after_match > loop_limit {
                return Err(Error::Corrupt(CorruptKind::TokenPastSuffixBoundary));
            }

            back -= lit_len;
            if lit_len > 0 {
                dst[out..after_lit].copy_from_slice(&src[back..back + lit_len]);
            }
            out = after_lit;

            if dist > out {
                return Err(Error::Corrupt(CorruptKind::DistanceOutOfBounds));
            }
            copy_match_non_overlapping(dst, out, dist, match_len);
            out = after_match;
        }
    }

    if out != loop_limit {
        return Err(Error::Corrupt(CorruptKind::OutputSizeMismatch));
    }

    {
        crate::zone!("light.decode.suffix");
        dst[loop_limit..n].copy_from_slice(&src[src.len() - suffix_len..]);
    }
    Ok(n)
}

/// Walk a Light stream without writing output bytes to collect shape statistics
/// for profiling attribution (tokens/KiB, mean literal/match lengths, distances).
pub fn inspect_stream(src: &[u8]) -> Result<LightStats, Error> {
    let hdr = Header::parse(src)?;
    if hdr.format != Format::Light {
        return Err(Error::InvalidFlags(hdr.format.flags()));
    }
    let n = hdr.uncompressed_len_usize()?;
    if hdr.uncompressed_len <= LIGHT_SMALL_LIM {
        let needed = HEADER_SIZE + n;
        if src.len() < needed {
            return Err(Error::InputTooShort {
                needed,
                actual: src.len(),
            });
        }
        if src.len() > needed {
            return Err(Error::TrailingInput {
                consumed: needed,
                total: src.len(),
            });
        }
        return Ok(LightStats {
            uncompressed_len: n,
            compressed_len: src.len(),
            is_small: true,
            suffix_len: n,
            ..LightStats::default()
        });
    }
    if src.len() < 16 {
        return Err(Error::InputTooShort {
            needed: 16,
            actual: src.len(),
        });
    }
    let suffix_u64 = u64::from_le_bytes([
        src[8], src[9], src[10], src[11], src[12], src[13], src[14], src[15],
    ]);
    let payload_len = (src.len() - 16) as u64;
    if suffix_u64 < LITERAL_SUFFIX_MIN as u64
        || suffix_u64 > hdr.uncompressed_len
        || suffix_u64 > payload_len
    {
        return Err(Error::Corrupt(CorruptKind::InvalidSuffixLength));
    }
    let suffix_len = suffix_u64 as usize;
    let loop_limit = n - suffix_len;

    let mut front = 16usize;
    let mut back = src.len() - suffix_len;
    let mut out = 0usize;

    let mut stats = LightStats {
        uncompressed_len: n,
        compressed_len: src.len(),
        is_small: false,
        suffix_len,
        min_distance: usize::MAX,
        max_distance: 0,
        ..LightStats::default()
    };

    while front < back {
        if back - front < 3 {
            return Err(Error::Corrupt(CorruptKind::CursorOverlap));
        }
        let token = src[front];
        let raw_lit = (token >> 5) as usize;
        let raw_match = (token & 0x1F) as usize;
        if raw_match == 0 || raw_match > (MAX_MATCH_LEN - MIN_MATCH_LEN + 1) {
            return Err(Error::Corrupt(CorruptKind::InvalidMatchLength));
        }
        let match_len = raw_match + (MIN_MATCH_LEN - 1);
        let offset = u16::from_le_bytes([src[front + 1], src[front + 2]]) as usize;
        let dist = MIN_DIS + offset;
        front += 3;

        let mut lit_len = raw_lit;
        if raw_lit == 7 {
            stats.extended_literal_sequences += 1;
            loop {
                if front >= back {
                    return Err(Error::Corrupt(CorruptKind::CursorOverlap));
                }
                let ext = src[front] as usize;
                front += 1;
                lit_len = lit_len
                    .checked_add(ext)
                    .ok_or(Error::Corrupt(CorruptKind::CursorOverlap))?;
                if ext < 255 {
                    break;
                }
            }
        }
        if lit_len > back - front {
            return Err(Error::Corrupt(CorruptKind::CursorOverlap));
        }
        let after_lit = out
            .checked_add(lit_len)
            .ok_or(Error::Corrupt(CorruptKind::TokenPastSuffixBoundary))?;
        let after_match = after_lit
            .checked_add(match_len)
            .ok_or(Error::Corrupt(CorruptKind::TokenPastSuffixBoundary))?;
        if after_match > loop_limit {
            return Err(Error::Corrupt(CorruptKind::TokenPastSuffixBoundary));
        }
        back -= lit_len;
        out = after_lit;
        if dist > out {
            return Err(Error::Corrupt(CorruptKind::DistanceOutOfBounds));
        }
        out = after_match;

        stats.sequences += 1;
        stats.total_seq_literals += lit_len as u64;
        stats.total_match_bytes += match_len as u64;
        if dist < stats.min_distance {
            stats.min_distance = dist;
        }
        if dist > stats.max_distance {
            stats.max_distance = dist;
        }
    }

    if out != loop_limit {
        return Err(Error::Corrupt(CorruptKind::OutputSizeMismatch));
    }
    if stats.sequences == 0 {
        stats.min_distance = 0;
    }
    stats.control_bytes = front - 16;
    stats.literal_bytes = (src.len() - suffix_len) - back;
    Ok(stats)
}

#[cfg(test)]
mod tests {
    use alloc::{vec, vec::Vec};

    use super::*;
    use crate::fixtures;

    fn build_light_stream(
        n: usize,
        seqs: &[(&[u8], usize, usize)], // (literals, dist, match_len)
        suffix: &[u8],
    ) -> Vec<u8> {
        let hdr = Header {
            uncompressed_len: n as u64,
            format: Format::Light,
        };
        let mut out = Vec::new();
        out.extend_from_slice(&hdr.to_bytes());
        if n <= LIGHT_SMALL_LIM as usize {
            out.extend_from_slice(suffix);
            return out;
        }
        out.extend_from_slice(&(suffix.len() as u64).to_le_bytes());
        for &(lits, dist, mlen) in seqs {
            let raw_lit = lits.len().min(7) as u8;
            let raw_match = (mlen - 3) as u8;
            out.push((raw_lit << 5) | raw_match);
            out.extend_from_slice(&((dist - MIN_DIS) as u16).to_le_bytes());
            if lits.len() >= 7 {
                let mut rem = lits.len() - 7;
                while rem >= 255 {
                    out.push(255);
                    rem -= 255;
                }
                out.push(rem as u8);
            }
        }
        // Literal runs in reverse sequence order; bytes within each run stay forward.
        for &(lits, _, _) in seqs.iter().rev() {
            out.extend_from_slice(lits);
        }
        out.extend_from_slice(suffix);
        out
    }

    #[test]
    fn decode_worked_ramp256_l3_example() {
        let stream = fixtures::worked_ramp256_l3_raw();
        let expected = fixtures::ramp256();
        let mut dst = vec![0u8; expected.len()];
        let written = decode_into(&stream, &mut dst).unwrap();
        assert_eq!(written, 256);
        assert_eq!(dst, expected);

        let stats = inspect_stream(&stream).unwrap();
        assert_eq!(stats.sequences, 5);
        assert_eq!(stats.extended_literal_sequences, 1);
        assert_eq!(stats.total_seq_literals, 64);
        assert_eq!(stats.total_match_bytes, 160);
        assert_eq!(stats.suffix_len, 32);
        assert_eq!(stats.min_distance, 64);
        assert_eq!(stats.max_distance, 128);
        assert_eq!(stats.control_bytes, 16);
        assert_eq!(stats.literal_bytes, 64);
    }

    #[test]
    fn decode_small_and_all_suffix_boundaries() {
        // n = 0
        let s0 = build_light_stream(0, &[], &[]);
        let mut d0 = [];
        assert_eq!(decode_into(&s0, &mut d0), Ok(0));

        // n = 32 (max small mode)
        let p32: Vec<u8> = (0..32).collect();
        let s32 = build_light_stream(32, &[], &p32);
        let mut d32 = vec![0u8; 32];
        assert_eq!(decode_into(&s32, &mut d32), Ok(32));
        assert_eq!(d32, p32);

        // n = 33 (min non-small, all suffix, zero sequences)
        let p33: Vec<u8> = (0..33).collect();
        let s33 = build_light_stream(33, &[], &p33);
        let mut d33 = vec![0u8; 33];
        assert_eq!(decode_into(&s33, &mut d33), Ok(33));
        assert_eq!(d33, p33);
    }

    #[test]
    fn decode_exact_255_extended_literal_and_min_max_distances() {
        // Extended literal of exact 7 + 255 = 262 bytes (exercises trailing 0x00 varint byte).
        let lits: Vec<u8> = (0..262).map(|i| (i % 251) as u8).collect();
        let suffix: Vec<u8> = (0..32).map(|i| 0xA0 + i).collect();
        let n = 262 + 4 + 32;
        let stream = build_light_stream(n, &[(&lits, MIN_DIS, MIN_MATCH_LEN)], &suffix);
        let mut dst = vec![0u8; n];
        assert_eq!(decode_into(&stream, &mut dst), Ok(n));
        assert_eq!(&dst[..262], &lits[..]);
        assert_eq!(&dst[262..266], &lits[262 - MIN_DIS..262 - MIN_DIS + 4]);
        assert_eq!(&dst[266..], &suffix[..]);

        // Max distance = 65568
        let big_lits: Vec<u8> = (0..MAX_DIS).map(|i| (i.wrapping_mul(13) & 0xff) as u8).collect();
        let n2 = MAX_DIS + MAX_MATCH_LEN + 32;
        let stream2 = build_light_stream(n2, &[(&big_lits, MAX_DIS, MAX_MATCH_LEN)], &suffix);
        let mut dst2 = vec![0u8; n2];
        assert_eq!(decode_into(&stream2, &mut dst2), Ok(n2));
        assert_eq!(&dst2[MAX_DIS..MAX_DIS + MAX_MATCH_LEN], &big_lits[..MAX_MATCH_LEN]);
    }

    #[test]
    fn reject_malformed_light_streams() {
        // Trailing bytes in small mode
        let mut s = build_light_stream(4, &[], b"abcd");
        s.push(0);
        assert_eq!(
            decode_into(&s, &mut [0u8; 4]),
            Err(Error::TrailingInput {
                consumed: 12,
                total: 13
            })
        );

        // Suffix length < 32
        let mut bad_suf = build_light_stream(64, &[], &[0u8; 64]);
        bad_suf[8..16].copy_from_slice(&31u64.to_le_bytes());
        assert_eq!(
            decode_into(&bad_suf, &mut [0u8; 64]),
            Err(Error::Corrupt(CorruptKind::InvalidSuffixLength))
        );

        // Invalid match length low5 == 0 and low5 == 30
        for bad_low5 in [0u8, 30, 31] {
            let mut st = fixtures::worked_ramp256_l3_raw();
            st[16] = (st[16] & 0xE0) | bad_low5;
            assert_eq!(
                decode_into(&st, &mut [0u8; 256]),
                Err(Error::Corrupt(CorruptKind::InvalidMatchLength))
            );
        }

        // Distance before output start
        let mut bad_dist = fixtures::worked_ramp256_l3_raw();
        // Token 1 outputs 64 literals; set distance = 33 + 64 = 97 > 64.
        bad_dist[17..19].copy_from_slice(&64u16.to_le_bytes());
        assert_eq!(
            decode_into(&bad_dist, &mut [0u8; 256]),
            Err(Error::Corrupt(CorruptKind::DistanceOutOfBounds))
        );

        // Truncated varint / crossed cursors
        let mut trunc = fixtures::worked_ramp256_l3_raw();
        trunc[19] = 255; // causes varint to keep reading into literals/controls
        assert!(matches!(
            decode_into(&trunc, &mut [0u8; 256]),
            Err(Error::Corrupt(_))
        ));

        // Output buffer too small
        let st = fixtures::worked_ramp256_l3_raw();
        assert_eq!(
            decode_into(&st, &mut [0u8; 255]),
            Err(Error::OutputBufferTooSmall {
                needed: 256,
                available: 255
            })
        );
    }
}
