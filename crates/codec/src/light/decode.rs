//! Light format decoder (safe fast path, exact scalar semantic oracle, and stream inspection).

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

const DEC_LITERAL_COPY: usize = 16;
const VECTOR_WIDTH: usize = 32;
const RED_SLACK: usize = 8;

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
    decode_fast(src, dst)
}

#[inline(always)]
fn copy16(src: &[u8], s_off: usize, dst: &mut [u8], d_off: usize) {
    let chunk: [u8; 16] = src[s_off..s_off + 16].try_into().unwrap();
    dst[d_off..d_off + 16].copy_from_slice(&chunk);
}

#[inline(always)]
fn copy32(src: &[u8], s_off: usize, dst: &mut [u8], d_off: usize) {
    let chunk: [u8; 32] = src[s_off..s_off + 32].try_into().unwrap();
    dst[d_off..d_off + 32].copy_from_slice(&chunk);
}

#[inline(always)]
fn copy_match32(dst: &mut [u8], out: usize, dist: usize) {
    let src_start = out - dist;
    let chunk: [u8; 32] = dst[src_start..src_start + 32].try_into().unwrap();
    dst[out..out + 32].copy_from_slice(&chunk);
}

#[inline(always)]
fn copy_literals_fast(src: &[u8], back: usize, dst: &mut [u8], out: usize, lit_len: usize) {
    if lit_len <= DEC_LITERAL_COPY {
        copy16(src, back, dst, out);
    } else if lit_len <= VECTOR_WIDTH {
        copy32(src, back, dst, out);
    } else {
        dst[out..out + lit_len].copy_from_slice(&src[back..back + lit_len]);
    }
}

#[inline(always)]
fn guarded_step(
    src: &[u8],
    dst: &mut [u8],
    front: &mut usize,
    back: &mut usize,
    out: &mut usize,
    loop_limit: usize,
) -> Result<(), Error> {
    if *back - *front < 3 {
        return Err(Error::Corrupt(CorruptKind::CursorOverlap));
    }
    let token = src[*front];
    let raw_lit = (token >> 5) as usize;
    let rm1 = (token & 0x1F).wrapping_sub(1);
    if rm1 >= (MAX_MATCH_LEN - MIN_MATCH_LEN + 1) as u8 {
        return Err(Error::Corrupt(CorruptKind::InvalidMatchLength));
    }
    let match_len = rm1 as usize + MIN_MATCH_LEN;
    let offset = u16::from_le_bytes([src[*front + 1], src[*front + 2]]) as usize;
    let dist = MIN_DIS + offset;
    *front += 3;

    let mut lit_len = raw_lit;
    if raw_lit == 7 {
        loop {
            if *front >= *back {
                return Err(Error::Corrupt(CorruptKind::CursorOverlap));
            }
            let ext = src[*front] as usize;
            *front += 1;
            lit_len = lit_len
                .checked_add(ext)
                .ok_or(Error::Corrupt(CorruptKind::CursorOverlap))?;
            if ext < 255 {
                break;
            }
        }
    }

    if lit_len > *back - *front {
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

    *back -= lit_len;
    copy_literals_fast(src, *back, dst, *out, lit_len);
    *out = after_lit;

    if dist > *out {
        return Err(Error::Corrupt(CorruptKind::DistanceOutOfBounds));
    }
    copy_match32(dst, *out, dist);
    *out = after_match;
    Ok(())
}

#[cold]
#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn fast_loop_extended_step(
    src: &[u8],
    dst: &mut [u8],
    mut front: usize,
    mut back: usize,
    mut out: usize,
    loop_limit: usize,
    dist: usize,
    match_len: usize,
) -> Result<(usize, usize, usize), Error> {
    let mut lit_len = 7usize;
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
    copy_literals_fast(src, back, dst, out, lit_len);
    out = after_lit;
    copy_match32(dst, out, dist);
    out = after_match;
    Ok((front, back, out))
}

#[inline(never)]
fn decode_fast_main_loop(
    src: &[u8],
    dst: &mut [u8],
    mut front: usize,
    mut back: usize,
    mut out: usize,
    loop_limit: usize,
    red: usize,
) -> Result<(usize, usize, usize), Error> {
    let Some(dst_red) = dst.len().checked_sub(RED_SLACK + LITERAL_SUFFIX_MIN) else {
        return Ok((front, back, out));
    };
    let red = red.min(dst_red);
    while front < back && out < red {
        let ctrl: [u8; 3] = src[front..front + 3].try_into().unwrap();
        let token = ctrl[0];
        let raw_lit = (token >> 5) as usize;
        let rm1 = (token & 0x1F).wrapping_sub(1);
        if rm1 >= (MAX_MATCH_LEN - MIN_MATCH_LEN + 1) as u8 {
            return Err(Error::Corrupt(CorruptKind::InvalidMatchLength));
        }
        let match_len = rm1 as usize + MIN_MATCH_LEN;
        let dist = MIN_DIS + u16::from_le_bytes([ctrl[1], ctrl[2]]) as usize;
        front += 3;

        if raw_lit == 7 {
            let (nf, nb, no) = fast_loop_extended_step(
                src, dst, front, back, out, loop_limit, dist, match_len,
            )?;
            front = nf;
            back = nb;
            out = no;
            continue;
        }

        back -= raw_lit;
        copy16(src, back, dst, out);
        out += raw_lit;

        copy_match32(dst, out, dist);
        out += match_len;
    }
    Ok((front, back, out))
}
/// Safe fixed-width fast decoder for Light streams (`#![forbid(unsafe_code)]`).
///
/// Uses a guarded prefix (first `MAX_DIS = 65_568` bytes), a tight
/// fixed-width `[u8; 16]` literal / `[u8; 32]` match hot loop up to
/// `loop_limit - 8`, and a guarded tail, while preserving exact validation
/// equivalence with [`decode_scalar`].
pub fn decode_fast(src: &[u8], dst: &mut [u8]) -> Result<usize, Error> {
    crate::zone!("light.decode");
    let hdr = Header::parse(src)?;
    if hdr.format != Format::Light {
        return Err(Error::InvalidFlags(hdr.format.flags()));
    }
    decode_fast_with_header(src, dst, hdr)
}

pub(crate) fn decode_fast_with_header(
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
    let dst = &mut dst[..n];

    let mut front = 16usize;
    let mut back = src.len() - suffix_len;
    let mut out = 0usize;

    {
        crate::zone!("light.decode.sequences");
        let prefix_end = MAX_DIS.min(loop_limit);
        while front < back && out < prefix_end {
            guarded_step(src, dst, &mut front, &mut back, &mut out, loop_limit)?;
        }

        if dst.len() >= RED_SLACK + LITERAL_SUFFIX_MIN && out >= MAX_DIS {
            let red = loop_limit
                .saturating_sub(RED_SLACK)
                .min(dst.len() - (RED_SLACK + LITERAL_SUFFIX_MIN));
            if front < back && out < red {
                (front, back, out) =
                    decode_fast_main_loop(src, dst, front, back, out, loop_limit, red)?;
            }
        }

        while front < back {
            guarded_step(src, dst, &mut front, &mut back, &mut out, loop_limit)?;
        }
    }

    if front != back {
        return Err(Error::Corrupt(CorruptKind::CursorOverlap));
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

    fn assert_fast_matches_scalar(stream: &[u8], dst_len: usize) {
        let mut dst_fast = vec![0xA5u8; dst_len];
        let mut dst_scalar = vec![0xA5u8; dst_len];
        let r_fast = decode_fast(stream, &mut dst_fast);
        let r_scalar = decode_scalar(stream, &mut dst_scalar);
        assert_eq!(
            r_fast.is_ok(),
            r_scalar.is_ok(),
            "accept/reject mismatch: fast={r_fast:?} scalar={r_scalar:?}"
        );
        if let (Ok(nf), Ok(ns)) = (r_fast, r_scalar) {
            assert_eq!(nf, ns);
            assert_eq!(dst_fast[..nf], dst_scalar[..ns]);
        }
    }

    #[test]
    fn fast_matches_scalar_across_prefix_main_and_tail() {
        // Construct a stream > MAX_DIS (65_568) that exercises:
        // - prefix loop (< 65_568)
        // - fast main loop (lit_len 0..=6, extended literals 7, 16, 17, 32, 33, 262, matches 4..=32)
        // - distances MIN_DIS (33), 64, 4096, MAX_DIS (65_568)
        // - guarded tail (within RED_SLACK=8 of loop_limit)
        // - exact 32-byte suffix and exact-sized dst buffer
        let mut seed = 0x1234_5678u32;
        let mut next_byte = || -> u8 {
            seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            (seed >> 24) as u8
        };

        let mut seq_lits: Vec<Vec<u8>> = Vec::new();
        let mut seq_meta: Vec<(usize, usize)> = Vec::new(); // (dist, mlen)
        let mut out_len = 0usize;

        // Initial seed literals to cross MIN_DIS, then fill past MAX_DIS + 8000 bytes.
        let initial: Vec<u8> = (0..128).map(|_| next_byte()).collect();
        out_len += initial.len() + 32;
        seq_lits.push(initial);
        seq_meta.push((64, 32));

        let lit_sizes = [0usize, 1, 2, 3, 4, 5, 6, 7, 15, 16, 17, 31, 32, 33, 262];
        let mut idx = 0usize;
        while out_len < MAX_DIS + 12_000 {
            let ll = lit_sizes[idx % lit_sizes.len()];
            let lits: Vec<u8> = (0..ll).map(|_| next_byte()).collect();
            let avail = out_len + ll;
            let dist = match idx % 4 {
                0 => MIN_DIS,
                1 => 64.min(avail),
                2 => 4096.min(avail),
                _ => MAX_DIS.min(avail),
            };
            let mlen = MIN_MATCH_LEN + (idx % (MAX_MATCH_LEN - MIN_MATCH_LEN + 1));
            out_len = avail + mlen;
            seq_lits.push(lits);
            seq_meta.push((dist, mlen));
            idx += 1;
        }

        // Add a final 4-byte match sequence to force execution into the guarded tail
        // (starting at loop_limit - 4 > red = loop_limit - 8).
        seq_lits.push(Vec::new());
        seq_meta.push((MIN_DIS, MIN_MATCH_LEN));
        out_len += MIN_MATCH_LEN;

        let suffix: Vec<u8> = (0..32).map(|_| next_byte()).collect();
        let total_n = out_len + suffix.len();
        let seqs: Vec<(&[u8], usize, usize)> = seq_lits
            .iter()
            .zip(seq_meta.iter())
            .map(|(l, &(d, m))| (l.as_slice(), d, m))
            .collect();
        let stream = build_light_stream(total_n, &seqs, &suffix);

        // Exact-sized dst buffer (zero extra slack).
        assert_fast_matches_scalar(&stream, total_n);

        // Mutated / truncated differential fuzzing across header, prefix, main loop, and tail.
        let mut fseed = 0xDEAD_BEEFu32;
        let mut frnd = || -> usize {
            fseed = fseed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            (fseed >> 8) as usize
        };
        for trial in 0..400 {
            let mut m = stream.clone();
            if trial % 4 == 0 && !m.is_empty() {
                let new_len = frnd() % m.len();
                m.truncate(new_len);
            }
            if !m.is_empty() {
                let flips = 1 + (frnd() % 3);
                for _ in 0..flips {
                    let pos = if trial % 2 == 0 {
                        frnd() % m.len()
                    } else {
                        // Bias toward control stream in main loop & tail
                        let cap = (m.len()).min(20_000);
                        frnd() % cap
                    };
                    m[pos] = (frnd() & 0xff) as u8;
                }
            }
            assert_fast_matches_scalar(&m, total_n);
        }

        // Also explicitly check worked ramp256 and boundary malformed cases against scalar.
        let ramp = fixtures::worked_ramp256_l3_raw();
        assert_fast_matches_scalar(&ramp, 256);
        for bad_low5 in [0u8, 30, 31] {
            let mut st = stream.clone();
            // Corrupt a token well inside the fast main loop (around control byte 4000).
            if st.len() > 4016 {
                st[4016] = (st[4016] & 0xE0) | bad_low5;
                assert_fast_matches_scalar(&st, total_n);
            }
        }
    }
}
