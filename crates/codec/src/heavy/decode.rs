//! Heavy format decoder (exact scalar semantic oracle + stream inspection).

use crate::{
    codebook::{HEAVY_MIN_DIS, HeavyKind, codebook_for},
    copy::copy_match_overlap,
    error::{CorruptKind, Error},
    wire::{Format, HEADER_SIZE, HEAVY_SMALL_LIM, Header, HeavyCodebook},
};

/// Minimum match distance encoded by Heavy offset `0`.
pub const MIN_DIS: usize = HEAVY_MIN_DIS;
/// Minimum trailing literal suffix bytes across the stream (`tokens end <= n - 32`).
pub const LITERAL_SUFFIX_MIN: usize = 32;
/// Fixed Heavy block header size in bytes (`[u24 tok][u24 off][u24 lit]`).
pub const BLOCK_HEADER_SIZE: usize = 9;

/// Non-timed structural statistics for a valid Heavy stream (`misa77 inspect`).
#[derive(Copy, Clone, Debug, Default, Eq, PartialEq)]
pub struct HeavyStats {
    pub codebook: Option<HeavyCodebook>,
    pub uncompressed_len: usize,
    pub compressed_len: usize,
    pub is_small: bool,
    pub blocks: u64,
    pub tokens: u64,
    pub small_tokens: u64,
    pub big_tokens: u64,
    pub kind_l: u64,
    pub kind_r: u64,
    pub kind_s: u64,
    pub kind_n: u64,
    pub kind_f: u64,
    pub total_cmd_literals: u64,
    pub total_trailing_literals: u64,
    pub total_match_bytes: u64,
    pub min_distance: usize,
    pub max_distance: usize,
    pub cmd_bytes: usize,
    pub off_bytes: usize,
    pub lit_bytes: usize,
}

#[inline(always)]
fn read_u24_le(src: &[u8], off: usize) -> usize {
    (src[off] as usize) | ((src[off + 1] as usize) << 8) | ((src[off + 2] as usize) << 16)
}

/// Decode a complete Heavy stream (`flags = 0x01` or `0x05`) into `dst`,
/// returning the exact number of bytes written (`header.uncompressed_len`).
///
/// Zero heap allocation (`#![no_std]` compatible).
pub fn decode_into(src: &[u8], dst: &mut [u8]) -> Result<usize, Error> {
    decode_scalar(src, dst)
}

/// Exact scalar semantic oracle for Heavy decoding.
///
/// Kept permanently as the reference specification for differential testing
/// against the batched fixed-width fast path.
pub fn decode_scalar(src: &[u8], dst: &mut [u8]) -> Result<usize, Error> {
    crate::zone!("heavy.decode");
    let hdr = Header::parse(src)?;
    let Format::Heavy(codebook) = hdr.format else {
        return Err(Error::InvalidFlags(hdr.format.flags()));
    };
    decode_scalar_with_header(src, dst, hdr, codebook)
}

pub(crate) fn decode_scalar_with_header(
    src: &[u8],
    dst: &mut [u8],
    hdr: Header,
    codebook: HeavyCodebook,
) -> Result<usize, Error> {
    let n = hdr.uncompressed_len_usize()?;
    if dst.len() < n {
        return Err(Error::OutputBufferTooSmall {
            needed: n,
            available: dst.len(),
        });
    }

    if hdr.uncompressed_len <= HEAVY_SMALL_LIM {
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

    let cb = codebook_for(codebook);
    let dst = &mut dst[..n];
    let out_lim = n - LITERAL_SUFFIX_MIN;

    let mut pos = HEADER_SIZE;
    let mut out = 0usize;
    let mut repeat: Option<usize> = None;

    while out < n {
        crate::zone!("heavy.decode.block");
        if src.len() - pos < BLOCK_HEADER_SIZE {
            return Err(Error::InputTooShort {
                needed: pos + BLOCK_HEADER_SIZE,
                actual: src.len(),
            });
        }
        let tok_cnt = read_u24_le(src, pos);
        let off_cnt = read_u24_le(src, pos + 3);
        let lit_cnt = read_u24_le(src, pos + 6);
        let payload_start = pos + BLOCK_HEADER_SIZE;
        let payload_total = tok_cnt + off_cnt + lit_cnt;
        if payload_total > src.len() - payload_start {
            return Err(Error::InputTooShort {
                needed: payload_start + payload_total,
                actual: src.len(),
            });
        }

        let cmds = &src[payload_start..payload_start + tok_cnt];
        let offs = &src[payload_start + tok_cnt..payload_start + tok_cnt + off_cnt];
        let lits = &src[payload_start + tok_cnt + off_cnt..payload_start + payload_total];

        let mut op = 0usize;
        let mut lp = 0usize;

        for &cmd in cmds {
            let entry = cb[cmd as usize];
            let lit = entry.lit as usize;
            let len = entry.len as usize;
            let ob = entry.kind.offset_bytes();

            if lit > lits.len() - lp || ob > offs.len() - op {
                return Err(Error::Corrupt(CorruptKind::InvalidBlockCounts));
            }
            if out > out_lim || lit + len > out_lim - out {
                return Err(Error::Corrupt(CorruptKind::TokenPastSuffixBoundary));
            }

            if lit > 0 {
                dst[out..out + lit].copy_from_slice(&lits[lp..lp + lit]);
                lp += lit;
                out += lit;
            }

            if ob > 0 {
                let mut v = 0usize;
                for i in 0..ob {
                    v |= (offs[op + i] as usize) << (8 * i);
                }
                op += ob;
                repeat = Some(MIN_DIS + v);
            }

            if len > 0 {
                let dist = repeat.ok_or(Error::Corrupt(CorruptKind::UninitializedRepeat))?;
                if dist > out {
                    return Err(Error::Corrupt(CorruptKind::DistanceOutOfBounds));
                }
                copy_match_overlap(dst, out, dist, len);
                out += len;
            }
        }

        if op != offs.len() {
            return Err(Error::Corrupt(CorruptKind::UnusedBlockBytes));
        }

        let trailing = lits.len() - lp;
        if trailing > n - out {
            return Err(Error::Corrupt(CorruptKind::OutputSizeMismatch));
        }
        if trailing > 0 {
            dst[out..out + trailing].copy_from_slice(&lits[lp..]);
            out += trailing;
        }

        pos = payload_start + payload_total;
    }

    if pos != src.len() {
        return Err(Error::TrailingInput {
            consumed: pos,
            total: src.len(),
        });
    }
    Ok(n)
}

/// Walk a Heavy stream without writing output bytes to collect shape statistics
/// for profiling attribution (`misa77 inspect`).
pub fn inspect_stream(src: &[u8]) -> Result<HeavyStats, Error> {
    let hdr = Header::parse(src)?;
    let Format::Heavy(codebook) = hdr.format else {
        return Err(Error::InvalidFlags(hdr.format.flags()));
    };
    let n = hdr.uncompressed_len_usize()?;
    if hdr.uncompressed_len <= HEAVY_SMALL_LIM {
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
        return Ok(HeavyStats {
            codebook: Some(codebook),
            uncompressed_len: n,
            compressed_len: src.len(),
            is_small: true,
            total_trailing_literals: n as u64,
            ..HeavyStats::default()
        });
    }

    let cb = codebook_for(codebook);
    let out_lim = n - LITERAL_SUFFIX_MIN;

    let mut pos = HEADER_SIZE;
    let mut out = 0usize;
    let mut repeat: Option<usize> = None;

    let mut stats = HeavyStats {
        codebook: Some(codebook),
        uncompressed_len: n,
        compressed_len: src.len(),
        is_small: false,
        min_distance: usize::MAX,
        max_distance: 0,
        ..HeavyStats::default()
    };

    while out < n {
        if src.len() - pos < BLOCK_HEADER_SIZE {
            return Err(Error::InputTooShort {
                needed: pos + BLOCK_HEADER_SIZE,
                actual: src.len(),
            });
        }
        let tok_cnt = read_u24_le(src, pos);
        let off_cnt = read_u24_le(src, pos + 3);
        let lit_cnt = read_u24_le(src, pos + 6);
        let payload_start = pos + BLOCK_HEADER_SIZE;
        let payload_total = tok_cnt + off_cnt + lit_cnt;
        if payload_total > src.len() - payload_start {
            return Err(Error::InputTooShort {
                needed: payload_start + payload_total,
                actual: src.len(),
            });
        }

        let cmds = &src[payload_start..payload_start + tok_cnt];
        let offs = &src[payload_start + tok_cnt..payload_start + tok_cnt + off_cnt];
        let lits = &src[payload_start + tok_cnt + off_cnt..payload_start + payload_total];

        let mut op = 0usize;
        let mut lp = 0usize;

        for &cmd in cmds {
            let entry = cb[cmd as usize];
            let lit = entry.lit as usize;
            let len = entry.len as usize;
            let ob = entry.kind.offset_bytes();

            if lit > lits.len() - lp || ob > offs.len() - op {
                return Err(Error::Corrupt(CorruptKind::InvalidBlockCounts));
            }
            if out > out_lim || lit + len > out_lim - out {
                return Err(Error::Corrupt(CorruptKind::TokenPastSuffixBoundary));
            }

            lp += lit;
            out += lit;

            if ob > 0 {
                let mut v = 0usize;
                for i in 0..ob {
                    v |= (offs[op + i] as usize) << (8 * i);
                }
                op += ob;
                repeat = Some(MIN_DIS + v);
            }

            if len > 0 {
                let dist = repeat.ok_or(Error::Corrupt(CorruptKind::UninitializedRepeat))?;
                if dist > out {
                    return Err(Error::Corrupt(CorruptKind::DistanceOutOfBounds));
                }
                if dist < stats.min_distance {
                    stats.min_distance = dist;
                }
                if dist > stats.max_distance {
                    stats.max_distance = dist;
                }
                out += len;
            }

            stats.tokens += 1;
            if entry.is_big() {
                stats.big_tokens += 1;
            } else {
                stats.small_tokens += 1;
            }
            match entry.kind {
                HeavyKind::L => stats.kind_l += 1,
                HeavyKind::R => stats.kind_r += 1,
                HeavyKind::S => stats.kind_s += 1,
                HeavyKind::N => stats.kind_n += 1,
                HeavyKind::F => stats.kind_f += 1,
            }
            stats.total_cmd_literals += lit as u64;
            stats.total_match_bytes += len as u64;
        }

        if op != offs.len() {
            return Err(Error::Corrupt(CorruptKind::UnusedBlockBytes));
        }

        let trailing = lits.len() - lp;
        if trailing > n - out {
            return Err(Error::Corrupt(CorruptKind::OutputSizeMismatch));
        }
        out += trailing;

        stats.blocks += 1;
        stats.total_trailing_literals += trailing as u64;
        stats.cmd_bytes += tok_cnt;
        stats.off_bytes += off_cnt;
        stats.lit_bytes += lit_cnt;

        pos = payload_start + payload_total;
    }

    if pos != src.len() {
        return Err(Error::TrailingInput {
            consumed: pos,
            total: src.len(),
        });
    }
    if stats.min_distance == usize::MAX {
        stats.min_distance = 0;
    }
    Ok(stats)
}

#[cfg(test)]
mod tests {
    use alloc::{vec, vec::Vec};

    use super::*;
    use crate::{
        codebook::{HeavyEntry, HeavyKind, codebook_for},
        fixtures,
    };

    /// Test-side Heavy stream assembler ported from upstream `tests/roundtrip.cpp`.
    struct HeavyBuilder {
        codebook: HeavyCodebook,
        cb: &'static [HeavyEntry; 256],
        cmd: Vec<u8>,
        off: Vec<u8>,
        lit: Vec<u8>,
        body: Vec<u8>,
        out: Vec<u8>,
        rep: Option<usize>,
        seed: u32,
    }

    impl HeavyBuilder {
        fn new(codebook: HeavyCodebook) -> Self {
            Self {
                codebook,
                cb: codebook_for(codebook),
                cmd: Vec::new(),
                off: Vec::new(),
                lit: Vec::new(),
                body: Vec::new(),
                out: Vec::new(),
                rep: None,
                seed: 12345,
            }
        }

        fn rnd(&mut self) -> u8 {
            self.seed = self.seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            (self.seed >> 24) as u8
        }

        fn literals(&mut self, count: usize) {
            for _ in 0..count {
                let b = self.rnd();
                self.lit.push(b);
                self.out.push(b);
            }
        }

        fn tok(&mut self, kind: HeavyKind, nlit: u32, len: u32, dis: usize) {
            let code = self
                .cb
                .iter()
                .position(|e| e.kind == kind && e.lit == nlit && e.len == len)
                .expect("codebook must contain requested entry");
            self.cmd.push(code as u8);
            self.literals(nlit as usize);
            let ob = kind.offset_bytes();
            if ob > 0 {
                let v = dis - MIN_DIS;
                for i in 0..ob {
                    self.off.push((v >> (8 * i)) as u8);
                }
                self.rep = Some(dis);
            }
            if len > 0 {
                let d = self.rep.expect("repeat must be initialized before R token");
                for _ in 0..len {
                    let b = self.out[self.out.len() - d];
                    self.out.push(b);
                }
            }
        }

        fn end_block(&mut self, trailing: usize) {
            self.literals(trailing);
            for cnt in [self.cmd.len(), self.off.len(), self.lit.len()] {
                self.body.push((cnt & 0xff) as u8);
                self.body.push(((cnt >> 8) & 0xff) as u8);
                self.body.push(((cnt >> 16) & 0xff) as u8);
            }
            self.body.extend_from_slice(&self.cmd);
            self.body.extend_from_slice(&self.off);
            self.body.extend_from_slice(&self.lit);
            self.cmd.clear();
            self.off.clear();
            self.lit.clear();
        }

        fn stream(&self) -> Vec<u8> {
            let hdr = Header {
                uncompressed_len: self.out.len() as u64,
                format: Format::Heavy(self.codebook),
            };
            let mut s = Vec::with_capacity(HEADER_SIZE + self.body.len());
            s.extend_from_slice(&hdr.to_bytes());
            s.extend_from_slice(&self.body);
            s
        }
    }

    #[test]
    fn decode_worked_ramp256_l6_example() {
        let stream = fixtures::worked_ramp256_l6_raw();
        let expected = fixtures::ramp256();
        assert_eq!(stream.len(), 119);
        let mut dst = vec![0u8; expected.len()];
        assert_eq!(decode_into(&stream, &mut dst), Ok(256));
        assert_eq!(dst, expected);

        let stats = inspect_stream(&stream).unwrap();
        assert_eq!(stats.codebook, Some(HeavyCodebook::S));
        assert_eq!(stats.blocks, 1);
        assert_eq!(stats.tokens, 4);
        assert_eq!(stats.big_tokens, 2);
        assert_eq!(stats.small_tokens, 2);
        assert_eq!(stats.kind_l, 1);
        assert_eq!(stats.kind_s, 1);
        assert_eq!(stats.kind_r, 2);
        assert_eq!(stats.total_cmd_literals, 65);
        assert_eq!(stats.total_trailing_literals, 32);
        assert_eq!(stats.total_match_bytes, 159);
        assert_eq!(stats.min_distance, 64);
        assert_eq!(stats.max_distance, 64);
    }

    #[test]
    fn decode_small_mode_both_codebooks() {
        for codebook in [HeavyCodebook::A, HeavyCodebook::S] {
            for n in [0usize, 1, 31, 32] {
                let payload: Vec<u8> = (0..n).map(|i| (i as u8).wrapping_mul(7)).collect();
                let hdr = Header {
                    uncompressed_len: n as u64,
                    format: Format::Heavy(codebook),
                };
                let mut stream = Vec::with_capacity(HEADER_SIZE + n);
                stream.extend_from_slice(&hdr.to_bytes());
                stream.extend_from_slice(&payload);
                let mut dst = vec![0xAAu8; n];
                assert_eq!(decode_into(&stream, &mut dst), Ok(n));
                assert_eq!(dst, payload);
            }
        }
    }

    #[test]
    fn decode_handbuilt_heavy_streams_from_upstream_roundtrip() {
        for codebook in [HeavyCodebook::A, HeavyCodebook::S] {
            // literal-only block
            {
                let mut b = HeavyBuilder::new(codebook);
                b.end_block(100);
                let s = b.stream();
                let mut dst = vec![0u8; b.out.len()];
                assert_eq!(decode_into(&s, &mut dst), Ok(b.out.len()));
                assert_eq!(dst, b.out);
            }

            // one-block: all kinds, big literal, long overlapping repeat, exact 32B trailing
            {
                let mut b = HeavyBuilder::new(codebook);
                b.tok(HeavyKind::L, 64, 0, 0);
                b.tok(HeavyKind::N, 0, 10, 40);
                b.tok(HeavyKind::S, 0, 5, MIN_DIS);
                b.tok(HeavyKind::R, 0, 16, 0);
                b.tok(HeavyKind::L, 4, 0, 0);
                b.tok(HeavyKind::N, 1, 5, 60);
                b.tok(HeavyKind::R, 0, 64, 0);
                b.tok(HeavyKind::L, 32_768, 0, 0);
                b.tok(HeavyKind::N, 0, 32, 30_000);
                b.tok(HeavyKind::S, 0, 4, 288);
                if codebook == HeavyCodebook::A {
                    b.tok(HeavyKind::F, 0, 6, 32_000);
                }
                b.tok(HeavyKind::R, 0, 65_536, 0);
                b.end_block(LITERAL_SUFFIX_MIN);

                let s = b.stream();
                let mut dst = vec![0u8; b.out.len()];
                assert_eq!(decode_into(&s, &mut dst), Ok(b.out.len()));
                assert_eq!(dst, b.out);
            }

            // three-blocks: repeat distance carries across blocks; middle block has 0 trailing literals
            {
                let mut b = HeavyBuilder::new(codebook);
                b.tok(HeavyKind::L, 64, 0, 0);
                b.tok(HeavyKind::N, 0, 10, 40);
                b.end_block(3);
                b.tok(HeavyKind::R, 0, 16, 0);
                b.tok(HeavyKind::N, 1, 5, 50);
                b.end_block(0);
                b.tok(HeavyKind::L, 2, 0, 0);
                b.tok(HeavyKind::R, 0, 32, 0);
                b.end_block(33);

                let s = b.stream();
                let mut dst = vec![0u8; b.out.len()];
                assert_eq!(decode_into(&s, &mut dst), Ok(b.out.len()));
                assert_eq!(dst, b.out);
            }
        }
    }

    #[test]
    fn decode_table_a_far_offset_beyond_encoder_window() {
        // Level-6 encoder searches up to 1 MiB (1_048_576), but Table A format supports
        // 3-byte offsets up to (1 << 24) + 32 = 16_777_248. Exercise dist = 1_200_000.
        let mut b = HeavyBuilder::new(HeavyCodebook::A);
        // Emit > 1.2 MiB of history using 32 KiB literal tokens across two blocks.
        for _ in 0..20 {
            b.tok(HeavyKind::L, 32_768, 0, 0);
        }
        b.end_block(0);
        for _ in 0..17 {
            b.tok(HeavyKind::L, 32_768, 0, 0);
        }
        // Now out.len() = 37 * 32768 = 1_212_416 > 1_200_000.
        b.tok(HeavyKind::F, 0, 32, 1_200_000);
        b.tok(HeavyKind::R, 0, 128, 0);
        b.end_block(LITERAL_SUFFIX_MIN);

        let s = b.stream();
        let mut dst = vec![0u8; b.out.len()];
        assert_eq!(decode_into(&s, &mut dst), Ok(b.out.len()));
        assert_eq!(dst, b.out);
    }

    #[test]
    fn reject_malformed_heavy_streams() {
        // R token before any S/N/F initializes repeat distance
        {
            let mut s = Vec::new();
            s.extend_from_slice(
                &Header {
                    uncompressed_len: 100,
                    format: Format::Heavy(HeavyCodebook::S),
                }
                .to_bytes(),
            );
            // Block: 2 cmds [L(32,0)=5, R(0,16)=16], 0 offs, 84 lits
            s.extend_from_slice(&[2, 0, 0, 0, 0, 0, 84, 0, 0]);
            s.extend_from_slice(&[5, 16]);
            s.resize(s.len() + 84, 0x11);
            assert_eq!(
                decode_into(&s, &mut [0u8; 100]),
                Err(Error::Corrupt(CorruptKind::UninitializedRepeat))
            );
        }

        // Distance > out
        {
            let mut s = fixtures::worked_ramp256_l6_raw();
            // Offset byte is at 8 (hdr) + 9 (blk hdr) + 4 (cmds) = 21.
            // At command 1 (af: S(1,15)), out = 65; set offset = 100 => dist = 133 > 65.
            s[21] = 100;
            assert_eq!(
                decode_into(&s, &mut [0u8; 256]),
                Err(Error::Corrupt(CorruptKind::DistanceOutOfBounds))
            );
        }

        // Token ending past n - 32 (suffix boundary)
        {
            let mut b = HeavyBuilder::new(HeavyCodebook::S);
            b.tok(HeavyKind::L, 64, 0, 0);
            b.end_block(31); // Only 31 trailing literals, so L(64) ends at n - 31 > n - 32!
            let s = b.stream();
            assert_eq!(
                decode_into(&s, &mut vec![0u8; b.out.len()]),
                Err(Error::Corrupt(CorruptKind::TokenPastSuffixBoundary))
            );
        }

        // Unused offset bytes in block
        {
            let mut s = Vec::new();
            s.extend_from_slice(
                &Header {
                    uncompressed_len: 64,
                    format: Format::Heavy(HeavyCodebook::S),
                }
                .to_bytes(),
            );
            // 0 cmds, 1 unused offset byte, 64 lits
            s.extend_from_slice(&[0, 0, 0, 1, 0, 0, 64, 0, 0]);
            s.push(0x00);
            s.resize(s.len() + 64, 0x22);
            assert_eq!(
                decode_into(&s, &mut [0u8; 64]),
                Err(Error::Corrupt(CorruptKind::UnusedBlockBytes))
            );
        }

        // Trailing input bytes after valid multi-block stream
        {
            let mut s = fixtures::worked_ramp256_l6_raw();
            s.push(0x99);
            assert_eq!(
                decode_into(&s, &mut [0u8; 256]),
                Err(Error::TrailingInput {
                    consumed: 119,
                    total: 120
                })
            );
        }

        // Trailing input bytes in small mode
        {
            let mut s = Vec::new();
            s.extend_from_slice(
                &Header {
                    uncompressed_len: 4,
                    format: Format::Heavy(HeavyCodebook::A),
                }
                .to_bytes(),
            );
            s.extend_from_slice(b"abcde");
            assert_eq!(
                decode_into(&s, &mut [0u8; 4]),
                Err(Error::TrailingInput {
                    consumed: 12,
                    total: 13
                })
            );
        }

        // Output buffer too small
        {
            let s = fixtures::worked_ramp256_l6_raw();
            assert_eq!(
                decode_into(&s, &mut [0u8; 255]),
                Err(Error::OutputBufferTooSmall {
                    needed: 256,
                    available: 255
                })
            );
        }
    }
}
