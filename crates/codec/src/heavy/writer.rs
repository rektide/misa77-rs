//! Zero-allocation Heavy wire format (`flags = 0x01` codebook A or `0x05` codebook S) stream writer.
//!
//! Decouples Heavy wire serialization from Level-6 match discovery and DP parsing:
//! - Small mode (`n <= 32`): 8-byte header (`flags = 0x05` or `0x01`) followed directly by `n` raw bytes.
//! - Non-small mode (`n > 32`): 8-byte header followed by one or more blocks, each with a
//!   9-byte header (`[u24 tok_cnt][u24 off_cnt][u24 lit_cnt]`) and three forward streams
//!   (`cmd`, `off`, `lit`). Any remaining bytes in `lit` after all commands are trailing
//!   literals for that block. Across the whole stream, every token must end at `<= n - 32`.
//!
//! # Upstream Compatibility
//!
//! Emits exact upstream `misa77` `0.9.0` (`8abad1d`, `src/format.h`) Heavy wire framing,
//! including [`CODEBOOK_S_LIM`] (`256 KiB`), 9-byte block headers, and cross-block repeat
//! carry. Exposing the wire writer as a standalone `#![no_std]`, zero-allocation public
//! API is a Rust modularization extension (upstream inlines emission inside
//! `heavy_optimal_cimpl.h`).

use crate::{
    codebook::{DecodeTables, HEAVY_BIG_FLAG, tables_for},
    error::Error,
    heavy::decode::{BLOCK_HEADER_SIZE, LITERAL_SUFFIX_MIN, MIN_DIS},
    wire::{Format, HEADER_SIZE, HEAVY_SMALL_LIM, Header, HeavyCodebook, MAX_SRC_SIZE},
};

/// Upper input-size threshold for selecting small codebook S (`flags = 0x05`, 256 KiB).
/// Inputs strictly larger than this use general codebook A (`flags = 0x01`).
pub const CODEBOOK_S_LIM: usize = 1 << 18;

/// Exclusive upper bound on any 24-bit block stream count (`1 << 24`).
const U24_LIM: usize = 1 << 24;

/// Select the canonical Heavy codebook for an input of `src_len` bytes.
///
/// Uses [`HeavyCodebook::S`] (`flags = 0x05`) for `src_len <= 256 KiB` and
/// [`HeavyCodebook::A`] (`flags = 0x01`) above.
#[must_use]
pub const fn codebook_for_size(src_len: usize) -> HeavyCodebook {
    if src_len <= CODEBOOK_S_LIM {
        HeavyCodebook::S
    } else {
        HeavyCodebook::A
    }
}

/// One encoded Heavy command token ready for wire emission.
///
/// `code` indexes the active 256-entry codebook (`CODEBOOK_A` or `CODEBOOK_S`).
/// `dis` is the match distance (`>= 33`) for `S`/`N`/`F` tokens (ignored for `L` and `R`).
#[derive(Copy, Clone, Debug, Default, Eq, PartialEq)]
pub struct HeavyToken {
    /// Command byte indexing the active Heavy codebook (`0..=255`).
    pub code: u8,
    /// Match distance in bytes (`>= 33`) for `S`/`N`/`F` tokens; ignored for `L` and `R`.
    pub dis: u32,
}

impl HeavyToken {
    /// Construct a Heavy token from its codebook byte and match distance.
    #[must_use]
    pub const fn new(code: u8, dis: u32) -> Self {
        Self { code, dis }
    }
}

#[inline(always)]
fn write_u24_le(dst: &mut [u8], off: usize, val: usize) {
    debug_assert!(val < U24_LIM);
    dst[off] = (val & 0xff) as u8;
    dst[off + 1] = ((val >> 8) & 0xff) as u8;
    dst[off + 2] = ((val >> 16) & 0xff) as u8;
}

/// Write a small-mode (`src.len() <= 32`) Heavy stream directly into `dst`.
pub fn write_small(src: &[u8], codebook: HeavyCodebook, dst: &mut [u8]) -> Result<usize, Error> {
    crate::zone!("heavy.encode.emit");
    debug_assert!(src.len() <= HEAVY_SMALL_LIM as usize);
    let needed = HEADER_SIZE + src.len();
    if dst.len() < needed {
        return Err(Error::OutputBufferTooSmall {
            needed,
            available: dst.len(),
        });
    }
    let hdr = Header {
        uncompressed_len: src.len() as u64,
        format: Format::Heavy(codebook),
    };
    dst[..HEADER_SIZE].copy_from_slice(&hdr.to_bytes());
    dst[HEADER_SIZE..needed].copy_from_slice(src);
    Ok(needed)
}

/// Zero-allocation multi-block Heavy stream writer operating directly on the caller's `dst` slice.
pub struct HeavyWriter<'a> {
    dst: &'a mut [u8],
    pos: usize,
    src_len: usize,
    produced: usize,
    codebook: HeavyCodebook,
    tables: &'static DecodeTables,
    repeat: Option<usize>,
}

impl<'a> HeavyWriter<'a> {
    /// Initialize a non-small (`src_len > 32`) Heavy stream writer into `dst`.
    ///
    /// Writes the 8-byte stream header immediately.
    pub fn new(
        dst: &'a mut [u8],
        src_len: usize,
        codebook: HeavyCodebook,
    ) -> Result<Self, Error> {
        if (src_len as u64) > MAX_SRC_SIZE {
            return Err(Error::SourceTooLarge(src_len as u64));
        }
        debug_assert!(src_len > HEAVY_SMALL_LIM as usize);

        let min_stream = HEADER_SIZE + BLOCK_HEADER_SIZE + LITERAL_SUFFIX_MIN;
        if dst.len() < min_stream {
            return Err(Error::OutputBufferTooSmall {
                needed: min_stream,
                available: dst.len(),
            });
        }

        let hdr = Header {
            uncompressed_len: src_len as u64,
            format: Format::Heavy(codebook),
        };
        dst[..HEADER_SIZE].copy_from_slice(&hdr.to_bytes());

        Ok(Self {
            dst,
            pos: HEADER_SIZE,
            src_len,
            produced: 0,
            codebook,
            tables: tables_for(codebook),
            repeat: None,
        })
    }

    /// Active codebook for this stream.
    #[must_use]
    pub const fn codebook(&self) -> HeavyCodebook {
        self.codebook
    }

    /// Persistent repeat distance carried into the next block (`None` until first `S`/`N`/`F`).
    #[must_use]
    pub const fn repeat(&self) -> Option<usize> {
        self.repeat
    }

    /// Number of compressed bytes written to `dst` so far (including the 8-byte stream header).
    #[must_use]
    pub const fn bytes_written(&self) -> usize {
        self.pos
    }

    /// Number of uncompressed bytes covered by blocks emitted so far.
    #[must_use]
    pub const fn uncompressed_written(&self) -> usize {
        self.produced
    }

    /// Emit one Heavy block from forward-ordered `tokens` covering `block_src`.
    ///
    /// When `fallback_to_raw` is `true` and `tok_cnt + off_cnt + lit_cnt > block_src.len()`,
    /// the block is emitted as raw literals (`tok_cnt = 0, off_cnt = 0, lit_cnt = block_src.len()`)
    /// so `compress_bound` always holds, and the persistent repeat distance is left unchanged.
    ///
    /// Returns the updated persistent repeat distance after this block.
    pub fn emit_block(
        &mut self,
        block_src: &[u8],
        tokens: &[HeavyToken],
        fallback_to_raw: bool,
    ) -> Result<Option<usize>, Error> {
        self.emit_block_inner(block_src, tokens, false, fallback_to_raw)
    }

    /// Emit one Heavy block from reverse-ordered `tokens` (e.g. directly from DP backtracking)
    /// covering `block_src`, avoiding an extra reversal pass.
    ///
    /// Returns the updated persistent repeat distance after this block.
    pub fn emit_block_rev(
        &mut self,
        block_src: &[u8],
        tokens_rev: &[HeavyToken],
        fallback_to_raw: bool,
    ) -> Result<Option<usize>, Error> {
        self.emit_block_inner(block_src, tokens_rev, true, fallback_to_raw)
    }

    /// Emit a raw literal-only block (`tok_cnt = 0, off_cnt = 0, lit_cnt = block_src.len()`).
    ///
    /// Leaves the persistent repeat distance unchanged.
    pub fn emit_raw_block(&mut self, block_src: &[u8]) -> Result<Option<usize>, Error> {
        self.emit_block_inner(block_src, &[], false, false)
    }

    fn emit_block_inner(
        &mut self,
        block_src: &[u8],
        tokens: &[HeavyToken],
        reversed: bool,
        fallback_to_raw: bool,
    ) -> Result<Option<usize>, Error> {
        crate::zone!("heavy.encode.emit");
        let blen = block_src.len();
        debug_assert!(self.produced + blen <= self.src_len);

        let tables = self.tables;
        let out_lim = self.src_len - LITERAL_SUFFIX_MIN;

        let mut tok_cnt = tokens.len();
        let mut off_cnt = 0usize;
        let mut match_bytes = 0usize;
        let mut tok_out = 0usize;

        for tok in tokens {
            let c = tok.code as usize;
            let lit = tables.full_lit[c] as usize;
            let len = tables.full_len[c] as usize;
            let ob = (tables.nb[c] & !HEAVY_BIG_FLAG) as usize;
            off_cnt += ob;
            match_bytes += len;
            tok_out += lit + len;
        }

        debug_assert!(tok_out <= blen, "block tokens exceed block length");
        debug_assert!(
            tok_cnt == 0 || self.produced + tok_out <= out_lim,
            "Heavy token ends past n - 32 suffix boundary"
        );
        let mut lit_cnt = blen - match_bytes;

        let use_raw = fallback_to_raw && (tok_cnt + off_cnt + lit_cnt > blen);
        if use_raw {
            tok_cnt = 0;
            off_cnt = 0;
            lit_cnt = blen;
        }

        debug_assert!(tok_cnt < U24_LIM && off_cnt < U24_LIM && lit_cnt < U24_LIM);

        let block_bytes = BLOCK_HEADER_SIZE + tok_cnt + off_cnt + lit_cnt;
        let end_pos = self.pos + block_bytes;
        if end_pos > self.dst.len() {
            return Err(Error::OutputBufferTooSmall {
                needed: end_pos,
                available: self.dst.len(),
            });
        }

        write_u24_le(self.dst, self.pos, tok_cnt);
        write_u24_le(self.dst, self.pos + 3, off_cnt);
        write_u24_le(self.dst, self.pos + 6, lit_cnt);

        let payload = &mut self.dst[self.pos + BLOCK_HEADER_SIZE..end_pos];
        let (cmd_buf, rest) = payload.split_at_mut(tok_cnt);
        let (off_buf, lit_buf) = rest.split_at_mut(off_cnt);

        let mut src_pos = 0usize;
        let mut op = 0usize;
        let mut lp = 0usize;
        let mut rep = self.repeat;

        if !use_raw {
            let emit_one = |cp_idx: usize,
                            t: HeavyToken,
                            cmd_buf: &mut [u8],
                            off_buf: &mut [u8],
                            lit_buf: &mut [u8],
                            src_pos: &mut usize,
                            op: &mut usize,
                            lp: &mut usize,
                            rep: &mut Option<usize>| {
                let c = t.code as usize;
                let lit = tables.full_lit[c] as usize;
                let len = tables.full_len[c] as usize;
                let ob = (tables.nb[c] & !HEAVY_BIG_FLAG) as usize;

                cmd_buf[cp_idx] = t.code;
                if lit > 0 {
                    lit_buf[*lp..*lp + lit].copy_from_slice(&block_src[*src_pos..*src_pos + lit]);
                    *lp += lit;
                }
                if ob > 0 {
                    let dis = t.dis as usize;
                    debug_assert!(
                        dis >= MIN_DIS && dis <= tables.kind[c].max_dis(),
                        "offset distance {dis} out of range for kind {:?}",
                        tables.kind[c]
                    );
                    debug_assert!(
                        dis <= self.produced + *src_pos + lit,
                        "distance {dis} exceeds produced bytes {}",
                        self.produced + *src_pos + lit
                    );
                    let v = dis - MIN_DIS;
                    for b in 0..ob {
                        off_buf[*op + b] = ((v >> (8 * b)) & 0xff) as u8;
                    }
                    *op += ob;
                    *rep = Some(dis);
                } else if len > 0 {
                    let cur_rep = rep.expect("repeat token emitted before initial distance");
                    debug_assert!(
                        cur_rep <= self.produced + *src_pos + lit,
                        "repeat distance {cur_rep} exceeds produced bytes"
                    );
                }
                *src_pos += lit + len;
            };

            if reversed {
                for (cp_idx, &t) in tokens.iter().rev().enumerate() {
                    emit_one(
                        cp_idx,
                        t,
                        cmd_buf,
                        off_buf,
                        lit_buf,
                        &mut src_pos,
                        &mut op,
                        &mut lp,
                        &mut rep,
                    );
                }
            } else {
                for (cp_idx, &t) in tokens.iter().enumerate() {
                    emit_one(
                        cp_idx,
                        t,
                        cmd_buf,
                        off_buf,
                        lit_buf,
                        &mut src_pos,
                        &mut op,
                        &mut lp,
                        &mut rep,
                    );
                }
            }
        }

        let trailing = blen - src_pos;
        debug_assert_eq!(op, off_cnt);
        debug_assert_eq!(lp + trailing, lit_cnt);
        if trailing > 0 {
            lit_buf[lp..lp + trailing].copy_from_slice(&block_src[src_pos..blen]);
        }

        self.repeat = rep;
        self.produced += blen;
        self.pos = end_pos;
        Ok(self.repeat)
    }

    /// Finalize the stream and return the exact total byte count written to `dst`.
    pub fn finish(self) -> Result<usize, Error> {
        debug_assert_eq!(
            self.produced, self.src_len,
            "HeavyWriter finalized with incomplete uncompressed coverage"
        );
        Ok(self.pos)
    }
}

#[cfg(all(test, feature = "alloc"))]
mod tests {
    use alloc::{vec, vec::Vec};

    use super::*;
    use crate::{
        codebook::{HeavyKind, codebook_for},
        fixtures,
        heavy::{decode_fast, decode_scalar, inspect_stream},
        wire::{Level, compress_bound},
    };

    fn find_code(codebook: HeavyCodebook, kind: HeavyKind, lit: u32, len: u32) -> u8 {
        codebook_for(codebook)
            .iter()
            .position(|e| e.kind == kind && e.lit == lit && e.len == len)
            .expect("requested entry must exist in codebook") as u8
    }

    fn assert_roundtrips_both(stream: &[u8], expected: &[u8]) {
        let mut dec_scalar = vec![0xA5u8; expected.len()];
        assert_eq!(decode_scalar(stream, &mut dec_scalar), Ok(expected.len()));
        assert_eq!(dec_scalar, expected, "decode_scalar mismatch");

        let mut dec_fast = vec![0x5Au8; expected.len()];
        assert_eq!(decode_fast(stream, &mut dec_fast), Ok(expected.len()));
        assert_eq!(dec_fast, expected, "decode_fast mismatch");

        let stats = inspect_stream(stream).expect("inspect_stream must succeed");
        assert_eq!(stats.uncompressed_len, expected.len());
        assert_eq!(stats.compressed_len, stream.len());
    }

    #[test]
    fn writer_reproduces_worked_ramp256_l6_exact_bytes() {
        let plain = fixtures::ramp256();
        let expected = fixtures::worked_ramp256_l6_raw();

        // Forward token order in an exact-sized 119-byte destination buffer.
        let tokens = [
            HeavyToken::new(0x06, 0),  // L(64, 0)
            HeavyToken::new(0xaf, 64), // S(1, 15) dist=64
            HeavyToken::new(0x13, 64), // R(0, 128) overlapping len > dist!
            HeavyToken::new(0x10, 64), // R(0, 16)
        ];
        let mut dst = vec![0u8; expected.len()];
        let mut w = HeavyWriter::new(&mut dst, plain.len(), HeavyCodebook::S).unwrap();
        let rep = w.emit_block(&plain, &tokens, true).unwrap();
        assert_eq!(rep, Some(64));
        let written = w.finish().unwrap();
        assert_eq!(written, expected.len());
        assert_eq!(dst, expected);
        assert_roundtrips_both(&dst[..written], &plain);

        // Reverse token order (as produced by DP backtracking) must yield identical bytes.
        let mut rev_tokens = tokens;
        rev_tokens.reverse();
        let mut dst_rev = vec![0u8; expected.len()];
        let mut w_rev = HeavyWriter::new(&mut dst_rev, plain.len(), HeavyCodebook::S).unwrap();
        let rep_rev = w_rev.emit_block_rev(&plain, &rev_tokens, true).unwrap();
        assert_eq!(rep_rev, Some(64));
        let written_rev = w_rev.finish().unwrap();
        assert_eq!(written_rev, expected.len());
        assert_eq!(dst_rev, expected);
    }

    #[test]
    fn writer_small_mode_both_codebooks_and_tight_buffer_errors() {
        for codebook in [HeavyCodebook::S, HeavyCodebook::A] {
            for len in [0usize, 1, 16, 31, 32] {
                let src: Vec<u8> = (0..len).map(|i| (i * 7 + 3) as u8).collect();
                let mut too_small = vec![0u8; HEADER_SIZE + len - 1];
                assert_eq!(
                    write_small(&src, codebook, &mut too_small),
                    Err(Error::OutputBufferTooSmall {
                        needed: HEADER_SIZE + len,
                        available: HEADER_SIZE + len - 1,
                    })
                );

                let mut exact = vec![0u8; HEADER_SIZE + len];
                let written = write_small(&src, codebook, &mut exact).unwrap();
                assert_eq!(written, HEADER_SIZE + len);
                assert_eq!(exact[7], Format::Heavy(codebook).flags());
                assert_roundtrips_both(&exact, &src);
            }
        }
    }

    #[test]
    fn writer_multi_block_repeat_carry_and_overlapping_matches() {
        // Construct a 3-block stream with Codebook A:
        // Block 1: L(64) + S(0, 32, dist=33) + R(0, 128) [overlapping len=128 > dist=33] + 16 trailing lits
        // Block 2: raw literal block (must preserve repeat=33!)
        // Block 3: R(0, 256) [uses carried repeat=33 across blocks!] + N(1, 32, dist=200) + F(0, 32, dist=300) + 40 trailing lits
        let cb = HeavyCodebook::A;
        let c_l64 = find_code(cb, HeavyKind::L, 64, 0);
        let c_s_0_32 = find_code(cb, HeavyKind::S, 0, 32);
        let c_r_0_128 = find_code(cb, HeavyKind::R, 0, 128);
        let c_r_0_256 = find_code(cb, HeavyKind::R, 0, 256);
        let c_n_1_32 = find_code(cb, HeavyKind::N, 1, 32);
        let c_f_0_32 = find_code(cb, HeavyKind::F, 0, 32);

        let mut plain = Vec::new();
        // Block 1 (len = 64 + 32 + 128 + 16 = 240)
        for i in 0..64u8 {
            plain.push(i.wrapping_mul(5).wrapping_add(1));
        }
        // S(0, 32) at dist=33
        for _ in 0..32 {
            let b = plain[plain.len() - 33];
            plain.push(b);
        }
        // R(0, 128) at dist=33 (overlapping copy!)
        for _ in 0..128 {
            let b = plain[plain.len() - 33];
            plain.push(b);
        }
        // 16 trailing lits in block 1
        for i in 0..16u8 {
            plain.push(0xE0 ^ i);
        }
        let b1_end = plain.len();
        assert_eq!(b1_end, 240);

        // Block 2: 64 raw literals (repeat must stay 33)
        for i in 0..64u8 {
            plain.push(0x80u8.wrapping_add(i));
        }
        let b2_end = plain.len();

        // Block 3: R(0, 256) at carried dist=33 + N(1, 32) at dist=200 + F(0, 32) at dist=300 + 40 trailing lits
        for _ in 0..256 {
            let b = plain[plain.len() - 33];
            plain.push(b);
        }
        plain.push(0x42); // 1 literal for N(1, 32)
        for _ in 0..32 {
            let b = plain[plain.len() - 200];
            plain.push(b);
        }
        for _ in 0..32 {
            let b = plain[plain.len() - 300];
            plain.push(b);
        }
        for i in 0..40u8 {
            plain.push(0x10u8.wrapping_add(i));
        }
        let total_len = plain.len();

        let bound = compress_bound(total_len as u64, Level::L6).unwrap() as usize;
        let mut dst = vec![0u8; bound];
        let mut w = HeavyWriter::new(&mut dst, total_len, cb).unwrap();

        let rep1 = w
            .emit_block(
                &plain[0..b1_end],
                &[
                    HeavyToken::new(c_l64, 0),
                    HeavyToken::new(c_s_0_32, 33),
                    HeavyToken::new(c_r_0_128, 33),
                ],
                false,
            )
            .unwrap();
        assert_eq!(rep1, Some(33));

        let rep2 = w.emit_raw_block(&plain[b1_end..b2_end]).unwrap();
        assert_eq!(rep2, Some(33));

        let rep3 = w
            .emit_block(
                &plain[b2_end..total_len],
                &[
                    HeavyToken::new(c_r_0_256, 33),
                    HeavyToken::new(c_n_1_32, 200),
                    HeavyToken::new(c_f_0_32, 300),
                ],
                false,
            )
            .unwrap();
        assert_eq!(rep3, Some(300));

        let written = w.finish().unwrap();
        assert!(written <= bound);
        assert_roundtrips_both(&dst[..written], &plain);
    }

    #[test]
    fn writer_raw_fallback_preserves_repeat_and_respects_bound() {
        // Using L(1, 0) tokens on incompressible data expands payload (tok_cnt + lit_cnt = 2*len > len),
        // so `fallback_to_raw = true` must emit a raw block and leave `repeat` untouched.
        let cb = HeavyCodebook::S;
        let c_l1 = find_code(cb, HeavyKind::L, 1, 0);
        let plain: Vec<u8> = (0..128).map(|i| (i * 19 + 5) as u8).collect();
        let expanding_tokens = vec![HeavyToken::new(c_l1, 0); 64];

        let bound = compress_bound(plain.len() as u64, Level::L6).unwrap() as usize;
        let mut dst = vec![0u8; bound];
        let mut w = HeavyWriter::new(&mut dst, plain.len(), cb).unwrap();
        let rep = w.emit_block(&plain, &expanding_tokens, true).unwrap();
        assert_eq!(rep, None);
        let written = w.finish().unwrap();
        // 8B header + 9B block header + 128B raw literals
        assert_eq!(written, HEADER_SIZE + BLOCK_HEADER_SIZE + plain.len());
        assert_roundtrips_both(&dst[..written], &plain);

        // Tight destination buffer returns OutputBufferTooSmall instead of panicking.
        let mut tiny = vec![0u8; written - 1];
        let mut w_tiny = HeavyWriter::new(&mut tiny, plain.len(), cb).unwrap();
        let err = w_tiny.emit_block(&plain, &expanding_tokens, true).unwrap_err();
        assert_eq!(
            err,
            Error::OutputBufferTooSmall {
                needed: written,
                available: written - 1,
            }
        );
    }

    #[test]
    fn codebook_selection_threshold_matches_upstream_256kib() {
        assert_eq!(codebook_for_size(0), HeavyCodebook::S);
        assert_eq!(codebook_for_size(32), HeavyCodebook::S);
        assert_eq!(codebook_for_size(262_144), HeavyCodebook::S);
        assert_eq!(codebook_for_size(262_145), HeavyCodebook::A);
        assert_eq!(codebook_for_size(1_048_576), HeavyCodebook::A);
    }
}
