//! Zero-allocation Light wire format (`flags = 0x00`) stream writer.
//!
//! Separates wire serialization from match selection:
//! - Small mode (`n <= 32`): 8-byte header followed directly by `n` raw bytes.
//! - Non-small mode (`n > 32`): 8-byte header, 8-byte little-endian suffix count,
//!   forward control stream, reverse-order literal runs (forward bytes within each
//!   run), and a raw trailing suffix of at least 32 bytes.
//!
//! # Upstream Compatibility
//!
//! Emits exact upstream `misa77` `0.9.0` (`8abad1d`, `src/format.h`) Light wire framing.
//! Exposing the two-cursor writer as a standalone `#![no_std]`, zero-allocation public
//! API (and capping the working slice at `compress_bound` to avoid cold-page touches on
//! oversized caller buffers) is a Rust modularization improvement over upstream's inline
//! raw-pointer emission inside each `light_*_cimpl.h`.

use crate::{
    error::Error,
    light::decode::{LITERAL_SUFFIX_MIN, MAX_DIS, MAX_MATCH_LEN, MIN_DIS, MIN_MATCH_LEN},
    wire::{Format, HEADER_SIZE, Header, LIGHT_SMALL_LIM, Level, compress_bound},
};

/// Header bytes before the control stream in non-small Light streams (8B header + 8B suffix len).
const NON_SMALL_PREFIX: usize = HEADER_SIZE + 8;

/// Write a small-mode (`src.len() <= 32`) Light stream directly into `dst`.
pub fn write_small(src: &[u8], dst: &mut [u8]) -> Result<usize, Error> {
    crate::zone!("light.encode.emit");
    debug_assert!(src.len() <= LIGHT_SMALL_LIM as usize);
    let needed = HEADER_SIZE + src.len();
    if dst.len() < needed {
        return Err(Error::OutputBufferTooSmall {
            needed,
            available: dst.len(),
        });
    }
    let hdr = Header {
        uncompressed_len: src.len() as u64,
        format: Format::Light,
    };
    dst[..HEADER_SIZE].copy_from_slice(&hdr.to_bytes());
    dst[HEADER_SIZE..needed].copy_from_slice(src);
    Ok(needed)
}

/// Two-cursor in-place Light stream writer operating directly on the caller's `dst` slice.
///
/// Forward controls grow upward from byte 16 while literal runs grow downward from
/// `cap = min(dst.len(), compress_bound(src_len, L3))`, avoiding cold-page touches
/// on oversized caller buffers and requiring zero heap allocation.
pub struct LightWriter<'a> {
    dst: &'a mut [u8],
    orig_available: usize,
    front: usize,
    back: usize,
    #[cfg(debug_assertions)]
    src_len: usize,
    #[cfg(debug_assertions)]
    produced: usize,
}

impl<'a> LightWriter<'a> {
    /// Initialize a non-small (`src_len > 32`) Light stream writer into `dst`.
    ///
    /// Writes the 8-byte stream header immediately and reserves bytes `8..16` for
    /// the final suffix length written in [`Self::finish`].
    pub fn new(dst: &'a mut [u8], src_len: usize) -> Result<Self, Error> {
        debug_assert!(src_len > LIGHT_SMALL_LIM as usize);
        let bound_u64 = compress_bound(src_len as u64, Level::L3)?;
        let bound = usize::try_from(bound_u64).unwrap_or(usize::MAX);
        let orig_available = dst.len();
        let min_stream = NON_SMALL_PREFIX + LITERAL_SUFFIX_MIN;
        if orig_available < min_stream {
            return Err(Error::OutputBufferTooSmall {
                needed: bound,
                available: orig_available,
            });
        }

        let hdr = Header {
            uncompressed_len: src_len as u64,
            format: Format::Light,
        };
        dst[..HEADER_SIZE].copy_from_slice(&hdr.to_bytes());

        let cap = orig_available.min(bound);
        Ok(Self {
            dst: &mut dst[..cap],
            orig_available,
            front: NON_SMALL_PREFIX,
            back: cap,
            #[cfg(debug_assertions)]
            src_len,
            #[cfg(debug_assertions)]
            produced: 0,
        })
    }

    #[cold]
    #[inline(never)]
    fn oom_err(&self, ctrl_len: usize, lit_len: usize) -> Error {
        let lit_written = self.dst.len() - self.back;
        let needed = self.front + ctrl_len + lit_written + lit_len + LITERAL_SUFFIX_MIN;
        Error::OutputBufferTooSmall {
            needed,
            available: self.orig_available,
        }
    }

    #[cold]
    #[inline(never)]
    fn emit_ctrl_long(
        &mut self,
        lit_len: usize,
        dist: usize,
        match_len: usize,
    ) -> Result<(), Error> {
        let ext_bytes = (lit_len - 7) / 255 + 1;
        let ctrl_len = 3 + ext_bytes;
        if self.back - self.front < ctrl_len + lit_len {
            return Err(self.oom_err(ctrl_len, lit_len));
        }
        let norm_match = (match_len - MIN_MATCH_LEN + 1) as u8;
        let dbytes = ((dist - MIN_DIS) as u16).to_le_bytes();
        let ctrl = &mut self.dst[self.front..self.front + 3];
        ctrl[0] = (7u8 << 5) | norm_match;
        ctrl[1] = dbytes[0];
        ctrl[2] = dbytes[1];
        self.front += 3;

        let mut rem = lit_len - 7;
        while rem >= 255 {
            self.dst[self.front] = 255;
            self.front += 1;
            rem -= 255;
        }
        self.dst[self.front] = rem as u8;
        self.front += 1;
        Ok(())
    }

    /// Emit one `(literals, dist, match_len)` Light sequence.
    ///
    /// Caller must ensure `MIN_DIS <= dist <= MAX_DIS` and
    /// `MIN_MATCH_LEN <= match_len <= MAX_MATCH_LEN`.
    #[inline(always)]
    pub fn emit_sequence(
        &mut self,
        literals: &[u8],
        dist: usize,
        match_len: usize,
    ) -> Result<(), Error> {
        debug_assert!((MIN_MATCH_LEN..=MAX_MATCH_LEN).contains(&match_len));
        debug_assert!((MIN_DIS..=MAX_DIS).contains(&dist));

        let lit_len = literals.len();
        if lit_len < 7 {
            if self.back - self.front < 3 + lit_len {
                return Err(self.oom_err(3, lit_len));
            }
            let norm_match = (match_len - MIN_MATCH_LEN + 1) as u8;
            let dbytes = ((dist - MIN_DIS) as u16).to_le_bytes();
            let ctrl = &mut self.dst[self.front..self.front + 3];
            ctrl[0] = ((lit_len as u8) << 5) | norm_match;
            ctrl[1] = dbytes[0];
            ctrl[2] = dbytes[1];
            self.front += 3;
        } else {
            self.emit_ctrl_long(lit_len, dist, match_len)?;
        }

        if lit_len > 0 {
            let old_back = self.back;
            self.back = old_back - lit_len;
            self.dst[self.back..old_back].copy_from_slice(literals);
        }

        #[cfg(debug_assertions)]
        {
            self.produced += lit_len + match_len;
        }
        Ok(())
    }

    /// Emit one Light sequence taking literals directly from `src[lit..pos]`.
    ///
    /// Uses a fixed 16-byte wildcard copy into unused gap space when `1 <= lit_len <= 16`,
    /// `pos >= 16`, and at least 16 gap bytes remain — matching upstream C++'s short-literal
    /// fast path under `#![forbid(unsafe_code)]`.
    #[cfg(feature = "alloc")]
    #[inline(always)]
    pub(crate) fn emit_sequence_from(
        &mut self,
        src: &[u8],
        lit: usize,
        pos: usize,
        dist: usize,
        match_len: usize,
    ) -> Result<(), Error> {
        debug_assert!((MIN_MATCH_LEN..=MAX_MATCH_LEN).contains(&match_len));
        debug_assert!((MIN_DIS..=MAX_DIS).contains(&dist));
        debug_assert!(lit <= pos && pos <= src.len());

        let lit_len = pos - lit;
        if lit_len < 7 {
            if self.back - self.front < 3 + lit_len {
                return Err(self.oom_err(3, lit_len));
            }
            let norm_match = (match_len - MIN_MATCH_LEN + 1) as u8;
            let dbytes = ((dist - MIN_DIS) as u16).to_le_bytes();
            let ctrl = &mut self.dst[self.front..self.front + 3];
            ctrl[0] = ((lit_len as u8) << 5) | norm_match;
            ctrl[1] = dbytes[0];
            ctrl[2] = dbytes[1];
            self.front += 3;
        } else {
            self.emit_ctrl_long(lit_len, dist, match_len)?;
        }

        if lit_len > 0 {
            let old_back = self.back;
            let new_back = old_back - lit_len;
            self.back = new_back;
            if lit_len <= 16 && pos >= 16 && old_back - self.front >= 16 {
                let src16: &[u8; 16] = src[pos - 16..pos].try_into().unwrap();
                let dst16: &mut [u8; 16] =
                    (&mut self.dst[old_back - 16..old_back]).try_into().unwrap();
                *dst16 = *src16;
            } else {
                self.dst[new_back..old_back].copy_from_slice(&src[lit..pos]);
            }
        }

        #[cfg(debug_assertions)]
        {
            self.produced += lit_len + match_len;
        }
        Ok(())
    }

    /// Close the gap between the forward control stream and reverse literal runs,
    /// write the 8-byte suffix count, and append the raw trailing `suffix`.
    pub fn finish(mut self, suffix: &[u8]) -> Result<usize, Error> {
        crate::zone!("light.encode.emit");
        debug_assert!(suffix.len() >= LITERAL_SUFFIX_MIN);
        #[cfg(debug_assertions)]
        debug_assert_eq!(self.produced + suffix.len(), self.src_len);

        let cap = self.dst.len();
        let lit_bytes = cap - self.back;
        let total = self.front + lit_bytes + suffix.len();
        if total > cap {
            return Err(Error::OutputBufferTooSmall {
                needed: total,
                available: self.orig_available,
            });
        }

        if self.back < cap {
            self.dst.copy_within(self.back..cap, self.front);
            self.front += lit_bytes;
        }

        self.dst[HEADER_SIZE..NON_SMALL_PREFIX]
            .copy_from_slice(&(suffix.len() as u64).to_le_bytes());
        self.dst[self.front..total].copy_from_slice(suffix);
        Ok(total)
    }
}

#[cfg(test)]
mod tests {
    use alloc::{vec, vec::Vec};

    use super::*;
    use crate::{fixtures, light::decode_into};

    #[test]
    fn writer_reproduces_worked_ramp256_l3_exact_bytes() {
        let plain = fixtures::ramp256();
        let expected = fixtures::worked_ramp256_l3_raw();

        // Exact-sized buffer (128 bytes) must succeed without needing compress_bound.
        let mut dst = vec![0u8; expected.len()];
        let mut w = LightWriter::new(&mut dst, plain.len()).unwrap();
        w.emit_sequence(&plain[0..64], 64, 32).unwrap();
        w.emit_sequence(&[], 64, 32).unwrap();
        w.emit_sequence(&[], 128, 32).unwrap();
        w.emit_sequence(&[], 128, 32).unwrap();
        w.emit_sequence(&[], 128, 32).unwrap();
        let n = w.finish(&plain[224..256]).unwrap();
        assert_eq!(n, 128);
        assert_eq!(dst, expected);
    }

    #[test]
    fn writer_small_mode_and_tight_buffer_errors() {
        let mut dst = [0u8; 7];
        assert_eq!(
            write_small(b"", &mut dst),
            Err(Error::OutputBufferTooSmall {
                needed: 8,
                available: 7
            })
        );

        let mut exact = [0u8; 40];
        let src: Vec<u8> = (0..32).collect();
        let written = write_small(&src, &mut exact).unwrap();
        assert_eq!(written, 40);
        let mut dec = [0u8; 32];
        assert_eq!(decode_into(&exact, &mut dec), Ok(32));
        assert_eq!(&dec[..], &src[..]);

        // Non-small buffer too small fails cleanly without panicking.
        let mut tiny = [0u8; 100];
        let mut w = LightWriter::new(&mut tiny, 256).unwrap();
        w.emit_sequence(&[0xAA; 64], 64, 32).unwrap();
        let err = w.finish(&[0xBB; 160]).unwrap_err();
        assert!(matches!(err, Error::OutputBufferTooSmall { .. }));
    }
}
