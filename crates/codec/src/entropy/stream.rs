//! Incremental Entropy decode with the raw edges supplied up front.
//!
//! Normal streams end in 32 bytes of prefix and 48 bytes of suffix. Block
//! zero can reference that prefix immediately. Give the trailer to the
//! constructor, then feed **only the blocks** between header and trailer.
//! Small streams (`<= 128` bytes) instead have just a header and raw payload.
//!
//! ```
//! use misa77::{EncodeConfig, HEADER_SIZE, Header, Level, Step, StreamConfig, encode_vec};
//! use misa77::entropy::{RAW_SIZE, StreamDecoder};
//!
//! let plain = b"history across blocks\n".repeat(16_000);
//! let wire = encode_vec(&plain, EncodeConfig { level: Level::L11 })?;
//! let (mut blocks, trailer) = wire[HEADER_SIZE..].split_at(wire.len() - HEADER_SIZE - RAW_SIZE);
//! let mut dec = StreamDecoder::new(Header::parse(&wire)?, trailer.try_into().unwrap(),
//!                                  StreamConfig::default())?;
//! let mut restored = Vec::new();
//! loop {
//!     let p = dec.step(blocks)?;
//!     blocks = &blocks[p.consumed..];
//!     restored.extend_from_slice(dec.output());
//!     dec.consume_output(dec.output().len());
//!     match p.status {
//!         Step::Output => continue,
//!         Step::Done => break,
//!         Step::NeedInput { .. } => panic!("complete body supplied"),
//!     }
//! }
//! dec.finish(blocks)?;
//! assert_eq!(restored, plain);
//! # Ok::<(), misa77::Error>(())
//! ```

use alloc::vec::Vec;

use super::{
    BLOCK_SIZE, EntropyScratch, INITIAL_DIS, MAX_DIS, MODE_STORED, MODE_SUB_DELTA, PREFIX_SIZE,
    RAW_SIZE, SUFFIX_SIZE,
    decode::{decode_coded_block, parse_coded_header},
};
use crate::{CorruptKind, Error, Format, Header, MAX_SRC_SIZE, Step, StepProgress, StreamConfig};

/// Entropy state for a caller-owned contiguous history and output window.
///
/// The state owns neither the input nor the window. Absolute positions stay
/// `u64` even on targets where a single slice cannot span the stream.
#[derive(Clone, Debug)]
pub struct BlockState {
    total_len: u64,
    produced: u64,
    trailer: Option<[u8; RAW_SIZE]>,
    repeat: usize,
    needed: usize,
    poisoned: Option<Error>,
}

impl BlockState {
    /// Retain this many preceding plaintext bytes after DELTA restoration.
    pub const HISTORY_LEN: usize = MAX_DIS + 1;
    /// Writable scratch space past the end of a body block for fixed-width copies.
    pub const SLACK: usize = 512;

    /// Start a normal Entropy stream with its mandatory 80-byte EOF trailer.
    pub fn new(hdr: Header, trailer: [u8; RAW_SIZE]) -> Result<Self, Error> {
        Self::init(hdr, Some(trailer))
    }

    /// Start a small Entropy stream (`<= 128` bytes), which has no trailer.
    pub fn new_small(hdr: Header) -> Result<Self, Error> {
        Self::init(hdr, None)
    }

    fn init(hdr: Header, trailer: Option<[u8; RAW_SIZE]>) -> Result<Self, Error> {
        if hdr.format != Format::Entropy {
            return Err(Error::InvalidFlags(hdr.format.flags()));
        }
        if hdr.uncompressed_len > MAX_SRC_SIZE {
            return Err(Error::UncompressedSizeTooLarge(hdr.uncompressed_len));
        }
        if hdr.is_small() != trailer.is_none() {
            return Err(Error::InvalidEntropyTrailer);
        }
        Ok(Self {
            total_len: hdr.uncompressed_len,
            produced: 0,
            trailer,
            repeat: INITIAL_DIS,
            needed: if hdr.is_small() {
                hdr.uncompressed_len as usize
            } else {
                1
            },
            poisoned: None,
        })
    }

    /// Plaintext bytes produced so far, including any undrained output.
    pub const fn produced(&self) -> u64 {
        self.produced
    }

    /// Declared plaintext length.
    pub const fn total_len(&self) -> u64 {
        self.total_len
    }

    /// Whether the entire plaintext (including the suffix) has been decoded.
    pub const fn is_done(&self) -> bool {
        self.produced == self.total_len
    }

    /// Contiguous output space needed for the next step, excluding history
    /// and [`Self::SLACK`]. Zero indicates completion.
    pub const fn next_len(&self) -> usize {
        if self.is_done() {
            return 0;
        }
        if self.trailer.is_none() {
            return self.total_len as usize;
        }
        if self.produced == 0 {
            return PREFIX_SIZE;
        }
        let left = self.total_len - SUFFIX_SIZE as u64 - self.produced;
        if left == 0 {
            return SUFFIX_SIZE;
        }
        let to_cut = BLOCK_SIZE - (self.produced as usize % BLOCK_SIZE);
        if left < to_cut as u64 {
            left as usize
        } else {
            to_cut
        }
    }

    fn history(&self) -> usize {
        self.produced.min(Self::HISTORY_LEN as u64) as usize
    }

    /// Emit one prefix, block, suffix or small payload into `win` at `*win_pos`.
    ///
    /// Retain the last `min(produced(), HISTORY_LEN)` plaintext bytes just before
    /// `*win_pos`, with room after it for [`Self::next_len`] bytes and
    /// [`Self::SLACK`] (no slack needed for raw edges or small streams).
    /// Drain `win[old_pos..*win_pos]` even on [`Step::Done`]. Before a step
    /// that would run out of room, slide the retained history to the front
    /// and adjust `*win_pos`. A short window is a retryable error.
    ///
    /// [`Step::NeedInput`] consumes nothing. Re-present the same bytes and
    /// enough more to meet `min_bytes`. Corrupt blocks poison the state;
    /// subsequent calls return the same error without advancing the cursor.
    pub fn step_into(
        &mut self,
        input: &[u8],
        win: &mut [u8],
        win_pos: &mut usize,
        scratch: &mut EntropyScratch,
    ) -> Result<StepProgress, Error> {
        self.step_with_limit(input, win, win_pos, scratch, None)
    }

    fn step_with_limit(
        &mut self,
        input: &[u8],
        win: &mut [u8],
        win_pos: &mut usize,
        scratch: &mut EntropyScratch,
        limit: Option<usize>,
    ) -> Result<StepProgress, Error> {
        if let Some(err) = self.poisoned {
            return Err(err);
        }
        if self.is_done() {
            return Ok(StepProgress {
                consumed: 0,
                status: Step::Done,
            });
        }
        let pos = *win_pos;
        let len = self.next_len();
        let history = self.history();
        if pos < history {
            return Err(Error::OutputBufferTooSmall {
                needed: history,
                available: pos,
            });
        }
        let body = self.trailer.is_some()
            && self.produced != 0
            && self.produced < self.total_len - SUFFIX_SIZE as u64;
        let needed = pos.saturating_add(len + if body { Self::SLACK } else { 0 });
        if win.len() < needed {
            return Err(Error::OutputBufferTooSmall {
                needed,
                available: win.len(),
            });
        }

        let consumed = if body {
            // Don't let unrelated bytes before the history count towards a
            // distance check, even when a caller starts at a nonzero cursor.
            let dst = &mut win[pos - history..];
            match self.decode_block(input, dst, history, len, scratch, limit) {
                Ok(n) => n,
                Err(Error::InputTooShort { needed, .. }) => {
                    self.needed = needed;
                    return Ok(StepProgress {
                        consumed: 0,
                        status: Step::NeedInput { min_bytes: needed },
                    });
                }
                Err(err) => {
                    self.poisoned = Some(err);
                    return Err(err);
                }
            }
        } else if let Some(trailer) = &self.trailer {
            let start = if self.produced == 0 { 0 } else { PREFIX_SIZE };
            win[pos..pos + len].copy_from_slice(&trailer[start..start + len]);
            0
        } else {
            if input.len() < len {
                return Ok(StepProgress {
                    consumed: 0,
                    status: Step::NeedInput { min_bytes: len },
                });
            }
            win[pos..pos + len].copy_from_slice(&input[..len]);
            len
        };
        *win_pos += len;
        self.produced += len as u64;
        self.needed = 1;
        Ok(StepProgress {
            consumed,
            status: if self.is_done() {
                Step::Done
            } else {
                Step::Output
            },
        })
    }

    fn decode_block(
        &mut self,
        input: &[u8],
        dst: &mut [u8],
        out: usize,
        len: usize,
        scratch: &mut EntropyScratch,
        limit: Option<usize>,
    ) -> Result<usize, Error> {
        crate::zone!("entropy.decode.block");
        let Some(&mode) = input.first() else {
            return Err(Error::InputTooShort {
                needed: 1,
                actual: 0,
            });
        };
        let (wire_len, coded) = if mode == MODE_STORED {
            (1 + len, None)
        } else if mode <= MODE_SUB_DELTA {
            let block = parse_coded_header(input, 0, input.len(), self.produced, len)?;
            block.check_huffman_sizes()?;
            (block.end(), Some(block))
        } else {
            return Err(Error::Corrupt(CorruptKind::InvalidBlockMode(mode)));
        };
        if let Some(limit) = limit
            && wire_len > limit
        {
            return Err(Error::BlockTooLarge {
                compressed: wire_len,
                limit,
            });
        }
        if input.len() < wire_len {
            return Err(Error::InputTooShort {
                needed: wire_len,
                actual: input.len(),
            });
        }
        if let Some(block) = coded {
            let cap = (self.total_len - RAW_SIZE as u64).min(BLOCK_SIZE as u64) as usize;
            scratch.ensure_capacity(cap);
            decode_coded_block::<true>(input, wire_len, block, dst, out, &mut self.repeat, scratch)
        } else {
            dst[out..out + len].copy_from_slice(&input[1..wire_len]);
            Ok(wire_len)
        }
    }

    /// Check completion at EOF and reject any unconsumed **body** bytes.
    /// The trailer supplied at construction is never part of `remaining_input`.
    pub fn finish(&self, remaining_input: &[u8]) -> Result<(), Error> {
        if let Some(err) = self.poisoned {
            return Err(err);
        }
        if !self.is_done() {
            return Err(Error::InputTooShort {
                needed: self.needed,
                actual: remaining_input.len(),
            });
        }
        if !remaining_input.is_empty() {
            return Err(Error::TrailingInput {
                consumed: 0,
                total: remaining_input.len(),
            });
        }
        Ok(())
    }
}

/// Owning Entropy decoder with reusable scratch and a contiguous shift window.
///
/// Uses at most the declared output size or 16 MiB of history plus a configurable
/// slab (default 16 MiB), plus scratch and slack. Never buffers compressed input.
/// See the [module example](crate::entropy::stream).
#[derive(Debug)]
pub struct StreamDecoder {
    state: BlockState,
    cfg: StreamConfig,
    scratch: EntropyScratch,
    win: Vec<u8>,
    read_pos: usize,
    write_pos: usize,
}

impl StreamDecoder {
    /// Construct a normal-mode decoder from the header and the last 80 wire bytes.
    pub fn new(hdr: Header, trailer: [u8; RAW_SIZE], cfg: StreamConfig) -> Result<Self, Error> {
        Self::init(hdr, Some(trailer), cfg)
    }

    /// Construct a decoder for small mode (`<= 128` bytes, no trailer).
    pub fn new_small(hdr: Header, cfg: StreamConfig) -> Result<Self, Error> {
        Self::init(hdr, None, cfg)
    }

    fn init(
        hdr: Header,
        trailer: Option<[u8; RAW_SIZE]>,
        cfg: StreamConfig,
    ) -> Result<Self, Error> {
        cfg.check_output_limit(hdr)?;
        let state = BlockState::init(hdr, trailer)?;
        let mut dec = Self {
            state,
            cfg,
            scratch: EntropyScratch::new(),
            win: Vec::new(),
            read_pos: 0,
            write_pos: 0,
        };
        dec.resize_window();
        Ok(dec)
    }

    /// Reuse the window, scratch and configuration for another normal stream.
    pub fn reset(&mut self, hdr: Header, trailer: [u8; RAW_SIZE]) -> Result<(), Error> {
        self.cfg.check_output_limit(hdr)?;
        self.state = BlockState::new(hdr, trailer)?;
        self.resize_window();
        Ok(())
    }

    /// Reuse the decoder for another small stream.
    pub fn reset_small(&mut self, hdr: Header) -> Result<(), Error> {
        self.cfg.check_output_limit(hdr)?;
        self.state = BlockState::new_small(hdr)?;
        self.resize_window();
        Ok(())
    }

    fn resize_window(&mut self) {
        let slab = self.cfg.slab_size.unwrap_or(16 << 20).max(BLOCK_SIZE);
        let cap = BlockState::HISTORY_LEN.saturating_add(slab);
        let body = self.total_len().min(cap as u64) as usize;
        let len = body + BlockState::SLACK;
        self.win.reserve_exact(len.saturating_sub(self.win.len()));
        self.win.resize(len, 0);
        self.read_pos = 0;
        self.write_pos = 0;
    }

    /// Decode one block or raw edge. While output is pending the next step
    /// consumes nothing. Input excludes the header and any EOF trailer.
    pub fn step(&mut self, input: &[u8]) -> Result<StepProgress, Error> {
        if !self.output().is_empty() {
            return Ok(StepProgress {
                consumed: 0,
                status: if self.is_done() {
                    Step::Done
                } else {
                    Step::Output
                },
            });
        }
        if self.win.len() - self.write_pos < self.state.next_len() + BlockState::SLACK {
            let keep = self.state.history();
            self.win
                .copy_within(self.write_pos - keep..self.write_pos, 0);
            self.read_pos = keep;
            self.write_pos = keep;
        }
        self.state.step_with_limit(
            input,
            &mut self.win,
            &mut self.write_pos,
            &mut self.scratch,
            self.cfg.max_block_compressed_bytes,
        )
    }

    /// Currently unread plaintext, available without copying.
    pub fn output(&self) -> &[u8] {
        &self.win[self.read_pos..self.write_pos]
    }

    /// Consume up to `n` bytes of [`Self::output`].
    pub fn consume_output(&mut self, n: usize) {
        self.read_pos += n.min(self.output().len());
    }

    /// Verify exact body consumption after [`Step::Done`] or report truncation at EOF.
    pub fn finish(&self, remaining_input: &[u8]) -> Result<(), Error> {
        self.state.finish(remaining_input)
    }

    /// Total plaintext bytes produced so far.
    pub const fn produced(&self) -> u64 {
        self.state.produced()
    }

    /// Declared plaintext length.
    pub const fn total_len(&self) -> u64 {
        self.state.total_len()
    }

    /// Whether all bytes have been decoded, including any pending output.
    pub const fn is_done(&self) -> bool {
        self.state.is_done()
    }

    /// Borrow the underlying block state.
    pub const fn state(&self) -> &BlockState {
        &self.state
    }

    /// Configuration supplied at construction.
    pub const fn config(&self) -> StreamConfig {
        self.cfg
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        EncodeConfig, HEADER_SIZE, Level, encode_vec,
        entropy::{BLOCK_HEADER_SIZE, CELL_SIZE, MODE_SUB_DELTA, decode_scalar},
        fixtures,
    };
    use alloc::vec;

    fn header(n: u64) -> Header {
        Header {
            format: Format::Entropy,
            uncompressed_len: n,
        }
    }

    fn drive(wire: &[u8]) -> Result<Vec<u8>, Error> {
        let hdr = Header::parse(wire)?;
        let mut body = &wire[HEADER_SIZE..];
        let mut dec = if hdr.is_small() {
            StreamDecoder::new_small(hdr, StreamConfig::default())?
        } else {
            let Some((blocks, trailer)) = body.split_last_chunk::<RAW_SIZE>() else {
                return Err(Error::InputTooShort {
                    needed: RAW_SIZE,
                    actual: body.len(),
                });
            };
            body = blocks;
            StreamDecoder::new(hdr, *trailer, StreamConfig::default())?
        };
        let mut visible = 0;
        let mut out = Vec::new();
        loop {
            let p = dec.step(&body[..visible])?;
            body = &body[p.consumed..];
            visible -= p.consumed;
            if let Step::NeedInput { min_bytes } = p.status {
                assert!(min_bytes > visible);
                if visible == body.len() {
                    return Err(dec.finish(body).unwrap_err());
                }
                visible = min_bytes.min(body.len());
                continue;
            }
            while !dec.output().is_empty() {
                let take = dec.output().len().min(173);
                out.extend_from_slice(&dec.output()[..take]);
                dec.consume_output(take);
                if !dec.output().is_empty() {
                    assert_eq!(
                        dec.step(&[]).unwrap(),
                        StepProgress {
                            consumed: 0,
                            status: p.status
                        }
                    );
                }
            }
            assert_eq!(dec.produced(), out.len() as u64);
            if p.status == Step::Done {
                dec.finish(body)?;
                return Ok(out);
            }
        }
    }

    #[test]
    fn incremental_levels_and_short_final_blocks_match_scalar() {
        for n in [0, 1, 128, 129, BLOCK_SIZE + SUFFIX_SIZE + 1] {
            let plain = fixtures::edge_payload(n, 42);
            let wire = encode_vec(&plain, EncodeConfig { level: Level::L11 }).unwrap();
            assert_eq!(drive(&wire).unwrap(), plain);
        }
        let plain = fixtures::walk64k();
        for level in [Level::L11, Level::L12, Level::L13] {
            let wire = encode_vec(&plain, EncodeConfig { level }).unwrap();
            let mut scalar = vec![0; plain.len()];
            decode_scalar(&wire, &mut scalar).unwrap();
            assert_eq!(drive(&wire).unwrap(), scalar);
        }
    }

    #[test]
    fn mutations_truncation_and_trailing_bytes_match_scalar() {
        let plain = fixtures::ramp256();
        let mut wire = encode_vec(&plain, EncodeConfig { level: Level::L11 }).unwrap();
        let mut scalar = vec![0; plain.len()];
        let mut compare = |wire: &[u8]| {
            let expected = decode_scalar(wire, &mut scalar);
            let got = drive(wire);
            assert_eq!(expected.is_ok(), got.is_ok());
            if let Ok(bytes) = got {
                assert_eq!(bytes, scalar);
            }
        };
        for i in HEADER_SIZE..wire.len() {
            compare(&wire[..i]);
            wire[i] ^= 0x81;
            compare(&wire);
            wire[i] ^= 0x81;
        }
        wire.push(0);
        compare(&wire);
    }

    #[test]
    fn caller_window_retries_and_rejects_a_distance_into_unrelated_bytes() {
        let mut state = BlockState::new(header(144), [0; RAW_SIZE]).unwrap();
        let mut win = vec![0; 100 + 144 + BlockState::SLACK];
        let mut scratch = EntropyScratch::new();
        let mut pos = 100;
        state
            .step_into(&[], &mut win, &mut pos, &mut scratch)
            .unwrap();
        assert_eq!(pos, 132);
        for mut bad_pos in [0, usize::MAX, win.len()] {
            assert!(matches!(
                state.step_into(&[], &mut win, &mut bad_pos, &mut scratch),
                Err(Error::OutputBufferTooSmall { .. })
            ));
        }
        // N(0,32) at distance 33 (only the 32-byte prefix exists), R(0,32).
        let mut block = vec![0; BLOCK_HEADER_SIZE];
        block[1] = 2;
        block[7] = 1;
        block.extend_from_slice(&[253, 129, 1, 0]);
        let err = Error::Corrupt(CorruptKind::DistanceOutOfBounds);
        assert_eq!(
            state.step_into(&block, &mut win, &mut pos, &mut scratch),
            Err(err)
        );
        assert_eq!(state.finish(&[]), Err(err));
        assert_eq!(pos, 132);
    }

    #[test]
    fn limits_before_buffering_poison_and_reset() {
        let cfg = StreamConfig::new()
            .with_max_output_size(200)
            .with_max_block_compressed_bytes(49);
        assert!(matches!(
            StreamDecoder::new_small(header(129), cfg),
            Err(Error::InvalidEntropyTrailer)
        ));
        assert!(matches!(
            StreamDecoder::new(header(128), [0; RAW_SIZE], cfg),
            Err(Error::InvalidEntropyTrailer)
        ));
        let mut dec = StreamDecoder::new(header(129), [7; RAW_SIZE], cfg).unwrap();
        dec.step(&[]).unwrap();
        assert_eq!(dec.output(), &[7; PREFIX_SIZE]);
        dec.consume_output(usize::MAX);
        let err = Error::BlockTooLarge {
            compressed: 50,
            limit: 49,
        };
        assert_eq!(dec.step(&[MODE_STORED]), Err(err));
        assert_eq!(dec.step(&[]), Err(err));
        assert_eq!(dec.finish(&[]), Err(err));
        assert!(matches!(
            dec.reset(header(201), [0; RAW_SIZE]),
            Err(Error::OutputLimitExceeded { .. })
        ));
        dec.reset(header(129), [0; RAW_SIZE]).unwrap();
        dec.step(&[]).unwrap();
        dec.consume_output(PREFIX_SIZE);
        let mut block = vec![0; BLOCK_HEADER_SIZE];
        block[1] = 1;
        block[16] = 1;
        block.extend_from_slice(&[255; 3]);
        assert_eq!(
            dec.step(&block),
            Err(Error::Corrupt(CorruptKind::InvalidHuffmanStream))
        );
        dec.reset_small(header(3)).unwrap();
        assert_eq!(dec.step(b"abc").unwrap().status, Step::Done);
        assert_eq!(dec.output(), b"abc");
        assert!(matches!(dec.finish(b"!"), Err(Error::TrailingInput { .. })));
    }

    #[test]
    fn stream_64mib_with_max_distance_and_delta_across_slides() {
        // Reuse a single stored block instead of materializing a 64 MiB fixture.
        let pattern = fixtures::edge_payload(BLOCK_SIZE, 42);
        let mut stored = vec![MODE_STORED];
        stored.extend_from_slice(&pattern);
        let mut trailer = [0x5a; RAW_SIZE];
        trailer[..PREFIX_SIZE].copy_from_slice(&pattern[..PREFIX_SIZE]);
        let n = 258 * BLOCK_SIZE + SUFFIX_SIZE;
        let mut dec = StreamDecoder::new(header(n as u64), trailer, StreamConfig::new()).unwrap();
        assert!(dec.win.capacity() < 33 << 20);
        dec.step(&[]).unwrap();
        dec.consume_output(PREFIX_SIZE);
        let mut first = stored[PREFIX_SIZE..].to_vec();
        first[0] = MODE_STORED;
        for i in 0..256 {
            let block = if i == 0 { &first } else { &stored };
            assert_eq!(dec.step(block).unwrap().consumed, block.len());
            assert_eq!(dec.output(), &block[1..]);
            dec.consume_output(BLOCK_SIZE);
        }
        // N(0,32) at MAX_DIS followed by repeats. Carry that distance over
        // a block boundary; alternating DELTA cells detect a shifted cut.
        for i in 0..2 {
            let mut block = vec![0; BLOCK_HEADER_SIZE];
            block[0] = MODE_SUB_DELTA;
            let count = BLOCK_SIZE / 32;
            block[1..4].copy_from_slice(&count.to_le_bytes()[..3]);
            let strides: Vec<_> = (0..BLOCK_SIZE / CELL_SIZE).map(|j| (j % 5) as u8).collect();
            block.extend_from_slice(&strides);
            let cmds = block.len();
            block.resize(cmds + count, 129);
            if i == 0 {
                block[13] = 1;
                block[cmds] = 253;
                block.extend_from_slice(&[255, 255, 255, 1, 1]);
            }
            assert_eq!(dec.step(&block).unwrap().consumed, block.len());
            let mut expected = pattern.clone();
            expected.rotate_right(MAX_DIS % BLOCK_SIZE);
            for j in 0..BLOCK_SIZE {
                let s = strides[j / CELL_SIZE] as usize;
                if s > 0 {
                    expected[j] = expected[j].wrapping_add(expected[j - s]);
                }
            }
            assert_eq!(dec.output(), expected);
            dec.consume_output(BLOCK_SIZE);
        }
        assert_eq!(dec.step(&[]).unwrap().status, Step::Done);
        assert_eq!(dec.output(), &[0x5a; SUFFIX_SIZE]);
        dec.finish(&[]).unwrap();
        assert_eq!(dec.produced(), n as u64);
    }
}
