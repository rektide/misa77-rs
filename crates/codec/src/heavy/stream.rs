//! Incremental sans-IO Heavy (`flags = 0x01` / `0x05`) streaming decoders.
//!
//! This module implements two layered sans-IO decoders matching ADR-0001:
//!
//! - **Layer 1 — [`BlockState`]** (`#![no_std]`, zero heap allocation):
//!   operates directly on a caller-provided contiguous history + output window
//!   slice `&mut [u8]`. Supports both whole-block decoding and intra-block
//!   resumable pauses so adversarial high-expansion blocks (e.g. repeated
//!   `R(0, 65536)` tokens) decode cleanly inside a bounded slab.
//! - **Layer 2 — `StreamDecoder`** (`#[cfg(feature = "alloc")]`):
//!   wraps [`BlockState`] with an owned contiguous shift-window buffer and
//!   [`crate::stream::StreamConfig`], exposing native backpressure through
//!   `StreamDecoder::output` and `StreamDecoder::consume_output`.
//!
//! # Upstream Compatibility
//!
//! **Intentional Rust extension (not present in upstream C++ `misa77` `0.9.0` / `8abad1d`):**
//! Upstream's C++ library only offers whole-buffer `misa77::decompress`. Because the
//! Heavy wire format is strictly forward-ordered (9-byte block headers followed by
//! self-contained `cmd`/`off`/`lit` streams and bounded history windows of `65,568` B
//! for Codebook S or `16,777,248` B for Codebook A), this module decodes standard
//! upstream Heavy streams incrementally in bounded RAM without any wire changes:
//! - Shares the batched fast block kernel with [`crate::heavy::decode_fast`] via
//!   `const RESUMABLE: bool`, enabling intra-block pausing on slab exhaustion with zero
//!   cost on the non-resumable whole-slice path.
//! - Enforces [`crate::stream::StreamConfig::max_block_compressed_bytes`] (zip-bomb
//!   block cap), [`crate::stream::StreamConfig::max_output_size`], unread block offset
//!   checks ([`CorruptKind::UnusedBlockBytes`]), and exact trailing-byte checks
//!   ([`Error::TrailingInput`]) in `finish`.
//!
//! # Example (`StreamDecoder`)
//!
//! ```
//! # #[cfg(feature = "alloc")] {
//! use misa77::{
//!     EncodeConfig, HEADER_SIZE, Header, Level, Step, StreamConfig, encode_vec,
//!     heavy::StreamDecoder,
//! };
//!
//! let plain = b"heavy streaming window example ".repeat(200);
//! let compressed = encode_vec(&plain, EncodeConfig { level: Level::L6 })?;
//!
//! let hdr = Header::parse(&compressed)?;
//! let mut dec = StreamDecoder::new(hdr, StreamConfig::default())?;
//! let mut input = &compressed[HEADER_SIZE..];
//! let mut restored = Vec::new();
//!
//! loop {
//!     let p = dec.step(input)?;
//!     input = &input[p.consumed..];
//!     match p.status {
//!         Step::Output => {
//!             restored.extend_from_slice(dec.output());
//!             let n = dec.output().len();
//!             dec.consume_output(n);
//!         }
//!         Step::Done => {
//!             restored.extend_from_slice(dec.output());
//!             let n = dec.output().len();
//!             dec.consume_output(n);
//!             dec.finish(input)?;
//!             break;
//!         }
//!         Step::NeedInput { .. } => panic!("full slice already provided"),
//!     }
//! }
//! assert_eq!(restored, plain);
//! # }
//! # Ok::<(), misa77::Error>(())
//! ```

#[cfg(feature = "alloc")]
use alloc::vec;
#[cfg(feature = "alloc")]
use alloc::vec::Vec;

#[cfg(feature = "alloc")]
use crate::stream::StreamConfig;
use crate::{
    codebook::{TABLES_A, TABLES_S},
    error::{CorruptKind, Error},
    heavy::decode::{
        BLOCK_HEADER_SIZE, BlockChunkStatus, BlockCursor, LITERAL_SUFFIX_MIN,
        decode_fast_block_chunk, read_u24_le,
    },
    stream::{Step, StepProgress},
    wire::{Format, HEAVY_SMALL_LIM, Header, HeavyCodebook, MAX_SRC_SIZE},
};

/// Maximum single-token output length across Heavy codebooks (`R(0, 65536)`).
#[cfg(feature = "alloc")]
const MAX_SINGLE_TOKEN_OUT: usize = 65_536;

/// Active mid-block decode state retained across intra-block slab pauses.
#[derive(Copy, Clone, Debug)]
struct ActiveBlock {
    wire_len: usize,
    cursor: BlockCursor,
}

/// Zero-allocation block-level sans-IO state machine for Heavy streams.
///
/// Compiles under `--no-default-features` (`#![no_std]`, zero heap allocation)
/// and uses 64-bit stream position counters so streams larger than `4 GiB`
/// decode cleanly even on 32-bit targets.
///
/// # Caller Window Invariants
///
/// For non-small streams (`hdr.uncompressed_len > 32`), the caller provides a
/// contiguous buffer `win` and cursor `win_pos`:
/// - Before calling [`BlockState::step_into`], `win[..*win_pos]` must retain at
///   least `min(produced(), history_len())` trailing decoded bytes immediately
///   preceding `*win_pos`.
/// - `win` must provide at least [`BlockState::SLACK`] bytes past the active
///   writable slab (`*win_pos + SLACK <= win.len()`).
/// - When [`BlockState::step_into`] returns [`Step::Output`], drain
///   `win[old_pos..*win_pos]` and, once ready for more output, slide the last
///   `keep = (*win_pos).min(state.history_len())` bytes to `win[0..keep]` and
///   set `*win_pos = keep`.
/// - When pausing mid-block (`Step::Output`), the paused block's wire bytes are
///   NOT counted in [`StepProgress::consumed`]; the caller must keep those bytes
///   at the front of `input` on the next call.
#[derive(Clone, Debug)]
pub struct BlockState {
    codebook: HeavyCodebook,
    total_len: u64,
    produced: u64,
    repeat_v: Option<usize>,
    active_block: Option<ActiveBlock>,
    poisoned: Option<Error>,
}

impl BlockState {
    /// Minimum scratch slack required past the writable slab end in `win`.
    ///
    /// Exceeds the Heavy fast-loop group slack (`376` bytes) and `32`-byte
    /// fixed-width match copy overshoot so the zero-bounds-check SIMD/scalar
    /// kernels run verbatim on `win`.
    pub const SLACK: usize = 512;

    /// Wire-format upper bound on a single Heavy block's compressed length
    /// (`9 + 3 * (2^24 - 1) = 50,331,654` bytes).
    pub const MAX_BLOCK_COMPRESSED_BYTES: usize = BLOCK_HEADER_SIZE + 3 * ((1 << 24) - 1);

    /// Construct a Heavy block state machine from a validated stream [`Header`].
    ///
    /// The input slices subsequently passed to [`BlockState::step_into`] begin
    /// immediately after the 8-byte stream header.
    ///
    /// # Errors
    ///
    /// - [`Error::InvalidFlags`] if `hdr.format` is not [`Format::Heavy`].
    /// - [`Error::UncompressedSizeTooLarge`] if `hdr.uncompressed_len > MAX_SRC_SIZE`.
    pub fn new(hdr: Header) -> Result<Self, Error> {
        let Format::Heavy(codebook) = hdr.format else {
            return Err(Error::InvalidFlags(hdr.format.flags()));
        };
        if hdr.uncompressed_len > MAX_SRC_SIZE {
            return Err(Error::UncompressedSizeTooLarge(hdr.uncompressed_len));
        }
        Ok(Self {
            codebook,
            total_len: hdr.uncompressed_len,
            produced: 0,
            repeat_v: None,
            active_block: None,
            poisoned: None,
        })
    }

    /// Required retained plaintext history window in bytes.
    ///
    /// Returns `65_568` (`64 KiB + 32 B`) for [`HeavyCodebook::S`] and
    /// `16_777_248` (`16 MiB + 32 B`) for [`HeavyCodebook::A`].
    #[must_use]
    pub const fn history_len(&self) -> usize {
        match self.codebook {
            HeavyCodebook::S => TABLES_S.max_dis,
            HeavyCodebook::A => TABLES_A.max_dis,
        }
    }

    /// Total plaintext bytes decoded so far across all completed and paused steps.
    #[must_use]
    pub const fn produced(&self) -> u64 {
        self.produced
    }

    /// Declared uncompressed stream length from the parsed [`Header`].
    #[must_use]
    pub const fn total_len(&self) -> u64 {
        self.total_len
    }

    /// Returns `true` once all [`BlockState::total_len`] plaintext bytes have been decoded.
    #[must_use]
    pub const fn is_done(&self) -> bool {
        self.produced == self.total_len
    }

    /// Active Heavy command codebook (`A` or `S`).
    #[must_use]
    pub const fn codebook(&self) -> HeavyCodebook {
        self.codebook
    }

    /// Return the fatal poison error if this state machine has entered a poisoned state.
    #[cfg(feature = "alloc")]
    pub(crate) const fn poison_error(&self) -> Option<Error> {
        self.poisoned
    }

    /// Verify stream completion and reject any unexpected trailing wire bytes.
    ///
    /// Call this after [`Step::Done`] (or upon reaching input EOF) with whatever
    /// unconsumed bytes remain in the caller's input buffer.
    ///
    /// # Errors
    ///
    /// - Returns the original fatal error if the state machine was poisoned by an
    ///   earlier decode error.
    /// - [`Error::InputTooShort`] if the stream has not yet produced all
    ///   [`BlockState::total_len`] bytes.
    /// - [`Error::TrailingInput`] if `remaining_input` is non-empty after completion.
    pub fn finish(&self, remaining_input: &[u8]) -> Result<(), Error> {
        if let Some(err) = self.poisoned {
            return Err(err);
        }
        if !self.is_done() {
            let needed = if self.total_len <= HEAVY_SMALL_LIM {
                self.total_len as usize
            } else if let Some(active) = self.active_block {
                active.wire_len
            } else if remaining_input.len() >= BLOCK_HEADER_SIZE {
                let tok_cnt = read_u24_le(remaining_input, 0);
                let off_cnt = read_u24_le(remaining_input, 3);
                let lit_cnt = read_u24_le(remaining_input, 6);
                BLOCK_HEADER_SIZE + tok_cnt + off_cnt + lit_cnt
            } else {
                BLOCK_HEADER_SIZE
            };
            return Err(Error::InputTooShort {
                needed,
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

    /// Decode forward into caller-owned contiguous window `win` starting at `*win_pos`.
    ///
    /// Advances `*win_pos` by the number of newly written plaintext bytes in
    /// `win[old_pos..*win_pos]` and returns a [`StepProgress`] reporting how many
    /// bytes were consumed from the front of `input` and the next required action.
    ///
    /// On a fatal stream error (such as [`Error::Corrupt`]), this state machine
    /// becomes poisoned: `*win_pos` is not advanced past valid previously emitted
    /// output, and all subsequent calls to `step_into` or [`BlockState::finish`]
    /// immediately return the same error.
    ///
    /// # Errors
    ///
    /// - [`Error::OutputBufferTooSmall`] if `*win_pos > win.len()`, if `win` does
    ///   not retain required history (`min(produced(), history_len())`), if `win`
    ///   lacks [`BlockState::SLACK`] bytes past the writable slab, or if `win` is
    ///   too small to fit the next token even after sliding.
    /// - [`Error::InputTooShort`] if resuming a paused mid-block decode and the
    ///   caller violated the contract by passing fewer bytes than the active
    ///   block's compressed wire length.
    /// - [`Error::Corrupt`] if the Heavy bitstream violates wire-format invariants
    ///   (poisons the state machine).
    pub fn step_into(
        &mut self,
        input: &[u8],
        win: &mut [u8],
        win_pos: &mut usize,
    ) -> Result<StepProgress, Error> {
        self.step_into_inner(input, win, win_pos, None)
    }

    pub(crate) fn step_into_inner(
        &mut self,
        input: &[u8],
        win: &mut [u8],
        win_pos: &mut usize,
        max_block_compressed_bytes: Option<usize>,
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
        if *win_pos > win.len() {
            return Err(Error::OutputBufferTooSmall {
                needed: *win_pos,
                available: win.len(),
            });
        }

        // Small mode (uncompressed_len <= 32): single raw payload copy, no block headers.
        if self.total_len <= HEAVY_SMALL_LIM {
            let n = self.total_len as usize;
            if win.len() - *win_pos < n {
                return Err(Error::OutputBufferTooSmall {
                    needed: *win_pos + n,
                    available: win.len(),
                });
            }
            if input.len() < n {
                return Ok(StepProgress {
                    consumed: 0,
                    status: Step::NeedInput { min_bytes: n },
                });
            }
            win[*win_pos..*win_pos + n].copy_from_slice(&input[..n]);
            *win_pos += n;
            self.produced = self.total_len;
            return Ok(StepProgress {
                consumed: n,
                status: Step::Done,
            });
        }

        // Normal mode (uncompressed_len > 32): verify retained history and slack invariants.
        let required_history = self.produced.min(self.history_len() as u64) as usize;
        if *win_pos < required_history {
            return Err(Error::OutputBufferTooSmall {
                needed: required_history,
                available: *win_pos,
            });
        }
        let Some(slab_cap_abs) = win.len().checked_sub(Self::SLACK) else {
            return Err(Error::OutputBufferTooSmall {
                needed: Self::SLACK,
                available: win.len(),
            });
        };
        if *win_pos > slab_cap_abs {
            return Err(Error::OutputBufferTooSmall {
                needed: *win_pos + Self::SLACK,
                available: win.len(),
            });
        }

        // Before the first full history window is filled, slice off any leading
        // caller prefix so local `out == produced` and distance checks match
        // `decode_scalar` identically without extra hot-loop arithmetic.
        let base = if self.produced < self.history_len() as u64 {
            *win_pos - (self.produced as usize)
        } else {
            0
        };
        let work = &mut win[base..];
        let slab_cap = slab_cap_abs - base;
        let mut out = *win_pos - base;
        let initial_out = out;
        let mut consumed = 0usize;

        while self.produced < self.total_len {
            let rem_in = &input[consumed..];
            let mut active = if let Some(active) = self.active_block {
                if rem_in.len() < active.wire_len {
                    return Err(Error::InputTooShort {
                        needed: active.wire_len,
                        actual: rem_in.len(),
                    });
                }
                active
            } else {
                if rem_in.len() < BLOCK_HEADER_SIZE {
                    *win_pos = base + out;
                    return Ok(StepProgress {
                        consumed,
                        status: Step::NeedInput {
                            min_bytes: BLOCK_HEADER_SIZE,
                        },
                    });
                }
                let tok_cnt = read_u24_le(rem_in, 0);
                let off_cnt = read_u24_le(rem_in, 3);
                let lit_cnt = read_u24_le(rem_in, 6);
                let wire_len = BLOCK_HEADER_SIZE + tok_cnt + off_cnt + lit_cnt;

                if let Some(limit) = max_block_compressed_bytes
                    && wire_len > limit
                {
                    let err = Error::BlockTooLarge {
                        compressed: wire_len,
                        limit,
                    };
                    self.poisoned = Some(err);
                    return Err(err);
                }

                if rem_in.len() < wire_len {
                    *win_pos = base + out;
                    return Ok(StepProgress {
                        consumed,
                        status: Step::NeedInput {
                            min_bytes: wire_len,
                        },
                    });
                }

                if tok_cnt == 0 {
                    if off_cnt != 0 {
                        let err = Error::Corrupt(CorruptKind::UnusedBlockBytes);
                        self.poisoned = Some(err);
                        return Err(err);
                    }
                    if (lit_cnt as u64) > (self.total_len - self.produced) {
                        let err = Error::Corrupt(CorruptKind::OutputSizeMismatch);
                        self.poisoned = Some(err);
                        return Err(err);
                    }
                }

                let cp = BLOCK_HEADER_SIZE;
                let cp_end = cp + tok_cnt;
                let op = cp_end;
                let op_end = op + off_cnt;
                let lp = op_end;
                let lp_end = lp + lit_cnt;
                ActiveBlock {
                    wire_len,
                    cursor: BlockCursor {
                        cp,
                        cp_end,
                        op,
                        op_end,
                        lp,
                        lp_end,
                    },
                }
            };

            let block_src = &rem_in[..active.wire_len];

            // Raw literal block or resumed trailing-literal tail: copy directly in bounded chunks.
            if active.cursor.cp == active.cursor.cp_end {
                let trailing = active.cursor.lp_end - active.cursor.lp;
                if (trailing as u64) > (self.total_len - self.produced) {
                    let err = Error::Corrupt(CorruptKind::OutputSizeMismatch);
                    self.poisoned = Some(err);
                    return Err(err);
                }
                let slab_avail = slab_cap - out;
                let take = trailing.min(slab_avail);
                if take > 0 {
                    work[out..out + take]
                        .copy_from_slice(&block_src[active.cursor.lp..active.cursor.lp + take]);
                    active.cursor.lp += take;
                    out += take;
                    self.produced += take as u64;
                }
                if active.cursor.lp == active.cursor.lp_end {
                    self.active_block = None;
                    consumed += active.wire_len;
                    continue;
                }
                if out == initial_out && consumed == 0 {
                    let keep = self.produced.min(self.history_len() as u64) as usize;
                    if slab_cap_abs.saturating_sub(keep) < 1 {
                        return Err(Error::OutputBufferTooSmall {
                            needed: keep + 1 + Self::SLACK,
                            available: win.len(),
                        });
                    }
                }
                self.active_block = Some(active);
                *win_pos = base + out;
                return Ok(StepProgress {
                    consumed,
                    status: Step::Output,
                });
            }

            // Tokenized block chunk via existing batched SIMD/scalar Heavy fast kernel.
            crate::zone!("heavy.decode.block");
            let rem_before_suffix =
                (self.total_len - LITERAL_SUFFIX_MIN as u64).saturating_sub(self.produced);
            let stream_out_lim =
                out.saturating_add(usize::try_from(rem_before_suffix).unwrap_or(usize::MAX));
            let tok_slab_lim = slab_cap.min(stream_out_lim);
            let rem_total = self.total_len - self.produced;
            let stream_total_lim =
                out.saturating_add(usize::try_from(rem_total).unwrap_or(usize::MAX));

            let out_before = out;
            let chunk_res = match self.codebook {
                HeavyCodebook::A => decode_fast_block_chunk::<false>(
                    block_src,
                    work,
                    &mut active.cursor,
                    &mut out,
                    tok_slab_lim,
                    stream_out_lim,
                    slab_cap,
                    stream_total_lim,
                    &mut self.repeat_v,
                ),
                HeavyCodebook::S => decode_fast_block_chunk::<true>(
                    block_src,
                    work,
                    &mut active.cursor,
                    &mut out,
                    tok_slab_lim,
                    stream_out_lim,
                    slab_cap,
                    stream_total_lim,
                    &mut self.repeat_v,
                ),
            };

            match chunk_res {
                Ok(BlockChunkStatus::Complete) => {
                    self.produced += (out - out_before) as u64;
                    self.active_block = None;
                    consumed += active.wire_len;
                }
                Ok(BlockChunkStatus::SlabFull { min_needed }) => {
                    self.produced += (out - out_before) as u64;
                    if out == initial_out && consumed == 0 {
                        let keep = self.produced.min(self.history_len() as u64) as usize;
                        if slab_cap_abs.saturating_sub(keep) < min_needed {
                            return Err(Error::OutputBufferTooSmall {
                                needed: keep + min_needed + Self::SLACK,
                                available: win.len(),
                            });
                        }
                    }
                    self.active_block = Some(active);
                    *win_pos = base + out;
                    return Ok(StepProgress {
                        consumed,
                        status: Step::Output,
                    });
                }
                Err(err) => {
                    self.poisoned = Some(err);
                    return Err(err);
                }
            }
        }

        *win_pos = base + out;
        Ok(StepProgress {
            consumed,
            status: Step::Done,
        })
    }
}

/// Owning contiguous shift-window sans-IO streaming decoder for Heavy streams.
///
/// Wraps [`BlockState`] with an internal `Vec<u8>` window sized to retain the
/// codebook's history window plus a configurable output slab and slack:
/// - Default Codebook S (`flags = 0x05`): `68 KiB` history + `1 MiB` slab (`~1.1 MiB` total).
/// - Default Codebook A (`flags = 0x01`): `16 MiB + 4 KiB` history + `16 MiB` slab (`~32 MiB` total).
/// - Streams whose declared `uncompressed_len` fits inside `history + slab` allocate
///   only `uncompressed_len + SLACK` bytes and perform zero window slides.
///
/// # Backpressure
///
/// Call [`StreamDecoder::output`] to inspect unread decoded plaintext and
/// [`StreamDecoder::consume_output`] to advance the read cursor in arbitrarily
/// small chunks. The internal window only slides once unread output has been
/// drained and more room is needed.
#[cfg(feature = "alloc")]
#[derive(Clone, Debug)]
pub struct StreamDecoder {
    state: BlockState,
    cfg: StreamConfig,
    slab_size: usize,
    win: Vec<u8>,
    read_pos: usize,
    write_pos: usize,
}

#[cfg(feature = "alloc")]
impl StreamDecoder {
    /// Minimum enforced output slab size (`128 KiB`), guaranteeing any valid
    /// Heavy token (up to `R(0, 65536)`) always fits after a window slide.
    pub const MIN_SLAB_SIZE: usize = 128 * 1024;

    /// Default output slab size for [`HeavyCodebook::S`] (`1 MiB`).
    pub const DEFAULT_SLAB_S: usize = 1024 * 1024;

    /// Default output slab size for [`HeavyCodebook::A`] (`16 MiB`).
    pub const DEFAULT_SLAB_A: usize = 16 * 1024 * 1024;

    /// Construct a new owning Heavy [`StreamDecoder`] from a parsed 8-byte
    /// [`Header`] and [`StreamConfig`].
    ///
    /// Compressed bytes subsequently passed to [`StreamDecoder::step`] start
    /// immediately after the 8-byte stream header.
    ///
    /// # Errors
    ///
    /// - [`Error::InvalidFlags`] if `hdr.format` is not [`Format::Heavy`].
    /// - [`Error::UncompressedSizeTooLarge`] if `hdr.uncompressed_len > MAX_SRC_SIZE`.
    /// - [`Error::OutputLimitExceeded`] if `cfg.max_output_size` is set and
    ///   `hdr.uncompressed_len` exceeds it.
    pub fn new(hdr: Header, cfg: StreamConfig) -> Result<Self, Error> {
        cfg.check_output_limit(hdr)?;
        let state = BlockState::new(hdr)?;
        let (slab_size, win_len) = Self::window_layout(&state, cfg);
        Ok(Self {
            state,
            cfg,
            slab_size,
            win: vec![0u8; win_len],
            read_pos: 0,
            write_pos: 0,
        })
    }

    /// Reset this decoder for a new Heavy stream while reusing the internal
    /// window allocation whenever possible.
    ///
    /// # Errors
    ///
    /// - [`Error::InvalidFlags`] if `hdr.format` is not [`Format::Heavy`].
    /// - [`Error::UncompressedSizeTooLarge`] if `hdr.uncompressed_len > MAX_SRC_SIZE`.
    /// - [`Error::OutputLimitExceeded`] if `self.config().max_output_size` is
    ///   set and `hdr.uncompressed_len` exceeds it.
    pub fn reset(&mut self, hdr: Header) -> Result<(), Error> {
        self.cfg.check_output_limit(hdr)?;
        let state = BlockState::new(hdr)?;
        let (slab_size, win_len) = Self::window_layout(&state, self.cfg);
        self.state = state;
        self.slab_size = slab_size;
        self.win.resize(win_len, 0);
        self.read_pos = 0;
        self.write_pos = 0;
        Ok(())
    }

    /// Advance decoding using contiguous compressed bytes in `input` (starting
    /// after the 8-byte header).
    ///
    /// Automatically compacts (slides) the internal window once unread output
    /// has been drained and additional slab space is needed.
    ///
    /// # Errors
    ///
    /// - [`Error::BlockTooLarge`] if a block's compressed wire length exceeds
    ///   [`StreamConfig::max_block_compressed_bytes`] (poisons the decoder).
    /// - [`Error::InputTooShort`] if resuming a mid-block pause and `input` is
    ///   shorter than the paused block's compressed wire length.
    /// - [`Error::Corrupt`] if the bitstream violates Heavy format invariants
    ///   (poisons the decoder).
    pub fn step(&mut self, input: &[u8]) -> Result<StepProgress, Error> {
        if let Some(err) = self.state.poison_error() {
            return Err(err);
        }
        if self.state.is_done() {
            return Ok(StepProgress {
                consumed: 0,
                status: Step::Done,
            });
        }

        // Small mode (<= 32 B): no sliding or slack required.
        if self.state.total_len() <= HEAVY_SMALL_LIM {
            return self.state.step_into_inner(
                input,
                &mut self.win,
                &mut self.write_pos,
                self.cfg.max_block_compressed_bytes,
            );
        }

        let win_slab_end = self.win.len() - BlockState::SLACK;
        let rem_stream = self.state.total_len() - self.state.produced();
        let need_for_step = (MAX_SINGLE_TOKEN_OUT as u64).min(rem_stream) as usize;
        let unread = self.write_pos - self.read_pos;

        // If all pending output is drained and the tail of `win` cannot fit a full
        // single-token step, slide retained history to the start of `win`.
        if unread == 0 && win_slab_end.saturating_sub(self.write_pos) < need_for_step {
            let keep = self.write_pos.min(self.state.history_len());
            if self.write_pos > keep {
                self.win
                    .copy_within(self.write_pos - keep..self.write_pos, 0);
                self.write_pos = keep;
                self.read_pos = keep;
            }
        }

        let target_slab_end = self
            .read_pos
            .saturating_add(self.slab_size)
            .min(win_slab_end);
        let avail = target_slab_end.saturating_sub(self.write_pos);

        // Native backpressure: wait for the caller to drain unread output before
        // overwriting history or exceeding the configured slab budget.
        if avail < need_for_step && self.write_pos > self.read_pos {
            return Ok(StepProgress {
                consumed: 0,
                status: Step::Output,
            });
        }

        let slice_end = target_slab_end + BlockState::SLACK;
        self.state.step_into_inner(
            input,
            &mut self.win[..slice_end],
            &mut self.write_pos,
            self.cfg.max_block_compressed_bytes,
        )
    }

    /// Zero-copy slice of currently decoded, unconsumed plaintext bytes.
    #[must_use]
    pub fn output(&self) -> &[u8] {
        &self.win[self.read_pos..self.write_pos]
    }

    /// Mark the first `n` bytes of [`StreamDecoder::output`] as consumed.
    ///
    /// Values larger than `self.output().len()` are cleanly clamped to the
    /// available unread length.
    pub fn consume_output(&mut self, n: usize) {
        let take = n.min(self.write_pos - self.read_pos);
        self.read_pos += take;
    }

    /// Verify stream completion and reject any unexpected trailing wire bytes.
    ///
    /// # Errors
    ///
    /// - Returns the original fatal error if the decoder was poisoned.
    /// - [`Error::InputTooShort`] if the stream has not finished decoding.
    /// - [`Error::TrailingInput`] if `remaining_input` is non-empty.
    pub fn finish(&self, remaining_input: &[u8]) -> Result<(), Error> {
        self.state.finish(remaining_input)
    }

    /// Total plaintext bytes decoded so far (including unconsumed [`StreamDecoder::output`]).
    #[must_use]
    pub const fn produced(&self) -> u64 {
        self.state.produced()
    }

    /// Declared uncompressed stream length from the parsed [`Header`].
    #[must_use]
    pub const fn total_len(&self) -> u64 {
        self.state.total_len()
    }

    /// Returns `true` once all [`StreamDecoder::total_len`] plaintext bytes have been decoded.
    #[must_use]
    pub const fn is_done(&self) -> bool {
        self.state.is_done()
    }

    /// Borrow the underlying Layer-1 [`BlockState`].
    #[must_use]
    pub const fn state(&self) -> &BlockState {
        &self.state
    }

    /// Return the [`StreamConfig`] this decoder was created with.
    #[must_use]
    pub const fn config(&self) -> StreamConfig {
        self.cfg
    }

    fn window_layout(state: &BlockState, cfg: StreamConfig) -> (usize, usize) {
        let default_slab = match state.codebook() {
            HeavyCodebook::S => Self::DEFAULT_SLAB_S,
            HeavyCodebook::A => Self::DEFAULT_SLAB_A,
        };
        let slab_size = cfg
            .slab_size
            .unwrap_or(default_slab)
            .max(Self::MIN_SLAB_SIZE);
        if state.total_len() <= HEAVY_SMALL_LIM {
            return (slab_size, state.total_len() as usize);
        }
        // Round history up to a 4 KiB page boundary for cache/page-friendly shifts.
        let hist_alloc = (state.history_len() + 4095) & !4095;
        let max_win_body = hist_alloc.saturating_add(slab_size);
        let body = if state.total_len() <= max_win_body as u64 {
            state.total_len() as usize
        } else {
            max_win_body
        };
        (slab_size, body.saturating_add(BlockState::SLACK))
    }
}

#[cfg(test)]
mod no_alloc_tests {
    use super::*;
    use crate::wire::{HEADER_SIZE, Header};

    #[test]
    fn block_state_zero_alloc_stack_decode_small_and_ramp256() {
        // Empty stream (0 bytes)
        let hdr0 = Header {
            uncompressed_len: 0,
            format: Format::Heavy(HeavyCodebook::S),
        };
        let mut st0 = BlockState::new(hdr0).unwrap();
        assert!(st0.is_done());
        assert_eq!(st0.history_len(), 65_568);
        assert_eq!(st0.codebook(), HeavyCodebook::S);
        let mut pos = 0;
        let p = st0.step_into(&[], &mut [], &mut pos).unwrap();
        assert_eq!(
            p,
            StepProgress {
                consumed: 0,
                status: Step::Done
            }
        );
        assert_eq!(st0.finish(&[]), Ok(()));
        assert_eq!(
            st0.finish(&[1]),
            Err(Error::TrailingInput {
                consumed: 0,
                total: 1
            })
        );

        // Small mode (5 bytes)
        let hdr5 = Header {
            uncompressed_len: 5,
            format: Format::Heavy(HeavyCodebook::A),
        };
        let mut st5 = BlockState::new(hdr5).unwrap();
        assert_eq!(st5.history_len(), 16_777_248);
        assert_eq!(st5.codebook(), HeavyCodebook::A);
        let mut win5 = [0u8; 5];
        let mut pos5 = 0;
        assert_eq!(
            st5.step_into(b"hel", &mut win5, &mut pos5).unwrap(),
            StepProgress {
                consumed: 0,
                status: Step::NeedInput { min_bytes: 5 }
            }
        );
        assert_eq!(
            st5.step_into(b"hello!", &mut win5, &mut pos5).unwrap(),
            StepProgress {
                consumed: 5,
                status: Step::Done
            }
        );
        assert_eq!(&win5, b"hello");
        assert_eq!(pos5, 5);
        assert_eq!(st5.produced(), 5);
        assert_eq!(st5.total_len(), 5);
        assert_eq!(
            st5.finish(b"!"),
            Err(Error::TrailingInput {
                consumed: 0,
                total: 1
            })
        );
        assert_eq!(st5.finish(b""), Ok(()));

        // Worked ramp256 Heavy stream decoded into a fixed stack buffer (no heap!)
        let mut raw = [0u8; 119];
        let hdr_word = 256u64 | (0x05u64 << 56);
        raw[..HEADER_SIZE].copy_from_slice(&hdr_word.to_le_bytes());
        raw[8..17].copy_from_slice(&[4, 0, 0, 1, 0, 0, 97, 0, 0]);
        raw[17..21].copy_from_slice(&[0x06, 0xaf, 0x13, 0x10]);
        raw[21] = 0x1f;
        for b in 0..64u8 {
            raw[22 + b as usize] = b;
        }
        raw[86] = 0x00;
        for b in 32..64u8 {
            raw[87 + (b - 32) as usize] = b;
        }
        let hdr = Header::parse(&raw).unwrap();
        let mut st = BlockState::new(hdr).unwrap();
        let mut win = [0u8; 256 + BlockState::SLACK];
        let mut wp = 0usize;
        let prog = st
            .step_into(&raw[HEADER_SIZE..], &mut win, &mut wp)
            .unwrap();
        assert_eq!(prog.consumed, raw.len() - HEADER_SIZE);
        assert_eq!(prog.status, Step::Done);
        assert_eq!(wp, 256);
        for (i, &b) in win.iter().enumerate().take(256) {
            assert_eq!(b, (i & 63) as u8);
        }
        assert_eq!(st.finish(&[]), Ok(()));
    }

    #[test]
    fn block_state_rejects_tiny_or_misaligned_win_without_panicking() {
        let hdr = Header {
            uncompressed_len: 100,
            format: Format::Heavy(HeavyCodebook::S),
        };
        let mut st = BlockState::new(hdr).unwrap();
        let mut tiny = [0u8; 16];
        let mut pos = 0;
        assert!(matches!(
            st.step_into(&[0; 9], &mut tiny, &mut pos),
            Err(Error::OutputBufferTooSmall { .. })
        ));
        let mut pos_oob = 999;
        assert!(matches!(
            st.step_into(&[0; 9], &mut tiny, &mut pos_oob),
            Err(Error::OutputBufferTooSmall { .. })
        ));
        let mut exact_slack = [0u8; BlockState::SLACK];
        let mut pos_at_end = 1;
        assert!(matches!(
            st.step_into(&[0; 9], &mut exact_slack, &mut pos_at_end),
            Err(Error::OutputBufferTooSmall { .. })
        ));
    }
}

#[cfg(all(test, feature = "alloc"))]
mod tests {
    use alloc::{vec, vec::Vec};

    use super::*;
    use crate::{
        codebook::{HeavyEntry, HeavyKind, codebook_for},
        fixtures,
        heavy::{MIN_DIS, decode_scalar, encode_l6},
        wire::{HEADER_SIZE, Level},
    };

    /// Minimal Heavy stream builder for targeted streaming / slide / zip-bomb tests.
    struct StreamBuilder {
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

    impl StreamBuilder {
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
                seed: 0x1357_9BDF,
            }
        }

        fn rnd(&mut self) -> u8 {
            self.seed = self
                .seed
                .wrapping_mul(1_664_525)
                .wrapping_add(1_013_904_223);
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
                .expect("codebook must contain entry");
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
                let d = self.rep.expect("repeat must be initialized");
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

    /// Drive `StreamDecoder` with configurable input chunk size and output drain chunk size.
    /// Returns `(decoded_bytes, mid_block_pauses)` where `mid_block_pauses` counts
    /// `Step::Output` results with `consumed == 0`.
    fn drive_stream_decoder(
        wire: &[u8],
        cfg: StreamConfig,
        in_chunk: usize,
        out_drain: usize,
    ) -> Result<(Vec<u8>, usize), Error> {
        let hdr = Header::parse(wire)?;
        let mut dec = StreamDecoder::new(hdr, cfg)?;
        let payload = &wire[HEADER_SIZE..];
        let mut fed = 0usize;
        let mut in_buf: Vec<u8> = Vec::new();
        let mut out = Vec::with_capacity(hdr.uncompressed_len.min(4 * 1024 * 1024) as usize);
        let mut mid_block_pauses = 0usize;

        loop {
            let prog = dec.step(&in_buf)?;
            if prog.consumed > 0 {
                in_buf.drain(..prog.consumed);
            }
            match prog.status {
                Step::NeedInput { min_bytes } => {
                    if fed == payload.len() {
                        dec.finish(&in_buf)?;
                        unreachable!();
                    }
                    // Feed in chunks of `in_chunk` (at least 1 byte) to stress framing boundaries.
                    let want = in_chunk.max(1);
                    let take = want.min(payload.len() - fed);
                    in_buf.extend_from_slice(&payload[fed..fed + take]);
                    fed += take;
                    let _ = min_bytes;
                }
                Step::Output => {
                    if prog.consumed == 0 {
                        mid_block_pauses += 1;
                    }
                    if out_drain == usize::MAX {
                        out.extend_from_slice(dec.output());
                        let avail = dec.output().len();
                        dec.consume_output(avail);
                    } else {
                        let avail = dec.output().len();
                        let take = avail.min(out_drain);
                        out.extend_from_slice(&dec.output()[..take]);
                        dec.consume_output(take);
                    }
                }
                Step::Done => {
                    while !dec.output().is_empty() {
                        let take = dec.output().len().min(out_drain);
                        out.extend_from_slice(&dec.output()[..take]);
                        dec.consume_output(take);
                    }
                    break;
                }
            }
        }
        // Any remaining unfed bytes count as trailing input.
        in_buf.extend_from_slice(&payload[fed..]);
        dec.finish(&in_buf)?;
        Ok((out, mid_block_pauses))
    }

    /// Drive Layer-1 `BlockState` directly with a caller-owned sliding window of `hist + slab + SLACK`.
    fn drive_block_state(wire: &[u8], slab: usize) -> Result<(Vec<u8>, usize, usize), Error> {
        let hdr = Header::parse(wire)?;
        let mut state = BlockState::new(hdr)?;
        let hist = state.history_len();
        let win_len = if hdr.uncompressed_len <= HEAVY_SMALL_LIM {
            hdr.uncompressed_len as usize
        } else {
            hist + slab + BlockState::SLACK
        };
        let mut win = vec![0u8; win_len];
        let mut win_pos = 0usize;
        let payload = &wire[HEADER_SIZE..];
        let mut in_pos = 0usize;
        let mut out = Vec::new();
        let mut slides = 0usize;
        let mut mid_pauses = 0usize;

        loop {
            let old_pos = win_pos;
            let prog = state.step_into(&payload[in_pos..], &mut win, &mut win_pos)?;
            in_pos += prog.consumed;
            if win_pos > old_pos {
                out.extend_from_slice(&win[old_pos..win_pos]);
            }
            match prog.status {
                Step::NeedInput { .. } => {
                    state.finish(&payload[in_pos..])?;
                    unreachable!();
                }
                Step::Output => {
                    if prog.consumed == 0 {
                        mid_pauses += 1;
                    }
                    let keep = win_pos.min(hist);
                    if win_pos > keep {
                        win.copy_within(win_pos - keep..win_pos, 0);
                        win_pos = keep;
                        slides += 1;
                    }
                }
                Step::Done => break,
            }
        }
        state.finish(&payload[in_pos..])?;
        Ok((out, slides, mid_pauses))
    }

    fn encode_heavy_stream(plain: &[u8]) -> Vec<u8> {
        let bound = crate::compress_bound(plain.len() as u64, Level::L6).unwrap() as usize;
        let mut out = vec![0u8; bound];
        let mut scratch = crate::heavy::HeavyEncodeScratch::new();
        let n = encode_l6(plain, &mut out, &mut scratch).unwrap();
        out.truncate(n);
        out
    }

    #[test]
    fn differential_parity_all_l6_fixtures_default_and_tiny_slabs() {
        let cases: &[(&str, Vec<u8>)] = &[
            ("empty", Vec::new()),
            ("tiny1", vec![0x42]),
            ("tiny32", (0..32u8).collect()),
            ("edge33", (0..33u8).collect()),
            ("ramp256", fixtures::ramp256()),
            ("walk64k", fixtures::walk64k()),
            ("rep1m", fixtures::rep1m()),
            ("mixed1m", fixtures::mixed1m()),
            ("incomp1m", fixtures::incomp1m()),
        ];

        for (name, plain) in cases {
            let wire = encode_heavy_stream(plain);
            let mut scalar = vec![0u8; plain.len()];
            assert_eq!(decode_scalar(&wire, &mut scalar), Ok(plain.len()), "{name}");
            assert_eq!(scalar, *plain, "{name}");

            // Default slab
            let (dec_def, _) =
                drive_stream_decoder(&wire, StreamConfig::default(), usize::MAX, usize::MAX)
                    .unwrap();
            assert_eq!(dec_def, scalar, "default StreamDecoder mismatch on {name}");

            // Forced tiny slabs: 128 KiB and 130 KiB
            for slab in [128 * 1024, 130 * 1024] {
                let cfg = StreamConfig::default().with_slab_size(slab);
                let (dec_tiny, mid_pauses) = drive_stream_decoder(&wire, cfg, 4096, 4096).unwrap();
                assert_eq!(
                    dec_tiny, scalar,
                    "StreamDecoder slab={slab} mismatch on {name}"
                );
                if plain.len() >= 1_048_576 {
                    assert!(
                        mid_pauses > 0,
                        "expected mid-block pauses for {name} with slab={slab}"
                    );
                }

                // Layer-1 BlockState directly (for Codebook S or smaller fixtures, and 1 MiB too)
                let (bs_out, _, _) = drive_block_state(&wire, slab).unwrap();
                assert_eq!(bs_out, scalar, "BlockState slab={slab} mismatch on {name}");
            }
        }
    }

    #[test]
    fn chunked_input_and_partial_output_draining_backpressure() {
        let ramp = fixtures::worked_ramp256_l6_raw();
        let expected_ramp = fixtures::ramp256();
        for in_chunk in [1usize, 7, 64, 4096] {
            for out_drain in [137usize, 4096, usize::MAX] {
                let (out, _) =
                    drive_stream_decoder(&ramp, StreamConfig::default(), in_chunk, out_drain)
                        .unwrap();
                assert_eq!(out, expected_ramp);
            }
        }

        // Larger L6 stream (`rep1m`) fed in tiny chunks and drained 137 B at a time
        let rep = fixtures::rep1m();
        let wire = encode_heavy_stream(&rep);
        let cfg = StreamConfig::default().with_slab_size(128 * 1024);
        for &(in_chunk, out_drain) in &[(7usize, 137usize), (64, 4096), (4096, 137)] {
            let (out, pauses) = drive_stream_decoder(&wire, cfg, in_chunk, out_drain).unwrap();
            assert_eq!(out, rep);
            assert!(pauses > 0);
        }
    }

    #[test]
    fn codebook_s_and_a_slides_and_cross_window_repeat_continuity() {
        // Codebook S: 640 KiB across multiple blocks -> forces ~5 copy_within slides on 128 KiB slab
        // while carrying `repeat_v` across both block and slide boundaries!
        {
            let mut b = StreamBuilder::new(HeavyCodebook::S);
            b.tok(HeavyKind::L, 128, 0, 0);
            b.tok(HeavyKind::N, 0, 16, 100);
            // Push > 500 KiB of matches referencing distances up to 65_568 (exact max_dis!)
            for blk in 0..5 {
                // Start block with R(0, 64) to prove repeat_v persists across blocks AND slides!
                b.tok(HeavyKind::R, 0, 64, 0);
                b.tok(HeavyKind::L, 32_768, 0, 0);
                b.tok(HeavyKind::L, 32_768, 0, 0);
                // Match at exact max Codebook S distance (65_568)
                b.tok(HeavyKind::N, 0, 32, 65_568);
                b.tok(HeavyKind::R, 0, 32_768, 0);
                b.tok(HeavyKind::R, 0, 32_768, 0);
                b.end_block(if blk == 4 { LITERAL_SUFFIX_MIN } else { 19 });
            }
            let wire = b.stream();
            let mut scalar = vec![0u8; b.out.len()];
            assert_eq!(decode_scalar(&wire, &mut scalar), Ok(b.out.len()));
            assert_eq!(scalar, b.out);

            let (bs_out, slides, mid_pauses) = drive_block_state(&wire, 128 * 1024).unwrap();
            assert_eq!(bs_out, scalar);
            assert!(slides >= 3, "expected multiple slides, got {slides}");
            assert!(
                mid_pauses > 0,
                "expected mid-block pauses, got {mid_pauses}"
            );

            let cfg = StreamConfig::default().with_slab_size(128 * 1024);
            let (sd_out, sd_pauses) = drive_stream_decoder(&wire, cfg, 4096, 4096).unwrap();
            assert_eq!(sd_out, scalar);
            assert!(sd_pauses > 0);
        }

        // Codebook A: > 17.5 MiB stream crossing the 16 MiB history window slide boundary
        // with a far 3-byte `F` match near 16 MiB and `repeat_v` carried across slides!
        {
            let mut b = StreamBuilder::new(HeavyCodebook::A);
            b.tok(HeavyKind::L, 256, 0, 0);
            b.tok(HeavyKind::S, 0, 32, 199);
            // Expand > 17.5 MiB using R(0, 65536) tokens across 2 blocks
            for _ in 0..280 {
                b.tok(HeavyKind::R, 0, 65_536, 0);
            }
            b.end_block(17);
            // Second block: starts with R (repeat_v carried across block + slides!),
            // then far 3-byte `F` match at distance 16_000_000, then another R(0, 65536)!
            b.tok(HeavyKind::R, 0, 65_536, 0);
            b.tok(HeavyKind::F, 0, 32, 16_000_000);
            b.tok(HeavyKind::R, 0, 65_536, 0);
            b.end_block(LITERAL_SUFFIX_MIN);

            let wire = b.stream();
            assert!(wire.len() < 4096, "stream should be tiny compressed");
            assert!(b.out.len() > 17 * 1024 * 1024);

            let cfg = StreamConfig::default().with_slab_size(128 * 1024);
            let (sd_out, pauses) = drive_stream_decoder(&wire, cfg, 64, 65_536).unwrap();
            assert_eq!(sd_out.len(), b.out.len());
            assert_eq!(sd_out, b.out);
            assert!(
                pauses >= 100,
                "expected many mid-block pauses, got {pauses}"
            );
        }
    }

    #[test]
    fn zip_bomb_single_block_bounded_ram_in_128k_slab() {
        // Craft a single Heavy block expanding to 2 MiB from < 100 compressed bytes!
        let mut b = StreamBuilder::new(HeavyCodebook::S);
        b.tok(HeavyKind::L, 64, 0, 0);
        b.tok(HeavyKind::S, 0, 32, 47);
        for _ in 0..32 {
            b.tok(HeavyKind::R, 0, 65_536, 0);
        }
        b.end_block(LITERAL_SUFFIX_MIN);

        let wire = b.stream();
        assert!(wire.len() < 200, "zip-bomb wire len = {}", wire.len());
        assert!(b.out.len() > 2 * 1024 * 1024);

        let cfg = StreamConfig::default().with_slab_size(128 * 1024);
        let hdr = Header::parse(&wire).unwrap();
        let dec = StreamDecoder::new(hdr, cfg).unwrap();
        // Verify internal window allocation is strictly bounded (~196.5 KiB, NOT 2 MiB!)
        assert!(
            dec.win.len() <= 210 * 1024,
            "window too large: {} bytes",
            dec.win.len()
        );

        let (decoded, pauses) = drive_stream_decoder(&wire, cfg, 16, 16_384).unwrap();
        assert_eq!(decoded, b.out);
        assert!(
            pauses >= 15,
            "expected >= 15 mid-block pauses, got {pauses}"
        );
    }

    #[test]
    fn sub_kib_block_expands_past_32_mib_in_a_256k_slab() {
        // Codebook S: L(64), S(0,32) at distance 47, then 512 R(0,65536).
        let mut block = vec![2, 2, 0, 1, 0, 0, 96, 0, 0, 6, 58];
        block.extend_from_slice(&[28; 512]);
        block.push(47 - MIN_DIS as u8);
        block.extend_from_slice(&[0x5a; 96]);
        assert!(block.len() < 1024);
        let hdr = Header {
            format: Format::Heavy(HeavyCodebook::S),
            uncompressed_len: (32 << 20) + 128,
        };
        let mut dec =
            StreamDecoder::new(hdr, StreamConfig::new().with_slab_size(256 << 10)).unwrap();
        let mut written = 0;
        while !dec.is_done() {
            let p = dec.step(&block).unwrap();
            assert_eq!(p.consumed, if dec.is_done() { block.len() } else { 0 });
            assert!((1..=256 << 10).contains(&dec.output().len()));
            assert!(dec.output().iter().all(|&byte| byte == 0x5a));
            written += dec.output().len() as u64;
            dec.consume_output(dec.output().len());
        }
        dec.finish(&[]).unwrap();
        assert_eq!(written, hdr.uncompressed_len);
    }

    #[test]
    fn raw_literal_blocks_and_empty_blocks_stream_across_slabs() {
        // Multi-block stream with empty (0,0,0) block + 400 KiB raw literal block (tok_cnt == 0)
        // decoded inside a 128 KiB slab!
        let mut b = StreamBuilder::new(HeavyCodebook::S);
        b.end_block(0); // Empty block: tok=0, off=0, lit=0
        b.end_block(400 * 1024); // Huge raw literal block
        b.end_block(0); // Another empty block
        b.end_block(64);

        let wire = b.stream();
        let cfg = StreamConfig::default().with_slab_size(128 * 1024);
        let (decoded, pauses) = drive_stream_decoder(&wire, cfg, 4096, 8192).unwrap();
        assert_eq!(decoded, b.out);
        assert!(pauses >= 2);
    }

    #[test]
    fn limits_errors_contract_violation_and_poison_semantics() {
        let ramp = fixtures::worked_ramp256_l6_raw();
        let hdr = Header::parse(&ramp).unwrap();

        // 1. max_output_size enforcement
        assert_eq!(
            StreamDecoder::new(hdr, StreamConfig::default().with_max_output_size(255)).unwrap_err(),
            Error::OutputLimitExceeded {
                declared: 256,
                limit: 255
            }
        );

        // 2. max_block_compressed_bytes enforcement (triggers BEFORE requesting payload!)
        let block_wire_len = ramp.len() - HEADER_SIZE;
        let mut dec_lim = StreamDecoder::new(
            hdr,
            StreamConfig::default().with_max_block_compressed_bytes(block_wire_len - 1),
        )
        .unwrap();
        // Passing only the 9-byte block header is enough to reject immediately!
        let err = dec_lim
            .step(&ramp[HEADER_SIZE..HEADER_SIZE + BLOCK_HEADER_SIZE])
            .unwrap_err();
        assert_eq!(
            err,
            Error::BlockTooLarge {
                compressed: block_wire_len,
                limit: block_wire_len - 1
            }
        );
        // Poisoned: subsequent step() and finish() return the same error!
        assert_eq!(dec_lim.step(&ramp[HEADER_SIZE..]), Err(err));
        assert_eq!(dec_lim.finish(&[]), Err(err));

        // 3. Trailing bytes rejected by finish()
        let mut dec_ok = StreamDecoder::new(hdr, StreamConfig::default()).unwrap();
        let mut with_extra = ramp[HEADER_SIZE..].to_vec();
        with_extra.push(0xAA);
        let prog = dec_ok.step(&with_extra).unwrap();
        assert_eq!(prog.status, Step::Done);
        assert_eq!(prog.consumed, block_wire_len);
        assert_eq!(
            dec_ok.finish(&with_extra[prog.consumed..]),
            Err(Error::TrailingInput {
                consumed: 0,
                total: 1
            })
        );

        // 4. Truncated input rejected by finish()
        let mut dec_trunc = StreamDecoder::new(hdr, StreamConfig::default()).unwrap();
        let short = &ramp[HEADER_SIZE..ramp.len() - 5];
        let p_short = dec_trunc.step(short).unwrap();
        assert_eq!(
            p_short,
            StepProgress {
                consumed: 0,
                status: Step::NeedInput {
                    min_bytes: block_wire_len
                }
            }
        );
        assert_eq!(
            dec_trunc.finish(short),
            Err(Error::InputTooShort {
                needed: block_wire_len,
                actual: short.len()
            })
        );

        // 5. Corrupt stream poisons decoder without emitting corrupt output
        let mut bad = ramp.clone();
        bad[21] = 100; // DistanceOutOfBounds
        let mut dec_bad = StreamDecoder::new(hdr, StreamConfig::default()).unwrap();
        let cerr = dec_bad.step(&bad[HEADER_SIZE..]).unwrap_err();
        assert_eq!(cerr, Error::Corrupt(CorruptKind::DistanceOutOfBounds));
        assert!(dec_bad.output().is_empty());
        assert_eq!(dec_bad.step(&ramp[HEADER_SIZE..]), Err(cerr));
        assert_eq!(dec_bad.finish(&[]), Err(cerr));

        // 6. Mid-block caller contract violation (`input.len() < active_block_wire_len`)
        let mut b = StreamBuilder::new(HeavyCodebook::S);
        b.tok(HeavyKind::L, 64, 0, 0);
        b.tok(HeavyKind::S, 0, 32, 47);
        for _ in 0..4 {
            b.tok(HeavyKind::R, 0, 65_536, 0);
        }
        b.end_block(LITERAL_SUFFIX_MIN);
        let wire = b.stream();
        let bhdr = Header::parse(&wire).unwrap();
        let mut dec_mid =
            StreamDecoder::new(bhdr, StreamConfig::default().with_slab_size(128 * 1024)).unwrap();
        let p1 = dec_mid.step(&wire[HEADER_SIZE..]).unwrap();
        assert_eq!(p1.status, Step::Output);
        assert_eq!(p1.consumed, 0);
        let avail = dec_mid.output().len();
        dec_mid.consume_output(avail);
        // Caller shrinks input below active block wire length!
        let shrunk = &wire[HEADER_SIZE..wire.len() - 1];
        assert_eq!(
            dec_mid.step(shrunk),
            Err(Error::InputTooShort {
                needed: wire.len() - HEADER_SIZE,
                actual: shrunk.len()
            })
        );

        // 7. StreamDecoder::reset reuses buffer cleanly across different streams
        let mut dec_reuse = StreamDecoder::new(hdr, StreamConfig::default()).unwrap();
        let _ = dec_reuse.step(&ramp[HEADER_SIZE..]).unwrap();
        assert_eq!(dec_reuse.output(), fixtures::ramp256().as_slice());
        dec_reuse.reset(bhdr).unwrap();
        assert!(dec_reuse.output().is_empty());
        assert_eq!(dec_reuse.produced(), 0);
        assert_eq!(dec_reuse.total_len(), b.out.len() as u64);
    }

    #[test]
    fn mutation_and_truncation_parity_with_decode_scalar() {
        let mut b = StreamBuilder::new(HeavyCodebook::S);
        b.tok(HeavyKind::L, 128, 0, 0);
        b.tok(HeavyKind::S, 0, 16, 40);
        for i in 0..30 {
            b.tok(HeavyKind::R, 1, 5, 0);
            b.tok(HeavyKind::N, 2, 10, 40 + i * 3);
            if i % 6 == 0 {
                b.tok(HeavyKind::R, 0, 64, 0);
            }
        }
        b.end_block(LITERAL_SUFFIX_MIN);
        let base = b.stream();
        let n = b.out.len();

        let mut seed = 0xCAFE_BABEu32;
        let mut rnd = || -> usize {
            seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            (seed >> 8) as usize
        };

        let cfg = StreamConfig::default().with_slab_size(128 * 1024);
        for trial in 0..200 {
            let mut m = base.clone();
            if trial % 4 == 3 && !m.is_empty() {
                let cut = rnd() % m.len();
                m.truncate(cut);
            }
            if !m.is_empty() {
                let flips = 1 + (rnd() % 3);
                for _ in 0..flips {
                    let pos = rnd() % m.len();
                    m[pos] = (rnd() & 0xff) as u8;
                }
            }
            let mut dst_scalar = vec![0u8; n];
            let r_scalar = decode_scalar(&m, &mut dst_scalar);
            let r_stream = drive_stream_decoder(&m, cfg, 64, 256);
            assert_eq!(
                r_stream.is_ok(),
                r_scalar.is_ok(),
                "trial {trial}: stream={r_stream:?}, scalar={r_scalar:?}"
            );
            if let (Ok((sout, _)), Ok(sn)) = (r_stream, r_scalar) {
                assert_eq!(sout, dst_scalar[..sn]);
            }
        }
    }
}
