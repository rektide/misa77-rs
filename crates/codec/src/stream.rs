//! Shared sans-IO streaming configuration and step progress types.
//!
//! These types are zero-allocation and always available (including under
//! `--no-default-features` / `#![no_std]`). They are shared across bounded-memory
//! Heavy and Entropy block states and owning decoders.
//!
//! # Upstream Compatibility
//!
//! Pure Rust extension not present in upstream C++ `misa77` `0.9.0` (`8abad1d`),
//! whose library API is strictly whole-buffer slice-to-slice. Consumes standard
//! upstream wire streams without any framing modifications.

/// Configuration for bounded-memory windowed streaming decoders.
///
/// All fields default to `None` (format-appropriate defaults with full wire-spec
/// compliance).
#[derive(Copy, Clone, Debug, Default, Eq, PartialEq)]
pub struct StreamConfig {
    /// Output slab size above the retained history window, in bytes.
    ///
    /// For Heavy streaming decoders this value is clamped to at least `128 KiB`
    /// so any spec-valid single token (up to `R(0, 65536)`) always fits after a
    /// window slide. When `None`, defaults to `16 MiB` for Heavy Codebook A
    /// (`~32 MiB` total window) and `1 MiB` for Heavy Codebook S (`~1.1 MiB`
    /// total window). Entropy defaults to `16 MiB`, with a minimum of one
    /// whole `256 KiB` block.
    pub slab_size: Option<usize>,

    /// Optional hard cap on compressed bytes required for a single block
    /// (including the block header).
    ///
    /// Honest L6 blocks are typically `<= 256 KiB + 9 B`, while the Heavy wire
    /// format permits up to `9 + 3 * (2^24 - 1) = 50,331,654` bytes. Setting a
    /// lower limit rejects oversized blocks with
    /// [`Error::BlockTooLarge`](crate::Error::BlockTooLarge) before asking the
    /// caller to buffer the block payload. When `None`, any spec-valid block
    /// size is accepted.
    pub max_block_compressed_bytes: Option<usize>,

    /// Optional safety cap on declared
    /// [`Header::uncompressed_len`](crate::Header::uncompressed_len).
    ///
    /// When `Some(limit)`, streams declaring `uncompressed_len > limit` are
    /// rejected at decoder construction with
    /// [`Error::OutputLimitExceeded`](crate::Error::OutputLimitExceeded).
    pub max_output_size: Option<u64>,
}

impl StreamConfig {
    /// Create a default [`StreamConfig`] with all limits unset.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            slab_size: None,
            max_block_compressed_bytes: None,
            max_output_size: None,
        }
    }

    /// Set the output slab size above the retained history window, in bytes.
    #[must_use]
    pub const fn with_slab_size(mut self, slab_size: usize) -> Self {
        self.slab_size = Some(slab_size);
        self
    }

    /// Set the maximum permitted compressed wire length of a single block, in bytes.
    #[must_use]
    pub const fn with_max_block_compressed_bytes(mut self, max_bytes: usize) -> Self {
        self.max_block_compressed_bytes = Some(max_bytes);
        self
    }

    /// Set the maximum permitted declared uncompressed stream length, in bytes.
    #[must_use]
    pub const fn with_max_output_size(mut self, max_output_size: u64) -> Self {
        self.max_output_size = Some(max_output_size);
        self
    }

    #[cfg(feature = "alloc")]
    pub(crate) fn check_output_limit(self, hdr: crate::Header) -> Result<(), crate::Error> {
        if let Some(limit) = self.max_output_size
            && hdr.uncompressed_len > limit
        {
            return Err(crate::Error::OutputLimitExceeded {
                declared: hdr.uncompressed_len,
                limit: usize::try_from(limit).unwrap_or(usize::MAX),
            });
        }
        Ok(())
    }
}

/// Outcome of a single incremental sans-IO decode step.
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub struct StepProgress {
    /// Number of compressed bytes consumed from the front of the caller's `input` slice.
    ///
    /// When a decoder pauses mid-block due to a full output slab, `consumed` is `0`
    /// for the paused block (though it may include bytes from earlier blocks completed
    /// in the same step); the caller must retain the unconsumed bytes at the front of
    /// `input` on the next call.
    pub consumed: usize,

    /// Next action required from the caller.
    pub status: Step,
}

/// Caller action returned by a sans-IO streaming decoder.
///
/// Intentionally `Copy` with no borrowed slices so callers can drive decoding
/// and output draining (including partial or async writes) without borrow-checker
/// conflicts.
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub enum Step {
    /// Caller must provide at least `min_bytes` contiguous bytes at the front of `input`.
    NeedInput {
        /// Minimum contiguous compressed bytes required at the front of `input`
        /// to parse the next header or complete the next block/payload.
        min_bytes: usize,
    },

    /// Decoded plaintext bytes are ready to be drained before continuing.
    ///
    /// For `heavy::StreamDecoder` and `entropy::StreamDecoder`, read from
    /// `output()` and advance via `consume_output(n)`. For
    /// [`crate::heavy::BlockState`], drain the newly written range in `win` and
    /// slide the trailing `history_len()` bytes to `win[0..]` when the slab is full.
    Output,

    /// All [`Header::uncompressed_len`](crate::Header::uncompressed_len) bytes
    /// have been decoded.
    ///
    /// Drain any remaining unread output and call `finish(remaining_input)` to
    /// verify there are no trailing wire bytes.
    Done,
}
