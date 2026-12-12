use core::fmt;

use crate::wire::{ContainerVersion, Format, Level};

/// Errors returned by the sans-IO `misa77` codec and framing layer.
///
/// # Upstream Compatibility
///
/// Upstream C++ `misa77` `0.9.0` (`8abad1d`, `include/misa77/misa77.h`) reports
/// all compression and decompression failures by returning `0` (which is also
/// the return value for a valid empty 0-byte payload). This crate intentionally
/// diverges by surfacing structured `Error` and [`CorruptKind`] diagnostics,
/// including strict checks upstream omits:
/// - [`Error::TrailingInput`] for unconsumed bytes after small-mode streams and
///   non-small Heavy streams (upstream ignores them);
/// - [`Error::OutputLimitExceeded`] and [`Error::BlockTooLarge`] for caller-configured
///   pre-allocation and streaming zip-bomb caps;
/// - [`Error::ContainerFormatMismatch`] when an `MSA7` header version disagrees
///   with the inner 8-byte stream header.
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
#[non_exhaustive]
pub enum Error {
    /// Input slice is shorter than required for a header or raw payload.
    InputTooShort {
        /// Minimum number of input bytes required.
        needed: usize,
        /// Actual number of input bytes provided.
        actual: usize,
    },
    /// Container does not start with the `MSA7` magic bytes.
    InvalidMagic([u8; 4]),
    /// Container version is not one of the supported formats (1, 3, 4).
    UnsupportedContainerVersion(u8),
    /// Container flags byte is non-zero.
    InvalidContainerFlags(u8),
    /// Container version disagrees with the inner stream header format.
    ContainerFormatMismatch {
        /// Version byte parsed from the outer `MSA7` container header.
        container: ContainerVersion,
        /// Wire format parsed from the inner 8-byte stream header.
        stream: Format,
    },
    /// Stream header flags byte is invalid.
    InvalidFlags(u8),
    /// Streaming Entropy requires an EOF trailer exactly when the output exceeds 128 bytes.
    InvalidEntropyTrailer,
    /// Declared uncompressed size exceeds `MAX_SRC_SIZE` or `usize::MAX`.
    UncompressedSizeTooLarge(u64),
    /// Declared uncompressed size exceeds caller's configured safety limit.
    OutputLimitExceeded {
        /// Uncompressed byte count declared in the stream header.
        declared: u64,
        /// Caller's configured maximum output size in bytes.
        limit: usize,
    },
    /// A single block's compressed wire length exceeds the configured streaming limit.
    BlockTooLarge {
        /// Compressed wire length of the offending block in bytes (header + payload).
        compressed: usize,
        /// Configured maximum compressed bytes per block.
        limit: usize,
    },
    /// Caller-provided destination slice is smaller than the declared output.
    OutputBufferTooSmall {
        /// Minimum destination buffer size required in bytes.
        needed: usize,
        /// Actual destination buffer length provided in bytes.
        available: usize,
    },
    /// Input slice contains unconsumed trailing bytes past the valid stream.
    TrailingInput {
        /// Exact number of compressed bytes consumed by the valid stream.
        consumed: usize,
        /// Total number of input bytes provided.
        total: usize,
    },
    /// Compression level is not in `1..=6` or `11..=13`.
    InvalidLevel(i32),
    /// Valid compression level not yet implemented in this build.
    UnsupportedLevel(Level),
    /// Source size exceeds `MAX_SRC_SIZE`.
    SourceTooLarge(u64),
    /// Valid wire format not yet implemented in this build.
    UnsupportedFormat(Format),
    /// Stream payload violates wire-format invariants.
    Corrupt(CorruptKind),
}

/// Specific bitstream invariant violated during decoding.
///
/// # Upstream Compatibility
///
/// Every stream rejected by upstream `misa77` `0.9.0` (`8abad1d`) is also rejected
/// here with a specific `CorruptKind`. In addition, this crate strictly enforces
/// wire invariants that upstream's permissive decoders do not reject:
/// - [`CorruptKind::InvalidMatchLength`] rejects Light match codes `0`, `30`, and `31`
///   (upstream's Light decoder computes `(token & 0x1F) + 3` without range checking);
/// - [`CorruptKind::CursorOverlap`] verifies exact `front == back` convergence at Light
///   loop exit (upstream checks only `out == out_limit`);
/// - [`CorruptKind::UnusedBlockBytes`] rejects unread Heavy block offset bytes
///   (`op != op_end`, whereas upstream checks only `op > op_end`).
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
#[non_exhaustive]
pub enum CorruptKind {
    /// Light suffix length is `< 32`, `> uncompressed_len`, or exceeds payload.
    InvalidSuffixLength,
    /// Light match length field is outside `1..=29` (match length `4..=32`).
    InvalidMatchLength,
    /// Forward control cursor crossed reverse literal cursor or varint truncated.
    CursorOverlap,
    /// Match distance exceeds already-produced output or format range.
    DistanceOutOfBounds,
    /// Heavy repeat token used before any distance-setting token.
    UninitializedRepeat,
    /// Sequence/token writes past `uncompressed_len - literal_suffix`.
    TokenPastSuffixBoundary,
    /// Final decoded byte count does not match declared stream/block length.
    OutputSizeMismatch,
    /// Block contains unread offset/literal/flag bytes.
    UnusedBlockBytes,
    /// Entropy block mode byte is not in `0..=4`.
    InvalidBlockMode(u8),
    /// Entropy block header counts or coded-stream mask are invalid.
    InvalidBlockCounts,
    /// Entropy DELTA cell stride exceeds 32.
    InvalidDeltaStride(u8),
    /// Entropy Huffman table tag, Kraft sum, or singleton code length is invalid.
    InvalidHuffmanTable,
    /// Entropy Huffman bitstring truncated or did not consume exact byte count.
    InvalidHuffmanStream,
    /// Entropy offset flag streams have bad popcount or non-zero padding bits.
    InvalidFlagBits,
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match *self {
            Self::InputTooShort { needed, actual } => {
                write!(f, "input too short: need {needed} bytes, got {actual}")
            }
            Self::InvalidMagic(m) => write!(f, "invalid container magic: {m:02x?}"),
            Self::UnsupportedContainerVersion(v) => {
                write!(f, "unsupported container version: {v}")
            }
            Self::InvalidContainerFlags(flags) => {
                write!(f, "invalid container flags: 0x{flags:02x}")
            }
            Self::ContainerFormatMismatch { container, stream } => {
                write!(
                    f,
                    "container version {container:?} does not match stream format {stream:?}"
                )
            }
            Self::InvalidFlags(flags) => write!(f, "invalid stream flags: 0x{flags:02x}"),
            Self::InvalidEntropyTrailer => write!(
                f,
                "provide an 80-byte Entropy trailer only for streams larger than 128 bytes"
            ),
            Self::UncompressedSizeTooLarge(n) => {
                write!(f, "declared uncompressed size too large: {n}")
            }
            Self::OutputLimitExceeded { declared, limit } => {
                write!(
                    f,
                    "declared output size {declared} exceeds configured limit {limit}"
                )
            }
            Self::BlockTooLarge { compressed, limit } => {
                write!(
                    f,
                    "block compressed size {compressed} exceeds configured limit {limit}"
                )
            }
            Self::OutputBufferTooSmall { needed, available } => {
                write!(
                    f,
                    "output buffer too small: need {needed} bytes, have {available}"
                )
            }
            Self::TrailingInput { consumed, total } => {
                write!(f, "trailing input: consumed {consumed} of {total} bytes")
            }
            Self::InvalidLevel(l) => write!(f, "invalid compression level: {l}"),
            Self::UnsupportedLevel(level) => {
                write!(f, "compression level not yet implemented: L{}", level.as_u8())
            }
            Self::SourceTooLarge(n) => write!(f, "source size too large: {n}"),
            Self::UnsupportedFormat(fmt_kind) => {
                write!(f, "format not yet implemented: {fmt_kind:?}")
            }
            Self::Corrupt(kind) => write!(f, "corrupt misa77 stream: {kind:?}"),
        }
    }
}

impl core::error::Error for Error {}
