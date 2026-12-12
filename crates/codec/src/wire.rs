//! Wire-format constants, stream headers, `MSA7` container framing, and size bounds.
//!
//! Works under `--no-default-features` (`#![no_std]`, zero heap allocation).
//!
//! # Upstream Compatibility
//!
//! Matches upstream `misa77` `0.9.0` (`8abad1d`, `include/misa77/misa77.h`,
//! `src/format.h`, and `app/misa77_cli.cpp`):
//! - **Exact wire & bound parity:** 8-byte little-endian stream header
//!   (`56`-bit length `<= MAX_SRC_SIZE = 10^15` + `8`-bit `flags` in
//!   `{0x00, 0x01, 0x05, 0x02}`), 6-byte `MSA7` container header (`v1` Light,
//!   `v3` Heavy, `v4` Entropy; retired `v2` rejected; reserved flags byte `0`),
//!   raw-mode thresholds (`32` B Light/Heavy, `128` B Entropy),
//!   [`compress_bound`], and [`decompressed_buffer_bound`].
//! - **Intentional divergences:**
//!   - [`Header::parse`] validates all 8 flags bits (upstream's Light dispatcher
//!     masks only the low 2 format bits and reads the full 64-bit word as length)
//!     and enforces `uncompressed_len <= MAX_SRC_SIZE` with typed [`Error`]s.
//!   - [`compress_bound`] returns `Result<u64, Error>` (enforcing
//!     `src_len <= MAX_SRC_SIZE` and statically typing [`Level`]) instead of
//!     upstream's `0`-return sentinel on invalid levels.
//!   - [`DecodeConfig::max_output_size`] adds an explicit pre-allocation cap for
//!     untrusted headers (not present in upstream's C++ API).
//!   - [`unwrap_container_checked`] cross-checks that the `MSA7` container
//!     version agrees with the inner 8-byte stream header format.
//!
//! # Example
//!
//! ```
//! use misa77::{
//!     ContainerHeader, ContainerVersion, Format, Header, Level, compress_bound,
//!     unwrap_container_checked,
//! };
//!
//! // Build a valid 6-byte container header + 8-byte Light stream header for a 0-byte payload.
//! let ch = ContainerHeader::for_format(Format::Light);
//! let hdr = Header { uncompressed_len: 0, format: Format::Light };
//! let mut buf = [0u8; 14];
//! buf[..6].copy_from_slice(&ch.to_bytes());
//! buf[6..14].copy_from_slice(&hdr.to_bytes());
//!
//! let (parsed_ch, parsed_hdr, stream) = unwrap_container_checked(&buf)?;
//! assert_eq!(parsed_ch.version, ContainerVersion::Light);
//! assert_eq!(parsed_hdr, hdr);
//! assert_eq!(stream.len(), 8);
//! assert!(compress_bound(1024, Level::L3)? >= 1024);
//! # Ok::<(), misa77::Error>(())
//! ```

use crate::error::Error;

/// Maximum documented uncompressed input size (`10^15` bytes).
pub const MAX_SRC_SIZE: u64 = 1_000_000_000_000_000;

/// Raw library stream header size in bytes (56-bit length + 8-bit flags).
pub const HEADER_SIZE: usize = 8;

/// CLI `.misa77` container header size in bytes (`"MSA7"` + version + flags).
pub const CONTAINER_HEADER_SIZE: usize = 6;

/// Four-byte magic prefix of `.misa77` container files.
pub const CONTAINER_MAGIC: [u8; 4] = *b"MSA7";

const SIZE_MASK: u64 = (1u64 << 56) - 1;

/// Raw-mode threshold for Light streams (`n <= 32`).
pub const LIGHT_SMALL_LIM: u64 = 32;
/// Raw-mode threshold for Heavy streams (`n <= 32`).
pub const HEAVY_SMALL_LIM: u64 = 32;
/// Raw-mode threshold for Entropy streams (`n <= 128`).
pub const ENTROPY_SMALL_LIM: u64 = 128;

/// Heavy stream codebook selection encoded in flags byte bits 2..=3.
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub enum HeavyCodebook {
    /// General codebook (`flags = 0x01`), supports 1/2/3-byte offsets.
    A,
    /// Small-input codebook (`flags = 0x05`), no 3-byte offsets.
    S,
}

/// Wire format identified by stream header byte 7 (`flags`).
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub enum Format {
    /// Light format (`flags = 0x00`), produced by levels 1–5.
    Light,
    /// Heavy format (`flags = 0x01` or `0x05`), produced by level 6.
    Heavy(HeavyCodebook),
    /// Entropy format (`flags = 0x02`), produced by levels 11–13.
    Entropy,
}

impl Format {
    /// Canonical stream header flags byte for this format.
    #[must_use]
    pub const fn flags(self) -> u8 {
        match self {
            Self::Light => 0x00,
            Self::Heavy(HeavyCodebook::A) => 0x01,
            Self::Heavy(HeavyCodebook::S) => 0x05,
            Self::Entropy => 0x02,
        }
    }

    /// Small-mode raw payload limit (`uncompressed_len <= small_lim`).
    #[must_use]
    pub const fn small_limit(self) -> u64 {
        match self {
            Self::Light => LIGHT_SMALL_LIM,
            Self::Heavy(_) => HEAVY_SMALL_LIM,
            Self::Entropy => ENTROPY_SMALL_LIM,
        }
    }

    /// Parse and validate the full flags byte.
    pub const fn from_flags(flags: u8) -> Result<Self, Error> {
        match flags {
            0x00 => Ok(Self::Light),
            0x01 => Ok(Self::Heavy(HeavyCodebook::A)),
            0x05 => Ok(Self::Heavy(HeavyCodebook::S)),
            0x02 => Ok(Self::Entropy),
            _ => Err(Error::InvalidFlags(flags)),
        }
    }
}

/// Parsed 8-byte `misa77` stream header.
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub struct Header {
    /// Declared uncompressed byte length (56-bit unsigned integer `<= MAX_SRC_SIZE`).
    pub uncompressed_len: u64,
    /// Wire format and Heavy codebook encoded in the top flags byte.
    pub format: Format,
}

impl Header {
    /// Parse and validate the 8-byte stream header from `src`.
    pub fn parse(src: &[u8]) -> Result<Self, Error> {
        if src.len() < HEADER_SIZE {
            return Err(Error::InputTooShort {
                needed: HEADER_SIZE,
                actual: src.len(),
            });
        }
        let word = u64::from_le_bytes([
            src[0], src[1], src[2], src[3], src[4], src[5], src[6], src[7],
        ]);
        let uncompressed_len = word & SIZE_MASK;
        let flags = (word >> 56) as u8;
        let format = Format::from_flags(flags)?;
        if uncompressed_len > MAX_SRC_SIZE {
            return Err(Error::UncompressedSizeTooLarge(uncompressed_len));
        }
        Ok(Self {
            uncompressed_len,
            format,
        })
    }

    /// Serialize this header into its 8 little-endian wire bytes.
    #[must_use]
    pub const fn to_bytes(self) -> [u8; HEADER_SIZE] {
        let word = (self.uncompressed_len & SIZE_MASK) | ((self.format.flags() as u64) << 56);
        word.to_le_bytes()
    }

    /// True if this stream uses small (raw payload) mode.
    #[must_use]
    pub const fn is_small(self) -> bool {
        self.uncompressed_len <= self.format.small_limit()
    }

    /// Convert `uncompressed_len` to `usize`, failing if it exceeds platform `usize::MAX`.
    pub fn uncompressed_len_usize(self) -> Result<usize, Error> {
        usize::try_from(self.uncompressed_len)
            .map_err(|_| Error::UncompressedSizeTooLarge(self.uncompressed_len))
    }
}

/// Inspect the 8-byte stream header without decoding any payload.
pub fn inspect_header(src: &[u8]) -> Result<Header, Error> {
    Header::parse(src)
}

/// Supported `.misa77` CLI container format versions.
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
#[repr(u8)]
pub enum ContainerVersion {
    /// Light stream (levels 1–5).
    Light = 1,
    /// Heavy stream (level 6, 0.7.0+). Version 2 was replaced and is rejected.
    Heavy = 3,
    /// Entropy stream (levels 11–13, 0.8.0+).
    Entropy = 4,
}

impl ContainerVersion {
    /// Map a stream [`Format`] to its `.misa77` container version byte.
    #[must_use]
    pub const fn for_format(format: Format) -> Self {
        match format {
            Format::Light => Self::Light,
            Format::Heavy(_) => Self::Heavy,
            Format::Entropy => Self::Entropy,
        }
    }

    /// Check whether this container version matches the inner stream format.
    #[must_use]
    pub const fn matches_format(self, format: Format) -> bool {
        matches!(
            (self, format),
            (Self::Light, Format::Light)
                | (Self::Heavy, Format::Heavy(_))
                | (Self::Entropy, Format::Entropy)
        )
    }

    const fn from_byte(v: u8) -> Result<Self, Error> {
        match v {
            1 => Ok(Self::Light),
            3 => Ok(Self::Heavy),
            4 => Ok(Self::Entropy),
            _ => Err(Error::UnsupportedContainerVersion(v)),
        }
    }
}

/// Parsed 6-byte `.misa77` CLI container header.
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub struct ContainerHeader {
    /// Container format version (`1` = Light, `3` = Heavy, `4` = Entropy).
    pub version: ContainerVersion,
    /// Reserved container flags byte (must be `0` in `misa77` 0.9.0).
    pub flags: u8,
}

impl ContainerHeader {
    /// Construct a valid container header for `format` (`flags = 0`).
    #[must_use]
    pub const fn for_format(format: Format) -> Self {
        Self {
            version: ContainerVersion::for_format(format),
            flags: 0,
        }
    }

    /// Parse and validate the 6-byte `MSA7` container header.
    pub fn parse(src: &[u8]) -> Result<Self, Error> {
        if src.len() < CONTAINER_HEADER_SIZE {
            return Err(Error::InputTooShort {
                needed: CONTAINER_HEADER_SIZE,
                actual: src.len(),
            });
        }
        let magic = [src[0], src[1], src[2], src[3]];
        if magic != CONTAINER_MAGIC {
            return Err(Error::InvalidMagic(magic));
        }
        let version = ContainerVersion::from_byte(src[4])?;
        let flags = src[5];
        if flags != 0 {
            return Err(Error::InvalidContainerFlags(flags));
        }
        Ok(Self { version, flags })
    }

    /// Serialize this container header into 6 wire bytes.
    #[must_use]
    pub const fn to_bytes(self) -> [u8; CONTAINER_HEADER_SIZE] {
        [
            CONTAINER_MAGIC[0],
            CONTAINER_MAGIC[1],
            CONTAINER_MAGIC[2],
            CONTAINER_MAGIC[3],
            self.version as u8,
            self.flags,
        ]
    }
}

/// Validate and strip the 6-byte `MSA7` container header, returning the raw stream slice.
pub fn unwrap_container(src: &[u8]) -> Result<(ContainerHeader, &[u8]), Error> {
    let ch = ContainerHeader::parse(src)?;
    Ok((ch, &src[CONTAINER_HEADER_SIZE..]))
}

/// Validate the `MSA7` container header, parse the inner 8-byte stream header,
/// and cross-check that container version and inner format agree.
pub fn unwrap_container_checked(src: &[u8]) -> Result<(ContainerHeader, Header, &[u8]), Error> {
    let (ch, stream) = unwrap_container(src)?;
    let hdr = Header::parse(stream)?;
    if !ch.version.matches_format(hdr.format) {
        return Err(Error::ContainerFormatMismatch {
            container: ch.version,
            stream: hdr.format,
        });
    }
    Ok((ch, hdr, stream))
}

/// Public `misa77` 0.9.0 compression levels.
#[derive(Copy, Clone, Debug, Default, Eq, PartialEq, Ord, PartialOrd)]
#[repr(u8)]
pub enum Level {
    /// Light level 1 (`light_blitz`): fastest greedy 1-slot 6-byte hash encoder.
    L1 = 1,
    /// Light level 2 (`light_swift`): fast dual-table (6-byte + 4-byte) hash encoder.
    L2 = 2,
    /// Light level 3 (`light_loose`, default): 16-slot SIMD-tagged row hash encoder.
    #[default]
    L3 = 3,
    /// Light level 4 (`light_keen`): 20-slot ring-buffer bucket lazy encoder.
    L4 = 4,
    /// Light level 5 (`light_optimal`): SA-IS suffix-array optimal Light parser.
    L5 = 5,
    /// Heavy level 6 (`heavy_optimal`): SA-IS + Codebook A/S optimal Heavy parser.
    L6 = 6,
    /// Entropy level 11 (`entropy_fast`): fast 3/4/8-byte hash Entropy encoder.
    L11 = 11,
    /// Entropy level 12 (`entropy_mid`): mid-tier 3/4/8/16-byte hash + 2-arrival DP Entropy encoder.
    L12 = 12,
    /// Entropy level 13 (`entropy_optimal`): bounded binary-tree + DELTA stride-proposing optimal Entropy encoder.
    L13 = 13,
}

impl Level {
    /// Convert a numeric level (`1..=6` or `11..=13`).
    pub const fn from_i32(value: i32) -> Result<Self, Error> {
        match value {
            1 => Ok(Self::L1),
            2 => Ok(Self::L2),
            3 => Ok(Self::L3),
            4 => Ok(Self::L4),
            5 => Ok(Self::L5),
            6 => Ok(Self::L6),
            11 => Ok(Self::L11),
            12 => Ok(Self::L12),
            13 => Ok(Self::L13),
            _ => Err(Error::InvalidLevel(value)),
        }
    }

    /// Numeric level ID matching upstream `misa -l <N>`.
    #[must_use]
    pub const fn as_u8(self) -> u8 {
        self as u8
    }

    /// Container version written by this level.
    #[must_use]
    pub const fn container_version(self) -> ContainerVersion {
        match self {
            Self::L1 | Self::L2 | Self::L3 | Self::L4 | Self::L5 => ContainerVersion::Light,
            Self::L6 => ContainerVersion::Heavy,
            Self::L11 | Self::L12 | Self::L13 => ContainerVersion::Entropy,
        }
    }
}

impl TryFrom<u8> for Level {
    type Error = Error;
    fn try_from(value: u8) -> Result<Self, Self::Error> {
        Self::from_i32(i32::from(value))
    }
}

impl TryFrom<i8> for Level {
    type Error = Error;
    fn try_from(value: i8) -> Result<Self, Self::Error> {
        Self::from_i32(i32::from(value))
    }
}

/// Configuration for encoding.
#[derive(Copy, Clone, Debug, Default, Eq, PartialEq)]
pub struct EncodeConfig {
    /// Compression level to apply (`L1`–`L6`, `L11`–`L13`; defaults to [`Level::L3`]).
    pub level: Level,
}

/// Configuration for decoding into newly allocated buffers (`decode_vec`, `io`).
#[derive(Copy, Clone, Debug, Default, Eq, PartialEq)]
pub struct DecodeConfig {
    /// Optional cap on declared uncompressed length before allocation.
    pub max_output_size: Option<usize>,
}

impl DecodeConfig {
    /// Validate a parsed header against this configuration and return `usize` length.
    pub fn checked_len(self, hdr: Header) -> Result<usize, Error> {
        self.check_output_limit(hdr)?;
        hdr.uncompressed_len_usize()
    }

    /// Check a parsed header against the configured output cap without
    /// requiring the complete stream length to fit in one `usize` buffer.
    pub fn check_output_limit(self, hdr: Header) -> Result<(), Error> {
        if let Some(limit) = self.max_output_size
            && hdr.uncompressed_len > limit as u64
        {
            return Err(Error::OutputLimitExceeded {
                declared: hdr.uncompressed_len,
                limit,
            });
        }
        Ok(())
    }
}

/// Upper bound on compressed stream size (without 6-byte container) for `src_len` and `level`.
///
/// Matches `misa77::compress_bound` in upstream `src/format.h`.
pub const fn compress_bound(src_len: u64, level: Level) -> Result<u64, Error> {
    if src_len > MAX_SRC_SIZE {
        return Err(Error::SourceTooLarge(src_len));
    }
    let bound = match level {
        Level::L1 | Level::L2 | Level::L3 | Level::L4 | Level::L5 => {
            (HEADER_SIZE as u64) + 8 + src_len + src_len / 255 + 16
        }
        Level::L6 => src_len + (HEADER_SIZE as u64) + 9 * (src_len / 65_536 + 1),
        Level::L11 | Level::L12 | Level::L13 => {
            src_len + (HEADER_SIZE as u64) + 1 + src_len / 262_144
        }
    };
    Ok(bound)
}

/// Minimum destination buffer size required to decode a stream of `uncompressed_len` bytes.
#[must_use]
pub const fn decompressed_buffer_bound(uncompressed_len: u64) -> u64 {
    uncompressed_len
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn header_roundtrip_and_flags() {
        for (flags, expected) in [
            (0x00, Format::Light),
            (0x01, Format::Heavy(HeavyCodebook::A)),
            (0x05, Format::Heavy(HeavyCodebook::S)),
            (0x02, Format::Entropy),
        ] {
            let hdr = Header {
                uncompressed_len: 256,
                format: expected,
            };
            let bytes = hdr.to_bytes();
            assert_eq!(bytes[7], flags);
            assert_eq!(Header::parse(&bytes), Ok(hdr));
        }
        for bad in [0x03u8, 0x04, 0x06, 0x09, 0x80, 0xff] {
            let mut b = [0u8; 8];
            b[7] = bad;
            assert_eq!(Header::parse(&b), Err(Error::InvalidFlags(bad)));
        }
    }

    #[test]
    fn header_rejects_oversized_length() {
        let mut b = (MAX_SRC_SIZE + 1).to_le_bytes();
        b[7] = 0x00;
        assert_eq!(
            Header::parse(&b),
            Err(Error::UncompressedSizeTooLarge(MAX_SRC_SIZE + 1))
        );
    }

    #[test]
    fn container_rejects_v2_and_mismatch() {
        assert_eq!(
            ContainerHeader::parse(b"MSA7\x02\x00"),
            Err(Error::UnsupportedContainerVersion(2))
        );
        assert_eq!(
            ContainerHeader::parse(b"NOPE\x01\x00"),
            Err(Error::InvalidMagic(*b"NOPE"))
        );
        assert_eq!(
            ContainerHeader::parse(b"MSA7\x01\x01"),
            Err(Error::InvalidContainerFlags(1))
        );
        let mut buf = [0u8; 14];
        buf[..6].copy_from_slice(b"MSA7\x01\x00");
        buf[6..14].copy_from_slice(
            &Header {
                uncompressed_len: 10,
                format: Format::Entropy,
            }
            .to_bytes(),
        );
        assert_eq!(
            unwrap_container_checked(&buf),
            Err(Error::ContainerFormatMismatch {
                container: ContainerVersion::Light,
                stream: Format::Entropy,
            })
        );
    }
}
