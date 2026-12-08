//! Top-level sans-IO codec entry points and reusable `Decoder` / `Encoder` workspaces.

#[cfg(feature = "alloc")]
use alloc::vec::Vec;

#[cfg(feature = "alloc")]
use crate::{
    entropy,
    wire::{
        CONTAINER_HEADER_SIZE, ContainerHeader, DecodeConfig, EncodeConfig, Level, compress_bound,
    },
};
use crate::{
    error::Error,
    heavy, light,
    wire::{Format, Header, unwrap_container_checked},
};

/// Decode a raw `misa77` stream into `dst`, returning the exact byte count written.
///
/// For Light and Heavy streams this performs zero heap allocation.
/// Entropy decoding requires the `alloc` feature (enabled by default).
pub fn decode_into(src: &[u8], dst: &mut [u8]) -> Result<usize, Error> {
    crate::zone!("misa77.decompress");
    let hdr = Header::parse(src)?;
    match hdr.format {
        Format::Light => light::decode_into(src, dst),
        Format::Heavy(_) => heavy::decode_into(src, dst),
        #[cfg(feature = "alloc")]
        Format::Entropy => entropy::decode_into(src, dst),
        #[cfg(not(feature = "alloc"))]
        other => Err(Error::UnsupportedFormat(other)),
    }
}

/// Validate an `MSA7` `.misa77` container and decode its inner stream into `dst`.
pub fn decode_container_into(src: &[u8], dst: &mut [u8]) -> Result<usize, Error> {
    let (_ch, _hdr, stream) = unwrap_container_checked(src)?;
    decode_into(stream, dst)
}

/// Decode a raw `misa77` stream into a newly allocated `Vec<u8>`.
///
/// Validates the header and `cfg.max_output_size` before allocating.
#[cfg(feature = "alloc")]
pub fn decode_vec(src: &[u8], cfg: DecodeConfig) -> Result<Vec<u8>, Error> {
    let mut decoder = Decoder::new();
    let mut out = Vec::new();
    decoder.decode_into_vec(src, &mut out, cfg)?;
    Ok(out)
}

/// Validate an `MSA7` `.misa77` container and decode into a newly allocated `Vec<u8>`.
#[cfg(feature = "alloc")]
pub fn decode_container_vec(src: &[u8], cfg: DecodeConfig) -> Result<Vec<u8>, Error> {
    let (_ch, _hdr, stream) = unwrap_container_checked(src)?;
    decode_vec(stream, cfg)
}

/// Reusable sans-IO decoder workspace.
///
/// Holds reusable Entropy scratch across calls so steady-state decode loops avoid
/// per-call scratch allocation and buffer zeroing.
#[cfg(feature = "alloc")]
#[derive(Debug, Default)]
pub struct Decoder {
    entropy_scratch: entropy::EntropyScratch,
}

#[cfg(feature = "alloc")]
impl Decoder {
    /// Create a fresh reusable decoder.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            entropy_scratch: entropy::EntropyScratch::new(),
        }
    }

    /// Decode a raw `misa77` stream into `dst`, returning exact bytes written.
    pub fn decode_into(&mut self, src: &[u8], dst: &mut [u8]) -> Result<usize, Error> {
        crate::zone!("misa77.decompress");
        let hdr = Header::parse(src)?;
        match hdr.format {
            Format::Light => light::decode_into(src, dst),
            Format::Heavy(_) => heavy::decode_into(src, dst),
            Format::Entropy => {
                entropy::decode_into_with_scratch(src, dst, &mut self.entropy_scratch)
            }
        }
    }

    /// Validate an `MSA7` container and decode its inner stream into `dst`.
    pub fn decode_container_into(&mut self, src: &[u8], dst: &mut [u8]) -> Result<usize, Error> {
        let (_ch, _hdr, stream) = unwrap_container_checked(src)?;
        self.decode_into(stream, dst)
    }

    /// Decode a raw `misa77` stream into `dst`, reusing its capacity when sufficient.
    pub fn decode_into_vec(
        &mut self,
        src: &[u8],
        dst: &mut Vec<u8>,
        cfg: DecodeConfig,
    ) -> Result<usize, Error> {
        let hdr = Header::parse(src)?;
        let n = cfg.checked_len(hdr)?;
        dst.resize(n, 0);
        let written = self.decode_into(src, dst)?;
        dst.truncate(written);
        Ok(written)
    }
}

/// Encode `src` into a raw `misa77` stream in `dst`, returning exact bytes written.
///
/// Allocates a temporary encoder workspace for this call; prefer [`Encoder`] when
/// compressing multiple buffers to reuse the hash table without reallocation.
#[cfg(feature = "alloc")]
pub fn encode_into(src: &[u8], dst: &mut [u8], cfg: EncodeConfig) -> Result<usize, Error> {
    let mut encoder = Encoder::new(cfg);
    encoder.encode_into(src, dst)
}

/// Encode `src` into a newly allocated raw `misa77` stream `Vec<u8>`.
#[cfg(feature = "alloc")]
pub fn encode_vec(src: &[u8], cfg: EncodeConfig) -> Result<Vec<u8>, Error> {
    let mut encoder = Encoder::new(cfg);
    let mut out = Vec::new();
    encoder.encode_into_vec(src, &mut out)?;
    Ok(out)
}

/// Encode `src` into an `MSA7` `.misa77` container in `dst`, returning exact bytes written.
#[cfg(feature = "alloc")]
pub fn encode_container_into(
    src: &[u8],
    dst: &mut [u8],
    cfg: EncodeConfig,
) -> Result<usize, Error> {
    let mut encoder = Encoder::new(cfg);
    encoder.encode_container_into(src, dst)
}

/// Encode `src` into a newly allocated `MSA7` `.misa77` container `Vec<u8>`.
#[cfg(feature = "alloc")]
pub fn encode_container_vec(src: &[u8], cfg: EncodeConfig) -> Result<Vec<u8>, Error> {
    let mut encoder = Encoder::new(cfg);
    let mut out = Vec::new();
    encoder.encode_container_into_vec(src, &mut out)?;
    Ok(out)
}

/// Reusable sans-IO encoder workspace.
///
/// Retains Light hash tables, Heavy SA-IS/DP workspaces, and Entropy block-coder
/// scratch across calls so steady-state encode loops avoid per-call reallocations.
#[cfg(feature = "alloc")]
#[derive(Debug, Default)]
pub struct Encoder {
    config: EncodeConfig,
    light_scratch: light::EncodeScratch,
    heavy_scratch: heavy::HeavyEncodeScratch,
    entropy_scratch: entropy::EntropyEncodeScratch,
}

#[cfg(feature = "alloc")]
impl Encoder {
    /// Create a reusable encoder configured with `config`.
    #[must_use]
    pub const fn new(config: EncodeConfig) -> Self {
        Self {
            config,
            light_scratch: light::EncodeScratch::new(),
            heavy_scratch: heavy::HeavyEncodeScratch::new(),
            entropy_scratch: entropy::EntropyEncodeScratch::new(),
        }
    }

    /// Update the active compression level without discarding reusable scratch.
    pub fn set_level(&mut self, level: Level) {
        self.config.level = level;
    }

    /// Currently configured compression level.
    #[must_use]
    pub const fn level(&self) -> Level {
        self.config.level
    }

    const fn is_level_supported(level: Level) -> bool {
        matches!(
            level,
            Level::L1
                | Level::L2
                | Level::L3
                | Level::L4
                | Level::L5
                | Level::L6
                | Level::L11
                | Level::L12
        )
    }

    /// Encode `src` into a raw `misa77` stream in `dst`, returning exact bytes written.
    pub fn encode_into(&mut self, src: &[u8], dst: &mut [u8]) -> Result<usize, Error> {
        crate::zone!("misa77.compress");
        match self.config.level {
            Level::L1 => light::encode_l1(src, dst, &mut self.light_scratch),
            Level::L2 => light::encode_l2(src, dst, &mut self.light_scratch),
            Level::L3 => light::encode_l3(src, dst, &mut self.light_scratch),
            Level::L4 => light::encode_l4(src, dst, &mut self.light_scratch),
            Level::L5 => light::encode_l5(src, dst, &mut self.light_scratch),
            Level::L6 => heavy::encode_l6(src, dst, &mut self.heavy_scratch),
            Level::L11 => entropy::encode_l11(src, dst, &mut self.entropy_scratch),
            Level::L12 => entropy::encode_l12(src, dst, &mut self.entropy_scratch),
            other => Err(Error::UnsupportedLevel(other)),
        }
    }

    /// Encode `src` into a raw `misa77` stream in `dst`, reusing its capacity when sufficient.
    pub fn encode_into_vec(&mut self, src: &[u8], dst: &mut Vec<u8>) -> Result<usize, Error> {
        if !Self::is_level_supported(self.config.level) {
            return Err(Error::UnsupportedLevel(self.config.level));
        }
        let bound_u64 = compress_bound(src.len() as u64, self.config.level)?;
        let bound = usize::try_from(bound_u64)
            .map_err(|_| Error::SourceTooLarge(src.len() as u64))?;
        dst.resize(bound, 0);
        let written = self.encode_into(src, dst)?;
        dst.truncate(written);
        Ok(written)
    }

    /// Encode `src` into an `MSA7` `.misa77` container in `dst`, returning exact bytes written.
    pub fn encode_container_into(&mut self, src: &[u8], dst: &mut [u8]) -> Result<usize, Error> {
        if !Self::is_level_supported(self.config.level) {
            return Err(Error::UnsupportedLevel(self.config.level));
        }
        if dst.len() < CONTAINER_HEADER_SIZE {
            let bound = compress_bound(src.len() as u64, self.config.level)
                .ok()
                .and_then(|b| usize::try_from(b).ok())
                .and_then(|b| b.checked_add(CONTAINER_HEADER_SIZE))
                .unwrap_or(CONTAINER_HEADER_SIZE);
            return Err(Error::OutputBufferTooSmall {
                needed: bound,
                available: dst.len(),
            });
        }
        let ch = ContainerHeader {
            version: self.config.level.container_version(),
            flags: 0,
        };
        dst[..CONTAINER_HEADER_SIZE].copy_from_slice(&ch.to_bytes());
        let inner = self
            .encode_into(src, &mut dst[CONTAINER_HEADER_SIZE..])
            .map_err(|err| match err {
                Error::OutputBufferTooSmall { needed, available } => Error::OutputBufferTooSmall {
                    needed: needed.saturating_add(CONTAINER_HEADER_SIZE),
                    available: available.saturating_add(CONTAINER_HEADER_SIZE),
                },
                other => other,
            })?;
        Ok(CONTAINER_HEADER_SIZE + inner)
    }

    /// Encode `src` into an `MSA7` `.misa77` container in `dst`, reusing its capacity.
    pub fn encode_container_into_vec(
        &mut self,
        src: &[u8],
        dst: &mut Vec<u8>,
    ) -> Result<usize, Error> {
        if !Self::is_level_supported(self.config.level) {
            return Err(Error::UnsupportedLevel(self.config.level));
        }
        let bound_u64 = compress_bound(src.len() as u64, self.config.level)?;
        let bound = usize::try_from(bound_u64)
            .ok()
            .and_then(|b| b.checked_add(CONTAINER_HEADER_SIZE))
            .ok_or(Error::SourceTooLarge(src.len() as u64))?;
        dst.resize(bound, 0);
        let written = self.encode_container_into(src, dst)?;
        dst.truncate(written);
        Ok(written)
    }
}

#[cfg(all(test, feature = "alloc"))]
mod tests {
    use super::*;
    use crate::{fixtures, wire::ContainerVersion};

    #[test]
    fn encoder_api_container_and_unsupported_levels() {
        let plain = fixtures::ramp256();
        let cfg = EncodeConfig { level: Level::L3 };

        let raw = encode_vec(&plain, cfg).unwrap();
        assert_eq!(raw, fixtures::worked_ramp256_l3_raw());

        let cont = encode_container_vec(&plain, cfg).unwrap();
        assert_eq!(cont.len(), CONTAINER_HEADER_SIZE + raw.len());
        let (ch, hdr, stream) = unwrap_container_checked(&cont).unwrap();
        assert_eq!(ch.version, ContainerVersion::Light);
        assert_eq!(hdr.uncompressed_len, 256);
        assert_eq!(stream, &raw[..]);

        let decoded = decode_container_vec(&cont, DecodeConfig::default()).unwrap();
        assert_eq!(decoded, plain);

        let mut enc = Encoder::new(cfg);
        for implemented in [
            Level::L1,
            Level::L2,
            Level::L3,
            Level::L4,
            Level::L5,
            Level::L6,
            Level::L11,
            Level::L12,
        ] {
            enc.set_level(implemented);
            let cont = encode_container_vec(&plain, EncodeConfig { level: implemented }).unwrap();
            let decoded = decode_container_vec(&cont, DecodeConfig::default()).unwrap();
            assert_eq!(decoded, plain);
        }
        let unimpl = Level::L13;
        enc.set_level(unimpl);
        assert_eq!(
            enc.encode_into(&plain, &mut [0u8; 512]),
            Err(Error::UnsupportedLevel(unimpl))
        );
        assert_eq!(
            encode_vec(&plain, EncodeConfig { level: unimpl }),
            Err(Error::UnsupportedLevel(unimpl))
        );
        assert_eq!(
            encode_container_vec(&plain, EncodeConfig { level: unimpl }),
            Err(Error::UnsupportedLevel(unimpl))
        );
    }
}
