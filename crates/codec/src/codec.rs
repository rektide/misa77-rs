//! Top-level sans-IO codec entry points and reusable `Decoder` workspace.

#[cfg(feature = "alloc")]
use alloc::vec::Vec;

#[cfg(feature = "alloc")]
use crate::wire::DecodeConfig;
use crate::{
    error::Error,
    heavy, light,
    wire::{Format, Header, unwrap_container_checked},
};

/// Decode a raw `misa77` stream into `dst`, returning the exact byte count written.
///
/// For Light and Heavy streams this performs zero heap allocation.
pub fn decode_into(src: &[u8], dst: &mut [u8]) -> Result<usize, Error> {
    crate::zone!("misa77.decompress");
    let hdr = Header::parse(src)?;
    match hdr.format {
        Format::Light => light::decode_into(src, dst),
        Format::Heavy(_) => heavy::decode_into(src, dst),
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
/// Holds reusable scratch across calls (used by Entropy decoding in Slice 4+)
/// so steady-state decode loops avoid per-call scratch allocation.
#[cfg(feature = "alloc")]
#[derive(Debug, Default)]
pub struct Decoder {
    _private: (),
}

#[cfg(feature = "alloc")]
impl Decoder {
    /// Create a fresh reusable decoder.
    #[must_use]
    pub const fn new() -> Self {
        Self { _private: () }
    }

    /// Decode a raw `misa77` stream into `dst`, returning exact bytes written.
    pub fn decode_into(&mut self, src: &[u8], dst: &mut [u8]) -> Result<usize, Error> {
        decode_into(src, dst)
    }

    /// Validate an `MSA7` container and decode its inner stream into `dst`.
    pub fn decode_container_into(&mut self, src: &[u8], dst: &mut [u8]) -> Result<usize, Error> {
        decode_container_into(src, dst)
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
