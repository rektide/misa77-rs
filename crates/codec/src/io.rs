//! Thin `std::io` adapters built over the sans-IO `misa77` core.
//!
//! Because Light streams store literals in reverse before a trailing suffix and
//! Entropy streams place their `[32B prefix][48B suffix]` at EOF, reading a full
//! stream into memory is required by the wire format. These helpers validate the
//! leading header before allocating output buffers.

use std::{
    io::{self, Read, Write},
    vec::Vec,
};

use crate::{
    codec::Decoder,
    error::Error,
    wire::{CONTAINER_HEADER_SIZE, ContainerHeader, DecodeConfig, HEADER_SIZE, Header},
};

impl From<Error> for io::Error {
    fn from(err: Error) -> Self {
        let kind = match err {
            Error::InputTooShort { .. } => io::ErrorKind::UnexpectedEof,
            _ => io::ErrorKind::InvalidData,
        };
        io::Error::new(kind, err)
    }
}

/// Read a raw `misa77` stream from `r`, decode it, and write plaintext to `w`.
pub fn decode_reader<R: Read, W: Write>(
    mut r: R,
    mut w: W,
    cfg: DecodeConfig,
) -> io::Result<u64> {
    let mut hdr_bytes = [0u8; HEADER_SIZE];
    r.read_exact(&mut hdr_bytes)?;
    let hdr = Header::parse(&hdr_bytes)?;
    let _ = cfg.checked_len(hdr)?;

    let mut input = Vec::from(hdr_bytes);
    r.read_to_end(&mut input)?;

    let mut decoder = Decoder::new();
    let mut output = Vec::new();
    let n = decoder.decode_into_vec(&input, &mut output, cfg)?;
    w.write_all(&output[..n])?;
    Ok(n as u64)
}

/// Read an `MSA7` `.misa77` container from `r`, decode it, and write plaintext to `w`.
pub fn decode_container_reader<R: Read, W: Write>(
    mut r: R,
    mut w: W,
    cfg: DecodeConfig,
) -> io::Result<u64> {
    let mut prefix = [0u8; CONTAINER_HEADER_SIZE + HEADER_SIZE];
    r.read_exact(&mut prefix)?;
    let ch = ContainerHeader::parse(&prefix[..CONTAINER_HEADER_SIZE])?;
    let hdr = Header::parse(&prefix[CONTAINER_HEADER_SIZE..])?;
    if !ch.version.matches_format(hdr.format) {
        return Err(Error::ContainerFormatMismatch {
            container: ch.version,
            stream: hdr.format,
        }
        .into());
    }
    let _ = cfg.checked_len(hdr)?;

    let mut stream = Vec::from(&prefix[CONTAINER_HEADER_SIZE..]);
    r.read_to_end(&mut stream)?;

    let mut decoder = Decoder::new();
    let mut output = Vec::new();
    let n = decoder.decode_into_vec(&stream, &mut output, cfg)?;
    w.write_all(&output[..n])?;
    Ok(n as u64)
}
