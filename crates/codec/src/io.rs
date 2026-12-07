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
    codec::{Decoder, encode_container_vec, encode_vec},
    error::Error,
    wire::{
        CONTAINER_HEADER_SIZE, ContainerHeader, DecodeConfig, EncodeConfig, HEADER_SIZE, Header,
    },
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

/// Read plaintext from `r`, encode a raw `misa77` stream, and write it to `w`.
pub fn encode_reader<R: Read, W: Write>(
    mut r: R,
    mut w: W,
    cfg: EncodeConfig,
) -> io::Result<u64> {
    let mut input = Vec::new();
    r.read_to_end(&mut input)?;
    let encoded = encode_vec(&input, cfg)?;
    w.write_all(&encoded)?;
    Ok(encoded.len() as u64)
}

/// Read plaintext from `r`, encode an `MSA7` `.misa77` container, and write it to `w`.
pub fn encode_container_reader<R: Read, W: Write>(
    mut r: R,
    mut w: W,
    cfg: EncodeConfig,
) -> io::Result<u64> {
    let mut input = Vec::new();
    r.read_to_end(&mut input)?;
    let encoded = encode_container_vec(&input, cfg)?;
    w.write_all(&encoded)?;
    Ok(encoded.len() as u64)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{fixtures, wire::Level};

    #[test]
    fn io_roundtrip_raw_and_container() {
        let plain = fixtures::ramp256();
        let ecfg = EncodeConfig { level: Level::L3 };
        let dcfg = DecodeConfig::default();

        let mut raw = Vec::new();
        let raw_n = encode_reader(&plain[..], &mut raw, ecfg).unwrap();
        assert_eq!(raw_n as usize, 128);
        let mut dec_raw = Vec::new();
        let dec_n = decode_reader(&raw[..], &mut dec_raw, dcfg).unwrap();
        assert_eq!(dec_n as usize, plain.len());
        assert_eq!(dec_raw, plain);

        let mut cont = Vec::new();
        let cont_n = encode_container_reader(&plain[..], &mut cont, ecfg).unwrap();
        assert_eq!(cont_n as usize, 134);
        let mut dec_cont = Vec::new();
        let dec_cn = decode_container_reader(&cont[..], &mut dec_cont, dcfg).unwrap();
        assert_eq!(dec_cn as usize, plain.len());
        assert_eq!(dec_cont, plain);
    }
}
