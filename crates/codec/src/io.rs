//! Thin `std::io` adapters built over the sans-IO `misa77` core.
//!
//! - **Heavy streams (`flags = 0x01` / `0x05`)** decode in bounded memory via
//!   [`crate::heavy::StreamDecoder`], streaming decoded plaintext directly to `w`
//!   without loading the full compressed or uncompressed payload into RAM.
//! - **Light (`flags = 0x00`) and non-seekable Entropy (`flags = 0x02`) streams**
//!   require whole-stream access by wire format (Light stores literals in reverse
//!   before its suffix; Entropy stores its `[32B prefix][48B suffix]` at EOF).
//!   These helpers validate the leading header before allocating output buffers.
//!
//! # Upstream Compatibility
//!
//! **Intentional Rust extension (not present in upstream C++ `misa77` `0.9.0` / `8abad1d`):**
//! Upstream's C++ library exposes only whole-buffer pointer APIs (`misa77::compress` /
//! `misa77::decompress`), and its `misa` CLI uses POSIX `mmap` on regular files. This
//! module provides portable `std::io::Read` / `std::io::Write` helpers consuming and
//! producing exact upstream raw streams and `MSA7` containers, with bounded-RAM
//! streaming on Heavy inputs, whole-stream buffering where required by Light and
//! non-seekable Entropy wire layouts, [`DecodeConfig::max_output_size`] pre-allocation
//! limits, and strict trailing-input rejection.
//!
//! # Example
//!
//! ```
//! use misa77::{DecodeConfig, EncodeConfig, Level, io};
//!
//! let plain = b"misa77::io streaming Heavy round-trip ".repeat(128);
//! let mut container = Vec::new();
//! io::encode_container_reader(&plain[..], &mut container, EncodeConfig { level: Level::L6 })?;
//!
//! let mut restored = Vec::new();
//! let written = io::decode_container_reader(&container[..], &mut restored, DecodeConfig::default())?;
//! assert_eq!(written as usize, plain.len());
//! assert_eq!(restored, plain);
//! # Ok::<(), std::io::Error>(())
//! ```

use std::{
    io::{self, Read, Write},
    vec,
    vec::Vec,
};

use crate::{
    codec::{Decoder, encode_container_vec, encode_vec},
    error::Error,
    heavy,
    stream::{Step, StreamConfig},
    wire::{
        CONTAINER_HEADER_SIZE, ContainerHeader, DecodeConfig, EncodeConfig, Format, HEADER_SIZE,
        Header,
    },
};

/// Default initial input staging buffer cap for streaming Heavy `Read` decoding.
const HEAVY_IO_INIT_IN_BUF: usize = 512 * 1024;
/// Minimum input staging buffer size for streaming Heavy `Read` decoding.
const HEAVY_IO_MIN_IN_BUF: usize = 4096;

fn drain_heavy_output<W: Write>(dec: &mut heavy::StreamDecoder, w: &mut W) -> io::Result<()> {
    while !dec.output().is_empty() {
        match w.write(dec.output()) {
            Ok(0) => {
                return Err(io::Error::new(
                    io::ErrorKind::WriteZero,
                    "failed to write decoded Heavy output",
                ));
            }
            Ok(n) => dec.consume_output(n),
            Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
            Err(e) => return Err(e),
        }
    }
    Ok(())
}

fn decode_heavy_stream<R: Read, W: Write>(
    mut r: R,
    mut w: W,
    hdr: Header,
    cfg: DecodeConfig,
) -> io::Result<u64> {
    let stream_cfg = StreamConfig {
        slab_size: None,
        max_block_compressed_bytes: None,
        max_output_size: cfg.max_output_size.map(|n| n as u64),
    };
    let mut dec = heavy::StreamDecoder::new(hdr, stream_cfg)?;

    let init_cap = (hdr.uncompressed_len.min(HEAVY_IO_INIT_IN_BUF as u64) as usize)
        .max(HEAVY_IO_MIN_IN_BUF);
    let mut in_buf = vec![0u8; init_cap];
    let mut in_pos = 0usize;
    let mut in_end = 0usize;
    let mut eof = false;

    loop {
        let progress = dec.step(&in_buf[in_pos..in_end])?;
        in_pos += progress.consumed;
        match progress.status {
            Step::Output => {
                drain_heavy_output(&mut dec, &mut w)?;
            }
            Step::NeedInput { min_bytes } => {
                let avail = in_end - in_pos;
                if in_pos > 0 {
                    in_buf.copy_within(in_pos..in_end, 0);
                    in_end = avail;
                    in_pos = 0;
                }
                if min_bytes > in_buf.len() {
                    let new_len = min_bytes.max(in_buf.len().saturating_mul(2));
                    in_buf.resize(new_len, 0);
                }
                while in_end < min_bytes {
                    match r.read(&mut in_buf[in_end..]) {
                        Ok(0) => {
                            eof = true;
                            break;
                        }
                        Ok(n) => in_end += n,
                        Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
                        Err(e) => return Err(e),
                    }
                }
                if eof && in_end < min_bytes {
                    dec.finish(&in_buf[in_pos..in_end])?;
                    unreachable!("unfinished StreamDecoder::finish must return Err");
                }
            }
            Step::Done => {
                drain_heavy_output(&mut dec, &mut w)?;
                break;
            }
        }
    }

    if in_pos == in_end && !eof {
        let mut probe = [0u8; 1];
        loop {
            match r.read(&mut probe) {
                Ok(0) => break,
                Ok(n) => {
                    dec.finish(&probe[..n])?;
                    unreachable!("trailing bytes in StreamDecoder::finish must return Err");
                }
                Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
                Err(e) => return Err(e),
            }
        }
    }
    dec.finish(&in_buf[in_pos..in_end])?;
    Ok(dec.total_len())
}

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
///
/// Heavy streams (`flags = 0x01` / `0x05`) are decoded in bounded memory via
/// [`crate::heavy::StreamDecoder`]. Light and Entropy streams are buffered
/// whole as required by their non-seekable wire formats.
///
/// # Errors
///
/// Returns an `io::Error` on underlying I/O failure, truncated input
/// (`ErrorKind::UnexpectedEof`), trailing input, corrupt bitstreams, or
/// declared sizes exceeding [`DecodeConfig::max_output_size`]
/// (`ErrorKind::InvalidData`).
pub fn decode_reader<R: Read, W: Write>(
    mut r: R,
    mut w: W,
    cfg: DecodeConfig,
) -> io::Result<u64> {
    let mut hdr_bytes = [0u8; HEADER_SIZE];
    r.read_exact(&mut hdr_bytes)?;
    let hdr = Header::parse(&hdr_bytes)?;
    if matches!(hdr.format, Format::Heavy(_)) {
        return decode_heavy_stream(r, w, hdr, cfg);
    }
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
///
/// Heavy containers (`version = 3`) are decoded in bounded memory via
/// [`crate::heavy::StreamDecoder`]. Light and Entropy containers are buffered
/// whole as required by their non-seekable wire formats.
///
/// # Errors
///
/// Returns an `io::Error` on underlying I/O failure, invalid container headers,
/// container/stream format mismatch, truncated input (`ErrorKind::UnexpectedEof`),
/// trailing input, corrupt bitstreams, or declared sizes exceeding
/// [`DecodeConfig::max_output_size`] (`ErrorKind::InvalidData`).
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
    if matches!(hdr.format, Format::Heavy(_)) {
        return decode_heavy_stream(r, w, hdr, cfg);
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

    struct ChunkedReader<'a> {
        data: &'a [u8],
        pos: usize,
        max_chunk: usize,
        calls: usize,
    }

    impl<'a> ChunkedReader<'a> {
        fn new(data: &'a [u8], max_chunk: usize) -> Self {
            Self {
                data,
                pos: 0,
                max_chunk,
                calls: 0,
            }
        }
    }

    impl Read for ChunkedReader<'_> {
        fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
            self.calls += 1;
            if self.calls % 5 == 0 {
                return Err(io::Error::new(io::ErrorKind::Interrupted, "simulated eintr"));
            }
            if self.pos >= self.data.len() {
                return Ok(0);
            }
            let take = buf.len().min(self.max_chunk).min(self.data.len() - self.pos);
            buf[..take].copy_from_slice(&self.data[self.pos..self.pos + take]);
            self.pos += take;
            Ok(take)
        }
    }

    struct TinyWriter {
        out: Vec<u8>,
        max_write: usize,
        calls: usize,
    }

    impl TinyWriter {
        fn new(max_write: usize) -> Self {
            Self {
                out: Vec::new(),
                max_write,
                calls: 0,
            }
        }
    }

    impl Write for TinyWriter {
        fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
            self.calls += 1;
            if self.calls % 7 == 0 {
                return Err(io::Error::new(io::ErrorKind::Interrupted, "simulated eintr"));
            }
            let take = buf.len().min(self.max_write);
            self.out.extend_from_slice(&buf[..take]);
            Ok(take)
        }

        fn flush(&mut self) -> io::Result<()> {
            Ok(())
        }
    }

    #[test]
    fn io_heavy_streaming_raw_and_container_chunked_read_tiny_write() {
        let ecfg = EncodeConfig { level: Level::L6 };
        let dcfg = DecodeConfig::default();

        // Covers empty, small mode, Codebook S (`ramp256`, `walk64k`), and Codebook A (`rep1m`, `mixed1m`)
        let cases: &[(&str, Vec<u8>, usize, usize)] = &[
            ("empty", Vec::new(), 1, 1),
            ("small5", b"hello".to_vec(), 2, 2),
            ("ramp256", fixtures::ramp256(), 7, 13),
            ("walk64k", fixtures::walk64k(), 137, 251),
            ("rep1m", fixtures::rep1m(), 4096, 4093),
            ("mixed1m", fixtures::mixed1m(), 8192, 4096),
        ];

        for (name, plain, read_chunk, write_chunk) in cases {
            // Raw Heavy stream
            let mut raw = Vec::new();
            let _ = encode_reader(&plain[..], &mut raw, ecfg).unwrap();
            let mut w_raw = TinyWriter::new(*write_chunk);
            let n_raw =
                decode_reader(ChunkedReader::new(&raw, *read_chunk), &mut w_raw, dcfg).unwrap();
            assert_eq!(n_raw, plain.len() as u64, "raw len mismatch on {name}");
            assert_eq!(w_raw.out, *plain, "raw content mismatch on {name}");

            // MSA7 Heavy container
            let mut cont = Vec::new();
            let _ = encode_container_reader(&plain[..], &mut cont, ecfg).unwrap();
            let mut w_cont = TinyWriter::new(*write_chunk);
            let n_cont = decode_container_reader(
                ChunkedReader::new(&cont, *read_chunk),
                &mut w_cont,
                dcfg,
            )
            .unwrap();
            assert_eq!(
                n_cont,
                plain.len() as u64,
                "container len mismatch on {name}"
            );
            assert_eq!(w_cont.out, *plain, "container content mismatch on {name}");
        }
    }

    #[test]
    fn io_heavy_streaming_rejects_trailing_truncated_and_limit_exceeded() {
        let ecfg = EncodeConfig { level: Level::L6 };
        let plain = fixtures::ramp256();
        let mut raw = Vec::new();
        encode_reader(&plain[..], &mut raw, ecfg).unwrap();
        let mut cont = Vec::new();
        encode_container_reader(&plain[..], &mut cont, ecfg).unwrap();

        // Trailing bytes on raw and container (including empty stream!)
        let mut raw_trailing = raw.clone();
        raw_trailing.push(0xFF);
        let err = decode_reader(
            ChunkedReader::new(&raw_trailing, 11),
            Vec::new(),
            DecodeConfig::default(),
        )
        .unwrap_err();
        assert_eq!(err.kind(), io::ErrorKind::InvalidData);

        let mut cont_trailing = cont.clone();
        cont_trailing.push(0xFF);
        let err = decode_container_reader(
            ChunkedReader::new(&cont_trailing, 11),
            Vec::new(),
            DecodeConfig::default(),
        )
        .unwrap_err();
        assert_eq!(err.kind(), io::ErrorKind::InvalidData);

        // Trailing byte after 0-byte Heavy stream (proves EOF probe works when Step::Done is immediate)
        let mut empty_raw = Vec::new();
        encode_reader(&[][..], &mut empty_raw, ecfg).unwrap();
        empty_raw.push(0x01);
        let err = decode_reader(&empty_raw[..], Vec::new(), DecodeConfig::default()).unwrap_err();
        assert_eq!(err.kind(), io::ErrorKind::InvalidData);

        // Truncated payload -> UnexpectedEof
        let trunc = &raw[..raw.len() - 4];
        let err = decode_reader(
            ChunkedReader::new(trunc, 7),
            Vec::new(),
            DecodeConfig::default(),
        )
        .unwrap_err();
        assert_eq!(err.kind(), io::ErrorKind::UnexpectedEof);

        // max_output_size limit exceeded -> InvalidData
        let err = decode_reader(
            &raw[..],
            Vec::new(),
            DecodeConfig {
                max_output_size: Some(255),
            },
        )
        .unwrap_err();
        assert_eq!(err.kind(), io::ErrorKind::InvalidData);
    }
}
