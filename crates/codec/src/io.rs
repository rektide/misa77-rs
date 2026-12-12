//! Thin `std::io` adapters built over the sans-IO `misa77` core.
//!
//! - **Heavy streams (`flags = 0x01` / `0x05`)** decode in bounded memory via
//!   [`crate::heavy::StreamDecoder`], streaming decoded plaintext directly to `w`
//!   without loading the full compressed or uncompressed payload into RAM.
//! - **Entropy (`flags = 0x02`)** streams in bounded memory with [`decode_seekable`]
//!   or [`decode_container_seekable`]. A forward-only reader buffers the compressed
//!   input to obtain the raw prefix and suffix stored at EOF.
//! - **Light (`flags = 0x00`)** buffers the entire stream and plaintext because
//!   the control and literal cursors move in opposite directions.
//!
//! Streaming writes can precede a later decode error. Use a temporary file
//! and publish it only after success when the destination must be atomic.
//!
//! # Upstream Compatibility
//!
//! **Intentional Rust extension (not present in upstream C++ `misa77` `0.9.0` / `8abad1d`):**
//! Upstream's C++ library exposes only whole-buffer pointer APIs (`misa77::compress` /
//! `misa77::decompress`), and its `misa` CLI uses POSIX `mmap` on regular files. This
//! module provides portable `std::io::Read` / `std::io::Write` helpers consuming and
//! producing exact upstream raw streams and `MSA7` containers, with bounded-RAM
//! streaming on Heavy and seekable Entropy, buffering where required by Light and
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
    io::{self, Read, Seek, SeekFrom, Write},
    vec,
    vec::Vec,
};

use crate::{
    codec::{Decoder, encode_container_vec, encode_vec},
    entropy,
    error::Error,
    heavy,
    stream::{Step, StreamConfig},
    wire::{CONTAINER_HEADER_SIZE, DecodeConfig, EncodeConfig, Format, HEADER_SIZE, Header},
};

enum WindowDecoder {
    Heavy(heavy::StreamDecoder),
    Entropy(entropy::StreamDecoder),
}

fn read_retry(r: &mut impl Read, buf: &mut [u8]) -> io::Result<usize> {
    loop {
        match r.read(buf) {
            Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
            result => return result,
        }
    }
}

fn decode_blocks<R: Read, W: Write>(
    mut r: R,
    mut w: W,
    hdr: Header,
    mut decoder: WindowDecoder,
) -> io::Result<u64> {
    crate::zone!("misa77.decompress");
    let mut buf = vec![0; hdr.uncompressed_len.clamp(4096, 512 * 1024) as usize];
    let (mut pos, mut end) = (0, 0);

    loop {
        let input = &buf[pos..end];
        // A Heavy step can finish blocks *and* request more input. Drain
        // before blocking on the next read so pipe producers can make progress.
        let progress = match &mut decoder {
            WindowDecoder::Heavy(dec) => {
                let p = dec.step(input)?;
                w.write_all(dec.output())?;
                dec.consume_output(dec.output().len());
                p
            }
            WindowDecoder::Entropy(dec) => {
                let p = dec.step(input)?;
                w.write_all(dec.output())?;
                dec.consume_output(dec.output().len());
                p
            }
        };
        pos += progress.consumed;
        match progress.status {
            Step::Output => continue,
            Step::NeedInput { min_bytes } => {
                if pos > 0 {
                    buf.copy_within(pos..end, 0);
                    end -= pos;
                    pos = 0;
                }
                if min_bytes > buf.len() {
                    buf.reserve_exact(min_bytes - buf.len());
                    buf.resize(min_bytes, 0);
                }
                while end < min_bytes {
                    let n = read_retry(&mut r, &mut buf[end..])?;
                    if n == 0 {
                        return Err(Error::InputTooShort {
                            needed: min_bytes,
                            actual: end,
                        }
                        .into());
                    }
                    end += n;
                }
            }
            Step::Done => break,
        }
    }

    if pos == end {
        pos = 0;
        end = read_retry(&mut r, &mut buf[..1])?;
    }
    match decoder {
        WindowDecoder::Heavy(dec) => dec.finish(&buf[pos..end])?,
        WindowDecoder::Entropy(dec) => dec.finish(&buf[pos..end])?,
    }
    Ok(hdr.uncompressed_len)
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
/// [`crate::heavy::StreamDecoder`]. Light and normal Entropy need the whole
/// input; prefer [`decode_seekable`] on files to stream Entropy too.
///
/// # Errors
///
/// Returns an `io::Error` on underlying I/O failure, truncated input
/// (`ErrorKind::UnexpectedEof`), trailing input, corrupt bitstreams, or
/// declared sizes exceeding [`DecodeConfig::max_output_size`]
/// (`ErrorKind::InvalidData`).
pub fn decode_reader<R: Read, W: Write>(mut r: R, w: W, cfg: DecodeConfig) -> io::Result<u64> {
    let hdr = read_header(&mut r, false, cfg)?;
    decode_forward(r, w, hdr, cfg)
}

/// Read an `MSA7` `.misa77` container from `r`, decode it, and write plaintext to `w`.
///
/// Heavy containers (`version = 3`) are decoded in bounded memory via
/// [`crate::heavy::StreamDecoder`]. Prefer [`decode_container_seekable`] on
/// files to stream Entropy too.
///
/// # Errors
///
/// Returns an `io::Error` on underlying I/O failure, invalid container headers,
/// container/stream format mismatch, truncated input (`ErrorKind::UnexpectedEof`),
/// trailing input, corrupt bitstreams, or declared sizes exceeding
/// [`DecodeConfig::max_output_size`] (`ErrorKind::InvalidData`).
pub fn decode_container_reader<R: Read, W: Write>(
    mut r: R,
    w: W,
    cfg: DecodeConfig,
) -> io::Result<u64> {
    let hdr = read_header(&mut r, true, cfg)?;
    decode_forward(r, w, hdr, cfg)
}

fn read_header(r: &mut impl Read, container: bool, cfg: DecodeConfig) -> io::Result<Header> {
    let mut prefix = [0; CONTAINER_HEADER_SIZE + HEADER_SIZE];
    let start = if container { 0 } else { CONTAINER_HEADER_SIZE };
    r.read_exact(&mut prefix[start..])?;
    let hdr = if container {
        crate::unwrap_container_checked(&prefix)?.1
    } else {
        Header::parse(&prefix[start..])?
    };
    // Stream counters are u64; only the whole-slice path requires usize.
    cfg.check_output_limit(hdr)?;
    Ok(hdr)
}

fn decode_forward<R: Read, W: Write>(
    mut r: R,
    mut w: W,
    hdr: Header,
    cfg: DecodeConfig,
) -> io::Result<u64> {
    let stream = StreamConfig::default();
    match hdr.format {
        Format::Heavy(_) => {
            let dec = heavy::StreamDecoder::new(hdr, stream)?;
            decode_blocks(r, w, hdr, WindowDecoder::Heavy(dec))
        }
        Format::Entropy if hdr.is_small() => {
            let dec = entropy::StreamDecoder::new_small(hdr, stream)?;
            decode_blocks(r, w, hdr, WindowDecoder::Entropy(dec))
        }
        Format::Entropy => {
            let mut input = Vec::new();
            r.read_to_end(&mut input)?;
            let Some((body, trailer)) = input.split_last_chunk::<{ entropy::RAW_SIZE }>() else {
                return Err(Error::InputTooShort {
                    needed: entropy::RAW_SIZE,
                    actual: input.len(),
                }
                .into());
            };
            let dec = entropy::StreamDecoder::new(hdr, *trailer, stream)?;
            decode_blocks(body, w, hdr, WindowDecoder::Entropy(dec))
        }
        Format::Light => {
            cfg.checked_len(hdr)?;
            let mut input = Vec::from(hdr.to_bytes());
            r.read_to_end(&mut input)?;
            let mut output = Vec::new();
            let n = Decoder::new().decode_into_vec(&input, &mut output, cfg)?;
            w.write_all(&output)?;
            Ok(n as u64)
        }
    }
}

/// Decode a raw stream from the current position to EOF. Heavy and Entropy
/// use bounded windows; Light still requires whole-buffer access.
///
/// Normal Entropy reads its final 80 bytes first, then decodes only the
/// intervening blocks. On success the reader is at EOF. Returns the number
/// of plaintext bytes written, or an I/O, framing or decode error as in
/// [`decode_reader`]. The output limit is checked before seeking or writing.
pub fn decode_seekable<R: Read + Seek, W: Write>(
    mut r: R,
    w: W,
    cfg: DecodeConfig,
) -> io::Result<u64> {
    let hdr = read_header(&mut r, false, cfg)?;
    decode_file_body(r, w, hdr, cfg)
}

/// Decode an `MSA7` container from the current position to EOF with the same
/// streaming behavior as [`decode_seekable`]. Also checks container magic,
/// version, flags and agreement with the inner stream before writing.
///
/// ```
/// use std::io::Cursor;
/// use misa77::{DecodeConfig, EncodeConfig, Level, encode_container_vec, io};
/// let plain = b"seekable Entropy\n".repeat(100);
/// let input = encode_container_vec(&plain, EncodeConfig { level: Level::L11 })?;
/// let mut out = Vec::new();
/// io::decode_container_seekable(Cursor::new(input), &mut out, DecodeConfig::default())?;
/// assert_eq!(out, plain);
/// # Ok::<(), std::io::Error>(())
/// ```
pub fn decode_container_seekable<R: Read + Seek, W: Write>(
    mut r: R,
    w: W,
    cfg: DecodeConfig,
) -> io::Result<u64> {
    let hdr = read_header(&mut r, true, cfg)?;
    decode_file_body(r, w, hdr, cfg)
}

fn decode_file_body<R: Read + Seek, W: Write>(
    mut r: R,
    w: W,
    hdr: Header,
    cfg: DecodeConfig,
) -> io::Result<u64> {
    if hdr.format != Format::Entropy || hdr.is_small() {
        return decode_forward(r, w, hdr, cfg);
    }
    let start = r.stream_position()?;
    let trailer_pos = match r.seek(SeekFrom::End(-(entropy::RAW_SIZE as i64))) {
        Ok(pos) if pos >= start => pos,
        Ok(_) => return Err(io::ErrorKind::UnexpectedEof.into()),
        Err(e)
            if e.kind() == io::ErrorKind::InvalidInput
                && r.seek(SeekFrom::End(0))? < entropy::RAW_SIZE as u64 =>
        {
            return Err(io::ErrorKind::UnexpectedEof.into());
        }
        Err(e) => return Err(e),
    };
    let mut trailer = [0; entropy::RAW_SIZE];
    r.read_exact(&mut trailer)?;
    r.seek(SeekFrom::Start(start))?;
    let dec = entropy::StreamDecoder::new(hdr, trailer, StreamConfig::default())?;
    let mut body = r.by_ref().take(trailer_pos - start);
    let n = decode_blocks(&mut body, w, hdr, WindowDecoder::Entropy(dec))?;
    if body.limit() != 0 {
        return Err(io::ErrorKind::UnexpectedEof.into());
    }
    r.seek(SeekFrom::Current(entropy::RAW_SIZE as i64))?;
    Ok(n)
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
            if self.calls.is_multiple_of(5) {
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

    impl Seek for ChunkedReader<'_> {
        fn seek(&mut self, from: SeekFrom) -> io::Result<u64> {
            let mut cursor = io::Cursor::new(self.data);
            cursor.set_position(self.pos as u64);
            let pos = cursor.seek(from)?;
            self.pos = pos as usize;
            Ok(pos)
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
            if self.calls.is_multiple_of(7) {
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
    fn seekable_raw_and_container_start_at_cursor_and_end_at_eof() {
        let cfg = DecodeConfig::default();
        for (level, n) in [
            (Level::L3, 256),
            (Level::L6, 256),
            (Level::L11, 0),
            (Level::L12, 128),
            (Level::L13, 129),
            (Level::L11, 2 * entropy::BLOCK_SIZE + 123),
        ] {
            let plain = fixtures::edge_payload(n, 17);
            let container = encode_container_vec(&plain, EncodeConfig { level }).unwrap();
            let mut file = vec![0xaa; 103];
            file.extend_from_slice(&container);
            for raw in [false, true] {
                let mut r = ChunkedReader::new(&file, 57);
                r.pos = 103 + if raw { CONTAINER_HEADER_SIZE } else { 0 };
                let mut w = TinyWriter::new(61);
                let written = if raw {
                    decode_seekable(&mut r, &mut w, cfg)
                } else {
                    decode_container_seekable(&mut r, &mut w, cfg)
                }
                .unwrap();
                assert_eq!(r.pos, file.len());
                assert_eq!(written, n as u64);
                assert_eq!(w.out, plain);
            }
            let mut piped = Vec::new();
            decode_container_reader(&container[..], &mut piped, cfg).unwrap();
            assert_eq!(piped, plain);
        }
    }

    #[test]
    fn entropy_trailer_is_never_body_and_limits_precede_io() {
        let cfg = DecodeConfig::default();
        let wire =
            encode_container_vec(&fixtures::ramp256(), EncodeConfig { level: Level::L11 }).unwrap();
        let mut out = Vec::new();
        let mut r = io::Cursor::new(&wire);
        let limit = DecodeConfig {
            max_output_size: Some(255),
        };
        let err = decode_container_seekable(&mut r, &mut out, limit).unwrap_err();
        assert_eq!(err.kind(), io::ErrorKind::InvalidData);
        assert_eq!(r.position(), (CONTAINER_HEADER_SIZE + HEADER_SIZE) as u64);
        assert!(out.is_empty());

        let mut bad = wire.clone();
        bad[4] = 3;
        let err = decode_container_seekable(io::Cursor::new(bad), &mut out, cfg).unwrap_err();
        assert_eq!(err.kind(), io::ErrorKind::InvalidData);
        assert!(out.is_empty());

        for end in [14, 79, 80, 93, 94, wire.len() - 1] {
            let err = decode_container_seekable(io::Cursor::new(&wire[..end]), io::sink(), cfg)
                .unwrap_err();
            assert_eq!(err.kind(), io::ErrorKind::UnexpectedEof, "end={end}");
        }
        let mut extra = wire.clone();
        extra.insert(wire.len() - entropy::RAW_SIZE, 0xff);
        let err = decode_container_seekable(io::Cursor::new(extra), io::sink(), cfg).unwrap_err();
        assert_eq!(err.kind(), io::ErrorKind::InvalidData);
        let err =
            decode_container_seekable(io::Cursor::new(wire), &mut [0; 31][..], cfg).unwrap_err();
        assert_eq!(err.kind(), io::ErrorKind::WriteZero);
    }

    #[test]
    fn heavy_emits_complete_blocks_before_requesting_more_input() {
        // A producer may wait for the first block's plaintext before sending
        // the second. Model that boundary with a WouldBlock after one block.
        struct Waiting;
        impl Read for Waiting {
            fn read(&mut self, _: &mut [u8]) -> io::Result<usize> {
                Err(io::ErrorKind::WouldBlock.into())
            }
        }
        let mut wire = Header {
            format: Format::Heavy(crate::HeavyCodebook::A),
            uncompressed_len: 100,
        }
        .to_bytes()
        .to_vec();
        wire.extend_from_slice(&[0, 0, 0, 0, 0, 0, 3, 0, 0]);
        wire.extend_from_slice(b"abc");
        let mut out = Vec::new();
        let err = decode_reader(
            wire.as_slice().chain(Waiting),
            &mut out,
            DecodeConfig::default(),
        )
        .unwrap_err();
        assert_eq!(err.kind(), io::ErrorKind::WouldBlock);
        assert_eq!(out, b"abc");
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
