use misa77::{Error, Format, Header, Step, StepProgress, StreamConfig, entropy, heavy};

use super::{MAX_OUTPUT, MAX_WIRE};

enum Decoder {
    Heavy(heavy::StreamDecoder),
    Entropy(entropy::StreamDecoder),
}

impl Decoder {
    fn step(&mut self, input: &[u8]) -> Result<StepProgress, Error> {
        match self {
            Self::Heavy(d) => d.step(input),
            Self::Entropy(d) => d.step(input),
        }
    }
    fn output(&self) -> &[u8] {
        match self {
            Self::Heavy(d) => d.output(),
            Self::Entropy(d) => d.output(),
        }
    }
    fn consume(&mut self, n: usize) {
        match self {
            Self::Heavy(d) => d.consume_output(n),
            Self::Entropy(d) => d.consume_output(n),
        }
    }
    fn finish(&self, remaining: &[u8]) -> Result<(), Error> {
        match self {
            Self::Heavy(d) => d.finish(remaining),
            Self::Entropy(d) => d.finish(remaining),
        }
    }
}

pub(super) fn decode(header: Header, payload: &[u8]) -> Result<Vec<u8>, Error> {
    let cfg = StreamConfig::new()
        .with_slab_size(128 << 10)
        .with_max_output_size(MAX_OUTPUT as u64)
        .with_max_block_compressed_bytes(MAX_WIRE);
    let (mut decoder, body) = match header.format {
        Format::Heavy(_) => (Decoder::Heavy(heavy::StreamDecoder::new(header, cfg)?), payload),
        Format::Entropy if header.is_small() => (Decoder::Entropy(entropy::StreamDecoder::new_small(header, cfg)?), payload),
        Format::Entropy => {
            let (body, trailer) = payload.split_last_chunk::<{ entropy::RAW_SIZE }>().ok_or(Error::InputTooShort {
                needed: entropy::RAW_SIZE,
                actual: payload.len(),
            })?;
            (Decoder::Entropy(entropy::StreamDecoder::new(header, *trailer, cfg)?), body)
        }
        Format::Light => unreachable!(),
    };
    let n = header.uncompressed_len as usize;
    let mut plain = Vec::with_capacity(n);
    let mut cursor = 0;
    let mut end = body.len().min(1 + usize::from(body.last().copied().unwrap_or(0) % 9));
    loop {
        let progress = decoder.step(&body[cursor..end])?;
        assert!(progress.consumed <= end - cursor);
        cursor += progress.consumed;
        let pending = decoder.output();
        let drain = if progress.status == Step::Output {
            assert!(!pending.is_empty());
            pending.len().div_ceil(2)
        } else {
            pending.len()
        };
        assert!(drain <= n - plain.len());
        plain.extend_from_slice(&pending[..drain]);
        decoder.consume(drain);
        match progress.status {
            Step::Done => {
                decoder.finish(&body[cursor..])?;
                return Ok(plain);
            }
            Step::NeedInput { min_bytes } => {
                assert!(min_bytes > end - cursor, "requested bytes already offered");
                if end == body.len() {
                    return Err(decoder.finish(&body[cursor..]).unwrap_err());
                }
                end = cursor.saturating_add(min_bytes).min(body.len());
            }
            // A positive drain or a strictly larger visible prefix on every retry
            // bounds iterations by declared plaintext bytes + input bytes + 1.
            Step::Output => {}
        }
    }
}
