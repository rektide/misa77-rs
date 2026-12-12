use misa77::{
    CONTAINER_HEADER_SIZE, ContainerHeader, DecodeConfig, EncodeConfig, Encoder, Error, Format, HEADER_SIZE, Header, Level, compress_bound,
    decode_container_into, decode_container_vec, decode_into, entropy, heavy, light,
};

mod limits;
mod stream;
use limits::{MAX_OUTPUT, MAX_PLAIN, MAX_WIRE};
const CONFIG: DecodeConfig = DecodeConfig {
    max_output_size: Some(MAX_OUTPUT),
};

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Family {
    Light,
    Heavy,
    Entropy,
}

impl From<Format> for Family {
    fn from(value: Format) -> Self {
        match value {
            Format::Light => Self::Light,
            Format::Heavy(_) => Self::Heavy,
            Format::Entropy => Self::Entropy,
        }
    }
}

impl Family {
    fn scalar(self, data: &[u8], dst: &mut [u8]) -> Result<usize, Error> {
        match self {
            Self::Light => light::decode_scalar(data, dst),
            Self::Heavy => heavy::decode_scalar(data, dst),
            Self::Entropy => entropy::decode_scalar(data, dst),
        }
    }
}

fn parity(a: Result<&[u8], Error>, b: Result<&[u8], Error>, declared: usize) {
    match (a, b) {
        (Ok(left), Ok(right)) => {
            assert_eq!((left.len(), right.len()), (declared, declared));
            assert!(left == right, "different plaintext");
        }
        (Err(_), Err(_)) => {}
        (Err(e), Ok(_)) => panic!("accepted by scalar only: {e}"),
        (Ok(_), Err(e)) => panic!("rejected by scalar only: {e}"),
    }
}

pub fn check_raw(family: Family, data: &[u8]) {
    if data.len() > MAX_WIRE {
        return;
    }
    let header = Header::parse(data).ok().filter(|h| Family::from(h.format) == family);
    let len = header.and_then(|h| CONFIG.checked_len(h).ok());
    let n = len.unwrap_or(0);
    let mut fast = vec![0x55; n];
    let mut scalar = vec![0xaa; n];
    let a = match family {
        Family::Light => light::decode_fast(data, &mut fast),
        Family::Heavy => heavy::decode_fast(data, &mut fast),
        Family::Entropy => entropy::decode_into(data, &mut fast),
    }
    .map(|n| &fast[..n]);
    let b = family.scalar(data, &mut scalar).map(|n| &scalar[..n]);
    parity(a, b, n);
    if let (Some(h), Some(_)) = (header, len) {
        if family != Family::Light {
            let streamed = stream::decode(h, &data[HEADER_SIZE..]);
            parity(streamed.as_deref().map_err(|e| *e), b, n);
        }
    } else {
        assert!(a.is_err(), "invalid header accepted with empty destination");
    }
}

fn framing(data: &[u8]) -> Result<(Header, &[u8]), Error> {
    let outer = ContainerHeader::parse(data)?;
    let raw = &data[CONTAINER_HEADER_SIZE..];
    let inner = Header::parse(raw)?;
    if !outer.version.matches_format(inner.format) {
        return Err(Error::ContainerFormatMismatch {
            container: outer.version,
            stream: inner.format,
        });
    }
    Ok((inner, raw))
}

pub fn check_container(data: &[u8]) {
    if data.len() > MAX_WIRE {
        return;
    }
    let framed = framing(data);
    let len = framed.and_then(|(h, _)| CONFIG.checked_len(h));
    let n = len.unwrap_or(0);
    let mut fast = vec![0x55; n];
    let a = decode_container_into(data, &mut fast);
    let owned = decode_container_vec(data, CONFIG);
    match (framed, len) {
        (Err(e), _) => {
            assert_eq!(a, Err(e));
            assert_eq!(owned.unwrap_err(), e);
        }
        (Ok(_), Err(e)) => {
            assert!(a.is_err());
            assert_eq!(owned.unwrap_err(), e);
        }
        (Ok((header, raw)), Ok(n)) => {
            let mut scalar = vec![0xaa; n];
            let b = Family::from(header.format).scalar(raw, &mut scalar).map(|n| &scalar[..n]);
            parity(a.map(|n| &fast[..n]), b, n);
            parity(owned.as_deref().map_err(|e| *e), b, n);
        }
    }
}

pub fn check_roundtrip(data: &[u8]) {
    let (&selector, plain) = data.split_first().unwrap_or((&0, &[]));
    if plain.len() > MAX_PLAIN {
        return;
    }
    let levels = [
        Level::L1,
        Level::L2,
        Level::L3,
        Level::L4,
        Level::L5,
        Level::L6,
        Level::L11,
        Level::L12,
        Level::L13,
    ];
    let level = levels[usize::from(selector) % levels.len()];
    let mut encoder = Encoder::new(EncodeConfig { level });
    let mut wire = vec![0; compress_bound(plain.len() as u64, level).unwrap() as usize];
    let count = encoder.encode_into(plain, &mut wire).unwrap();
    let raw = &wire[..count];
    let header = Header::parse(raw).unwrap();
    assert!(level.container_version().matches_format(header.format));
    assert_eq!(header.uncompressed_len, plain.len() as u64);
    let mut fast = vec![0x55; plain.len()];
    let mut scalar = vec![0xaa; plain.len()];
    assert_eq!(decode_into(raw, &mut fast), Ok(plain.len()));
    assert_eq!(Family::from(header.format).scalar(raw, &mut scalar), Ok(plain.len()));
    assert!(fast == plain && scalar == plain, "roundtrip failed at {level:?}");
}
