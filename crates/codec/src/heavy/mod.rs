//! Heavy wire format (`flags = 0x01` codebook A or `0x05` codebook S, produced by level 6).

mod decode;

pub use decode::{
    BLOCK_HEADER_SIZE, HeavyStats, LITERAL_SUFFIX_MIN, MIN_DIS, decode_fast, decode_into,
    decode_scalar, inspect_stream,
};
