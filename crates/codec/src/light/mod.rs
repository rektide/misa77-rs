//! Light wire format (`flags = 0x00`, produced by encoder levels 1–5).

mod decode;

pub use decode::{
    LITERAL_SUFFIX_MIN, LightStats, MAX_DIS, MAX_MATCH_LEN, MIN_DIS, MIN_MATCH_LEN, decode_fast,
    decode_into, decode_scalar, inspect_stream,
};
