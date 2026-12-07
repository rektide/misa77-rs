//! Light wire format (`flags = 0x00`, produced by encoder levels 1–5).

mod decode;
#[cfg(feature = "alloc")]
pub mod encode;
pub mod writer;

pub use decode::{
    LITERAL_SUFFIX_MIN, LightStats, MAX_DIS, MAX_MATCH_LEN, MIN_DIS, MIN_MATCH_LEN, decode_fast,
    decode_into, decode_scalar, inspect_stream,
};
#[cfg(feature = "alloc")]
pub use encode::{
    EncodeScratch, encode_l1, encode_l2, encode_l3, encode_l4, encode_l5, row_mask_scalar,
};
pub use writer::LightWriter;
