//! Heavy wire format (`flags = 0x01` codebook A or `0x05` codebook S, produced by level 6).

mod decode;
#[cfg(feature = "alloc")]
pub mod encode;
pub mod stream;
pub mod writer;

pub use crate::stream::{Step, StepProgress, StreamConfig};
pub use decode::{
    BLOCK_HEADER_SIZE, HeavyStats, LITERAL_SUFFIX_MIN, MIN_DIS, decode_fast, decode_into,
    decode_scalar, inspect_stream,
};
#[cfg(feature = "alloc")]
pub use encode::{HeavyEncodeScratch, encode_l6, encode_l6_scalar};
pub use stream::BlockState;
#[cfg(feature = "alloc")]
pub use stream::StreamDecoder;
pub use writer::{CODEBOOK_S_LIM, HeavyToken, HeavyWriter, codebook_for_size, write_small};
