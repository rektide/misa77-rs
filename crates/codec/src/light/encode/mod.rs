//! Light format encoders (levels 1–5).

pub mod loose;

pub use loose::{EncodeScratch, encode_l3, row_mask_scalar};
