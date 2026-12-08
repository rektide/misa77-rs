//! Entropy format encoders (Level 11 `fast`, and shared hash tables).

pub mod fast;
pub mod hash_tables;

pub use fast::{EntropyEncodeScratch, encode_l11};
