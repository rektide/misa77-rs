//! Suffix array construction utilities shared by Light L5 (`light_optimal`)
//! and Heavy L6 (`heavy_optimal`) encoders.
//!
//! # Upstream Compatibility
//!
//! Produces identical suffix arrays and inverse rank permutations to upstream
//! `src/suffix/sais.h` (`sais_chan`, `8abad1d`), implemented as a reusable
//! `#![forbid(unsafe_code)]`, `#![no_std]` + `alloc` workspace ([`SaisScratch`])
//! with a compact `u16` top-level byte pass instead of upstream's `int32_t`-widened
//! input array and `__builtin_prefetch` hints.

pub mod sais;

pub use sais::SaisScratch;
