//! Entropy format encoders (Level 11 `fast`, Level 12 `mid`, Level 13 `optimal`, and shared hash tables).
//!
//! # Upstream Compatibility
//!
//! All three Entropy encoders ([`encode_l11`], [`encode_l12`], [`encode_l13`]) produce
//! **100% byte-for-byte identical** streams to upstream `misa77` `0.9.0` (`8abad1d`,
//! `src/compressor_zoo/entropy_{fast,mid,optimal}_cimpl.h`) across all standard fixtures
//! and Silesia files, under both scalar and `simd` builds.
//!
//! Intentional implementation divergences:
//! - Pure `#![forbid(unsafe_code)]` and `#![no_std]` + `alloc` (using pure-`core`
//!   `< 1 ULP` `log2_f64` instead of `libm` `std::log2`).
//! - [`EntropyEncodeScratch`] retains hash tables, block coder buffers, and lazily
//!   allocated L12/L13 workspaces across [`crate::Encoder`] calls.
//! - Replaces `__builtin_prefetch` and C++ multi-TU intrinsics with safe ring-buffered
//!   read-burst warming (`L11`), staggered DP lane layouts (`L12`/`L13`), and
//!   single-entry `fearless_simd` dispatch.

use alloc::{boxed::Box, vec::Vec};

use crate::entropy::{encode::hash_tables::Row8, writer::EntropyBlockCoder};

pub mod fast;
pub mod hash_tables;
pub mod mid;
pub mod optimal;

pub use fast::encode_l11;
pub use mid::{encode_l12, encode_l12_scalar};
pub use optimal::{encode_l13, encode_l13_scalar};

/// Reusable scratch workspace for Entropy encoders (Levels 11–13).
///
/// Retains the [`EntropyBlockCoder`], Level 11 hash tables, and lazily allocated
/// Level 12/13 workspaces across [`crate::Encoder::encode_into`] calls to avoid
/// steady-state reallocations.
#[derive(Debug, Default)]
pub struct EntropyEncodeScratch {
    pub(crate) coder: EntropyBlockCoder,
    pub(crate) h3_tab: Vec<u16>,
    pub(crate) h4_tab: Vec<u32>,
    pub(crate) h8_tab: Vec<Row8>,
    pub(crate) lit_pre: Vec<u32>,
    pub(crate) sub_lit_pre: Vec<u32>,
    pub(crate) mid: Option<Box<mid::MidScratch>>,
    pub(crate) optimal: Option<Box<optimal::OptimalScratch>>,
}

impl EntropyEncodeScratch {
    /// Create an empty reusable Entropy encoder scratch without allocating.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            coder: EntropyBlockCoder::new(),
            h3_tab: Vec::new(),
            h4_tab: Vec::new(),
            h8_tab: Vec::new(),
            lit_pre: Vec::new(),
            sub_lit_pre: Vec::new(),
            mid: None,
            optimal: None,
        }
    }

    pub(crate) fn prepare_fast(
        &mut self,
        max_block: usize,
        h3_bits: u32,
        h4_bits: u32,
        h8_bits: u32,
    ) {
        self.coder.reset(max_block);

        let h3_len = 1usize << h3_bits;
        if self.h3_tab.len() < h3_len {
            self.h3_tab.resize(h3_len, 0);
        }
        self.h3_tab[..h3_len].fill(0);

        let h4_len = 1usize << h4_bits;
        if self.h4_tab.len() < h4_len {
            self.h4_tab.resize(h4_len, 0);
        }
        self.h4_tab[..h4_len].fill(0);

        let h8_len = 1usize << h8_bits;
        if self.h8_tab.len() < h8_len {
            self.h8_tab.resize(h8_len, Row8::default());
        }
        self.h8_tab[..h8_len].fill(Row8::default());

        let lit_len = max_block + 1;
        if self.lit_pre.len() < lit_len {
            self.lit_pre.resize(lit_len, 0);
        }
        let sub_len = max_block + 128;
        if self.sub_lit_pre.len() < sub_len {
            self.sub_lit_pre.resize(sub_len, 0);
        }
    }

    pub(crate) fn prepare_mid(&mut self) -> &mut mid::MidScratch {
        self.mid.get_or_insert_with(Box::default)
    }

    pub(crate) fn prepare_optimal(&mut self) -> &mut optimal::OptimalScratch {
        self.optimal.get_or_insert_with(Box::default)
    }
}
