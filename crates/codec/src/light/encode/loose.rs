//! Level-3 Light encoder (`light_loose`), ported faithfully from upstream
//! `src/compressor_zoo/light_loose_cimpl.h` under `#![forbid(unsafe_code)]`.

use crate::{
    error::Error,
    light::{
        decode::{LITERAL_SUFFIX_MIN, MAX_MATCH_LEN, MIN_MATCH_LEN},
        encode::{EncodeScratch, lcp32_scalar, load_u64_le},
        writer::{LightWriter, write_small},
    },
    wire::{LIGHT_SMALL_LIM, MAX_SRC_SIZE},
};

/// Number of 32-bit slots per cache-line bucket row.
pub const ROW_WID: usize = 16;

const MAX_ROW_BITS: u32 = 14;
const MIN_ROW_BITS: u32 = 6;
const SMALL_SCALE: u64 = 4;

const HASHTAB_LAG: usize = 32;
const POS_SHIFT: u32 = 12;

/// Window + `tag4` filter mask: `((key - slot) & KEEP4) == 0`.
pub const KEEP4: u32 = 0xF000_0F00;
/// Window + `tag4` + `tag5` filter mask.
pub const KEEP5: u32 = 0xF000_0FF0;
/// Window + `tag4` + `tag5` + `tag7` filter mask.
pub const KEEP7: u32 = 0xF000_0FFF;

const ACCEPT_LEN: usize = 7;
const FIRE_AT: usize = 6;
const SKIP_SHIFT: usize = 6;
const WEAK_TRIES: u32 = 2;
const REP_MIN_DIS: usize = 128;
const REGIME_CAP: i64 = 64;
const REGIME_THRESHOLD: i64 = 32;
const BATCH: usize = 8;

/// Cache-line-aligned 16-slot ring buffer row.
///
/// Each slot packs:
/// - bits `12..=31`: position mod `2^20`
/// - bits `8..=11`: `tag4` (4-byte prefix hash bits unused by the row index)
/// - bits `4..=7`: `tag5` (5-byte prefix hash)
/// - bits `0..=3`: `tag7` (7-byte prefix hash)
#[repr(C, align(64))]
#[derive(Copy, Clone, Debug)]
pub(crate) struct Row {
    pub(crate) slot: [u32; ROW_WID],
}

impl Row {
    pub(crate) const ZERO: Self = Self {
        slot: [0; ROW_WID],
    };
}

#[derive(Copy, Clone)]
struct HashKey {
    bucket: u32,
    tags: u32,
}

#[inline(always)]
fn make_key(v: u64, row_bits: u32) -> HashKey {
    const HASH_MUL: u64 = 0x9E37_79B1_9E37_79B1;
    let p = v.wrapping_mul(HASH_MUL);
    let lo = p as u32;
    let tag4_shifted = (lo >> (20 - row_bits)) & 0xF00;
    let tag5_shifted = ((p >> 32) as u32) & 0xF0;
    let tag7 = ((p >> 52) as u32) & 0xF;
    HashKey {
        bucket: lo >> (32 - row_bits),
        tags: tag4_shifted | tag5_shifted | tag7,
    }
}

trait RowTable {
    fn row_bits(&self) -> u32;
    fn insert(&mut self, bucket: u32, entry: u32);
    fn slots(&self, bucket: u32) -> &[u32; ROW_WID];
}

struct FixedRowTable<'a, const ROW_BITS: u32, const N: usize> {
    rows: &'a mut [Row; N],
    idx: &'a mut [u8; N],
}

impl<const ROW_BITS: u32, const N: usize> RowTable for FixedRowTable<'_, ROW_BITS, N> {
    #[inline(always)]
    fn row_bits(&self) -> u32 {
        ROW_BITS
    }

    #[inline(always)]
    fn insert(&mut self, bucket: u32, entry: u32) {
        let b = (bucket as usize) & (N - 1);
        let raw_slot = self.idx[b];
        let slot = (raw_slot as usize) & (ROW_WID - 1);
        self.rows[b].slot[slot] = entry;
        self.idx[b] = raw_slot.wrapping_add(1);
    }

    #[inline(always)]
    fn slots(&self, bucket: u32) -> &[u32; ROW_WID] {
        &self.rows[(bucket as usize) & (N - 1)].slot
    }
}

struct DynRowTable<'a> {
    rows: &'a mut [Row],
    idx: &'a mut [u8],
    row_bits: u32,
    bucket_mask: usize,
}

impl RowTable for DynRowTable<'_> {
    #[inline(always)]
    fn row_bits(&self) -> u32 {
        self.row_bits
    }

    #[inline(always)]
    fn insert(&mut self, bucket: u32, entry: u32) {
        let b = (bucket as usize) & self.bucket_mask;
        let raw_slot = self.idx[b];
        let slot = (raw_slot as usize) & (ROW_WID - 1);
        self.rows[b].slot[slot] = entry;
        self.idx[b] = raw_slot.wrapping_add(1);
    }

    #[inline(always)]
    fn slots(&self, bucket: u32) -> &[u32; ROW_WID] {
        &self.rows[(bucket as usize) & self.bucket_mask].slot
    }
}

/// Scalar semantic oracle for the Level-3 16-slot row filter predicate.
///
/// Bit `j` (`0..16`) is set iff `((key.wrapping_sub(row[j])) & keep) == 0`.
/// Kept permanently as the differential reference alongside SIMD implementations.
#[inline(always)]
pub fn row_mask_scalar(row: &[u32; ROW_WID], key: u32, keep: u32) -> u16 {
    let mut mask = 0u16;
    let mut j = 0usize;
    while j < ROW_WID {
        if (key.wrapping_sub(row[j]) & keep) == 0 {
            mask |= 1u16 << j;
        }
        j += 1;
    }
    mask
}

/// Kernel policy for the Level-3 match finder (dispatched once per stream).
pub(crate) trait LooseKernel {
    type Query: Copy;
    fn load_query(&self, query: &[u8; 32]) -> Self::Query;
    fn row_mask(&self, row: &[u32; ROW_WID], key: u32, keep: u32) -> u16;
    fn lcp32(&self, query: Self::Query, cand: &[u8; 32]) -> usize;
}

pub(crate) struct ScalarKernel;

impl LooseKernel for ScalarKernel {
    type Query = [u8; 32];

    #[inline(always)]
    fn load_query(&self, query: &[u8; 32]) -> Self::Query {
        *query
    }

    #[inline(always)]
    fn row_mask(&self, row: &[u32; ROW_WID], key: u32, keep: u32) -> u16 {
        row_mask_scalar(row, key, keep)
    }

    #[inline(always)]
    fn lcp32(&self, query: Self::Query, cand: &[u8; 32]) -> usize {
        lcp32_scalar(&query, cand)
    }
}

#[cfg(feature = "simd")]
struct SimdKernel<S: fearless_simd::Simd>(S);

#[cfg(feature = "simd")]
impl<S: fearless_simd::Simd> LooseKernel for SimdKernel<S> {
    type Query = fearless_simd::u8x32<S>;

    #[inline(always)]
    fn load_query(&self, query: &[u8; 32]) -> Self::Query {
        use fearless_simd::SimdBase;
        fearless_simd::u8x32::from_slice(self.0, query)
    }

    #[inline(always)]
    fn row_mask(&self, row: &[u32; ROW_WID], key: u32, keep: u32) -> u16 {
        crate::simd::row_mask(self.0, row, key, keep)
    }

    #[inline(always)]
    fn lcp32(&self, query: Self::Query, cand: &[u8; 32]) -> usize {
        crate::simd::lcp32_loaded(self.0, query, cand)
    }
}

#[cfg(all(feature = "simd", target_arch = "x86_64"))]
struct Avx2Kernel(fearless_simd::Avx2);

#[cfg(all(feature = "simd", target_arch = "x86_64"))]
impl LooseKernel for Avx2Kernel {
    type Query = fearless_simd::u8x32<fearless_simd::Avx2>;

    #[inline(always)]
    fn load_query(&self, query: &[u8; 32]) -> Self::Query {
        use fearless_simd::SimdBase;
        fearless_simd::u8x32::from_slice(self.0, query)
    }

    #[inline(always)]
    fn row_mask(&self, row: &[u32; ROW_WID], key: u32, keep: u32) -> u16 {
        crate::simd::row_mask_avx2(self.0, row, key, keep)
    }

    #[inline(always)]
    fn lcp32(&self, query: Self::Query, cand: &[u8; 32]) -> usize {
        crate::simd::lcp32_loaded(self.0, query, cand)
    }
}

/// Encode `src` into `dst` at Level 3 (`light_loose`), reusing `scratch`.
pub fn encode_l3(src: &[u8], dst: &mut [u8], scratch: &mut EncodeScratch) -> Result<usize, Error> {
    #[cfg(feature = "simd")]
    {
        let level = fearless_simd::Level::new();
        #[cfg(target_arch = "x86_64")]
        if let Some(avx2) = level.as_avx2() {
            use fearless_simd::Simd;
            return avx2.vectorize(
                #[inline(always)]
                || encode_l3_with(src, dst, scratch, Avx2Kernel(avx2)),
            );
        }
        fearless_simd::dispatch!(level, simd => {
            encode_l3_with(src, dst, scratch, SimdKernel(simd))
        })
    }
    #[cfg(not(feature = "simd"))]
    {
        encode_l3_scalar(src, dst, scratch)
    }
}

/// Pure scalar Level-3 encoder (semantic reference for scalar vs SIMD byte-identity tests).
pub fn encode_l3_scalar(
    src: &[u8],
    dst: &mut [u8],
    scratch: &mut EncodeScratch,
) -> Result<usize, Error> {
    encode_l3_with(src, dst, scratch, ScalarKernel)
}

#[inline(always)]
pub(crate) fn encode_l3_with<K: LooseKernel>(
    src: &[u8],
    dst: &mut [u8],
    scratch: &mut EncodeScratch,
    kernel: K,
) -> Result<usize, Error> {
    crate::zone!("light.encode");
    let src_len = src.len();
    if (src_len as u64) > MAX_SRC_SIZE {
        return Err(Error::SourceTooLarge(src_len as u64));
    }
    if (src_len as u64) <= LIGHT_SMALL_LIM {
        return write_small(src, dst);
    }

    let writer = LightWriter::new(dst, src_len)?;
    let match_end_limit = src_len - LITERAL_SUFFIX_MIN;

    let mut row_bits = MIN_ROW_BITS;
    while row_bits < MAX_ROW_BITS
        && ((ROW_WID as u64) << row_bits) < SMALL_SCALE.saturating_mul(src_len as u64)
    {
        row_bits += 1;
    }
    let (hashtab, hashtab_idx) = scratch.prepare_l3(row_bits);
    debug_assert_eq!(hashtab.len(), hashtab_idx.len());
    debug_assert!(hashtab.len().is_power_of_two());

    const MAX_ROWS: usize = 1 << MAX_ROW_BITS;
    if row_bits == MAX_ROW_BITS {
        let rows: &mut [Row; MAX_ROWS] = hashtab.try_into().unwrap();
        let idx: &mut [u8; MAX_ROWS] = hashtab_idx.try_into().unwrap();
        encode_l3_loop(
            src,
            match_end_limit,
            writer,
            FixedRowTable::<MAX_ROW_BITS, MAX_ROWS> { rows, idx },
            kernel,
        )
    } else {
        let bucket_mask = hashtab.len() - 1;
        encode_l3_loop(
            src,
            match_end_limit,
            writer,
            DynRowTable {
                rows: hashtab,
                idx: hashtab_idx,
                row_bits,
                bucket_mask,
            },
            kernel,
        )
    }
}

#[inline(always)]
fn encode_l3_loop<K: LooseKernel, T: RowTable>(
    src: &[u8],
    match_end_limit: usize,
    mut writer: LightWriter<'_>,
    mut table: T,
    kernel: K,
) -> Result<usize, Error> {
    let row_bits = table.row_bits();

    let mut lit = 0usize;
    let mut pos = 0usize;
    let mut hpos = 0usize;
    let mut miss_run = 0usize;

    let mut cand_pos = 0usize;
    let mut cand_len = 0usize;
    let mut cand_lst = 0usize;

    let mut regime = 0i64;
    let mut rep_dis = 0usize;

    {
        crate::zone!("light.encode.parse");
        while pos + MAX_MATCH_LEN <= match_end_limit {
            while pos >= hpos + HASHTAB_LAG + BATCH {
                let win: &[u8; BATCH + 7] = src[hpos..hpos + BATCH + 7].try_into().unwrap();
                for i in 0..BATCH {
                    let p = hpos + i;
                    let v = u64::from_le_bytes(win[i..i + 8].try_into().unwrap());
                    let k = make_key(v, row_bits);
                    table.insert(k.bucket, ((p as u32) << POS_SHIFT) | k.tags);
                }
                hpos += BATCH;
            }

            let mut lst = 0usize;
            let mut match_len = 0usize;

            if pos > HASHTAB_LAG {
                let mut rep_hit = false;
                if rep_dis != 0 {
                    let rpos = pos.saturating_sub(rep_dis);
                    let query: &[u8; 32] = src[pos..pos + 32].try_into().unwrap();
                    let prev: &[u8; 32] = src[rpos..rpos + 32].try_into().unwrap();
                    let qv = kernel.load_query(query);
                    if kernel.lcp32(qv, prev) == MAX_MATCH_LEN {
                        lst = rpos;
                        match_len = MAX_MATCH_LEN;
                        rep_hit = true;
                    }
                }

                if !rep_hit {
                    let k = make_key(load_u64_le(src, pos), row_bits);
                    let slots = table.slots(k.bucket);
                    let base = ((pos - HASHTAB_LAG - 1) as u32) << POS_SHIFT;

                    let mask4 = kernel.row_mask(slots, base | k.tags | 0xFF, KEEP4);
                    if mask4 != 0 {
                        let query_arr: &[u8; 32] = src[pos..pos + 32].try_into().unwrap();
                        let query = kernel.load_query(query_arr);
                        let mask7 = kernel.row_mask(slots, base | k.tags, KEEP7);

                        compare_candidates(
                            &kernel,
                            src,
                            pos,
                            query,
                            slots,
                            mask7,
                            ROW_WID as u32,
                            MAX_MATCH_LEN,
                            &mut lst,
                            &mut match_len,
                        );

                        if match_len < ACCEPT_LEN {
                            let mask5 =
                                kernel.row_mask(slots, base | k.tags | 0xF, KEEP5) & !mask7;
                            if mask5 != 0 {
                                compare_candidates(
                                    &kernel,
                                    src,
                                    pos,
                                    query,
                                    slots,
                                    mask5,
                                    WEAK_TRIES,
                                    ACCEPT_LEN - 1,
                                    &mut lst,
                                    &mut match_len,
                                );
                            } else {
                                compare_candidates(
                                    &kernel,
                                    src,
                                    pos,
                                    query,
                                    slots,
                                    mask4 & !mask7,
                                    WEAK_TRIES,
                                    MIN_MATCH_LEN,
                                    &mut lst,
                                    &mut match_len,
                                );
                            }
                        }
                    }
                }
            }

            let pos_safe_bound = pos;
            let mut accept = match_len >= ACCEPT_LEN;

            let pend = pos - lit;
            let fire = if regime >= REGIME_THRESHOLD {
                pend >= FIRE_AT
            } else {
                pend == FIRE_AT
            };

            if !accept {
                if fire {
                    if cand_len != 0
                        && (match_len < MIN_MATCH_LEN || cand_pos + cand_len >= pos + match_len)
                    {
                        pos = cand_pos;
                        lst = cand_lst;
                        match_len = cand_len;
                    }
                    accept = match_len >= MIN_MATCH_LEN;
                } else if match_len >= MIN_MATCH_LEN
                    && (cand_len == 0 || pos + match_len >= cand_pos + cand_len)
                {
                    cand_pos = pos;
                    cand_len = match_len;
                    cand_lst = lst;
                }
            }

            if accept {
                while pos > lit
                    && lst > 0
                    && match_len < MAX_MATCH_LEN
                    && src[pos - 1] == src[lst - 1]
                {
                    pos -= 1;
                    lst -= 1;
                    match_len += 1;
                }

                let lit_len = pos - lit;
                regime += if (7..=32).contains(&lit_len) { 2 } else { -1 };
                regime = regime.clamp(0, REGIME_CAP);

                let dis = pos - lst;
                writer.emit_sequence_from(src, lit, pos, dis, match_len)?;

                rep_dis = if match_len == MAX_MATCH_LEN && dis >= REP_MIN_DIS {
                    dis
                } else {
                    0
                };
                pos += match_len;
                lit = pos;
                pos = pos.max(pos_safe_bound);
                cand_len = 0;
                miss_run = 0;
            } else {
                pos += 1 + (miss_run >> SKIP_SHIFT);
                miss_run += 1;
            }
        }
    }

    writer.finish(&src[lit..])
}

#[allow(clippy::too_many_arguments)]
#[inline(always)]
fn compare_candidates<K: LooseKernel>(
    kernel: &K,
    src: &[u8],
    pos: usize,
    query: K::Query,
    slots: &[u32; ROW_WID],
    mut mask: u16,
    mut tries: u32,
    stop: usize,
    lst: &mut usize,
    match_len: &mut usize,
) {
    while mask != 0 && tries != 0 && *match_len < stop {
        let slot = mask.trailing_zeros() as usize;
        mask &= mask - 1;
        tries -= 1;

        let d = ((pos - HASHTAB_LAG - 1) as u32).wrapping_sub(slots[slot] >> POS_SHIFT) as u16;
        let ilst = (pos - MAX_MATCH_LEN - 1).saturating_sub(usize::from(d));
        let cand: &[u8; 32] = src[ilst..ilst + 32].try_into().unwrap();
        let imatch_len = kernel.lcp32(query, cand);
        if imatch_len > *match_len {
            *lst = ilst;
            *match_len = imatch_len;
        }
    }
}

#[cfg(test)]
mod tests {
    use alloc::vec;

    use super::*;
    use crate::{
        fixtures,
        light::{decode_into, inspect_stream},
        wire::{Format, Header, Level, compress_bound},
    };

    #[test]
    fn encode_ramp256_l3_matches_upstream_worked_stream_byte_for_byte() {
        let plain = fixtures::ramp256();
        let expected = fixtures::worked_ramp256_l3_raw();
        let bound = compress_bound(plain.len() as u64, Level::L3).unwrap() as usize;
        let mut dst = vec![0u8; bound];
        let mut scratch = EncodeScratch::new();
        let written = encode_l3(&plain, &mut dst, &mut scratch).unwrap();
        assert!(written <= bound);
        assert_eq!(written, 128);
        assert_eq!(&dst[..written], &expected[..]);

        let hdr = Header::parse(&dst[..written]).unwrap();
        assert_eq!(hdr.format, Format::Light);
        assert_eq!(hdr.uncompressed_len, 256);
        let stats = inspect_stream(&dst[..written]).unwrap();
        assert_eq!(stats.sequences, 5);

        let mut decoded = vec![0u8; plain.len()];
        assert_eq!(decode_into(&dst[..written], &mut decoded), Ok(plain.len()));
        assert_eq!(decoded, plain);
    }

    #[test]
    fn roundtrip_standard_fixtures_with_reused_scratch() {
        let mut scratch = EncodeScratch::new();
        for spec in fixtures::STANDARD_FIXTURES {
            let plain = fixtures::generate_named(spec.name).unwrap();
            let bound = compress_bound(plain.len() as u64, Level::L3).unwrap() as usize;
            let mut compressed = vec![0u8; bound];
            let written = encode_l3(&plain, &mut compressed, &mut scratch).unwrap();
            assert!(
                written <= bound,
                "{}: compressed {written} > bound {bound}",
                spec.name
            );
            let stream = &compressed[..written];

            let hdr = Header::parse(stream).unwrap();
            assert_eq!(hdr.format, Format::Light);
            assert_eq!(hdr.uncompressed_len as usize, plain.len());
            let stats = inspect_stream(stream).unwrap();
            assert_eq!(stats.uncompressed_len, plain.len());
            assert_eq!(stats.compressed_len, written);

            let mut decoded = vec![0u8; plain.len()];
            let dec_len = decode_into(stream, &mut decoded).unwrap();
            assert_eq!(dec_len, plain.len());
            assert_eq!(decoded, plain, "roundtrip mismatch for {}", spec.name);
        }
    }

    #[test]
    fn roundtrip_all_edge_sizes() {
        let mut scratch = EncodeScratch::new();
        for &sz in fixtures::EDGE_SIZES {
            let plain = fixtures::edge_payload(sz, 0x1234_5678);
            let bound = compress_bound(plain.len() as u64, Level::L3).unwrap() as usize;
            let mut compressed = vec![0u8; bound];
            let written = encode_l3(&plain, &mut compressed, &mut scratch).unwrap();
            assert!(written <= bound, "edge {sz}: {written} > {bound}");
            let stream = &compressed[..written];

            let hdr = Header::parse(stream).unwrap();
            assert_eq!(hdr.format, Format::Light);
            assert_eq!(hdr.uncompressed_len as usize, sz);
            let stats = inspect_stream(stream).unwrap();
            assert_eq!(stats.uncompressed_len, sz);

            let mut decoded = vec![0u8; sz];
            assert_eq!(decode_into(stream, &mut decoded), Ok(sz));
            assert_eq!(decoded, plain, "edge size {sz} roundtrip mismatch");
        }
    }

    #[test]
    fn encode_determinism_across_scratch_reuse_large_to_small() {
        // Ensure encoding a large input then a small input leaves no stale hashtable state.
        let large = fixtures::mixed1m();
        let small = fixtures::walk64k();

        let mut fresh = EncodeScratch::new();
        let bound_s = compress_bound(small.len() as u64, Level::L3).unwrap() as usize;
        let mut out_fresh = vec![0u8; bound_s];
        let n_fresh = encode_l3(&small, &mut out_fresh, &mut fresh).unwrap();

        let mut reused = EncodeScratch::new();
        let bound_l = compress_bound(large.len() as u64, Level::L3).unwrap() as usize;
        let mut out_large = vec![0u8; bound_l];
        let _ = encode_l3(&large, &mut out_large, &mut reused).unwrap();

        let mut out_reused = vec![0u8; bound_s];
        let n_reused = encode_l3(&small, &mut out_reused, &mut reused).unwrap();

        assert_eq!(n_fresh, n_reused);
        assert_eq!(&out_fresh[..n_fresh], &out_reused[..n_reused]);
    }

    #[test]
    fn lcp32_scalar_checks_every_position() {
        let a = [0x5Au8; 32];
        assert_eq!(lcp32_scalar(&a, &a), 32);
        for diff_at in 0..32 {
            let mut b = a;
            b[diff_at] ^= 0x01;
            assert_eq!(lcp32_scalar(&a, &b), diff_at);
            let mut c = a;
            c[diff_at] ^= 0x80;
            assert_eq!(lcp32_scalar(&a, &c), diff_at);
        }
    }

    #[cfg(feature = "simd")]
    #[test]
    fn simd_and_scalar_l3_are_byte_identical_on_all_standard_fixtures() {
        let mut s_scalar = EncodeScratch::new();
        let mut s_simd = EncodeScratch::new();
        for spec in fixtures::STANDARD_FIXTURES {
            let plain = fixtures::generate_named(spec.name).unwrap();
            let bound = compress_bound(plain.len() as u64, Level::L3).unwrap() as usize;
            let mut out_scalar = vec![0u8; bound];
            let mut out_simd = vec![0u8; bound];
            let n_scalar = encode_l3_scalar(&plain, &mut out_scalar, &mut s_scalar).unwrap();
            let n_simd = encode_l3(&plain, &mut out_simd, &mut s_simd).unwrap();
            assert_eq!(n_scalar, n_simd, "length mismatch on {}", spec.name);
            assert_eq!(
                &out_scalar[..n_scalar],
                &out_simd[..n_simd],
                "byte divergence between scalar and simd on {}",
                spec.name
            );
        }
    }
}
