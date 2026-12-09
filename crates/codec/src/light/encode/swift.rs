//! Level-2 Light encoder (`light_swift`), ported faithfully from upstream
//! `src/compressor_zoo/light_swift_cimpl.h` under `#![forbid(unsafe_code)]`.

use crate::{
    error::Error,
    light::{
        decode::{LITERAL_SUFFIX_MIN, MAX_MATCH_LEN, MIN_MATCH_LEN},
        encode::{EncodeScratch, LcpKernel, ScalarLcp, load_u32_le, load_u64_le},
        writer::{LightWriter, write_small},
    },
    wire::{LIGHT_SMALL_LIM, MAX_SRC_SIZE},
};

const HASH_TOP: u32 = 16;
const HASH_SIZ: usize = 1 << HASH_TOP;
const HASH4_MUL: u32 = 2_654_435_761;
const HASH6_MUL: u64 = 0x9E37_79B1_85EB_CA87;

const HASHTAB_LAG: usize = 32;
const ACCEPT_LEN: usize = 7;
const FIRE_AT: usize = 6;
const SKIP_SHIFT: usize = 6;
const REGIME_CAP: i64 = 64;
const REGIME_THRESHOLD: i64 = 32;
const BATCH: usize = 8;

#[inline(always)]
fn hash4(val: u32) -> usize {
    (val.wrapping_mul(HASH4_MUL) >> (32 - HASH_TOP)) as usize
}

#[inline(always)]
fn hash6(val: u64) -> usize {
    const MASK: u64 = (1u64 << 48) - 1;
    ((val & MASK).wrapping_mul(HASH6_MUL) >> (64 - HASH_TOP)) as usize
}

/// Encode `src` into `dst` at Level 2 (`light_swift`), reusing `scratch`.
pub fn encode_l2(src: &[u8], dst: &mut [u8], scratch: &mut EncodeScratch) -> Result<usize, Error> {
    #[cfg(feature = "simd")]
    {
        let level = fearless_simd::Level::new();
        fearless_simd::dispatch!(level, simd => {
            encode_l2_with(src, dst, scratch, super::SimdLcp(simd))
        })
    }
    #[cfg(not(feature = "simd"))]
    {
        encode_l2_scalar(src, dst, scratch)
    }
}

/// Pure scalar Level-2 encoder (semantic reference for scalar vs SIMD byte-identity tests).
pub fn encode_l2_scalar(
    src: &[u8],
    dst: &mut [u8],
    scratch: &mut EncodeScratch,
) -> Result<usize, Error> {
    encode_l2_with(src, dst, scratch, ScalarLcp)
}

#[inline(always)]
fn encode_l2_with<K: LcpKernel>(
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

    let mut writer = LightWriter::new(dst, src_len)?;
    let match_end_limit = src_len - LITERAL_SUFFIX_MIN;
    let (hashtab6, hashtab4) = scratch.prepare_l2::<HASH_SIZ>();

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
                debug_assert_eq!(hpos & 1, 0);
                let win: &[u8; BATCH + 7] = src[hpos..hpos + BATCH + 7].try_into().unwrap();
                for i in 0..BATCH {
                    let p = hpos + i;
                    let v = u64::from_le_bytes(win[i..i + 8].try_into().unwrap());
                    hashtab6[hash6(v)] = p as u16;
                    if (i & 1) == 0 {
                        hashtab4[hash4(v as u32)] = p as u16;
                    }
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
                    if kernel.lcp32(query, prev) == MAX_MATCH_LEN {
                        lst = rpos;
                        match_len = MAX_MATCH_LEN;
                        rep_hit = true;
                    }
                }

                if !rep_hit {
                    let val8 = load_u64_le(src, pos);
                    let val4 = val8 as u32;
                    let pos_sub = pos - MAX_MATCH_LEN - 1;
                    let d = (pos as u16)
                        .wrapping_sub(hashtab6[hash6(val8)])
                        .wrapping_sub((HASHTAB_LAG + 1) as u16);
                    let mut ilst = pos_sub.saturating_sub(usize::from(d));
                    let mut hit = load_u32_le(src, ilst) == val4;

                    if !hit && cand_len == 0 {
                        let d4 = (pos as u16)
                            .wrapping_sub(hashtab4[hash4(val4)])
                            .wrapping_sub((HASHTAB_LAG + 1) as u16);
                        ilst = pos_sub.saturating_sub(usize::from(d4));
                        hit = load_u32_le(src, ilst) == val4;
                    }

                    if hit {
                        let query: &[u8; 32] = src[pos..pos + 32].try_into().unwrap();
                        let cand: &[u8; 32] = src[ilst..ilst + 32].try_into().unwrap();
                        lst = ilst;
                        match_len = kernel.lcp32(query, cand);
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

                rep_dis = if match_len == MAX_MATCH_LEN { dis } else { 0 };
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
    fn roundtrip_standard_fixtures_with_reused_scratch() {
        let mut scratch = EncodeScratch::new();
        for spec in fixtures::STANDARD_FIXTURES {
            let plain = fixtures::generate_named(spec.name).unwrap();
            let bound = compress_bound(plain.len() as u64, Level::L2).unwrap() as usize;
            let mut compressed = vec![0u8; bound];
            let written = encode_l2(&plain, &mut compressed, &mut scratch).unwrap();
            assert!(written <= bound, "{}: {written} > {bound}", spec.name);
            let stream = &compressed[..written];

            let hdr = Header::parse(stream).unwrap();
            assert_eq!(hdr.format, Format::Light);
            assert_eq!(hdr.uncompressed_len as usize, plain.len());
            let stats = inspect_stream(stream).unwrap();
            assert_eq!(stats.uncompressed_len, plain.len());
            assert_eq!(stats.compressed_len, written);

            let mut decoded = vec![0u8; plain.len()];
            assert_eq!(decode_into(stream, &mut decoded), Ok(plain.len()));
            assert_eq!(decoded, plain, "L2 roundtrip mismatch for {}", spec.name);
        }
    }

    #[test]
    fn roundtrip_all_edge_sizes() {
        let mut scratch = EncodeScratch::new();
        for &sz in fixtures::EDGE_SIZES {
            let plain = fixtures::edge_payload(sz, 0x2222_3333);
            let bound = compress_bound(plain.len() as u64, Level::L2).unwrap() as usize;
            let mut compressed = vec![0u8; bound];
            let written = encode_l2(&plain, &mut compressed, &mut scratch).unwrap();
            assert!(written <= bound, "L2 edge {sz}: {written} > {bound}");
            let stream = &compressed[..written];

            let mut decoded = vec![0u8; sz];
            assert_eq!(decode_into(stream, &mut decoded), Ok(sz));
            assert_eq!(decoded, plain, "L2 edge size {sz} roundtrip mismatch");
        }
    }

    #[test]
    fn encode_determinism_across_scratch_reuse() {
        let large = fixtures::mixed1m();
        let small = fixtures::walk64k();

        let mut fresh = EncodeScratch::new();
        let bound_s = compress_bound(small.len() as u64, Level::L2).unwrap() as usize;
        let mut out_fresh = vec![0u8; bound_s];
        let n_fresh = encode_l2(&small, &mut out_fresh, &mut fresh).unwrap();

        let mut reused = EncodeScratch::new();
        let bound_l = compress_bound(large.len() as u64, Level::L2).unwrap() as usize;
        let mut out_large = vec![0u8; bound_l];
        let _ = encode_l2(&large, &mut out_large, &mut reused).unwrap();

        let mut out_reused = vec![0u8; bound_s];
        let n_reused = encode_l2(&small, &mut out_reused, &mut reused).unwrap();

        assert_eq!(n_fresh, n_reused);
        assert_eq!(&out_fresh[..n_fresh], &out_reused[..n_reused]);
    }

    #[cfg(feature = "simd")]
    #[test]
    fn simd_and_scalar_l2_are_byte_identical_on_all_standard_fixtures() {
        let mut s_scalar = EncodeScratch::new();
        let mut s_simd = EncodeScratch::new();
        for spec in fixtures::STANDARD_FIXTURES {
            let plain = fixtures::generate_named(spec.name).unwrap();
            let bound = compress_bound(plain.len() as u64, Level::L2).unwrap() as usize;
            let mut out_scalar = vec![0u8; bound];
            let mut out_simd = vec![0u8; bound];
            let n_scalar = encode_l2_scalar(&plain, &mut out_scalar, &mut s_scalar).unwrap();
            let n_simd = encode_l2(&plain, &mut out_simd, &mut s_simd).unwrap();
            assert_eq!(n_scalar, n_simd, "L2 length mismatch on {}", spec.name);
            assert_eq!(
                &out_scalar[..n_scalar],
                &out_simd[..n_simd],
                "L2 scalar vs simd byte divergence on {}",
                spec.name
            );
        }
    }
}
