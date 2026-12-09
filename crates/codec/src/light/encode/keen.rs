//! Level-4 Light encoder (`light_keen`), ported faithfully from upstream
//! `src/compressor_zoo/light_keen_cimpl.h` under `#![forbid(unsafe_code)]`.

use crate::{
    error::Error,
    light::{
        decode::{LITERAL_SUFFIX_MIN, MAX_MATCH_LEN, MIN_MATCH_LEN},
        encode::{EncodeScratch, LcpKernel, ScalarLcp, load_u32_le},
        writer::{LightWriter, write_small},
    },
    wire::{LIGHT_SMALL_LIM, MAX_SRC_SIZE},
};

const HASH_TOP: u32 = 16;
const HASH_SIZ: usize = 1 << HASH_TOP;
const HASH_MUL: u32 = 2_654_435_761;

/// Width of each ring-buffer hash bucket in Level 4 (`light_keen`).
pub(crate) const HASHTAB_WID: usize = 20;

const HASHTAB_LAG: usize = 32;
const ACCEPT_LEN: usize = 6;
const FIRE_AT: usize = 6;
const LOOKAHEAD: usize = 2;
const LA_GATE: usize = 16;
const LA_PATE: usize = 8;
const SKIP_SHIFT: usize = 6;
const LIT_LIM: usize = 7;
const REGIME_CAP: i64 = 64;
const REGIME_THRESHOLD: i64 = 32;
const BATCH: usize = 8;

#[inline(always)]
fn hash4(val: u32) -> usize {
    (val.wrapping_mul(HASH_MUL) >> (32 - HASH_TOP)) as usize
}

/// Scan all `HASHTAB_WID` candidates in `bucket` for the longest 32-byte match at `pos`.
#[inline(always)]
fn probe_bucket<K: LcpKernel>(
    kernel: &K,
    src: &[u8],
    pos: usize,
    bucket: &[u16; HASHTAB_WID],
) -> (usize, usize) {
    const WIN_SPAN: usize = u16::MAX as usize;
    const WIN_LEN: usize = WIN_SPAN + MAX_MATCH_LEN;

    let query_arr: &[u8; 32] = src[pos..pos + 32].try_into().unwrap();
    let query = kernel.load_query(query_arr);
    let pos_sub = pos - MAX_MATCH_LEN - 1;
    let (chunks, _) = bucket.as_chunks::<4>();

    if pos_sub >= WIN_SPAN {
        let base = pos_sub - WIN_SPAN;
        let win: &[u8; WIN_LEN] = src[base..base + WIN_LEN].try_into().unwrap();
        let pos_m32 = (pos - MAX_MATCH_LEN) as u16;
        let mut best_off = 0usize;
        let mut best_len = 0usize;

        for &[s0, s1, s2, s3] in chunks {
            let o0 = usize::from(s0.wrapping_sub(pos_m32));
            let o1 = usize::from(s1.wrapping_sub(pos_m32));
            let o2 = usize::from(s2.wrapping_sub(pos_m32));
            let o3 = usize::from(s3.wrapping_sub(pos_m32));

            let l0 = kernel.lcp32_loaded(query, win[o0..o0 + 32].try_into().unwrap());
            let l1 = kernel.lcp32_loaded(query, win[o1..o1 + 32].try_into().unwrap());
            let l2 = kernel.lcp32_loaded(query, win[o2..o2 + 32].try_into().unwrap());
            let l3 = kernel.lcp32_loaded(query, win[o3..o3 + 32].try_into().unwrap());

            if l0 > best_len {
                best_len = l0;
                best_off = o0;
            }
            if l1 > best_len {
                best_len = l1;
                best_off = o1;
            }
            if l2 > best_len {
                best_len = l2;
                best_off = o2;
            }
            if l3 > best_len {
                best_len = l3;
                best_off = o3;
            }
        }

        let best_lst = if best_len > 0 { base + best_off } else { 0 };
        (best_lst, best_len)
    } else {
        let pos_base = pos_sub as u16;
        let hist = &src[..pos];
        let mut best_lst = 0usize;
        let mut best_len = 0usize;

        for &[s0, s1, s2, s3] in chunks {
            let i0 = pos_sub.saturating_sub(usize::from(pos_base.wrapping_sub(s0)));
            let i1 = pos_sub.saturating_sub(usize::from(pos_base.wrapping_sub(s1)));
            let i2 = pos_sub.saturating_sub(usize::from(pos_base.wrapping_sub(s2)));
            let i3 = pos_sub.saturating_sub(usize::from(pos_base.wrapping_sub(s3)));

            let l0 = kernel.lcp32_loaded(query, hist[i0..i0 + 32].try_into().unwrap());
            let l1 = kernel.lcp32_loaded(query, hist[i1..i1 + 32].try_into().unwrap());
            let l2 = kernel.lcp32_loaded(query, hist[i2..i2 + 32].try_into().unwrap());
            let l3 = kernel.lcp32_loaded(query, hist[i3..i3 + 32].try_into().unwrap());

            if l0 > best_len {
                best_len = l0;
                best_lst = i0;
            }
            if l1 > best_len {
                best_len = l1;
                best_lst = i1;
            }
            if l2 > best_len {
                best_len = l2;
                best_lst = i2;
            }
            if l3 > best_len {
                best_len = l3;
                best_lst = i3;
            }
        }

        (best_lst, best_len)
    }
}

/// Encode `src` into `dst` at Level 4 (`light_keen`), reusing `scratch`.
pub fn encode_l4(src: &[u8], dst: &mut [u8], scratch: &mut EncodeScratch) -> Result<usize, Error> {
    #[cfg(feature = "simd")]
    {
        let level = fearless_simd::Level::new();
        fearless_simd::dispatch!(level, simd => {
            encode_l4_with(src, dst, scratch, super::SimdLcp(simd))
        })
    }
    #[cfg(not(feature = "simd"))]
    {
        encode_l4_scalar(src, dst, scratch)
    }
}

/// Pure scalar Level-4 encoder (semantic reference for scalar vs SIMD byte-identity tests).
pub fn encode_l4_scalar(
    src: &[u8],
    dst: &mut [u8],
    scratch: &mut EncodeScratch,
) -> Result<usize, Error> {
    encode_l4_with(src, dst, scratch, ScalarLcp)
}

#[inline(always)]
fn encode_l4_with<K: LcpKernel>(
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
    let (hashtab, hashtab_idx) = scratch.prepare_l4::<HASH_SIZ>();

    let mut lit = 0usize;
    let mut pos = 0usize;
    let mut hpos = 0usize;
    let mut miss_run = 0usize;

    let mut cand_pos = 0usize;
    let mut cand_len = 0usize;
    let mut cand_lst = 0usize;

    let mut regime = 0i64;

    {
        crate::zone!("light.encode.parse");
        while pos + MAX_MATCH_LEN <= match_end_limit {
            while pos >= hpos + HASHTAB_LAG + BATCH {
                let win: &[u8; BATCH + 3] = src[hpos..hpos + BATCH + 3].try_into().unwrap();
                for i in 0..BATCH {
                    let p = hpos + i;
                    let v = u32::from_le_bytes(win[i..i + 4].try_into().unwrap());
                    let hsh = hash4(v);
                    let idx = usize::from(hashtab_idx[hsh]);
                    hashtab[hsh][idx] = p as u16;
                    hashtab_idx[hsh] = if idx == HASHTAB_WID - 1 {
                        0
                    } else {
                        (idx + 1) as u8
                    };
                }
                hpos += BATCH;
            }

            let mut lst = 0usize;
            let mut match_len = 0usize;

            if pos > HASHTAB_LAG {
                let hsh = hash4(load_u32_le(src, pos));
                (lst, match_len) = probe_bucket(&kernel, src, pos, &hashtab[hsh]);
            }

            let pos_safe_bound = pos;
            let bar = if regime >= REGIME_THRESHOLD {
                MIN_MATCH_LEN
            } else {
                ACCEPT_LEN
            };
            let mut accept = match_len >= bar;

            if accept {
                let mut npos = pos + 1;
                while npos <= pos + LOOKAHEAD
                    && npos + MAX_MATCH_LEN <= match_end_limit
                    && match_len < LA_GATE
                {
                    let nhsh = hash4(load_u32_le(src, npos));
                    let (nlst, nmatch_len) = probe_bucket(&kernel, src, npos, &hashtab[nhsh]);

                    let improved = nmatch_len > match_len;
                    if improved {
                        pos = npos;
                        lst = nlst;
                        match_len = nmatch_len;
                    } else if match_len >= LA_PATE {
                        break;
                    }
                    npos += 1;
                }
            } else {
                let pend = pos - lit;
                if pend >= FIRE_AT {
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
                regime += if lit_len >= LIT_LIM { 3 } else { -1 };
                regime = regime.clamp(0, REGIME_CAP);

                let dis = pos - lst;
                writer.emit_sequence_from(src, lit, pos, dis, match_len)?;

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
            let bound = compress_bound(plain.len() as u64, Level::L4).unwrap() as usize;
            let mut compressed = vec![0u8; bound];
            let written = encode_l4(&plain, &mut compressed, &mut scratch).unwrap();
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
            assert_eq!(decoded, plain, "L4 roundtrip mismatch for {}", spec.name);
        }
    }

    #[test]
    fn roundtrip_all_edge_sizes() {
        let mut scratch = EncodeScratch::new();
        for &sz in fixtures::EDGE_SIZES {
            let plain = fixtures::edge_payload(sz, 0x4444_5555);
            let bound = compress_bound(plain.len() as u64, Level::L4).unwrap() as usize;
            let mut compressed = vec![0u8; bound];
            let written = encode_l4(&plain, &mut compressed, &mut scratch).unwrap();
            assert!(written <= bound, "L4 edge {sz}: {written} > {bound}");
            let stream = &compressed[..written];

            let mut decoded = vec![0u8; sz];
            assert_eq!(decode_into(stream, &mut decoded), Ok(sz));
            assert_eq!(decoded, plain, "L4 edge size {sz} roundtrip mismatch");
        }
    }

    #[test]
    fn encode_determinism_across_scratch_reuse() {
        let large = fixtures::mixed1m();
        let small = fixtures::walk64k();

        let mut fresh = EncodeScratch::new();
        let bound_s = compress_bound(small.len() as u64, Level::L4).unwrap() as usize;
        let mut out_fresh = vec![0u8; bound_s];
        let n_fresh = encode_l4(&small, &mut out_fresh, &mut fresh).unwrap();

        let mut reused = EncodeScratch::new();
        let bound_l = compress_bound(large.len() as u64, Level::L4).unwrap() as usize;
        let mut out_large = vec![0u8; bound_l];
        let _ = encode_l4(&large, &mut out_large, &mut reused).unwrap();

        let mut out_reused = vec![0u8; bound_s];
        let n_reused = encode_l4(&small, &mut out_reused, &mut reused).unwrap();

        assert_eq!(n_fresh, n_reused);
        assert_eq!(&out_fresh[..n_fresh], &out_reused[..n_reused]);
    }

    #[cfg(feature = "simd")]
    #[test]
    fn simd_and_scalar_l4_are_byte_identical_on_all_standard_fixtures() {
        let mut s_scalar = EncodeScratch::new();
        let mut s_simd = EncodeScratch::new();
        for spec in fixtures::STANDARD_FIXTURES {
            let plain = fixtures::generate_named(spec.name).unwrap();
            let bound = compress_bound(plain.len() as u64, Level::L4).unwrap() as usize;
            let mut out_scalar = vec![0u8; bound];
            let mut out_simd = vec![0u8; bound];
            let n_scalar = encode_l4_scalar(&plain, &mut out_scalar, &mut s_scalar).unwrap();
            let n_simd = encode_l4(&plain, &mut out_simd, &mut s_simd).unwrap();
            assert_eq!(n_scalar, n_simd, "L4 length mismatch on {}", spec.name);
            assert_eq!(
                &out_scalar[..n_scalar],
                &out_simd[..n_simd],
                "L4 scalar vs simd byte divergence on {}",
                spec.name
            );
        }
    }
}
