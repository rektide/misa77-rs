//! Heavy format decoder (safe batched fast path, exact scalar semantic oracle, and stream inspection).
//!
//! # Upstream Compatibility
//!
//! Wire-compatible with upstream `heavy_safe_dimpl` and `heavy_safe_kernels` (`8abad1d`),
//! with intentional safety, strictness, and streaming divergences:
//! - Replaces hand-written `.S` assembly kernels with `#![forbid(unsafe_code)]`
//!   compile-time packed 64-bit tables (`PACK_A` / `PACK_S`), a 4-small-token fixed-window
//!   batch loop (`GROUP_TOKS = 4`), call-free inline `split_at_mut` 64B/128B big-token
//!   copies (`copy_big_match_fast`), optional single-dispatch `fearless_simd` copies, and
//!   a permanent [`decode_scalar`] oracle.
//! - Shares the hot block kernel via `const RESUMABLE: bool` with [`crate::heavy::BlockState`]
//!   so intra-block slab pausing compiles away to zero overhead on whole-slice [`decode_into`].
//! - Strictly rejects unread block offset bytes (`op != op_end` ->
//!   [`CorruptKind::UnusedBlockBytes`]) and trailing bytes after the final block or small
//!   payload ([`Error::TrailingInput`]); upstream checks only `op > op_end` and ignores
//!   trailing input bytes.

use crate::{
    codebook::{
        DecodeTables, HEAVY_BIG_FLAG, HEAVY_DEC_LITERAL_COPY, HEAVY_MAX_SMALL_LEN, HEAVY_MIN_DIS,
        HeavyKind, codebook_for, tables_for,
    },
    copy::copy_match_overlap,
    error::{CorruptKind, Error},
    wire::{Format, HEADER_SIZE, HEAVY_SMALL_LIM, Header, HeavyCodebook},
};

/// Minimum match distance encoded by Heavy offset `0`.
pub const MIN_DIS: usize = HEAVY_MIN_DIS;
/// Minimum trailing literal suffix bytes across the stream (`tokens end <= n - 32`).
pub const LITERAL_SUFFIX_MIN: usize = 32;
/// Fixed Heavy block header size in bytes (`[u24 tok][u24 off][u24 lit]`).
pub const BLOCK_HEADER_SIZE: usize = 9;

const DEC_LITERAL_COPY: usize = HEAVY_DEC_LITERAL_COPY;
const VECTOR_WIDTH: usize = HEAVY_MAX_SMALL_LEN;
const GROUP_TOKS: usize = 4;
// Sized to KnownBits domains for a 4-small-token batch:
// - ob = (p >> 32) & 0x3 <= 3: 3*3 + 4 = 13 <= 16
// - lit = (p >> 40) & 0x1F <= 31: 3*31 + 16 = 109 <= 112
// - lit + len <= 31 + 63 = 94: 4*94 = 376
const GROUP_OFF_WIN: usize = 16;
const GROUP_LIT_WIN: usize = 112;
const GROUP_OUT_SLACK: usize = 376;

/// Packed 64-bit fast-decode table derived at compile time from a Heavy codebook.
///
/// Layout of `pack[c]`:
/// - bits  0..31: little-endian offset mask (`0`, `0xFF`, `0xFFFF`, `0xFF_FFFF`)
/// - bit      31: big-token flag (`1` iff `lit > 16 || len > 32`; tested via `(p as i32) < 0`)
/// - bits 32..39: offset byte count `ob` (`0..=3`, always `0` for big tokens)
/// - bits 40..47: small-token literal length (`0..=16`)
/// - bits 48..55: small-token match length (`0..=32`)
#[repr(C, align(64))]
struct HeavyPackTables {
    pack: [u64; 256],
    full_lit: [u32; 256],
    full_len: [u32; 256],
}

impl HeavyPackTables {
    const fn from_codebook(cb: &[crate::codebook::HeavyEntry; 256]) -> Self {
        let mut pack = [0u64; 256];
        let mut full_lit = [0u32; 256];
        let mut full_len = [0u32; 256];
        let mut c = 0usize;
        while c < 256 {
            let e = cb[c];
            let ob = e.kind.offset_bytes();
            let big = e.is_big();
            let mask = ((1u64 << (8 * ob)) - 1) as u32;
            if big {
                // Invariant verified at compile time: every big token has ob == 0,
                // is strictly literal-only or match-only, and has a multiple-of-32 length.
                assert!(ob == 0);
                assert!((e.lit == 0) != (e.len == 0));
                assert!(e.lit.is_multiple_of(32) && e.len.is_multiple_of(32));
                pack[c] = 1u64 << 31;
            } else {
                assert!(e.lit <= HEAVY_DEC_LITERAL_COPY as u32);
                assert!(e.len <= HEAVY_MAX_SMALL_LEN as u32);
                assert!(ob <= 3);
                assert!((mask != 0) == (ob != 0));
                pack[c] = (mask as u64)
                    | ((ob as u64) << 32)
                    | ((e.lit as u64) << 40)
                    | ((e.len as u64) << 48);
            }
            full_lit[c] = e.lit;
            full_len[c] = e.len;
            c += 1;
        }
        Self {
            pack,
            full_lit,
            full_len,
        }
    }
}

static PACK_A: HeavyPackTables = HeavyPackTables::from_codebook(codebook_for(HeavyCodebook::A));
static PACK_S: HeavyPackTables = HeavyPackTables::from_codebook(codebook_for(HeavyCodebook::S));

trait CopyKernel: Copy {
    fn copy16(self, src: &[u8; 16], dst: &mut [u8; 16]);
    fn copy32(self, src: &[u8; 32], dst: &mut [u8; 32]);
    fn copy32_within(self, buf: &mut [u8], src_off: usize, dst_off: usize);
}

#[cfg(not(feature = "simd"))]
#[derive(Copy, Clone)]
struct ScalarCopy;

#[cfg(not(feature = "simd"))]
impl CopyKernel for ScalarCopy {
    #[inline(always)]
    fn copy16(self, src: &[u8; 16], dst: &mut [u8; 16]) {
        *dst = *src;
    }

    #[inline(always)]
    fn copy32(self, src: &[u8; 32], dst: &mut [u8; 32]) {
        *dst = *src;
    }

    #[inline(always)]
    fn copy32_within(self, buf: &mut [u8], src_off: usize, dst_off: usize) {
        let chunk: [u8; 32] = buf[src_off..src_off + 32].try_into().unwrap();
        buf[dst_off..dst_off + 32].copy_from_slice(&chunk);
    }
}

#[cfg(feature = "simd")]
#[derive(Copy, Clone)]
struct SimdCopy<S: fearless_simd::Simd>(S);

#[cfg(feature = "simd")]
impl<S: fearless_simd::Simd> CopyKernel for SimdCopy<S> {
    #[inline(always)]
    fn copy16(self, src: &[u8; 16], dst: &mut [u8; 16]) {
        crate::simd::copy16(self.0, src, dst);
    }

    #[inline(always)]
    fn copy32(self, src: &[u8; 32], dst: &mut [u8; 32]) {
        crate::simd::copy32(self.0, src, dst);
    }

    #[inline(always)]
    fn copy32_within(self, buf: &mut [u8], src_off: usize, dst_off: usize) {
        crate::simd::copy32_within(self.0, buf, src_off, dst_off);
    }
}

/// Non-timed structural statistics for a valid Heavy stream (`misa77 inspect`).
#[derive(Copy, Clone, Debug, Default, Eq, PartialEq)]
pub struct HeavyStats {
    /// Active Heavy codebook (`A` or `S`) parsed from the stream header.
    pub codebook: Option<HeavyCodebook>,
    /// Declared uncompressed payload length in bytes.
    pub uncompressed_len: usize,
    /// Total raw compressed stream length in bytes (including the 8-byte header).
    pub compressed_len: usize,
    /// True when `uncompressed_len <= HEAVY_SMALL_LIM` (raw stored without blocks).
    pub is_small: bool,
    /// Number of Heavy blocks decoded in this stream.
    pub blocks: u64,
    /// Total number of command tokens across all blocks.
    pub tokens: u64,
    /// Number of small tokens (`lit <= 16 && len <= 32`) handled by fixed-width copies.
    pub small_tokens: u64,
    /// Number of big tokens (`lit > 16 || len > 32`) requiring general copies.
    pub big_tokens: u64,
    /// Count of `L` (literals-only) tokens.
    pub kind_l: u64,
    /// Count of `R` (repeat-distance match) tokens.
    pub kind_r: u64,
    /// Count of `S` (1-byte offset match) tokens.
    pub kind_s: u64,
    /// Count of `N` (2-byte offset match) tokens.
    pub kind_n: u64,
    /// Count of `F` (3-byte offset match) tokens.
    pub kind_f: u64,
    /// Total literal bytes emitted directly by command tokens.
    pub total_cmd_literals: u64,
    /// Total trailing raw literal bytes emitted at the end of blocks.
    pub total_trailing_literals: u64,
    /// Total match bytes copied across all blocks.
    pub total_match_bytes: u64,
    /// Minimum match distance observed (`0` if no matches were present).
    pub min_distance: usize,
    /// Maximum match distance observed (`0` if no matches were present).
    pub max_distance: usize,
    /// Total command-stream bytes across all blocks.
    pub cmd_bytes: usize,
    /// Total offset-stream bytes across all blocks.
    pub off_bytes: usize,
    /// Total literal-stream bytes across all blocks.
    pub lit_bytes: usize,
}

#[inline(always)]
pub(crate) fn read_u24_le(src: &[u8], off: usize) -> usize {
    (src[off] as usize) | ((src[off + 1] as usize) << 8) | ((src[off + 2] as usize) << 16)
}

/// Cursor positions within a single Heavy block's `[cmd][off][lit]` wire payload.
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub(crate) struct BlockCursor {
    pub(crate) cp: usize,
    pub(crate) cp_end: usize,
    pub(crate) op: usize,
    pub(crate) op_end: usize,
    pub(crate) lp: usize,
    pub(crate) lp_end: usize,
}

/// Completion state of a resumable Heavy block chunk decode.
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub(crate) enum BlockChunkStatus {
    /// All commands and trailing literals in the block have been decoded.
    Complete,
    /// Decoding paused mid-block because the current output slab cannot fit the next token
    /// or trailing literal chunk.
    SlabFull {
        /// Minimum free slab bytes needed to execute the next token or trailing literal byte.
        min_needed: usize,
    },
}

/// Decode a complete Heavy stream (`flags = 0x01` or `0x05`) into `dst`,
/// returning the exact number of bytes written (`header.uncompressed_len`).
///
/// Zero heap allocation (`#![no_std]` compatible).
pub fn decode_into(src: &[u8], dst: &mut [u8]) -> Result<usize, Error> {
    decode_fast(src, dst)
}

#[inline(always)]
fn copy_match32(dst: &mut [u8], out: usize, dist: usize) {
    let src_start = out - dist;
    let chunk: [u8; 32] = dst[src_start..src_start + 32].try_into().unwrap();
    dst[out..out + 32].copy_from_slice(&chunk);
}

#[inline(always)]
fn copy_match_big(dst: &mut [u8], out: usize, dist: usize, len: usize) {
    if len <= 2 * VECTOR_WIDTH {
        copy_match32(dst, out, dist);
        if len > VECTOR_WIDTH {
            copy_match32(dst, out + VECTOR_WIDTH, dist);
        }
    } else {
        copy_match_overlap(dst, out, dist, len);
    }
}

#[cold]
#[inline(never)]
fn copy_big_match_slow(dst: &mut [u8], out: usize, dis: usize, blen: usize) {
    if dis >= blen {
        dst.copy_within(out - dis..out - dis + blen, out);
    } else {
        copy_match_overlap(dst, out, dis, blen);
    }
}

#[cold]
#[inline(never)]
fn copy_big_lit_slow(src: &[u8], dst: &mut [u8], lp: usize, out: usize, blit: usize) {
    dst[out..out + blit].copy_from_slice(&src[lp..lp + blit]);
}

#[inline(always)]
fn copy_big_match_fast<K: CopyKernel>(
    dst: &mut [u8],
    out: usize,
    dis: usize,
    blen: usize,
    kernel: K,
) {
    if blen == 64 {
        let end = out + 64;
        if dis >= 64 {
            let (hist, cur) = dst[..end].split_at_mut(out);
            let tail = &hist[hist.len() - dis..];
            let src64: &[u8; 64] = tail[..64].try_into().unwrap();
            let dst64: &mut [u8; 64] = cur.try_into().unwrap();
            kernel.copy32(
                src64[..32].try_into().unwrap(),
                (&mut dst64[..32]).try_into().unwrap(),
            );
            kernel.copy32(
                src64[32..64].try_into().unwrap(),
                (&mut dst64[32..64]).try_into().unwrap(),
            );
        } else {
            let work = &mut dst[..end];
            kernel.copy32_within(work, out - dis, out);
            kernel.copy32_within(work, out + 32 - dis, out + 32);
        }
    } else if blen == 128 && dis >= 128 {
        let (hist, cur) = dst[..out + 128].split_at_mut(out);
        let tail = &hist[hist.len() - dis..];
        let src128: &[u8; 128] = tail[..128].try_into().unwrap();
        let dst128: &mut [u8; 128] = cur.try_into().unwrap();
        kernel.copy32(
            src128[..32].try_into().unwrap(),
            (&mut dst128[..32]).try_into().unwrap(),
        );
        kernel.copy32(
            src128[32..64].try_into().unwrap(),
            (&mut dst128[32..64]).try_into().unwrap(),
        );
        kernel.copy32(
            src128[64..96].try_into().unwrap(),
            (&mut dst128[64..96]).try_into().unwrap(),
        );
        kernel.copy32(
            src128[96..128].try_into().unwrap(),
            (&mut dst128[96..128]).try_into().unwrap(),
        );
    } else {
        copy_big_match_slow(dst, out, dis, blen);
    }
}

#[inline(always)]
fn copy_big_lit_fast<K: CopyKernel>(
    src: &[u8],
    dst: &mut [u8],
    lp: usize,
    out: usize,
    blit: usize,
    kernel: K,
) {
    if blit == 32 {
        kernel.copy32(
            src[lp..lp + 32].try_into().unwrap(),
            (&mut dst[out..out + 32]).try_into().unwrap(),
        );
    } else if blit == 64 {
        let s64: &[u8; 64] = src[lp..lp + 64].try_into().unwrap();
        let d64: &mut [u8; 64] = (&mut dst[out..out + 64]).try_into().unwrap();
        kernel.copy32(
            s64[..32].try_into().unwrap(),
            (&mut d64[..32]).try_into().unwrap(),
        );
        kernel.copy32(
            s64[32..64].try_into().unwrap(),
            (&mut d64[32..64]).try_into().unwrap(),
        );
    } else {
        copy_big_lit_slow(src, dst, lp, out, blit);
    }
}

#[derive(Copy, Clone, Eq, PartialEq)]
enum ExactStepOutcome {
    Continue,
    SlabFull { min_needed: usize },
}

#[cold]
#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn decode_exact_step<const RESUMABLE: bool>(
    src: &[u8],
    dst: &mut [u8],
    tables: &DecodeTables,
    cp: &mut usize,
    op: &mut usize,
    op_end: usize,
    lp: &mut usize,
    lp_end: usize,
    out: &mut usize,
    tok_slab_lim: usize,
    stream_out_lim: usize,
    repeat_v: &mut Option<usize>,
) -> Result<ExactStepOutcome, Error> {
    let c = src[*cp] as usize;

    let lit = tables.full_lit[c] as usize;
    let len = tables.full_len[c] as usize;
    let ob = (tables.nb[c] & !HEAVY_BIG_FLAG) as usize;

    if lit > lp_end - *lp || ob > op_end - *op {
        return Err(Error::Corrupt(CorruptKind::InvalidBlockCounts));
    }
    if *out > stream_out_lim || lit + len > stream_out_lim - *out {
        return Err(Error::Corrupt(CorruptKind::TokenPastSuffixBoundary));
    }
    if RESUMABLE && (*out > tok_slab_lim || lit + len > tok_slab_lim - *out) {
        return Ok(ExactStepOutcome::SlabFull {
            min_needed: lit + len,
        });
    }

    *cp += 1;

    if lit > 0 {
        dst[*out..*out + lit].copy_from_slice(&src[*lp..*lp + lit]);
        *lp += lit;
        *out += lit;
    }

    if ob > 0 {
        let mut v = 0usize;
        for i in 0..ob {
            v |= (src[*op + i] as usize) << (8 * i);
        }
        *op += ob;
        *repeat_v = Some(v);
    }

    if len > 0 {
        let v = repeat_v.ok_or(Error::Corrupt(CorruptKind::UninitializedRepeat))?;
        let dis = v + MIN_DIS;
        if dis > *out {
            return Err(Error::Corrupt(CorruptKind::DistanceOutOfBounds));
        }
        copy_match_big(dst, *out, dis, len);
        *out += len;
    }
    Ok(ExactStepOutcome::Continue)
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn decode_fast_block_with<const IS_TABLE_S: bool, const RESUMABLE: bool, K: CopyKernel>(
    src: &[u8],
    dst: &mut [u8],
    cursor: &mut BlockCursor,
    out_slot: &mut usize,
    tok_slab_lim: usize,
    stream_out_lim: usize,
    slab_cap: usize,
    stream_total_lim: usize,
    repeat_slot: &mut Option<usize>,
    kernel: K,
) -> Result<BlockChunkStatus, Error> {
    let tables = if IS_TABLE_S {
        tables_for(HeavyCodebook::S)
    } else {
        tables_for(HeavyCodebook::A)
    };
    let pack = if IS_TABLE_S { &PACK_S } else { &PACK_A };

    let mut cp = cursor.cp;
    let cp_end = cursor.cp_end;
    let mut op = cursor.op;
    let op_end = cursor.op_end;
    let mut lp = cursor.lp;
    let lp_end = cursor.lp_end;
    let mut out = *out_slot;
    let mut repeat_v = *repeat_slot;

    // Advance with exact step until repeat distance is initialized (typically 1-2 tokens in block 0).
    while cp < cp_end && repeat_v.is_none() {
        match decode_exact_step::<RESUMABLE>(
            src,
            dst,
            tables,
            &mut cp,
            &mut op,
            op_end,
            &mut lp,
            lp_end,
            &mut out,
            tok_slab_lim,
            stream_out_lim,
            &mut repeat_v,
        )? {
            ExactStepOutcome::Continue => {}
            ExactStepOutcome::SlabFull { min_needed } => {
                cursor.cp = cp;
                cursor.op = op;
                cursor.lp = lp;
                *out_slot = out;
                *repeat_slot = repeat_v;
                return Ok(BlockChunkStatus::SlabFull { min_needed });
            }
        }
    }

    if let Some(v_init) = repeat_v {
        let mut v = v_init as u32;
        let cmd_slice = &src[..cp_end];
        let dst_inner = &mut dst[..tok_slab_lim];

        // Phase 1: 4-small-token single-budget loop with call-free inline big-token fast path.
        if let (Some(cp_lim), Some(op_lim), Some(lp_lim), Some(out_lim_g)) = (
            cmd_slice.len().checked_sub(GROUP_TOKS),
            src.len().checked_sub(GROUP_OFF_WIN),
            src.len().checked_sub(GROUP_LIT_WIN),
            dst_inner.len().checked_sub(GROUP_OUT_SLACK),
        ) {
            while cp <= cp_lim && op <= op_lim && lp <= lp_lim && out <= out_lim_g {
                let cmds: &[u8; GROUP_TOKS] = cmd_slice[cp..cp + GROUP_TOKS].try_into().unwrap();
                let off_win: &[u8; GROUP_OFF_WIN] =
                    src[op..op + GROUP_OFF_WIN].try_into().unwrap();
                let lit_win: &[u8; GROUP_LIT_WIN] =
                    src[lp..lp + GROUP_LIT_WIN].try_into().unwrap();

                let mut op_rel = 0usize;
                let mut lp_rel = 0usize;
                let mut o = out;
                let mut hit_big = usize::MAX;

                macro_rules! small_tok {
                    ($lbl:lifetime, $j:expr) => {{
                        let c = cmds[$j] as usize;
                        let p = pack.pack[c];
                        if (p as i32) < 0 {
                            hit_big = c;
                            cp += $j + 1;
                            op += op_rel;
                            lp += lp_rel;
                            out = o;
                            break $lbl;
                        }
                        let mask = p as u32;
                        let ob = ((p >> 32) & 0x3) as usize;
                        let lit = ((p >> 40) & 0x1F) as usize;
                        let len = ((p >> 48) & 0x3F) as usize;

                        let loaded =
                            u32::from_le_bytes(off_win[op_rel..op_rel + 4].try_into().unwrap());
                        let masked = loaded & mask;
                        v = if mask != 0 { masked } else { v };
                        op_rel += ob;

                        kernel.copy16(
                            lit_win[lp_rel..lp_rel + DEC_LITERAL_COPY]
                                .try_into()
                                .unwrap(),
                            (&mut dst_inner[o..o + DEC_LITERAL_COPY])
                                .try_into()
                                .unwrap(),
                        );
                        lp_rel += lit;
                        o += lit;

                        let dis = (v as usize) + MIN_DIS;
                        let Some(src_pos) = o.checked_sub(dis) else {
                            return Err(Error::Corrupt(CorruptKind::DistanceOutOfBounds));
                        };
                        kernel.copy32_within(dst_inner, src_pos, o);
                        o += len;
                    }};
                }

                'toks: {
                    small_tok!('toks, 0);
                    small_tok!('toks, 1);
                    small_tok!('toks, 2);
                    small_tok!('toks, 3);
                    cp += GROUP_TOKS;
                    op += op_rel;
                    lp += lp_rel;
                    out = o;
                }

                if hit_big != usize::MAX {
                    let blen = pack.full_len[hit_big] as usize;
                    if blen > 0 {
                        if RESUMABLE {
                            if blen > stream_out_lim - out {
                                return Err(Error::Corrupt(CorruptKind::TokenPastSuffixBoundary));
                            }
                            let dis = (v as usize) + MIN_DIS;
                            if dis > out {
                                return Err(Error::Corrupt(CorruptKind::DistanceOutOfBounds));
                            }
                            if blen > dst_inner.len() - out {
                                if lp > lp_end || op > op_end {
                                    return Err(Error::Corrupt(CorruptKind::InvalidBlockCounts));
                                }
                                cursor.cp = cp - 1;
                                cursor.op = op;
                                cursor.lp = lp;
                                *out_slot = out;
                                *repeat_slot = Some(v as usize);
                                return Ok(BlockChunkStatus::SlabFull { min_needed: blen });
                            }
                            copy_big_match_fast(dst_inner, out, dis, blen, kernel);
                            out += blen;
                        } else {
                            if blen > dst_inner.len() - out {
                                return Err(Error::Corrupt(CorruptKind::TokenPastSuffixBoundary));
                            }
                            let dis = (v as usize) + MIN_DIS;
                            if dis > out {
                                return Err(Error::Corrupt(CorruptKind::DistanceOutOfBounds));
                            }
                            copy_big_match_fast(dst_inner, out, dis, blen, kernel);
                            out += blen;
                        }
                    } else {
                        let blit = pack.full_lit[hit_big] as usize;
                        if lp > lp_end || blit > lp_end - lp {
                            return Err(Error::Corrupt(CorruptKind::InvalidBlockCounts));
                        }
                        if RESUMABLE {
                            if blit > stream_out_lim - out {
                                return Err(Error::Corrupt(CorruptKind::TokenPastSuffixBoundary));
                            }
                            if blit > dst_inner.len() - out {
                                if op > op_end {
                                    return Err(Error::Corrupt(CorruptKind::InvalidBlockCounts));
                                }
                                cursor.cp = cp - 1;
                                cursor.op = op;
                                cursor.lp = lp;
                                *out_slot = out;
                                *repeat_slot = Some(v as usize);
                                return Ok(BlockChunkStatus::SlabFull { min_needed: blit });
                            }
                        } else if blit > dst_inner.len() - out {
                            return Err(Error::Corrupt(CorruptKind::TokenPastSuffixBoundary));
                        }
                        copy_big_lit_fast(src, dst_inner, lp, out, blit, kernel);
                        lp += blit;
                        out += blit;
                    }
                }
            }
        }

        // Phase 2: single-token fast loop for the remaining tail before `decode_exact_step`.
        if let (Some(op_lim1), Some(lp_lim1), Some(out_lim1)) = (
            src.len().checked_sub(4),
            src.len().checked_sub(DEC_LITERAL_COPY),
            dst_inner.len().checked_sub(DEC_LITERAL_COPY + VECTOR_WIDTH),
        ) {
            while cp < cp_end && op <= op_lim1 && lp <= lp_lim1 && out <= out_lim1 {
                let c = cmd_slice[cp] as usize;
                cp += 1;
                let p = pack.pack[c];
                if (p as i32) < 0 {
                    let blen = pack.full_len[c] as usize;
                    if blen > 0 {
                        if RESUMABLE {
                            if blen > stream_out_lim - out {
                                return Err(Error::Corrupt(CorruptKind::TokenPastSuffixBoundary));
                            }
                            let dis = (v as usize) + MIN_DIS;
                            if dis > out {
                                return Err(Error::Corrupt(CorruptKind::DistanceOutOfBounds));
                            }
                            if blen > dst_inner.len() - out {
                                if lp > lp_end || op > op_end {
                                    return Err(Error::Corrupt(CorruptKind::InvalidBlockCounts));
                                }
                                cursor.cp = cp - 1;
                                cursor.op = op;
                                cursor.lp = lp;
                                *out_slot = out;
                                *repeat_slot = Some(v as usize);
                                return Ok(BlockChunkStatus::SlabFull { min_needed: blen });
                            }
                            copy_big_match_fast(dst_inner, out, dis, blen, kernel);
                            out += blen;
                        } else {
                            if blen > dst_inner.len() - out {
                                return Err(Error::Corrupt(CorruptKind::TokenPastSuffixBoundary));
                            }
                            let dis = (v as usize) + MIN_DIS;
                            if dis > out {
                                return Err(Error::Corrupt(CorruptKind::DistanceOutOfBounds));
                            }
                            copy_big_match_fast(dst_inner, out, dis, blen, kernel);
                            out += blen;
                        }
                    } else {
                        let blit = pack.full_lit[c] as usize;
                        if lp > lp_end || blit > lp_end - lp {
                            return Err(Error::Corrupt(CorruptKind::InvalidBlockCounts));
                        }
                        if RESUMABLE {
                            if blit > stream_out_lim - out {
                                return Err(Error::Corrupt(CorruptKind::TokenPastSuffixBoundary));
                            }
                            if blit > dst_inner.len() - out {
                                if op > op_end {
                                    return Err(Error::Corrupt(CorruptKind::InvalidBlockCounts));
                                }
                                cursor.cp = cp - 1;
                                cursor.op = op;
                                cursor.lp = lp;
                                *out_slot = out;
                                *repeat_slot = Some(v as usize);
                                return Ok(BlockChunkStatus::SlabFull { min_needed: blit });
                            }
                        } else if blit > dst_inner.len() - out {
                            return Err(Error::Corrupt(CorruptKind::TokenPastSuffixBoundary));
                        }
                        copy_big_lit_fast(src, dst_inner, lp, out, blit, kernel);
                        lp += blit;
                        out += blit;
                    }
                    continue;
                }

                let mask = p as u32;
                let ob = ((p >> 32) & 0x3) as usize;
                let lit = ((p >> 40) & 0x1F) as usize;
                let len = ((p >> 48) & 0x3F) as usize;

                let loaded = u32::from_le_bytes(src[op..op + 4].try_into().unwrap());
                let masked = loaded & mask;
                v = if mask != 0 { masked } else { v };
                op += ob;

                kernel.copy16(
                    src[lp..lp + DEC_LITERAL_COPY].try_into().unwrap(),
                    (&mut dst_inner[out..out + DEC_LITERAL_COPY])
                        .try_into()
                        .unwrap(),
                );
                lp += lit;
                out += lit;

                let dis = (v as usize) + MIN_DIS;
                let Some(src_pos) = out.checked_sub(dis) else {
                    return Err(Error::Corrupt(CorruptKind::DistanceOutOfBounds));
                };
                kernel.copy32_within(dst_inner, src_pos, out);
                out += len;
            }
        }

        repeat_v = Some(v as usize);
    }

    if lp > lp_end || op > op_end {
        return Err(Error::Corrupt(CorruptKind::InvalidBlockCounts));
    }

    while cp < cp_end {
        match decode_exact_step::<RESUMABLE>(
            src,
            dst,
            tables,
            &mut cp,
            &mut op,
            op_end,
            &mut lp,
            lp_end,
            &mut out,
            tok_slab_lim,
            stream_out_lim,
            &mut repeat_v,
        )? {
            ExactStepOutcome::Continue => {}
            ExactStepOutcome::SlabFull { min_needed } => {
                cursor.cp = cp;
                cursor.op = op;
                cursor.lp = lp;
                *out_slot = out;
                *repeat_slot = repeat_v;
                return Ok(BlockChunkStatus::SlabFull { min_needed });
            }
        }
    }

    if lp > lp_end || op > op_end {
        return Err(Error::Corrupt(CorruptKind::InvalidBlockCounts));
    }
    if op != op_end {
        return Err(Error::Corrupt(CorruptKind::UnusedBlockBytes));
    }

    let trailing = lp_end - lp;
    if trailing > stream_total_lim - out {
        return Err(Error::Corrupt(CorruptKind::OutputSizeMismatch));
    }
    if RESUMABLE {
        if trailing > 0 {
            let slab_avail = slab_cap.saturating_sub(out);
            let take = trailing.min(slab_avail);
            if take > 0 {
                dst[out..out + take].copy_from_slice(&src[lp..lp + take]);
                lp += take;
                out += take;
            }
            if lp < lp_end {
                cursor.cp = cp;
                cursor.op = op;
                cursor.lp = lp;
                *out_slot = out;
                *repeat_slot = repeat_v;
                return Ok(BlockChunkStatus::SlabFull { min_needed: 1 });
            }
        }
    } else if trailing > 0 {
        dst[out..out + trailing].copy_from_slice(&src[lp..lp_end]);
        out += trailing;
    }

    cursor.cp = cp;
    cursor.op = op;
    cursor.lp = lp;
    *out_slot = out;
    *repeat_slot = repeat_v;
    Ok(BlockChunkStatus::Complete)
}

#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn decode_fast_block<const IS_TABLE_S: bool>(
    src: &[u8],
    dst: &mut [u8],
    cp: usize,
    cp_end: usize,
    op: usize,
    op_end: usize,
    lp: usize,
    lp_end: usize,
    mut out: usize,
    out_lim: usize,
    mut repeat_v: Option<usize>,
) -> Result<(usize, Option<usize>), Error> {
    let mut cursor = BlockCursor {
        cp,
        cp_end,
        op,
        op_end,
        lp,
        lp_end,
    };
    let n = dst.len();
    #[cfg(feature = "simd")]
    {
        let level = fearless_simd::Level::new();
        let _ = fearless_simd::dispatch!(level, simd => {
            decode_fast_block_with::<IS_TABLE_S, false, _>(
                src,
                dst,
                &mut cursor,
                &mut out,
                out_lim,
                out_lim,
                n,
                n,
                &mut repeat_v,
                SimdCopy(simd),
            )
        })?;
    }
    #[cfg(not(feature = "simd"))]
    {
        decode_fast_block_with::<IS_TABLE_S, false, _>(
            src,
            dst,
            &mut cursor,
            &mut out,
            out_lim,
            out_lim,
            n,
            n,
            &mut repeat_v,
            ScalarCopy,
        )?;
    }
    Ok((out, repeat_v))
}

#[inline(never)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn decode_fast_block_chunk<const IS_TABLE_S: bool>(
    src: &[u8],
    dst: &mut [u8],
    cursor: &mut BlockCursor,
    out: &mut usize,
    tok_slab_lim: usize,
    stream_out_lim: usize,
    slab_cap: usize,
    stream_total_lim: usize,
    repeat_v: &mut Option<usize>,
) -> Result<BlockChunkStatus, Error> {
    #[cfg(feature = "simd")]
    {
        let level = fearless_simd::Level::new();
        fearless_simd::dispatch!(level, simd => {
            decode_fast_block_with::<IS_TABLE_S, true, _>(
                src,
                dst,
                cursor,
                out,
                tok_slab_lim,
                stream_out_lim,
                slab_cap,
                stream_total_lim,
                repeat_v,
                SimdCopy(simd),
            )
        })
    }
    #[cfg(not(feature = "simd"))]
    {
        decode_fast_block_with::<IS_TABLE_S, true, _>(
            src,
            dst,
            cursor,
            out,
            tok_slab_lim,
            stream_out_lim,
            slab_cap,
            stream_total_lim,
            repeat_v,
            ScalarCopy,
        )
    }
}

/// Safe batched fixed-width fast decoder for Heavy streams (`#![forbid(unsafe_code)]`).
///
/// Uses compile-time packed 64-bit lookup tables (`PACK_A` / `PACK_S`), a
/// single-dispatch runtime SIMD kernel (`fearless_simd::dispatch!` when
/// `feature = "simd"` is enabled), a 4-small-token single-budget hot loop with
/// call-free inline `split_at_mut` 2x32B/4x32B big-token copies, a 1-token fast
/// tail, and an exact checked fallback before the first distance or at stream tails.
///
/// # Upstream Compatibility
///
/// Wire-compatible with upstream `heavy_safe_dimpl` (`8abad1d`), while strictly
/// rejecting unread block offset bytes ([`CorruptKind::UnusedBlockBytes`]) and
/// trailing input bytes ([`Error::TrailingInput`]).
pub fn decode_fast(src: &[u8], dst: &mut [u8]) -> Result<usize, Error> {
    crate::zone!("heavy.decode");
    let hdr = Header::parse(src)?;
    let Format::Heavy(codebook) = hdr.format else {
        return Err(Error::InvalidFlags(hdr.format.flags()));
    };
    decode_fast_with_header(src, dst, hdr, codebook)
}

pub(crate) fn decode_fast_with_header(
    src: &[u8],
    dst: &mut [u8],
    hdr: Header,
    codebook: HeavyCodebook,
) -> Result<usize, Error> {
    let n = hdr.uncompressed_len_usize()?;
    if dst.len() < n {
        return Err(Error::OutputBufferTooSmall {
            needed: n,
            available: dst.len(),
        });
    }

    if hdr.uncompressed_len <= HEAVY_SMALL_LIM {
        let needed = HEADER_SIZE + n;
        if src.len() < needed {
            return Err(Error::InputTooShort {
                needed,
                actual: src.len(),
            });
        }
        if src.len() > needed {
            return Err(Error::TrailingInput {
                consumed: needed,
                total: src.len(),
            });
        }
        dst[..n].copy_from_slice(&src[HEADER_SIZE..needed]);
        return Ok(n);
    }

    let dst = &mut dst[..n];
    let out_lim = n - LITERAL_SUFFIX_MIN;

    let mut pos = HEADER_SIZE;
    let mut out = 0usize;
    let mut repeat_v: Option<usize> = None;

    while out < n {
        crate::zone!("heavy.decode.block");
        if src.len() - pos < BLOCK_HEADER_SIZE {
            return Err(Error::InputTooShort {
                needed: pos + BLOCK_HEADER_SIZE,
                actual: src.len(),
            });
        }
        let tok_cnt = read_u24_le(src, pos);
        let off_cnt = read_u24_le(src, pos + 3);
        let lit_cnt = read_u24_le(src, pos + 6);
        let payload_start = pos + BLOCK_HEADER_SIZE;
        let payload_total = tok_cnt + off_cnt + lit_cnt;
        if payload_total > src.len() - payload_start {
            return Err(Error::InputTooShort {
                needed: payload_start + payload_total,
                actual: src.len(),
            });
        }

        let cp = payload_start;
        let cp_end = cp + tok_cnt;
        let op = cp_end;
        let op_end = op + off_cnt;
        let lp = op_end;
        let lp_end = lp + lit_cnt;

        if tok_cnt == 0 {
            if off_cnt != 0 {
                return Err(Error::Corrupt(CorruptKind::UnusedBlockBytes));
            }
            if lit_cnt > n - out {
                return Err(Error::Corrupt(CorruptKind::OutputSizeMismatch));
            }
            if lit_cnt > 0 {
                dst[out..out + lit_cnt].copy_from_slice(&src[lp..lp_end]);
                out += lit_cnt;
            }
            pos = lp_end;
            continue;
        }

        (out, repeat_v) = match codebook {
            HeavyCodebook::A => decode_fast_block::<false>(
                src, dst, cp, cp_end, op, op_end, lp, lp_end, out, out_lim, repeat_v,
            )?,
            HeavyCodebook::S => decode_fast_block::<true>(
                src, dst, cp, cp_end, op, op_end, lp, lp_end, out, out_lim, repeat_v,
            )?,
        };
        pos = lp_end;
    }

    if pos != src.len() {
        return Err(Error::TrailingInput {
            consumed: pos,
            total: src.len(),
        });
    }
    Ok(n)
}

/// Exact scalar semantic oracle for Heavy decoding.
///
/// Kept permanently as the reference specification for differential testing
/// against the batched fixed-width fast path.
pub fn decode_scalar(src: &[u8], dst: &mut [u8]) -> Result<usize, Error> {
    crate::zone!("heavy.decode");
    let hdr = Header::parse(src)?;
    let Format::Heavy(codebook) = hdr.format else {
        return Err(Error::InvalidFlags(hdr.format.flags()));
    };
    decode_scalar_with_header(src, dst, hdr, codebook)
}

pub(crate) fn decode_scalar_with_header(
    src: &[u8],
    dst: &mut [u8],
    hdr: Header,
    codebook: HeavyCodebook,
) -> Result<usize, Error> {
    let n = hdr.uncompressed_len_usize()?;
    if dst.len() < n {
        return Err(Error::OutputBufferTooSmall {
            needed: n,
            available: dst.len(),
        });
    }

    if hdr.uncompressed_len <= HEAVY_SMALL_LIM {
        let needed = HEADER_SIZE + n;
        if src.len() < needed {
            return Err(Error::InputTooShort {
                needed,
                actual: src.len(),
            });
        }
        if src.len() > needed {
            return Err(Error::TrailingInput {
                consumed: needed,
                total: src.len(),
            });
        }
        dst[..n].copy_from_slice(&src[HEADER_SIZE..needed]);
        return Ok(n);
    }

    let cb = codebook_for(codebook);
    let dst = &mut dst[..n];
    let out_lim = n - LITERAL_SUFFIX_MIN;

    let mut pos = HEADER_SIZE;
    let mut out = 0usize;
    let mut repeat: Option<usize> = None;

    while out < n {
        crate::zone!("heavy.decode.block");
        if src.len() - pos < BLOCK_HEADER_SIZE {
            return Err(Error::InputTooShort {
                needed: pos + BLOCK_HEADER_SIZE,
                actual: src.len(),
            });
        }
        let tok_cnt = read_u24_le(src, pos);
        let off_cnt = read_u24_le(src, pos + 3);
        let lit_cnt = read_u24_le(src, pos + 6);
        let payload_start = pos + BLOCK_HEADER_SIZE;
        let payload_total = tok_cnt + off_cnt + lit_cnt;
        if payload_total > src.len() - payload_start {
            return Err(Error::InputTooShort {
                needed: payload_start + payload_total,
                actual: src.len(),
            });
        }

        let cmds = &src[payload_start..payload_start + tok_cnt];
        let offs = &src[payload_start + tok_cnt..payload_start + tok_cnt + off_cnt];
        let lits = &src[payload_start + tok_cnt + off_cnt..payload_start + payload_total];

        let mut op = 0usize;
        let mut lp = 0usize;

        for &cmd in cmds {
            let entry = cb[cmd as usize];
            let lit = entry.lit as usize;
            let len = entry.len as usize;
            let ob = entry.kind.offset_bytes();

            if lit > lits.len() - lp || ob > offs.len() - op {
                return Err(Error::Corrupt(CorruptKind::InvalidBlockCounts));
            }
            if out > out_lim || lit + len > out_lim - out {
                return Err(Error::Corrupt(CorruptKind::TokenPastSuffixBoundary));
            }

            if lit > 0 {
                dst[out..out + lit].copy_from_slice(&lits[lp..lp + lit]);
                lp += lit;
                out += lit;
            }

            if ob > 0 {
                let mut v = 0usize;
                for i in 0..ob {
                    v |= (offs[op + i] as usize) << (8 * i);
                }
                op += ob;
                repeat = Some(MIN_DIS + v);
            }

            if len > 0 {
                let dist = repeat.ok_or(Error::Corrupt(CorruptKind::UninitializedRepeat))?;
                if dist > out {
                    return Err(Error::Corrupt(CorruptKind::DistanceOutOfBounds));
                }
                copy_match_overlap(dst, out, dist, len);
                out += len;
            }
        }

        if op != offs.len() {
            return Err(Error::Corrupt(CorruptKind::UnusedBlockBytes));
        }

        let trailing = lits.len() - lp;
        if trailing > n - out {
            return Err(Error::Corrupt(CorruptKind::OutputSizeMismatch));
        }
        if trailing > 0 {
            dst[out..out + trailing].copy_from_slice(&lits[lp..]);
            out += trailing;
        }

        pos = payload_start + payload_total;
    }

    if pos != src.len() {
        return Err(Error::TrailingInput {
            consumed: pos,
            total: src.len(),
        });
    }
    Ok(n)
}

/// Walk a Heavy stream without writing output bytes to collect shape statistics
/// for profiling attribution (`misa77 inspect`).
pub fn inspect_stream(src: &[u8]) -> Result<HeavyStats, Error> {
    let hdr = Header::parse(src)?;
    let Format::Heavy(codebook) = hdr.format else {
        return Err(Error::InvalidFlags(hdr.format.flags()));
    };
    let n = hdr.uncompressed_len_usize()?;
    if hdr.uncompressed_len <= HEAVY_SMALL_LIM {
        let needed = HEADER_SIZE + n;
        if src.len() < needed {
            return Err(Error::InputTooShort {
                needed,
                actual: src.len(),
            });
        }
        if src.len() > needed {
            return Err(Error::TrailingInput {
                consumed: needed,
                total: src.len(),
            });
        }
        return Ok(HeavyStats {
            codebook: Some(codebook),
            uncompressed_len: n,
            compressed_len: src.len(),
            is_small: true,
            total_trailing_literals: n as u64,
            ..HeavyStats::default()
        });
    }

    let cb = codebook_for(codebook);
    let out_lim = n - LITERAL_SUFFIX_MIN;

    let mut pos = HEADER_SIZE;
    let mut out = 0usize;
    let mut repeat: Option<usize> = None;

    let mut stats = HeavyStats {
        codebook: Some(codebook),
        uncompressed_len: n,
        compressed_len: src.len(),
        is_small: false,
        min_distance: usize::MAX,
        max_distance: 0,
        ..HeavyStats::default()
    };

    while out < n {
        if src.len() - pos < BLOCK_HEADER_SIZE {
            return Err(Error::InputTooShort {
                needed: pos + BLOCK_HEADER_SIZE,
                actual: src.len(),
            });
        }
        let tok_cnt = read_u24_le(src, pos);
        let off_cnt = read_u24_le(src, pos + 3);
        let lit_cnt = read_u24_le(src, pos + 6);
        let payload_start = pos + BLOCK_HEADER_SIZE;
        let payload_total = tok_cnt + off_cnt + lit_cnt;
        if payload_total > src.len() - payload_start {
            return Err(Error::InputTooShort {
                needed: payload_start + payload_total,
                actual: src.len(),
            });
        }

        let cmds = &src[payload_start..payload_start + tok_cnt];
        let offs = &src[payload_start + tok_cnt..payload_start + tok_cnt + off_cnt];
        let lits = &src[payload_start + tok_cnt + off_cnt..payload_start + payload_total];

        let mut op = 0usize;
        let mut lp = 0usize;

        for &cmd in cmds {
            let entry = cb[cmd as usize];
            let lit = entry.lit as usize;
            let len = entry.len as usize;
            let ob = entry.kind.offset_bytes();

            if lit > lits.len() - lp || ob > offs.len() - op {
                return Err(Error::Corrupt(CorruptKind::InvalidBlockCounts));
            }
            if out > out_lim || lit + len > out_lim - out {
                return Err(Error::Corrupt(CorruptKind::TokenPastSuffixBoundary));
            }

            lp += lit;
            out += lit;

            if ob > 0 {
                let mut v = 0usize;
                for i in 0..ob {
                    v |= (offs[op + i] as usize) << (8 * i);
                }
                op += ob;
                repeat = Some(MIN_DIS + v);
            }

            if len > 0 {
                let dist = repeat.ok_or(Error::Corrupt(CorruptKind::UninitializedRepeat))?;
                if dist > out {
                    return Err(Error::Corrupt(CorruptKind::DistanceOutOfBounds));
                }
                if dist < stats.min_distance {
                    stats.min_distance = dist;
                }
                if dist > stats.max_distance {
                    stats.max_distance = dist;
                }
                out += len;
            }

            stats.tokens += 1;
            if entry.is_big() {
                stats.big_tokens += 1;
            } else {
                stats.small_tokens += 1;
            }
            match entry.kind {
                HeavyKind::L => stats.kind_l += 1,
                HeavyKind::R => stats.kind_r += 1,
                HeavyKind::S => stats.kind_s += 1,
                HeavyKind::N => stats.kind_n += 1,
                HeavyKind::F => stats.kind_f += 1,
            }
            stats.total_cmd_literals += lit as u64;
            stats.total_match_bytes += len as u64;
        }

        if op != offs.len() {
            return Err(Error::Corrupt(CorruptKind::UnusedBlockBytes));
        }

        let trailing = lits.len() - lp;
        if trailing > n - out {
            return Err(Error::Corrupt(CorruptKind::OutputSizeMismatch));
        }
        out += trailing;

        stats.blocks += 1;
        stats.total_trailing_literals += trailing as u64;
        stats.cmd_bytes += tok_cnt;
        stats.off_bytes += off_cnt;
        stats.lit_bytes += lit_cnt;

        pos = payload_start + payload_total;
    }

    if pos != src.len() {
        return Err(Error::TrailingInput {
            consumed: pos,
            total: src.len(),
        });
    }
    if stats.min_distance == usize::MAX {
        stats.min_distance = 0;
    }
    Ok(stats)
}

#[cfg(test)]
mod tests {
    use alloc::{vec, vec::Vec};

    use super::*;
    use crate::{
        codebook::{HeavyEntry, HeavyKind, codebook_for},
        fixtures,
    };

    /// Test-side Heavy stream assembler ported from upstream `tests/roundtrip.cpp`.
    struct HeavyBuilder {
        codebook: HeavyCodebook,
        cb: &'static [HeavyEntry; 256],
        cmd: Vec<u8>,
        off: Vec<u8>,
        lit: Vec<u8>,
        body: Vec<u8>,
        out: Vec<u8>,
        rep: Option<usize>,
        seed: u32,
    }

    impl HeavyBuilder {
        fn new(codebook: HeavyCodebook) -> Self {
            Self {
                codebook,
                cb: codebook_for(codebook),
                cmd: Vec::new(),
                off: Vec::new(),
                lit: Vec::new(),
                body: Vec::new(),
                out: Vec::new(),
                rep: None,
                seed: 12345,
            }
        }

        fn rnd(&mut self) -> u8 {
            self.seed = self.seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            (self.seed >> 24) as u8
        }

        fn literals(&mut self, count: usize) {
            for _ in 0..count {
                let b = self.rnd();
                self.lit.push(b);
                self.out.push(b);
            }
        }

        fn tok(&mut self, kind: HeavyKind, nlit: u32, len: u32, dis: usize) {
            let code = self
                .cb
                .iter()
                .position(|e| e.kind == kind && e.lit == nlit && e.len == len)
                .expect("codebook must contain requested entry");
            self.cmd.push(code as u8);
            self.literals(nlit as usize);
            let ob = kind.offset_bytes();
            if ob > 0 {
                let v = dis - MIN_DIS;
                for i in 0..ob {
                    self.off.push((v >> (8 * i)) as u8);
                }
                self.rep = Some(dis);
            }
            if len > 0 {
                let d = self.rep.expect("repeat must be initialized before R token");
                for _ in 0..len {
                    let b = self.out[self.out.len() - d];
                    self.out.push(b);
                }
            }
        }

        fn end_block(&mut self, trailing: usize) {
            self.literals(trailing);
            for cnt in [self.cmd.len(), self.off.len(), self.lit.len()] {
                self.body.push((cnt & 0xff) as u8);
                self.body.push(((cnt >> 8) & 0xff) as u8);
                self.body.push(((cnt >> 16) & 0xff) as u8);
            }
            self.body.extend_from_slice(&self.cmd);
            self.body.extend_from_slice(&self.off);
            self.body.extend_from_slice(&self.lit);
            self.cmd.clear();
            self.off.clear();
            self.lit.clear();
        }

        fn stream(&self) -> Vec<u8> {
            let hdr = Header {
                uncompressed_len: self.out.len() as u64,
                format: Format::Heavy(self.codebook),
            };
            let mut s = Vec::with_capacity(HEADER_SIZE + self.body.len());
            s.extend_from_slice(&hdr.to_bytes());
            s.extend_from_slice(&self.body);
            s
        }
    }

    #[test]
    fn decode_worked_ramp256_l6_example() {
        let stream = fixtures::worked_ramp256_l6_raw();
        let expected = fixtures::ramp256();
        assert_eq!(stream.len(), 119);
        let mut dst = vec![0u8; expected.len()];
        assert_eq!(decode_into(&stream, &mut dst), Ok(256));
        assert_eq!(dst, expected);

        let stats = inspect_stream(&stream).unwrap();
        assert_eq!(stats.codebook, Some(HeavyCodebook::S));
        assert_eq!(stats.blocks, 1);
        assert_eq!(stats.tokens, 4);
        assert_eq!(stats.big_tokens, 2);
        assert_eq!(stats.small_tokens, 2);
        assert_eq!(stats.kind_l, 1);
        assert_eq!(stats.kind_s, 1);
        assert_eq!(stats.kind_r, 2);
        assert_eq!(stats.total_cmd_literals, 65);
        assert_eq!(stats.total_trailing_literals, 32);
        assert_eq!(stats.total_match_bytes, 159);
        assert_eq!(stats.min_distance, 64);
        assert_eq!(stats.max_distance, 64);
    }

    #[test]
    fn decode_small_mode_both_codebooks() {
        for codebook in [HeavyCodebook::A, HeavyCodebook::S] {
            for n in [0usize, 1, 31, 32] {
                let payload: Vec<u8> = (0..n).map(|i| (i as u8).wrapping_mul(7)).collect();
                let hdr = Header {
                    uncompressed_len: n as u64,
                    format: Format::Heavy(codebook),
                };
                let mut stream = Vec::with_capacity(HEADER_SIZE + n);
                stream.extend_from_slice(&hdr.to_bytes());
                stream.extend_from_slice(&payload);
                let mut dst = vec![0xAAu8; n];
                assert_eq!(decode_into(&stream, &mut dst), Ok(n));
                assert_eq!(dst, payload);
            }
        }
    }

    #[test]
    fn decode_handbuilt_heavy_streams_from_upstream_roundtrip() {
        for codebook in [HeavyCodebook::A, HeavyCodebook::S] {
            // literal-only block
            {
                let mut b = HeavyBuilder::new(codebook);
                b.end_block(100);
                let s = b.stream();
                let mut dst = vec![0u8; b.out.len()];
                assert_eq!(decode_into(&s, &mut dst), Ok(b.out.len()));
                assert_eq!(dst, b.out);
            }

            // one-block: all kinds, big literal, long overlapping repeat, exact 32B trailing
            {
                let mut b = HeavyBuilder::new(codebook);
                b.tok(HeavyKind::L, 64, 0, 0);
                b.tok(HeavyKind::N, 0, 10, 40);
                b.tok(HeavyKind::S, 0, 5, MIN_DIS);
                b.tok(HeavyKind::R, 0, 16, 0);
                b.tok(HeavyKind::L, 4, 0, 0);
                b.tok(HeavyKind::N, 1, 5, 60);
                b.tok(HeavyKind::R, 0, 64, 0);
                b.tok(HeavyKind::L, 32_768, 0, 0);
                b.tok(HeavyKind::N, 0, 32, 30_000);
                b.tok(HeavyKind::S, 0, 4, 288);
                if codebook == HeavyCodebook::A {
                    b.tok(HeavyKind::F, 0, 6, 32_000);
                }
                b.tok(HeavyKind::R, 0, 65_536, 0);
                b.end_block(LITERAL_SUFFIX_MIN);

                let s = b.stream();
                let mut dst = vec![0u8; b.out.len()];
                assert_eq!(decode_into(&s, &mut dst), Ok(b.out.len()));
                assert_eq!(dst, b.out);
            }

            // three-blocks: repeat distance carries across blocks; middle block has 0 trailing literals
            {
                let mut b = HeavyBuilder::new(codebook);
                b.tok(HeavyKind::L, 64, 0, 0);
                b.tok(HeavyKind::N, 0, 10, 40);
                b.end_block(3);
                b.tok(HeavyKind::R, 0, 16, 0);
                b.tok(HeavyKind::N, 1, 5, 50);
                b.end_block(0);
                b.tok(HeavyKind::L, 2, 0, 0);
                b.tok(HeavyKind::R, 0, 32, 0);
                b.end_block(33);

                let s = b.stream();
                let mut dst = vec![0u8; b.out.len()];
                assert_eq!(decode_into(&s, &mut dst), Ok(b.out.len()));
                assert_eq!(dst, b.out);
            }
        }
    }

    #[test]
    fn decode_table_a_far_offset_beyond_encoder_window() {
        // Level-6 encoder searches up to 1 MiB (1_048_576), but Table A format supports
        // 3-byte offsets up to (1 << 24) + 32 = 16_777_248. Exercise dist = 1_200_000.
        let mut b = HeavyBuilder::new(HeavyCodebook::A);
        // Emit > 1.2 MiB of history using 32 KiB literal tokens across two blocks.
        for _ in 0..20 {
            b.tok(HeavyKind::L, 32_768, 0, 0);
        }
        b.end_block(0);
        for _ in 0..17 {
            b.tok(HeavyKind::L, 32_768, 0, 0);
        }
        // Now out.len() = 37 * 32768 = 1_212_416 > 1_200_000.
        b.tok(HeavyKind::F, 0, 32, 1_200_000);
        b.tok(HeavyKind::R, 0, 128, 0);
        b.end_block(LITERAL_SUFFIX_MIN);

        let s = b.stream();
        let mut dst = vec![0u8; b.out.len()];
        assert_eq!(decode_into(&s, &mut dst), Ok(b.out.len()));
        assert_eq!(dst, b.out);
    }

    #[test]
    fn reject_malformed_heavy_streams() {
        // R token before any S/N/F initializes repeat distance
        {
            let mut s = Vec::new();
            s.extend_from_slice(
                &Header {
                    uncompressed_len: 100,
                    format: Format::Heavy(HeavyCodebook::S),
                }
                .to_bytes(),
            );
            // Block: 2 cmds [L(32,0)=5, R(0,16)=16], 0 offs, 84 lits
            s.extend_from_slice(&[2, 0, 0, 0, 0, 0, 84, 0, 0]);
            s.extend_from_slice(&[5, 16]);
            s.resize(s.len() + 84, 0x11);
            assert_eq!(
                decode_into(&s, &mut [0u8; 100]),
                Err(Error::Corrupt(CorruptKind::UninitializedRepeat))
            );
        }

        // Distance > out
        {
            let mut s = fixtures::worked_ramp256_l6_raw();
            // Offset byte is at 8 (hdr) + 9 (blk hdr) + 4 (cmds) = 21.
            // At command 1 (af: S(1,15)), out = 65; set offset = 100 => dist = 133 > 65.
            s[21] = 100;
            assert_eq!(
                decode_into(&s, &mut [0u8; 256]),
                Err(Error::Corrupt(CorruptKind::DistanceOutOfBounds))
            );
        }

        // Token ending past n - 32 (suffix boundary)
        {
            let mut b = HeavyBuilder::new(HeavyCodebook::S);
            b.tok(HeavyKind::L, 64, 0, 0);
            b.end_block(31); // Only 31 trailing literals, so L(64) ends at n - 31 > n - 32!
            let s = b.stream();
            assert_eq!(
                decode_into(&s, &mut vec![0u8; b.out.len()]),
                Err(Error::Corrupt(CorruptKind::TokenPastSuffixBoundary))
            );
        }

        // Unused offset bytes in block
        {
            let mut s = Vec::new();
            s.extend_from_slice(
                &Header {
                    uncompressed_len: 64,
                    format: Format::Heavy(HeavyCodebook::S),
                }
                .to_bytes(),
            );
            // 0 cmds, 1 unused offset byte, 64 lits
            s.extend_from_slice(&[0, 0, 0, 1, 0, 0, 64, 0, 0]);
            s.push(0x00);
            s.resize(s.len() + 64, 0x22);
            assert_eq!(
                decode_into(&s, &mut [0u8; 64]),
                Err(Error::Corrupt(CorruptKind::UnusedBlockBytes))
            );
        }

        // Trailing input bytes after valid multi-block stream
        {
            let mut s = fixtures::worked_ramp256_l6_raw();
            s.push(0x99);
            assert_eq!(
                decode_into(&s, &mut [0u8; 256]),
                Err(Error::TrailingInput {
                    consumed: 119,
                    total: 120
                })
            );
        }

        // Trailing input bytes in small mode
        {
            let mut s = Vec::new();
            s.extend_from_slice(
                &Header {
                    uncompressed_len: 4,
                    format: Format::Heavy(HeavyCodebook::A),
                }
                .to_bytes(),
            );
            s.extend_from_slice(b"abcde");
            assert_eq!(
                decode_into(&s, &mut [0u8; 4]),
                Err(Error::TrailingInput {
                    consumed: 12,
                    total: 13
                })
            );
        }

        // Output buffer too small
        {
            let s = fixtures::worked_ramp256_l6_raw();
            assert_eq!(
                decode_into(&s, &mut [0u8; 255]),
                Err(Error::OutputBufferTooSmall {
                    needed: 256,
                    available: 255
                })
            );
        }
    }

    fn assert_fast_matches_scalar(stream: &[u8], dst_len: usize) {
        let mut dst_fast = vec![0xA5u8; dst_len];
        let mut dst_scalar = vec![0xA5u8; dst_len];
        let r_fast = decode_fast(stream, &mut dst_fast);
        let r_scalar = decode_scalar(stream, &mut dst_scalar);
        assert_eq!(
            r_fast.is_ok(),
            r_scalar.is_ok(),
            "accept/reject mismatch: fast={r_fast:?} scalar={r_scalar:?}"
        );
        if let (Ok(nf), Ok(ns)) = (r_fast, r_scalar) {
            assert_eq!(nf, ns);
            assert_eq!(dst_fast[..nf], dst_scalar[..ns]);
        }
    }

    #[test]
    fn fast_matches_scalar_on_batches_overlapping_and_mutations() {
        // Worked ramp256 L6 stream
        let ramp = fixtures::worked_ramp256_l6_raw();
        assert_fast_matches_scalar(&ramp, 256);

        // Multi-block stream exercising small batches, big L/R tokens, overlapping matches
        // (len > dis at dis=33 and dis=64), small L tokens after repeat init, and exact 32B tail.
        for codebook in [HeavyCodebook::A, HeavyCodebook::S] {
            let mut b = HeavyBuilder::new(codebook);
            // Block 1: starts with L before repeat init (exercises exact step), then S/N/R batches + big R(64), R(128)
            b.tok(HeavyKind::L, 64, 0, 0);
            b.tok(HeavyKind::S, 0, 5, MIN_DIS);
            for i in 0..40 {
                b.tok(HeavyKind::R, 1, 5, 0);
                b.tok(HeavyKind::S, 0, 7, MIN_DIS + (i % 20));
                if i % 5 == 0 {
                    b.tok(HeavyKind::L, 4, 0, 0);
                }
                if i % 7 == 0 {
                    b.tok(HeavyKind::R, 0, 64, 0);
                }
                if i % 11 == 0 {
                    b.tok(HeavyKind::N, 2, 10, 40 + i * 3);
                }
            }
            // Long overlapping repeat at dis = 33 (len = 256 > 33)
            b.tok(HeavyKind::S, 0, 4, MIN_DIS);
            b.tok(HeavyKind::R, 0, 256, 0);
            b.end_block(5);

            // Block 2: starts immediately with R (repeat carried across blocks!), plus big L and big R
            b.tok(HeavyKind::R, 0, 32, 0);
            b.tok(HeavyKind::L, 128, 0, 0);
            if codebook == HeavyCodebook::A {
                b.tok(HeavyKind::F, 0, 16, 512);
            } else {
                b.tok(HeavyKind::N, 0, 16, 512);
            }
            for _ in 0..30 {
                b.tok(HeavyKind::R, 2, 6, 0);
                b.tok(HeavyKind::N, 1, 7, 100);
            }
            b.tok(HeavyKind::R, 0, 1024, 0);
            b.end_block(LITERAL_SUFFIX_MIN);

            let s = b.stream();
            let n = b.out.len();
            // Exact-sized dst buffer (zero extra slack).
            assert_fast_matches_scalar(&s, n);

            // Mutation & truncation fuzzing (ported from upstream tests/roundtrip.cpp check_heavy)
            let mut seed = 987_654_321u32 ^ (n as u32);
            let mut rnd = || -> usize {
                seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                (seed >> 8) as usize
            };
            for trial in 0..500 {
                let mut m = s.clone();
                if trial % 4 == 3 && !m.is_empty() {
                    let cut = rnd() % m.len();
                    m.truncate(cut);
                }
                if !m.is_empty() {
                    let flips = 1 + (rnd() % 3);
                    for _ in 0..flips {
                        let pos = if rnd() & 1 != 0 {
                            rnd() % m.len().min(64)
                        } else {
                            rnd() % m.len()
                        };
                        m[pos] = (rnd() & 0xff) as u8;
                    }
                }
                assert_fast_matches_scalar(&m, n);
            }
        }
    }

    #[test]
    fn fast_batch_transitions_and_big_tokens_match_scalar() {
        for codebook in [HeavyCodebook::A, HeavyCodebook::S] {
            let mut b = HeavyBuilder::new(codebook);
            // Seed history > 256 bytes and initialize repeat distance.
            b.tok(HeavyKind::L, 256, 0, 0);
            b.tok(HeavyKind::S, 0, 16, 64);

            // Hit big tokens (R 64/128/256 and L 32/64/128/256) at every slot 0..4 of a batch,
            // covering overlapping (dis < 64, dis < 128) and non-overlapping (dis >= 64, dis >= 128).
            let big_cases: &[(HeavyKind, u32, u32, usize)] = &[
                (HeavyKind::R, 0, 64, 33),
                (HeavyKind::R, 0, 64, 63),
                (HeavyKind::R, 0, 64, 64),
                (HeavyKind::R, 0, 64, 128),
                (HeavyKind::R, 0, 128, 33),
                (HeavyKind::R, 0, 128, 127),
                (HeavyKind::R, 0, 128, 128),
                (HeavyKind::R, 0, 128, 256),
                (HeavyKind::R, 0, 256, 33),
                (HeavyKind::R, 0, 256, 256),
                (HeavyKind::L, 32, 0, 0),
                (HeavyKind::L, 64, 0, 0),
                (HeavyKind::L, 128, 0, 0),
                (HeavyKind::L, 256, 0, 0),
            ];
            for (idx, &(kind, lit, len, dis)) in big_cases.iter().enumerate() {
                // Emit `idx % 4` small tokens before the big token so every batch slot 0..4 is hit.
                if kind == HeavyKind::R {
                    b.tok(HeavyKind::S, 0, 5, dis);
                }
                for _ in 0..(idx % 4) {
                    b.tok(HeavyKind::R, 1, 5, 0);
                }
                b.tok(kind, lit, len, 0);
            }
            // Add enough small tokens to cross into both the 1-token fast tail and exact step tail.
            for i in 0..20 {
                b.tok(HeavyKind::S, 1, 6, MIN_DIS + (i % 16));
            }
            b.end_block(LITERAL_SUFFIX_MIN);

            let s = b.stream();
            let n = b.out.len();
            assert_fast_matches_scalar(&s, n);

            // Corrupt offsets across the entire offset stream (hitting DistanceOutOfBounds in batch slots).
            let tok_cnt = read_u24_le(&s, HEADER_SIZE);
            let off_cnt = read_u24_le(&s, HEADER_SIZE + 3);
            let off_start = HEADER_SIZE + BLOCK_HEADER_SIZE + tok_cnt;
            for i in (0..off_cnt).step_by(3) {
                let mut m = s.clone();
                m[off_start + i] = 0xFF;
                assert_fast_matches_scalar(&m, n);
            }
        }
    }
}
