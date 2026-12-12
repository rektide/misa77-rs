//! Light format decoder (safe fast path, exact scalar semantic oracle, and stream inspection).
//!
//! # Upstream Compatibility
//!
//! Wire-compatible with upstream `light_safe_dimpl` and `light_safe_kernels` (`8abad1d`),
//! with intentional safety and strictness divergences:
//! - Replaces raw-pointer over-reads and x86-64/AArch64 `.S` assembly kernels with
//!   `#![forbid(unsafe_code)]` fixed-window slicing: an 8-sequence short-literal loop
//!   (`MAIN_SEQS = 8`) backed by a 256-byte `FAST_STEP` validation/advance LUT, an
//!   adaptive 8-sequence inline extended-literal loop (`EXT_SEQS = 8`, `lit_len <= 32`),
//!   a 4-sequence prefix/tail loop, and a permanent [`decode_scalar`] semantic oracle.
//! - Strictly rejects out-of-range match codes (`raw_match` outside `1..=29`),
//!   non-converging cursors (`front != back`), and trailing input bytes in small mode
//!   (`Error::TrailingInput`).

use crate::{
    copy::copy_match_non_overlapping,
    error::{CorruptKind, Error},
    wire::{Format, HEADER_SIZE, Header, LIGHT_SMALL_LIM},
};

/// Minimum distance encoded by light offset `0`.
pub const MIN_DIS: usize = 33;
/// Maximum distance encoded by light offset `65535`.
pub const MAX_DIS: usize = 65_568;
/// Minimum match length (`low5 = 1`).
pub const MIN_MATCH_LEN: usize = 4;
/// Maximum match length (`low5 = 29`).
pub const MAX_MATCH_LEN: usize = 32;
/// Minimum raw trailing literal suffix length.
pub const LITERAL_SUFFIX_MIN: usize = 32;

const DEC_LITERAL_COPY: usize = 16;
const VECTOR_WIDTH: usize = 32;
// Inline extended literals (`raw_lit == 7` with single extra byte `ext <= 25`)
// produce up to `7 + 25 = 32` literals and consume up to `4` control bytes.
const INLINE_EXT_MAX: usize = VECTOR_WIDTH - 7; // 25
const INLINE_SEQ_CTRL: usize = 4;
const INLINE_SEQ_LIT: usize = VECTOR_WIDTH; // 32
const INLINE_SEQ_OUT: usize = INLINE_SEQ_LIT + MAX_MATCH_LEN; // 64

const GROUP_SEQS: usize = 4;
const GROUP_CTRL: usize = GROUP_SEQS * INLINE_SEQ_CTRL; // 16
const GROUP_MAX_LIT: usize = GROUP_SEQS * INLINE_SEQ_LIT; // 128
const GROUP_LIT_WIN: usize = GROUP_MAX_LIT + VECTOR_WIDTH; // 160
const GROUP_MAX_OUT: usize = GROUP_SEQS * INLINE_SEQ_OUT; // 256
const GROUP_MIN_SRC: usize = GROUP_CTRL + GROUP_MAX_LIT + VECTOR_WIDTH; // 176

// Loop A: 8-sequence pure short-literal (`raw_lit < 7`) main loop.
// `FAST_STEP` guarantees `step <= 38` on the fast path, while `raw_lit = token >> 5`
// has KnownBits `<= 7`. Sizing `MAIN_MAX_OUT` to `7 * 38 + 7 + 32` lets LLVM prove
// every inner slice access is in bounds with zero panicking checks.
const MAIN_SEQS: usize = 8;
const MAIN_CTRL: usize = MAIN_SEQS * 3; // 24
const MAIN_MAX_LIT: usize = MAIN_SEQS * 7; // 56
const MAIN_MAX_OUT: usize = (MAIN_SEQS - 1) * 38 + 7 + VECTOR_WIDTH; // 305
const MAIN_MIN_SRC: usize = MAIN_CTRL + MAIN_MAX_LIT + DEC_LITERAL_COPY; // 96
const MAIN_DST_WIN: usize = MAX_DIS + MAIN_MAX_OUT; // 65_873

// Loop B: 8-sequence extended-literal (`lit_len <= 32`) main loop.
const EXT_SEQS: usize = 8;
const EXT_CTRL: usize = EXT_SEQS * INLINE_SEQ_CTRL; // 32
const EXT_MAX_LIT: usize = EXT_SEQS * INLINE_SEQ_LIT; // 256
const EXT_LIT_WIN: usize = EXT_MAX_LIT + VECTOR_WIDTH; // 288
const EXT_MAX_OUT: usize = EXT_SEQS * INLINE_SEQ_OUT; // 512
const EXT_MIN_SRC: usize = EXT_CTRL + EXT_MAX_LIT + VECTOR_WIDTH; // 320
const EXT_DST_WIN: usize = MAX_DIS + EXT_MAX_OUT; // 66_080

const FAST_STEP_MAX: u8 = 6 + MAX_MATCH_LEN as u8; // 38
const FAST_STEP_SLOW: u8 = 0xFF;

/// Single-lookup fast-path validator and combined output advance (`raw_lit + match_len`).
///
/// Entry `token` is `raw_lit + match_len` (`4..=38`) iff `raw_lit < 7` (`token < 0xE0`)
/// and `raw_match in 1..=29`, or `FAST_STEP_SLOW` (`0xFF`) otherwise.
/// Checking `step > FAST_STEP_MAX` validates both conditions in a single branch,
/// exposes `step <= 38` to LLVM range analysis for bounds-check elimination, and
/// collapses the loop-carried `op` update to a single 1-cycle `op += step` add.
static FAST_STEP: [u8; 256] = {
    let mut table = [FAST_STEP_SLOW; 256];
    let mut t = 0usize;
    while t < 256 {
        let raw_lit = t >> 5;
        let raw_match = t & 0x1F;
        if raw_lit < 7 && raw_match >= 1 && raw_match <= (MAX_MATCH_LEN - MIN_MATCH_LEN + 1) {
            table[t] = (raw_lit + raw_match + (MIN_MATCH_LEN - 1)) as u8;
        }
        t += 1;
    }
    table
};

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

/// Non-timed structural statistics for a valid Light stream (`misa77 inspect`).
#[derive(Copy, Clone, Debug, Default, Eq, PartialEq)]
pub struct LightStats {
    /// Declared uncompressed payload length in bytes.
    pub uncompressed_len: usize,
    /// Total raw compressed stream length in bytes (including the 8-byte header).
    pub compressed_len: usize,
    /// True when `uncompressed_len <= LIGHT_SMALL_LIM` (raw stored without sequences).
    pub is_small: bool,
    /// Trailing raw literal suffix length in bytes (`>= 32` for non-small streams).
    pub suffix_len: usize,
    /// Total number of `(literals, match)` sequences decoded before the suffix.
    pub sequences: u64,
    /// Number of sequences whose literal run used extended varint bytes (`raw_lit == 7`).
    pub extended_literal_sequences: u64,
    /// Total literal bytes emitted across all sequences (excluding `suffix_len`).
    pub total_seq_literals: u64,
    /// Total match bytes copied across all sequences.
    pub total_match_bytes: u64,
    /// Minimum match distance observed (`0` if no sequences were present).
    pub min_distance: usize,
    /// Maximum match distance observed (`0` if no sequences were present).
    pub max_distance: usize,
    /// Total bytes consumed by forward control tokens and extended-literal varints.
    pub control_bytes: usize,
    /// Total bytes stored in the reverse literal stream (excluding `suffix_len`).
    pub literal_bytes: usize,
}

/// Decode a complete Light stream (`flags = 0x00`) into `dst`, returning the
/// exact number of bytes written (`header.uncompressed_len`).
///
/// Zero heap allocation (`#![no_std]` compatible).
///
/// # Upstream Compatibility
///
/// Wire-compatible with upstream `light_safe_dimpl` (`8abad1d`), while strictly
/// rejecting out-of-range match codes (`0`, `30`, `31`), cursor non-convergence,
/// and small-mode trailing bytes.
pub fn decode_into(src: &[u8], dst: &mut [u8]) -> Result<usize, Error> {
    decode_fast(src, dst)
}

#[inline(always)]
fn copy16(src: &[u8], s_off: usize, dst: &mut [u8], d_off: usize) {
    let chunk: [u8; 16] = src[s_off..s_off + 16].try_into().unwrap();
    dst[d_off..d_off + 16].copy_from_slice(&chunk);
}

#[inline(always)]
fn copy32(src: &[u8], s_off: usize, dst: &mut [u8], d_off: usize) {
    let chunk: [u8; 32] = src[s_off..s_off + 32].try_into().unwrap();
    dst[d_off..d_off + 32].copy_from_slice(&chunk);
}

#[inline(always)]
fn copy_match32(dst: &mut [u8], out: usize, dist: usize) {
    let src_start = out - dist;
    let chunk: [u8; 32] = dst[src_start..src_start + 32].try_into().unwrap();
    dst[out..out + 32].copy_from_slice(&chunk);
}

#[inline(always)]
fn copy_literals_fast(src: &[u8], back: usize, dst: &mut [u8], out: usize, lit_len: usize) {
    if lit_len <= DEC_LITERAL_COPY {
        copy16(src, back, dst, out);
    } else if lit_len <= VECTOR_WIDTH {
        copy32(src, back, dst, out);
    } else {
        dst[out..out + lit_len].copy_from_slice(&src[back..back + lit_len]);
    }
}

#[inline(always)]
fn guarded_step(
    src: &[u8],
    dst: &mut [u8],
    front: &mut usize,
    back: &mut usize,
    out: &mut usize,
    loop_limit: usize,
) -> Result<(), Error> {
    if *back - *front < 3 {
        return Err(Error::Corrupt(CorruptKind::CursorOverlap));
    }
    let token = src[*front];
    let raw_lit = (token >> 5) as usize;
    let rm1 = (token & 0x1F).wrapping_sub(1);
    if rm1 >= (MAX_MATCH_LEN - MIN_MATCH_LEN + 1) as u8 {
        return Err(Error::Corrupt(CorruptKind::InvalidMatchLength));
    }
    let match_len = rm1 as usize + MIN_MATCH_LEN;
    let offset = u16::from_le_bytes([src[*front + 1], src[*front + 2]]) as usize;
    let dist = MIN_DIS + offset;
    *front += 3;

    let mut lit_len = raw_lit;
    if raw_lit == 7 {
        loop {
            if *front >= *back {
                return Err(Error::Corrupt(CorruptKind::CursorOverlap));
            }
            let ext = src[*front] as usize;
            *front += 1;
            lit_len = lit_len
                .checked_add(ext)
                .ok_or(Error::Corrupt(CorruptKind::CursorOverlap))?;
            if ext < 255 {
                break;
            }
        }
    }

    if lit_len > *back - *front {
        return Err(Error::Corrupt(CorruptKind::CursorOverlap));
    }

    let after_lit = out
        .checked_add(lit_len)
        .ok_or(Error::Corrupt(CorruptKind::TokenPastSuffixBoundary))?;
    let after_match = after_lit
        .checked_add(match_len)
        .ok_or(Error::Corrupt(CorruptKind::TokenPastSuffixBoundary))?;
    if after_match > loop_limit {
        return Err(Error::Corrupt(CorruptKind::TokenPastSuffixBoundary));
    }

    *back -= lit_len;
    copy_literals_fast(src, *back, dst, *out, lit_len);
    *out = after_lit;

    if dist > *out {
        return Err(Error::Corrupt(CorruptKind::DistanceOutOfBounds));
    }
    copy_match32(dst, *out, dist);
    *out = after_match;
    Ok(())
}

#[inline(always)]
fn copy_literals_with<K: CopyKernel>(
    src: &[u8],
    back: usize,
    dst: &mut [u8],
    out: usize,
    lit_len: usize,
    kernel: K,
) {
    if lit_len <= DEC_LITERAL_COPY {
        kernel.copy16(
            src[back..back + DEC_LITERAL_COPY].try_into().unwrap(),
            (&mut dst[out..out + DEC_LITERAL_COPY]).try_into().unwrap(),
        );
    } else if lit_len <= VECTOR_WIDTH {
        kernel.copy32(
            src[back..back + VECTOR_WIDTH].try_into().unwrap(),
            (&mut dst[out..out + VECTOR_WIDTH]).try_into().unwrap(),
        );
    } else {
        dst[out..out + lit_len].copy_from_slice(&src[back..back + lit_len]);
    }
}

#[inline(always)]
fn guarded_step_with<K: CopyKernel>(
    src: &[u8],
    dst: &mut [u8],
    front: &mut usize,
    back: &mut usize,
    out: &mut usize,
    loop_limit: usize,
    kernel: K,
) -> Result<(), Error> {
    if *back - *front < 3 {
        return Err(Error::Corrupt(CorruptKind::CursorOverlap));
    }
    let token = src[*front];
    let raw_lit = (token >> 5) as usize;
    let rm1 = (token & 0x1F).wrapping_sub(1);
    if rm1 >= (MAX_MATCH_LEN - MIN_MATCH_LEN + 1) as u8 {
        return Err(Error::Corrupt(CorruptKind::InvalidMatchLength));
    }
    let match_len = rm1 as usize + MIN_MATCH_LEN;
    let offset = u16::from_le_bytes([src[*front + 1], src[*front + 2]]) as usize;
    let dist = MIN_DIS + offset;
    *front += 3;

    let mut lit_len = raw_lit;
    if raw_lit == 7 {
        loop {
            if *front >= *back {
                return Err(Error::Corrupt(CorruptKind::CursorOverlap));
            }
            let ext = src[*front] as usize;
            *front += 1;
            lit_len = lit_len
                .checked_add(ext)
                .ok_or(Error::Corrupt(CorruptKind::CursorOverlap))?;
            if ext < 255 {
                break;
            }
        }
    }

    if lit_len > *back - *front {
        return Err(Error::Corrupt(CorruptKind::CursorOverlap));
    }

    let after_lit = out
        .checked_add(lit_len)
        .ok_or(Error::Corrupt(CorruptKind::TokenPastSuffixBoundary))?;
    let after_match = after_lit
        .checked_add(match_len)
        .ok_or(Error::Corrupt(CorruptKind::TokenPastSuffixBoundary))?;
    if after_match > loop_limit {
        return Err(Error::Corrupt(CorruptKind::TokenPastSuffixBoundary));
    }

    *back -= lit_len;
    copy_literals_with(src, *back, dst, *out, lit_len, kernel);
    *out = after_lit;

    if dist > *out {
        return Err(Error::Corrupt(CorruptKind::DistanceOutOfBounds));
    }
    kernel.copy32_within(dst, *out - dist, *out);
    *out = after_match;
    Ok(())
}

#[cold]
#[inline(never)]
fn decode_slow_one_with<K: CopyKernel>(
    src: &[u8],
    dst: &mut [u8],
    front: &mut usize,
    back: &mut usize,
    out: &mut usize,
    loop_limit: usize,
    kernel: K,
) -> Result<(), Error> {
    guarded_step_with(src, dst, front, back, out, loop_limit, kernel)
}

#[derive(Copy, Clone, Eq, PartialEq)]
enum ShortOutcome {
    Done,
    SwitchToExt,
}

#[derive(Copy, Clone, Eq, PartialEq)]
enum ExtOutcome {
    Done,
    BackToShort,
}

#[inline(always)]
fn decode_prefix_group_with<K: CopyKernel>(
    src: &[u8],
    dst: &mut [u8],
    front: &mut usize,
    back: &mut usize,
    out: &mut usize,
    loop_limit: usize,
    kernel: K,
) -> Result<(), Error> {
    loop {
        if *out >= MAX_DIS || *front > *back || *back + VECTOR_WIDTH > src.len() {
            return Ok(());
        }
        let hit_slow = {
            let dst_prefix: &mut [u8; MAX_DIS + GROUP_MAX_OUT] =
                (&mut dst[..MAX_DIS + GROUP_MAX_OUT]).try_into().unwrap();
            let mut win_src = &src[*front..*back + VECTOR_WIDTH];
            let mut f = *front;
            let mut o = *out;
            let mut hit = false;

            while o < MAX_DIS && win_src.len() >= GROUP_MIN_SRC {
                let ctrl: &[u8; GROUP_CTRL] = win_src[..GROUP_CTRL].try_into().unwrap();
                let lit_win: &[u8; GROUP_LIT_WIN] =
                    win_src[win_src.len() - GROUP_LIT_WIN..].try_into().unwrap();
                let mut cp = 0usize;
                let mut lp = GROUP_MAX_LIT;

                macro_rules! prefix_seq {
                    () => {{
                        let token = ctrl[cp];
                        let dist =
                            MIN_DIS + u16::from_le_bytes([ctrl[cp + 1], ctrl[cp + 2]]) as usize;
                        let rm1 = (token & 0x1F).wrapping_sub(1);
                        if rm1 >= (MAX_MATCH_LEN - MIN_MATCH_LEN + 1) as u8 {
                            win_src = &win_src[cp..win_src.len() - (GROUP_MAX_LIT - lp)];
                            f += cp;
                            hit = true;
                            break;
                        }
                        let match_len = rm1 as usize + MIN_MATCH_LEN;
                        let lit_len = if token < 0xE0 {
                            let raw_lit = (token >> 5) as usize;
                            cp += 3;
                            lp -= raw_lit;
                            kernel.copy16(
                                lit_win[lp..lp + DEC_LITERAL_COPY].try_into().unwrap(),
                                (&mut dst_prefix[o..o + DEC_LITERAL_COPY])
                                    .try_into()
                                    .unwrap(),
                            );
                            raw_lit
                        } else {
                            let ext = ctrl[cp + 3] as usize;
                            if ext > INLINE_EXT_MAX {
                                win_src = &win_src[cp..win_src.len() - (GROUP_MAX_LIT - lp)];
                                f += cp;
                                hit = true;
                                break;
                            }
                            let ll = 7 + ext;
                            cp += 4;
                            lp -= ll;
                            kernel.copy32(
                                lit_win[lp..lp + VECTOR_WIDTH].try_into().unwrap(),
                                (&mut dst_prefix[o..o + VECTOR_WIDTH]).try_into().unwrap(),
                            );
                            ll
                        };
                        let seq_step = lit_len + match_len;
                        let match_o = o + lit_len;
                        if dist > match_o {
                            return Err(Error::Corrupt(CorruptKind::DistanceOutOfBounds));
                        }
                        kernel.copy32_within(dst_prefix, match_o - dist, match_o);
                        o += seq_step;
                    }};
                }

                prefix_seq!();
                prefix_seq!();
                prefix_seq!();
                prefix_seq!();

                win_src = &win_src[cp..win_src.len() - (GROUP_MAX_LIT - lp)];
                f += cp;
            }

            *front = f;
            *back = f + (win_src.len() - VECTOR_WIDTH);
            *out = o;
            hit
        };

        if !hit_slow {
            return Ok(());
        }
        decode_slow_one_with(src, dst, front, back, out, loop_limit, kernel)?;
    }
}

#[inline(always)]
fn decode_main_short_with<K: CopyKernel>(
    src: &[u8],
    dst: &mut [u8],
    front: &mut usize,
    back: &mut usize,
    out: &mut usize,
    loop_limit: usize,
    kernel: K,
) -> Result<ShortOutcome, Error> {
    let can_ext = loop_limit >= EXT_DST_WIN;
    let mut had_recent_ext = false;
    loop {
        if *front > *back || *back + DEC_LITERAL_COPY > src.len() {
            return Ok(ShortOutcome::Done);
        }
        let prev_front = *front;
        let hit = {
            let dst_inner = &mut dst[..loop_limit];
            let Some(out_base_lim) = dst_inner.len().checked_sub(MAIN_DST_WIN) else {
                return Ok(ShortOutcome::Done);
            };
            let mut win_src = &src[*front..*back + DEC_LITERAL_COPY];
            let mut f = *front;
            let mut out_base = *out - MAX_DIS;
            let mut hit = false;

            while out_base <= out_base_lim && win_src.len() >= MAIN_MIN_SRC {
                let ctrl: &[u8; MAIN_CTRL] = win_src[..MAIN_CTRL].try_into().unwrap();
                let mut cur = win_src;
                let dst_win: &mut [u8; MAIN_DST_WIN] =
                    (&mut dst_inner[out_base..out_base + MAIN_DST_WIN])
                        .try_into()
                        .unwrap();

                let mut op = MAX_DIS;

                macro_rules! main_seq {
                    ($k:expr) => {{
                        let token = ctrl[3 * $k];
                        let step = FAST_STEP[token as usize];
                        if step > FAST_STEP_MAX {
                            win_src = &cur[3 * $k..];
                            f += 3 * $k;
                            out_base += op - MAX_DIS;
                            hit = true;
                            break;
                        }
                        let raw_lit = (token >> 5) as usize;
                        let dist = MIN_DIS
                            + u16::from_le_bytes([ctrl[3 * $k + 1], ctrl[3 * $k + 2]]) as usize;
                        cur = &cur[..cur.len() - raw_lit];
                        kernel.copy16(
                            cur[cur.len() - DEC_LITERAL_COPY..].try_into().unwrap(),
                            (&mut dst_win[op..op + DEC_LITERAL_COPY])
                                .try_into()
                                .unwrap(),
                        );
                        let match_op = op + raw_lit;
                        kernel.copy32_within(dst_win, match_op - dist, match_op);
                        op += step as usize;
                    }};
                }

                main_seq!(0);
                main_seq!(1);
                main_seq!(2);
                main_seq!(3);
                main_seq!(4);
                main_seq!(5);
                main_seq!(6);
                main_seq!(7);

                win_src = &cur[MAIN_CTRL..];
                f += MAIN_CTRL;
                out_base += op - MAX_DIS;
            }

            *front = f;
            *back = f + (win_src.len() - DEC_LITERAL_COPY);
            *out = out_base + MAX_DIS;
            hit
        };

        if !hit {
            return Ok(ShortOutcome::Done);
        }

        // If extended literals (`lit_len <= 32`) are arriving densely (fewer than 2
        // full 8-seq groups since the previous non-short token), hand off to the
        // inline-ext-lit main loop. Isolated ext-lits (dickens/xml) and long
        // incompressible runs (mixed1m) stay in this kernel with zero re-dispatch.
        let short_span = *front - prev_front;
        if can_ext
            && had_recent_ext
            && short_span < 2 * MAIN_CTRL
            && *back - *front >= 4
            && src[*front].wrapping_sub(0xE1) < (MAX_MATCH_LEN - MIN_MATCH_LEN + 1) as u8
            && (src[*front + 3] as usize) <= INLINE_EXT_MAX
            && loop_limit.saturating_sub(*out) >= EXT_MAX_OUT
            && *back - *front >= EXT_CTRL + EXT_MAX_LIT
        {
            return Ok(ShortOutcome::SwitchToExt);
        }

        decode_slow_one_with(src, dst, front, back, out, loop_limit, kernel)?;
        had_recent_ext = true;
    }
}

#[inline(always)]
fn decode_main_ext_with<K: CopyKernel>(
    src: &[u8],
    dst: &mut [u8],
    front: &mut usize,
    back: &mut usize,
    out: &mut usize,
    loop_limit: usize,
    kernel: K,
) -> Result<ExtOutcome, Error> {
    loop {
        if *front > *back || *back + VECTOR_WIDTH > src.len() {
            return Ok(ExtOutcome::Done);
        }
        let hit_slow = {
            let dst_inner = &mut dst[..loop_limit];
            let Some(out_base_lim) = dst_inner.len().checked_sub(EXT_DST_WIN) else {
                return Ok(ExtOutcome::Done);
            };
            let mut win_src = &src[*front..*back + VECTOR_WIDTH];
            let mut f = *front;
            let mut out_base = *out - MAX_DIS;
            let mut hit_slow = false;
            let mut back_to_short = false;

            while out_base <= out_base_lim && win_src.len() >= EXT_MIN_SRC {
                let ctrl: &[u8; EXT_CTRL] = win_src[..EXT_CTRL].try_into().unwrap();
                let lit_win: &[u8; EXT_LIT_WIN] =
                    win_src[win_src.len() - EXT_LIT_WIN..].try_into().unwrap();
                let dst_win: &mut [u8; EXT_DST_WIN] =
                    (&mut dst_inner[out_base..out_base + EXT_DST_WIN])
                        .try_into()
                        .unwrap();

                let mut cp = 0usize;
                let mut lp = EXT_MAX_LIT;
                let mut op = MAX_DIS;

                macro_rules! ext_seq {
                    () => {{
                        let token = ctrl[cp];
                        let dist =
                            MIN_DIS + u16::from_le_bytes([ctrl[cp + 1], ctrl[cp + 2]]) as usize;
                        let rm1 = (token & 0x1F).wrapping_sub(1);
                        if rm1 >= (MAX_MATCH_LEN - MIN_MATCH_LEN + 1) as u8 {
                            win_src = &win_src[cp..win_src.len() - (EXT_MAX_LIT - lp)];
                            f += cp;
                            out_base += op - MAX_DIS;
                            hit_slow = true;
                            break;
                        }
                        let match_len = rm1 as usize + MIN_MATCH_LEN;
                        let lit_len = if token < 0xE0 {
                            let raw_lit = (token >> 5) as usize;
                            cp += 3;
                            lp -= raw_lit;
                            kernel.copy16(
                                lit_win[lp..lp + DEC_LITERAL_COPY].try_into().unwrap(),
                                (&mut dst_win[op..op + DEC_LITERAL_COPY])
                                    .try_into()
                                    .unwrap(),
                            );
                            raw_lit
                        } else {
                            let ext = ctrl[cp + 3] as usize;
                            if ext > INLINE_EXT_MAX {
                                win_src = &win_src[cp..win_src.len() - (EXT_MAX_LIT - lp)];
                                f += cp;
                                out_base += op - MAX_DIS;
                                hit_slow = true;
                                break;
                            }
                            let ll = 7 + ext;
                            cp += 4;
                            lp -= ll;
                            kernel.copy32(
                                lit_win[lp..lp + VECTOR_WIDTH].try_into().unwrap(),
                                (&mut dst_win[op..op + VECTOR_WIDTH]).try_into().unwrap(),
                            );
                            ll
                        };
                        let seq_step = lit_len + match_len;
                        let match_op = op + lit_len;
                        kernel.copy32_within(dst_win, match_op - dist, match_op);
                        op += seq_step;
                    }};
                }

                ext_seq!();
                ext_seq!();
                ext_seq!();
                ext_seq!();
                ext_seq!();
                ext_seq!();
                ext_seq!();
                ext_seq!();

                win_src = &win_src[cp..win_src.len() - (EXT_MAX_LIT - lp)];
                f += cp;
                out_base += op - MAX_DIS;

                // If all 8 sequences in the group were short literals, return to Loop A.
                if cp == EXT_SEQS * 3 {
                    back_to_short = true;
                    break;
                }
            }

            *front = f;
            *back = f + (win_src.len() - VECTOR_WIDTH);
            *out = out_base + MAX_DIS;
            if back_to_short {
                return Ok(ExtOutcome::BackToShort);
            }
            hit_slow
        };

        if !hit_slow {
            return Ok(ExtOutcome::Done);
        }
        decode_slow_one_with(src, dst, front, back, out, loop_limit, kernel)?;
    }
}

#[cfg(feature = "simd")]
type DispatchToken = fearless_simd::Level;
#[cfg(not(feature = "simd"))]
type DispatchToken = ();

#[inline(never)]
fn dispatch_prefix_group(
    token: DispatchToken,
    src: &[u8],
    dst: &mut [u8],
    front: &mut usize,
    back: &mut usize,
    out: &mut usize,
    loop_limit: usize,
) -> Result<(), Error> {
    #[cfg(feature = "simd")]
    {
        fearless_simd::dispatch!(token, simd => {
            decode_prefix_group_with(src, dst, front, back, out, loop_limit, SimdCopy(simd))
        })
    }
    #[cfg(not(feature = "simd"))]
    {
        let () = token;
        decode_prefix_group_with(src, dst, front, back, out, loop_limit, ScalarCopy)
    }
}

#[inline(never)]
fn dispatch_main_short(
    token: DispatchToken,
    src: &[u8],
    dst: &mut [u8],
    front: &mut usize,
    back: &mut usize,
    out: &mut usize,
    loop_limit: usize,
) -> Result<ShortOutcome, Error> {
    #[cfg(feature = "simd")]
    {
        fearless_simd::dispatch!(token, simd => {
            decode_main_short_with(src, dst, front, back, out, loop_limit, SimdCopy(simd))
        })
    }
    #[cfg(not(feature = "simd"))]
    {
        let () = token;
        decode_main_short_with(src, dst, front, back, out, loop_limit, ScalarCopy)
    }
}

#[inline(never)]
fn dispatch_main_ext(
    token: DispatchToken,
    src: &[u8],
    dst: &mut [u8],
    front: &mut usize,
    back: &mut usize,
    out: &mut usize,
    loop_limit: usize,
) -> Result<ExtOutcome, Error> {
    #[cfg(feature = "simd")]
    {
        fearless_simd::dispatch!(token, simd => {
            decode_main_ext_with(src, dst, front, back, out, loop_limit, SimdCopy(simd))
        })
    }
    #[cfg(not(feature = "simd"))]
    {
        let () = token;
        decode_main_ext_with(src, dst, front, back, out, loop_limit, ScalarCopy)
    }
}

#[inline(never)]
fn decode_fast_main_loop(
    src: &[u8],
    dst: &mut [u8],
    mut front: usize,
    mut back: usize,
    mut out: usize,
    loop_limit: usize,
) -> Result<(usize, usize, usize), Error> {
    if loop_limit > dst.len() {
        return Ok((front, back, out));
    }

    #[cfg(feature = "simd")]
    let token: DispatchToken = fearless_simd::Level::new();
    #[cfg(not(feature = "simd"))]
    let token: DispatchToken = ();

    // Phase 1: grouped prefix (`out < MAX_DIS`), checking `dist <= out` per sequence.
    if loop_limit >= MAX_DIS + GROUP_MAX_OUT {
        dispatch_prefix_group(
            token,
            src,
            dst,
            &mut front,
            &mut back,
            &mut out,
            loop_limit,
        )?;
    }

    // Bridge any small gap between `prefix_lim` and `MAX_DIS` before entering the unchecked main loop.
    let prefix_end = MAX_DIS.min(loop_limit);
    while front < back && out < prefix_end {
        guarded_step(src, dst, &mut front, &mut back, &mut out, loop_limit)?;
    }

    // Phase 2: adaptive dual main loop (`out >= MAX_DIS`), zero distance checks and
    // zero inner bounds checks. Each hot loop lives in its own `#[inline(never)]`
    // vectorized kernel so LLVM optimizes register allocation and store elimination independently.
    if out < MAX_DIS || loop_limit < MAIN_DST_WIN {
        return Ok((front, back, out));
    }

    loop {
        match dispatch_main_short(
            token,
            src,
            dst,
            &mut front,
            &mut back,
            &mut out,
            loop_limit,
        )? {
            ShortOutcome::Done => break,
            ShortOutcome::SwitchToExt => {}
        }

        match dispatch_main_ext(
            token,
            src,
            dst,
            &mut front,
            &mut back,
            &mut out,
            loop_limit,
        )? {
            ExtOutcome::Done => break,
            ExtOutcome::BackToShort => {}
        }
    }

    Ok((front, back, out))
}
/// Safe fixed-width fast decoder for Light streams (`#![forbid(unsafe_code)]`).
///
/// Uses a 4-sequence grouped prefix (`out < MAX_DIS = 65_568`), an adaptive dual
/// 8-sequence main loop (a fixed-offset short-literal `[u8; 16]` loop paired with
/// an inline extended-literal `lit_len <= 32` `[u8; 32]` loop, runtime AVX2/SIMD-dispatched
/// when `feature = "simd"` is enabled) with zero inner slice bounds checks, and a
/// guarded tail, while preserving exact validation equivalence with [`decode_scalar`].
pub fn decode_fast(src: &[u8], dst: &mut [u8]) -> Result<usize, Error> {
    crate::zone!("light.decode");
    let hdr = Header::parse(src)?;
    if hdr.format != Format::Light {
        return Err(Error::InvalidFlags(hdr.format.flags()));
    }
    decode_fast_with_header(src, dst, hdr)
}

pub(crate) fn decode_fast_with_header(
    src: &[u8],
    dst: &mut [u8],
    hdr: Header,
) -> Result<usize, Error> {
    let n = hdr.uncompressed_len_usize()?;
    if dst.len() < n {
        return Err(Error::OutputBufferTooSmall {
            needed: n,
            available: dst.len(),
        });
    }

    if hdr.uncompressed_len <= LIGHT_SMALL_LIM {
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

    if src.len() < 16 {
        return Err(Error::InputTooShort {
            needed: 16,
            actual: src.len(),
        });
    }

    let suffix_u64 = u64::from_le_bytes([
        src[8], src[9], src[10], src[11], src[12], src[13], src[14], src[15],
    ]);
    let payload_len = (src.len() - 16) as u64;
    if suffix_u64 < LITERAL_SUFFIX_MIN as u64
        || suffix_u64 > hdr.uncompressed_len
        || suffix_u64 > payload_len
    {
        return Err(Error::Corrupt(CorruptKind::InvalidSuffixLength));
    }
    let suffix_len = suffix_u64 as usize;
    let loop_limit = n - suffix_len;
    let dst = &mut dst[..n];

    let mut front = 16usize;
    let mut back = src.len() - suffix_len;
    let mut out = 0usize;

    {
        crate::zone!("light.decode.sequences");
        if back.saturating_sub(front) >= GROUP_CTRL + GROUP_MAX_LIT
            && loop_limit >= GROUP_MAX_OUT
        {
            (front, back, out) =
                decode_fast_main_loop(src, dst, front, back, out, loop_limit)?;
        }

        while front < back {
            guarded_step(src, dst, &mut front, &mut back, &mut out, loop_limit)?;
        }
    }

    if front != back {
        return Err(Error::Corrupt(CorruptKind::CursorOverlap));
    }
    if out != loop_limit {
        return Err(Error::Corrupt(CorruptKind::OutputSizeMismatch));
    }

    {
        crate::zone!("light.decode.suffix");
        dst[loop_limit..n].copy_from_slice(&src[src.len() - suffix_len..]);
    }
    Ok(n)
}

/// Exact scalar semantic oracle for Light decoding.
///
/// Kept permanently as the reference specification for differential testing
/// against [`decode_fast`].
///
/// # Upstream Compatibility
///
/// Matches upstream `light_safe_dimpl` (`8abad1d`) on all valid Light streams;
/// diverges only in strictly rejecting invalid match codes (`0`, `30`, `31`),
/// cursor non-convergence (`front != back`), and small-mode trailing bytes.
pub fn decode_scalar(src: &[u8], dst: &mut [u8]) -> Result<usize, Error> {
    crate::zone!("light.decode");
    let hdr = Header::parse(src)?;
    if hdr.format != Format::Light {
        return Err(Error::InvalidFlags(hdr.format.flags()));
    }
    decode_scalar_with_header(src, dst, hdr)
}

pub(crate) fn decode_scalar_with_header(
    src: &[u8],
    dst: &mut [u8],
    hdr: Header,
) -> Result<usize, Error> {
    let n = hdr.uncompressed_len_usize()?;
    if dst.len() < n {
        return Err(Error::OutputBufferTooSmall {
            needed: n,
            available: dst.len(),
        });
    }

    if hdr.uncompressed_len <= LIGHT_SMALL_LIM {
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

    if src.len() < 16 {
        return Err(Error::InputTooShort {
            needed: 16,
            actual: src.len(),
        });
    }

    let suffix_u64 = u64::from_le_bytes([
        src[8], src[9], src[10], src[11], src[12], src[13], src[14], src[15],
    ]);
    let payload_len = (src.len() - 16) as u64;
    if suffix_u64 < LITERAL_SUFFIX_MIN as u64
        || suffix_u64 > hdr.uncompressed_len
        || suffix_u64 > payload_len
    {
        return Err(Error::Corrupt(CorruptKind::InvalidSuffixLength));
    }
    let suffix_len = suffix_u64 as usize;
    let loop_limit = n - suffix_len;

    let mut front = 16usize;
    let mut back = src.len() - suffix_len;
    let mut out = 0usize;

    {
        crate::zone!("light.decode.sequences");
        while front < back {
            if back - front < 3 {
                return Err(Error::Corrupt(CorruptKind::CursorOverlap));
            }
            let token = src[front];
            let raw_lit = (token >> 5) as usize;
            let raw_match = (token & 0x1F) as usize;
            if raw_match == 0 || raw_match > (MAX_MATCH_LEN - MIN_MATCH_LEN + 1) {
                return Err(Error::Corrupt(CorruptKind::InvalidMatchLength));
            }
            let match_len = raw_match + (MIN_MATCH_LEN - 1);
            let offset = u16::from_le_bytes([src[front + 1], src[front + 2]]) as usize;
            let dist = MIN_DIS + offset;
            front += 3;

            let mut lit_len = raw_lit;
            if raw_lit == 7 {
                loop {
                    if front >= back {
                        return Err(Error::Corrupt(CorruptKind::CursorOverlap));
                    }
                    let ext = src[front] as usize;
                    front += 1;
                    lit_len = lit_len
                        .checked_add(ext)
                        .ok_or(Error::Corrupt(CorruptKind::CursorOverlap))?;
                    if ext < 255 {
                        break;
                    }
                }
            }

            if lit_len > back - front {
                return Err(Error::Corrupt(CorruptKind::CursorOverlap));
            }

            let after_lit = out
                .checked_add(lit_len)
                .ok_or(Error::Corrupt(CorruptKind::TokenPastSuffixBoundary))?;
            let after_match = after_lit
                .checked_add(match_len)
                .ok_or(Error::Corrupt(CorruptKind::TokenPastSuffixBoundary))?;
            if after_match > loop_limit {
                return Err(Error::Corrupt(CorruptKind::TokenPastSuffixBoundary));
            }

            back -= lit_len;
            if lit_len > 0 {
                dst[out..after_lit].copy_from_slice(&src[back..back + lit_len]);
            }
            out = after_lit;

            if dist > out {
                return Err(Error::Corrupt(CorruptKind::DistanceOutOfBounds));
            }
            copy_match_non_overlapping(dst, out, dist, match_len);
            out = after_match;
        }
    }

    if out != loop_limit {
        return Err(Error::Corrupt(CorruptKind::OutputSizeMismatch));
    }

    {
        crate::zone!("light.decode.suffix");
        dst[loop_limit..n].copy_from_slice(&src[src.len() - suffix_len..]);
    }
    Ok(n)
}

/// Walk a Light stream without writing output bytes to collect shape statistics
/// for profiling attribution (tokens/KiB, mean literal/match lengths, distances).
pub fn inspect_stream(src: &[u8]) -> Result<LightStats, Error> {
    let hdr = Header::parse(src)?;
    if hdr.format != Format::Light {
        return Err(Error::InvalidFlags(hdr.format.flags()));
    }
    let n = hdr.uncompressed_len_usize()?;
    if hdr.uncompressed_len <= LIGHT_SMALL_LIM {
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
        return Ok(LightStats {
            uncompressed_len: n,
            compressed_len: src.len(),
            is_small: true,
            suffix_len: n,
            ..LightStats::default()
        });
    }
    if src.len() < 16 {
        return Err(Error::InputTooShort {
            needed: 16,
            actual: src.len(),
        });
    }
    let suffix_u64 = u64::from_le_bytes([
        src[8], src[9], src[10], src[11], src[12], src[13], src[14], src[15],
    ]);
    let payload_len = (src.len() - 16) as u64;
    if suffix_u64 < LITERAL_SUFFIX_MIN as u64
        || suffix_u64 > hdr.uncompressed_len
        || suffix_u64 > payload_len
    {
        return Err(Error::Corrupt(CorruptKind::InvalidSuffixLength));
    }
    let suffix_len = suffix_u64 as usize;
    let loop_limit = n - suffix_len;

    let mut front = 16usize;
    let mut back = src.len() - suffix_len;
    let mut out = 0usize;

    let mut stats = LightStats {
        uncompressed_len: n,
        compressed_len: src.len(),
        is_small: false,
        suffix_len,
        min_distance: usize::MAX,
        max_distance: 0,
        ..LightStats::default()
    };

    while front < back {
        if back - front < 3 {
            return Err(Error::Corrupt(CorruptKind::CursorOverlap));
        }
        let token = src[front];
        let raw_lit = (token >> 5) as usize;
        let raw_match = (token & 0x1F) as usize;
        if raw_match == 0 || raw_match > (MAX_MATCH_LEN - MIN_MATCH_LEN + 1) {
            return Err(Error::Corrupt(CorruptKind::InvalidMatchLength));
        }
        let match_len = raw_match + (MIN_MATCH_LEN - 1);
        let offset = u16::from_le_bytes([src[front + 1], src[front + 2]]) as usize;
        let dist = MIN_DIS + offset;
        front += 3;

        let mut lit_len = raw_lit;
        if raw_lit == 7 {
            stats.extended_literal_sequences += 1;
            loop {
                if front >= back {
                    return Err(Error::Corrupt(CorruptKind::CursorOverlap));
                }
                let ext = src[front] as usize;
                front += 1;
                lit_len = lit_len
                    .checked_add(ext)
                    .ok_or(Error::Corrupt(CorruptKind::CursorOverlap))?;
                if ext < 255 {
                    break;
                }
            }
        }
        if lit_len > back - front {
            return Err(Error::Corrupt(CorruptKind::CursorOverlap));
        }
        let after_lit = out
            .checked_add(lit_len)
            .ok_or(Error::Corrupt(CorruptKind::TokenPastSuffixBoundary))?;
        let after_match = after_lit
            .checked_add(match_len)
            .ok_or(Error::Corrupt(CorruptKind::TokenPastSuffixBoundary))?;
        if after_match > loop_limit {
            return Err(Error::Corrupt(CorruptKind::TokenPastSuffixBoundary));
        }
        back -= lit_len;
        out = after_lit;
        if dist > out {
            return Err(Error::Corrupt(CorruptKind::DistanceOutOfBounds));
        }
        out = after_match;

        stats.sequences += 1;
        stats.total_seq_literals += lit_len as u64;
        stats.total_match_bytes += match_len as u64;
        if dist < stats.min_distance {
            stats.min_distance = dist;
        }
        if dist > stats.max_distance {
            stats.max_distance = dist;
        }
    }

    if out != loop_limit {
        return Err(Error::Corrupt(CorruptKind::OutputSizeMismatch));
    }
    if stats.sequences == 0 {
        stats.min_distance = 0;
    }
    stats.control_bytes = front - 16;
    stats.literal_bytes = (src.len() - suffix_len) - back;
    Ok(stats)
}

#[cfg(test)]
mod tests {
    use alloc::{vec, vec::Vec};

    use super::*;
    use crate::fixtures;

    fn build_light_stream(
        n: usize,
        seqs: &[(&[u8], usize, usize)], // (literals, dist, match_len)
        suffix: &[u8],
    ) -> Vec<u8> {
        let hdr = Header {
            uncompressed_len: n as u64,
            format: Format::Light,
        };
        let mut out = Vec::new();
        out.extend_from_slice(&hdr.to_bytes());
        if n <= LIGHT_SMALL_LIM as usize {
            out.extend_from_slice(suffix);
            return out;
        }
        out.extend_from_slice(&(suffix.len() as u64).to_le_bytes());
        for &(lits, dist, mlen) in seqs {
            let raw_lit = lits.len().min(7) as u8;
            let raw_match = (mlen - 3) as u8;
            out.push((raw_lit << 5) | raw_match);
            out.extend_from_slice(&((dist - MIN_DIS) as u16).to_le_bytes());
            if lits.len() >= 7 {
                let mut rem = lits.len() - 7;
                while rem >= 255 {
                    out.push(255);
                    rem -= 255;
                }
                out.push(rem as u8);
            }
        }
        // Literal runs in reverse sequence order; bytes within each run stay forward.
        for &(lits, _, _) in seqs.iter().rev() {
            out.extend_from_slice(lits);
        }
        out.extend_from_slice(suffix);
        out
    }

    #[test]
    fn fast_step_table_matches_scalar_token_rules() {
        for t in 0u8..=255 {
            let raw_lit = (t >> 5) as usize;
            let raw_match = (t & 0x1F) as usize;
            let entry = FAST_STEP[t as usize];
            let valid_fast = raw_lit < 7 && (1..=(MAX_MATCH_LEN - MIN_MATCH_LEN + 1)).contains(&raw_match);
            if valid_fast {
                let expected = (raw_lit + raw_match + (MIN_MATCH_LEN - 1)) as u8;
                assert_eq!(entry, expected);
                assert!(entry <= FAST_STEP_MAX);
            } else {
                assert_eq!(entry, FAST_STEP_SLOW);
                assert!(entry > FAST_STEP_MAX);
            }
        }
    }

    #[test]
    fn decode_worked_ramp256_l3_example() {
        let stream = fixtures::worked_ramp256_l3_raw();
        let expected = fixtures::ramp256();
        let mut dst = vec![0u8; expected.len()];
        let written = decode_into(&stream, &mut dst).unwrap();
        assert_eq!(written, 256);
        assert_eq!(dst, expected);

        let stats = inspect_stream(&stream).unwrap();
        assert_eq!(stats.sequences, 5);
        assert_eq!(stats.extended_literal_sequences, 1);
        assert_eq!(stats.total_seq_literals, 64);
        assert_eq!(stats.total_match_bytes, 160);
        assert_eq!(stats.suffix_len, 32);
        assert_eq!(stats.min_distance, 64);
        assert_eq!(stats.max_distance, 128);
        assert_eq!(stats.control_bytes, 16);
        assert_eq!(stats.literal_bytes, 64);
    }

    #[test]
    fn decode_small_and_all_suffix_boundaries() {
        // n = 0
        let s0 = build_light_stream(0, &[], &[]);
        let mut d0 = [];
        assert_eq!(decode_into(&s0, &mut d0), Ok(0));

        // n = 32 (max small mode)
        let p32: Vec<u8> = (0..32).collect();
        let s32 = build_light_stream(32, &[], &p32);
        let mut d32 = vec![0u8; 32];
        assert_eq!(decode_into(&s32, &mut d32), Ok(32));
        assert_eq!(d32, p32);

        // n = 33 (min non-small, all suffix, zero sequences)
        let p33: Vec<u8> = (0..33).collect();
        let s33 = build_light_stream(33, &[], &p33);
        let mut d33 = vec![0u8; 33];
        assert_eq!(decode_into(&s33, &mut d33), Ok(33));
        assert_eq!(d33, p33);
    }

    #[test]
    fn decode_exact_255_extended_literal_and_min_max_distances() {
        // Extended literal of exact 7 + 255 = 262 bytes (exercises trailing 0x00 varint byte).
        let lits: Vec<u8> = (0..262).map(|i| (i % 251) as u8).collect();
        let suffix: Vec<u8> = (0..32).map(|i| 0xA0 + i).collect();
        let n = 262 + 4 + 32;
        let stream = build_light_stream(n, &[(&lits, MIN_DIS, MIN_MATCH_LEN)], &suffix);
        let mut dst = vec![0u8; n];
        assert_eq!(decode_into(&stream, &mut dst), Ok(n));
        assert_eq!(&dst[..262], &lits[..]);
        assert_eq!(&dst[262..266], &lits[262 - MIN_DIS..262 - MIN_DIS + 4]);
        assert_eq!(&dst[266..], &suffix[..]);

        // Max distance = 65568
        let big_lits: Vec<u8> = (0..MAX_DIS).map(|i| (i.wrapping_mul(13) & 0xff) as u8).collect();
        let n2 = MAX_DIS + MAX_MATCH_LEN + 32;
        let stream2 = build_light_stream(n2, &[(&big_lits, MAX_DIS, MAX_MATCH_LEN)], &suffix);
        let mut dst2 = vec![0u8; n2];
        assert_eq!(decode_into(&stream2, &mut dst2), Ok(n2));
        assert_eq!(&dst2[MAX_DIS..MAX_DIS + MAX_MATCH_LEN], &big_lits[..MAX_MATCH_LEN]);
    }

    #[test]
    fn reject_malformed_light_streams() {
        // Trailing bytes in small mode
        let mut s = build_light_stream(4, &[], b"abcd");
        s.push(0);
        assert_eq!(
            decode_into(&s, &mut [0u8; 4]),
            Err(Error::TrailingInput {
                consumed: 12,
                total: 13
            })
        );

        // Suffix length < 32
        let mut bad_suf = build_light_stream(64, &[], &[0u8; 64]);
        bad_suf[8..16].copy_from_slice(&31u64.to_le_bytes());
        assert_eq!(
            decode_into(&bad_suf, &mut [0u8; 64]),
            Err(Error::Corrupt(CorruptKind::InvalidSuffixLength))
        );

        // Invalid match length low5 == 0 and low5 == 30
        for bad_low5 in [0u8, 30, 31] {
            let mut st = fixtures::worked_ramp256_l3_raw();
            st[16] = (st[16] & 0xE0) | bad_low5;
            assert_eq!(
                decode_into(&st, &mut [0u8; 256]),
                Err(Error::Corrupt(CorruptKind::InvalidMatchLength))
            );
        }

        // Distance before output start
        let mut bad_dist = fixtures::worked_ramp256_l3_raw();
        // Token 1 outputs 64 literals; set distance = 33 + 64 = 97 > 64.
        bad_dist[17..19].copy_from_slice(&64u16.to_le_bytes());
        assert_eq!(
            decode_into(&bad_dist, &mut [0u8; 256]),
            Err(Error::Corrupt(CorruptKind::DistanceOutOfBounds))
        );

        // Truncated varint / crossed cursors
        let mut trunc = fixtures::worked_ramp256_l3_raw();
        trunc[19] = 255; // causes varint to keep reading into literals/controls
        assert!(matches!(
            decode_into(&trunc, &mut [0u8; 256]),
            Err(Error::Corrupt(_))
        ));

        // Output buffer too small
        let st = fixtures::worked_ramp256_l3_raw();
        assert_eq!(
            decode_into(&st, &mut [0u8; 255]),
            Err(Error::OutputBufferTooSmall {
                needed: 256,
                available: 255
            })
        );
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
    fn fast_matches_scalar_across_prefix_main_and_tail() {
        // Construct a stream > MAX_DIS (65_568) that exercises:
        // - prefix loop (< 65_568)
        // - fast main loop (lit_len 0..=6, extended literals 7, 16, 17, 32, 33, 262, matches 4..=32)
        // - distances MIN_DIS (33), 64, 4096, MAX_DIS (65_568)
        // - guarded tail (within RED_SLACK=8 of loop_limit)
        // - exact 32-byte suffix and exact-sized dst buffer
        let mut seed = 0x1234_5678u32;
        let mut next_byte = || -> u8 {
            seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            (seed >> 24) as u8
        };

        let mut seq_lits: Vec<Vec<u8>> = Vec::new();
        let mut seq_meta: Vec<(usize, usize)> = Vec::new(); // (dist, mlen)
        let mut out_len = 0usize;

        // Initial seed literals to cross MIN_DIS, then fill past MAX_DIS + 8000 bytes.
        let initial: Vec<u8> = (0..128).map(|_| next_byte()).collect();
        out_len += initial.len() + 32;
        seq_lits.push(initial);
        seq_meta.push((64, 32));

        let lit_sizes = [0usize, 1, 2, 3, 4, 5, 6, 7, 15, 16, 17, 31, 32, 33, 262];
        let mut idx = 0usize;
        while out_len < MAX_DIS + 12_000 {
            let ll = lit_sizes[idx % lit_sizes.len()];
            let lits: Vec<u8> = (0..ll).map(|_| next_byte()).collect();
            let avail = out_len + ll;
            let dist = match idx % 4 {
                0 => MIN_DIS,
                1 => 64.min(avail),
                2 => 4096.min(avail),
                _ => MAX_DIS.min(avail),
            };
            let mlen = MIN_MATCH_LEN + (idx % (MAX_MATCH_LEN - MIN_MATCH_LEN + 1));
            out_len = avail + mlen;
            seq_lits.push(lits);
            seq_meta.push((dist, mlen));
            idx += 1;
        }

        // Add a final 4-byte match sequence to force execution into the guarded tail
        // (starting at loop_limit - 4 > red = loop_limit - 8).
        seq_lits.push(Vec::new());
        seq_meta.push((MIN_DIS, MIN_MATCH_LEN));
        out_len += MIN_MATCH_LEN;

        let suffix: Vec<u8> = (0..32).map(|_| next_byte()).collect();
        let total_n = out_len + suffix.len();
        let seqs: Vec<(&[u8], usize, usize)> = seq_lits
            .iter()
            .zip(seq_meta.iter())
            .map(|(l, &(d, m))| (l.as_slice(), d, m))
            .collect();
        let stream = build_light_stream(total_n, &seqs, &suffix);

        // Exact-sized dst buffer (zero extra slack).
        assert_fast_matches_scalar(&stream, total_n);

        // Mutated / truncated differential fuzzing across header, prefix, main loop, and tail.
        let mut fseed = 0xDEAD_BEEFu32;
        let mut frnd = || -> usize {
            fseed = fseed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            (fseed >> 8) as usize
        };
        for trial in 0..400 {
            let mut m = stream.clone();
            if trial % 4 == 0 && !m.is_empty() {
                let new_len = frnd() % m.len();
                m.truncate(new_len);
            }
            if !m.is_empty() {
                let flips = 1 + (frnd() % 3);
                for _ in 0..flips {
                    let pos = if trial % 2 == 0 {
                        frnd() % m.len()
                    } else {
                        // Bias toward control stream in main loop & tail
                        let cap = (m.len()).min(20_000);
                        frnd() % cap
                    };
                    m[pos] = (frnd() & 0xff) as u8;
                }
            }
            assert_fast_matches_scalar(&m, total_n);
        }

        // Also explicitly check worked ramp256 and boundary malformed cases against scalar.
        let ramp = fixtures::worked_ramp256_l3_raw();
        assert_fast_matches_scalar(&ramp, 256);
        for bad_low5 in [0u8, 30, 31] {
            let mut st = stream.clone();
            // Corrupt a token well inside the fast main loop (around control byte 4000).
            if st.len() > 4016 {
                st[4016] = (st[4016] & 0xE0) | bad_low5;
                assert_fast_matches_scalar(&st, total_n);
            }
        }
    }

    #[test]
    fn fast_grouped_slot_boundaries_and_corruptions_match_scalar() {
        let mut seed = 0x55AA_33CCu32;
        let mut next_byte = || -> u8 {
            seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            (seed >> 24) as u8
        };

        // Build a stream with pure non-extended sequences across both 4-seq prefix and 8-seq main loops,
        // injecting extended literals at every slot 0..4 (prefix) and 0..8 (main).
        let mut seq_lits: Vec<Vec<u8>> = Vec::new();
        let mut seq_meta: Vec<(usize, usize)> = Vec::new();
        let mut out_len = 0usize;

        // Seed 64 literals so MIN_DIS=33 is valid from seq 1 onward.
        let init: Vec<u8> = (0..64).map(|_| next_byte()).collect();
        out_len += init.len() + 32;
        seq_lits.push(init);
        seq_meta.push((33, 32));

        // 40 short sequences in prefix (hitting 4-seq prefix groups), with an extended lit at each slot 0..4.
        let mut seq_idx = 0usize;
        while out_len < MAX_DIS + 8_192 {
            let ll = if seq_idx.is_multiple_of(25) {
                7 + (seq_idx % 40)
            } else {
                seq_idx % 7
            };
            let lits: Vec<u8> = (0..ll).map(|_| next_byte()).collect();
            let avail = out_len + ll;
            let dist = if avail >= MAX_DIS && seq_idx.is_multiple_of(5) {
                MAX_DIS
            } else {
                (MIN_DIS + (seq_idx * 17) % 1024).min(avail)
            };
            let mlen = MIN_MATCH_LEN + (seq_idx % (MAX_MATCH_LEN - MIN_MATCH_LEN + 1));
            out_len = avail + mlen;
            seq_lits.push(lits);
            seq_meta.push((dist, mlen));
            seq_idx += 1;
        }

        let suffix: Vec<u8> = (0..32).map(|_| next_byte()).collect();
        let total_n = out_len + suffix.len();
        let seqs: Vec<(&[u8], usize, usize)> = seq_lits
            .iter()
            .zip(seq_meta.iter())
            .map(|(l, &(d, m))| (l.as_slice(), d, m))
            .collect();
        let stream = build_light_stream(total_n, &seqs, &suffix);
        assert_fast_matches_scalar(&stream, total_n);

        // Find the byte offset of each sequence's control token to corrupt exact slots 0..4 (prefix)
        // and 0..8 (main) with invalid match lengths (0, 30, 31) and out-of-bounds prefix distances.
        let mut ctrl_offsets = Vec::with_capacity(seqs.len());
        let mut pos = 16usize;
        for &(lits, _, _) in &seqs {
            ctrl_offsets.push(pos);
            pos += 3;
            if lits.len() >= 7 {
                let mut rem = lits.len() - 7;
                while rem >= 255 {
                    pos += 1;
                    rem -= 255;
                }
                pos += 1;
            }
        }

        // Prefix slots (sequences 4..8 are inside a 4-seq prefix group).
        for &slot in &ctrl_offsets[4..12] {
            for bad_low5 in [0u8, 30, 31] {
                let mut m = stream.clone();
                m[slot] = (m[slot] & 0xE0) | bad_low5;
                assert_fast_matches_scalar(&m, total_n);
            }
            // Out-of-bounds distance inside prefix group (offset = 65535 -> dist = 65568 > out).
            let mut m = stream.clone();
            m[slot + 1] = 0xFF;
            m[slot + 2] = 0xFF;
            assert_fast_matches_scalar(&m, total_n);
        }

        // Main loop slots (last ~32 sequences well past MAX_DIS, covering all 8 slots of an 8-seq group).
        let main_start = ctrl_offsets.len().saturating_sub(40);
        for &slot in &ctrl_offsets[main_start..main_start + 16] {
            for bad_low5 in [0u8, 30, 31] {
                let mut m = stream.clone();
                m[slot] = (m[slot] & 0xE0) | bad_low5;
                assert_fast_matches_scalar(&m, total_n);
            }
        }
    }

    #[test]
    fn fast_dense_extended_literals_and_corruptions_match_scalar() {
        let mut seed = 0xCAFE_BABEu32;
        let mut next_byte = || -> u8 {
            seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            (seed >> 24) as u8
        };

        let mut seq_lits: Vec<Vec<u8>> = Vec::new();
        let mut seq_meta: Vec<(usize, usize)> = Vec::new();
        let mut out_len = 0usize;

        let mut push_seq = |seq_lits: &mut Vec<Vec<u8>>,
                            seq_meta: &mut Vec<(usize, usize)>,
                            out_len: &mut usize,
                            ll: usize,
                            dist_hint: usize,
                            mlen: usize| {
            let lits: Vec<u8> = (0..ll).map(|_| next_byte()).collect();
            let avail = *out_len + ll;
            let dist = dist_hint.clamp(MIN_DIS, avail.min(MAX_DIS));
            *out_len = avail + mlen;
            seq_lits.push(lits);
            seq_meta.push((dist, mlen));
        };

        // Initial seed past MIN_DIS.
        push_seq(&mut seq_lits, &mut seq_meta, &mut out_len, 64, MIN_DIS, 16);

        // 1. Dense extended literals inside the prefix (`out < MAX_DIS`) across all boundary lengths.
        let boundary_lens = [7usize, 15, 16, 17, 31, 32, 33, 261, 262, 517];
        let mut idx = 0usize;
        while out_len < MAX_DIS + 2_048 {
            let ll = if idx.is_multiple_of(3) {
                boundary_lens[(idx / 3) % boundary_lens.len()]
            } else if idx.is_multiple_of(2) {
                7 + (idx % 26) // inline ext-lit 7..=32
            } else {
                idx % 7
            };
            let dist = MIN_DIS + (idx * 97) % 8192;
            let mlen = MIN_MATCH_LEN + (idx % (MAX_MATCH_LEN - MIN_MATCH_LEN + 1));
            push_seq(&mut seq_lits, &mut seq_meta, &mut out_len, ll, dist, mlen);
            idx += 1;
        }

        // 2. Main loop (`out >= MAX_DIS`): alternating short / ext-lit runs (like Silesia `sao`)
        // to trigger short -> ext mode switch, followed by consecutive ext-lits across every
        // boundary length (7, 15, 16, 17, 31, 32, 33, 261, 262, 517), followed by >= 24 pure
        // short sequences to trigger ext -> short return, then dense ext-lits again.
        let ext_start_seq = seq_lits.len();
        for i in 0..80 {
            let ll = if i % 2 == 0 {
                i % 7
            } else {
                7 + (i % 26)
            };
            let dist = if i % 7 == 0 { MAX_DIS } else { MIN_DIS + (i * 53) % 4096 };
            let mlen = MIN_MATCH_LEN + (i % (MAX_MATCH_LEN - MIN_MATCH_LEN + 1));
            push_seq(&mut seq_lits, &mut seq_meta, &mut out_len, ll, dist, mlen);
        }

        // Consecutive extended-literal-only sequences covering every exact boundary length.
        let consec_ext_start_seq = seq_lits.len();
        for (i, &ll) in boundary_lens.iter().chain(boundary_lens.iter()).enumerate() {
            let dist = if i % 3 == 0 { MIN_DIS } else { MAX_DIS };
            let mlen = MIN_MATCH_LEN + (i % (MAX_MATCH_LEN - MIN_MATCH_LEN + 1));
            push_seq(&mut seq_lits, &mut seq_meta, &mut out_len, ll, dist, mlen);
        }

        // Pure short-literal run (24 sequences -> returns from ext loop back to short loop).
        for i in 0..24 {
            push_seq(
                &mut seq_lits,
                &mut seq_meta,
                &mut out_len,
                i % 7,
                MIN_DIS + i * 19,
                MIN_MATCH_LEN + (i % 29),
            );
        }

        // Second dense ext-lit burst to verify short -> ext re-entry and clean tail exit.
        for i in 0..48 {
            let ll = if i % 5 == 0 {
                boundary_lens[i % boundary_lens.len()]
            } else {
                7 + (i % 26)
            };
            push_seq(
                &mut seq_lits,
                &mut seq_meta,
                &mut out_len,
                ll,
                MIN_DIS + (i * 131) % 32_768,
                MIN_MATCH_LEN + (i % 29),
            );
        }

        let suffix: Vec<u8> = (0..32).map(|_| next_byte()).collect();
        let total_n = out_len + suffix.len();
        let seqs: Vec<(&[u8], usize, usize)> = seq_lits
            .iter()
            .zip(seq_meta.iter())
            .map(|(l, &(d, m))| (l.as_slice(), d, m))
            .collect();
        let stream = build_light_stream(total_n, &seqs, &suffix);

        // Valid decode must match scalar byte-for-byte with exact dst sizing.
        assert_fast_matches_scalar(&stream, total_n);

        // Compute control byte offset of each sequence so we can corrupt exact ext-lit tokens
        // across all 8 slots of the ext loop and verify exact error parity with decode_scalar.
        let mut ctrl_offsets = Vec::with_capacity(seqs.len());
        let mut pos = 16usize;
        for &(lits, _, _) in &seqs {
            ctrl_offsets.push(pos);
            pos += 3;
            if lits.len() >= 7 {
                let mut rem = lits.len() - 7;
                while rem >= 255 {
                    pos += 1;
                    rem -= 255;
                }
                pos += 1;
            }
        }

        // Corrupt invalid match lengths (0, 30, 31) on both short and ext tokens inside
        // the dense ext-lit main region (covering all 8 slots of `decode_main_ext_with`).
        for &slot in &ctrl_offsets[ext_start_seq..ext_start_seq + 20] {
            for bad_low5 in [0u8, 30, 31] {
                let mut m = stream.clone();
                m[slot] = (m[slot] & 0xE0) | bad_low5;
                assert_fast_matches_scalar(&m, total_n);
            }
        }

        // Corrupt extended literal length bytes (0 -> 255, 25 -> 26, 26 -> 255) to test
        // inline->slow boundary transitions, cursor overlap, and past-suffix checks.
        for &slot in &ctrl_offsets[consec_ext_start_seq..consec_ext_start_seq + 12] {
            for bad_ext in [25u8, 26, 254, 255] {
                let mut m = stream.clone();
                m[slot + 3] = bad_ext;
                assert_fast_matches_scalar(&m, total_n);
            }
        }

        // Corrupt prefix ext-lit distance out of bounds.
        for &slot in &ctrl_offsets[4..14] {
            let mut m = stream.clone();
            m[slot + 1] = 0xFF;
            m[slot + 2] = 0xFF;
            assert_fast_matches_scalar(&m, total_n);
        }
    }
}
