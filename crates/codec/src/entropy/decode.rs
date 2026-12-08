//! Entropy format decoder (reusable scratch, exact scalar semantic oracle, and stream inspection).

use alloc::{boxed::Box, vec::Vec};
use core::ops::Range;

use crate::{
    codebook::{ENTROPY_CODEBOOK, ENTROPY_FIRST_NEW, ENTROPY_TABLES, EntropyKind},
    copy::copy_match_non_overlapping,
    entropy::{
        BLOCK_HEADER_SIZE, BLOCK_SIZE, CELL_SIZE, CODED_SIZE_BYTES, DEC_LITERAL_COPY, INITIAL_DIS,
        MAX_LIT, MAX_MATCH_LEN, MAX_STRIDE, MIN_NEW_TOK_MATCH_LEN, MODE_DELTA, MODE_STORED,
        MODE_SUB, MODE_SUB_DELTA, PREFIX_SIZE, RAW_SIZE, S_CMD, S_F1, S_F2, S_LIT, S_O1, S_O2H,
        S_O2L, S_O3H, S_O3L, S_O3M, STREAM_CNT, SUFFIX_SIZE,
        huffman::{self, DecodeTable},
        offset::{
            count_new_commands, flags_ok, merge_offsets_scalar, merge_offsets_with_scratch,
            merge_tmp_len,
        },
        transform::{delta_restore_block, delta_restore_block_scalar, sub_copy_scalar},
    },
    error::{CorruptKind, Error},
    wire::{Format, HEADER_SIZE, Header},
};

const STREAM_PAD: usize = 16;
const OFF_PAD: usize = 16;
const MAX_CMD_OUT: usize = MAX_LIT + MAX_MATCH_LEN;
const CMD_GROUP: usize = 4;
// Sized to KnownBits domains for a 4-command batch:
// - lit_len = pack[2 * c] & 0x0F <= 15 => 3 * 15 + 16 = 61 <= 64
// - total = pack[2 * c + 1] & 0x3F <= 63 => 3 * 63 + 15 + 32 = 236 <= 256
const CMD_LIT_WIN: usize = 64;
const CMD_DST_SLACK: usize = 256;
const WIN_64K: usize = 65_536;
const WIN_64K_MASK: usize = WIN_64K - 1;
const WIN_64K_FULL: usize = WIN_64K + CMD_DST_SLACK;

trait CmdKernel: Copy {
    fn copy16(self, src: &[u8; DEC_LITERAL_COPY], dst: &mut [u8; DEC_LITERAL_COPY]);
    fn sub_copy16(self, lit: &[u8; DEC_LITERAL_COPY], dst: &mut [u8], src_off: usize, dst_off: usize);
    fn copy32_within(self, buf: &mut [u8], src_off: usize, dst_off: usize);
}

#[cfg(not(feature = "simd"))]
#[derive(Copy, Clone)]
struct ScalarCmdKernel;

#[cfg(not(feature = "simd"))]
impl CmdKernel for ScalarCmdKernel {
    #[inline(always)]
    fn copy16(self, src: &[u8; DEC_LITERAL_COPY], dst: &mut [u8; DEC_LITERAL_COPY]) {
        *dst = *src;
    }

    #[inline(always)]
    fn sub_copy16(
        self,
        lit: &[u8; DEC_LITERAL_COPY],
        dst: &mut [u8],
        src_off: usize,
        dst_off: usize,
    ) {
        crate::entropy::transform::sub_copy16_portable(lit, dst, src_off, dst_off);
    }

    #[inline(always)]
    fn copy32_within(self, buf: &mut [u8], src_off: usize, dst_off: usize) {
        let chunk: [u8; 32] = buf[src_off..src_off + 32].try_into().unwrap();
        buf[dst_off..dst_off + 32].copy_from_slice(&chunk);
    }
}

#[cfg(feature = "simd")]
#[derive(Copy, Clone)]
struct SimdCmdKernel<S: fearless_simd::Simd>(S);

#[cfg(feature = "simd")]
impl<S: fearless_simd::Simd> CmdKernel for SimdCmdKernel<S> {
    #[inline(always)]
    fn copy16(self, src: &[u8; DEC_LITERAL_COPY], dst: &mut [u8; DEC_LITERAL_COPY]) {
        crate::simd::copy16(self.0, src, dst);
    }

    #[inline(always)]
    fn sub_copy16(
        self,
        lit: &[u8; DEC_LITERAL_COPY],
        dst: &mut [u8],
        src_off: usize,
        dst_off: usize,
    ) {
        crate::simd::sub_copy16_within(self.0, lit, dst, src_off, dst_off);
    }

    #[inline(always)]
    fn copy32_within(self, buf: &mut [u8], src_off: usize, dst_off: usize) {
        crate::simd::copy32_within(self.0, buf, src_off, dst_off);
    }
}

/// Reusable working memory for Entropy decoding.
///
/// Sized lazily to the largest coded block encountered (at most `256 KiB`) and
/// retained across blocks and across [`crate::Decoder::decode_into`] calls so
/// steady-state decode loops avoid per-call allocations and buffer zeroing.
#[derive(Debug, Default)]
pub struct EntropyScratch {
    cap: usize,
    pub(crate) huff: Option<Box<DecodeTable>>,
    pub(crate) cmd: Vec<u8>,
    pub(crate) lit: Vec<u8>,
    pub(crate) planes: Vec<u8>,
    pub(crate) merge_tmp: Vec<u8>,
    pub(crate) offsets: Vec<u32>,
}

impl EntropyScratch {
    /// Create an empty reusable scratch workspace without allocating.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            cap: 0,
            huff: None,
            cmd: Vec::new(),
            lit: Vec::new(),
            planes: Vec::new(),
            merge_tmp: Vec::new(),
            offsets: Vec::new(),
        }
    }

    /// Ensure internal buffers can accommodate any coded block up to `cap` bytes.
    pub(crate) fn ensure_capacity(&mut self, cap: usize) {
        if self.huff.is_none() {
            self.huff = Some(Box::new(DecodeTable::new()));
        }
        if cap <= self.cap {
            return;
        }
        let max_off_cnt = cap / MIN_NEW_TOK_MATCH_LEN;
        self.cmd.resize(cap + STREAM_PAD, 0);
        self.lit.resize(cap + CMD_LIT_WIN + STREAM_PAD, 0);
        self.planes
            .resize(cap + cap / 8 + STREAM_CNT * STREAM_PAD, 0);
        self.offsets.resize(max_off_cnt + OFF_PAD, 0);
        self.cap = cap;
    }
}

/// Structural metadata for one block inside an Entropy stream (`misa77 inspect`).
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct EntropyBlockStats {
    pub index: usize,
    pub output_len: usize,
    pub mode: u8,
    pub coded_mask: u16,
    pub cmd_cnt: usize,
    pub lit_cnt: usize,
    pub o1_cnt: usize,
    pub o2_cnt: usize,
    pub o3_cnt: usize,
    pub delta_strides: Vec<u8>,
}

/// Non-timed structural statistics for a valid Entropy stream (`misa77 inspect`).
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct EntropyStats {
    pub uncompressed_len: usize,
    pub compressed_len: usize,
    pub is_small: bool,
    pub blocks: Vec<EntropyBlockStats>,
    pub stored_blocks: u64,
    pub coded_blocks: u64,
    pub total_cmds: u64,
    pub total_lits: u64,
    pub total_o1: u64,
    pub total_o2: u64,
    pub total_o3: u64,
}

#[inline(always)]
fn read_u24_le(src: &[u8], off: usize) -> usize {
    (src[off] as usize) | ((src[off + 1] as usize) << 8) | ((src[off + 2] as usize) << 16)
}

#[inline(always)]
fn read_u16_le(src: &[u8], off: usize) -> u16 {
    u16::from_le_bytes([src[off], src[off + 1]])
}

#[inline(always)]
fn block_len(out_pos: usize, body_end: usize) -> usize {
    ((out_pos / BLOCK_SIZE + 1) * BLOCK_SIZE).min(body_end) - out_pos
}

#[inline(always)]
fn cell_count(bs: usize, be: usize) -> usize {
    debug_assert!(be > bs);
    (be - 1) / CELL_SIZE - bs / CELL_SIZE + 1
}

/// Decode a complete Entropy stream (`flags = 0x02`) into `dst`, allocating temporary scratch.
///
/// Prefer [`decode_into_with_scratch`] or [`crate::Decoder`] when decoding multiple streams.
pub fn decode_into(src: &[u8], dst: &mut [u8]) -> Result<usize, Error> {
    let mut scratch = EntropyScratch::new();
    decode_into_with_scratch(src, dst, &mut scratch)
}

/// Decode a complete Entropy stream (`flags = 0x02`) into `dst`, reusing `scratch`.
pub fn decode_into_with_scratch(
    src: &[u8],
    dst: &mut [u8],
    scratch: &mut EntropyScratch,
) -> Result<usize, Error> {
    decode_with_mode::<true>(src, dst, scratch)
}

/// Exact scalar oracle decoder for Entropy streams (allocates temporary scratch).
pub fn decode_scalar(src: &[u8], dst: &mut [u8]) -> Result<usize, Error> {
    let mut scratch = EntropyScratch::new();
    decode_scalar_with_scratch(src, dst, &mut scratch)
}

/// Exact scalar oracle decoder for Entropy streams, reusing `scratch`.
///
/// Permanently preserved as the semantic reference against which optimized kernels
/// are differentially verified.
pub fn decode_scalar_with_scratch(
    src: &[u8],
    dst: &mut [u8],
    scratch: &mut EntropyScratch,
) -> Result<usize, Error> {
    decode_with_mode::<false>(src, dst, scratch)
}

fn decode_with_mode<const FAST: bool>(
    src: &[u8],
    dst: &mut [u8],
    scratch: &mut EntropyScratch,
) -> Result<usize, Error> {
    crate::zone!("entropy.decode");
    let hdr = Header::parse(src)?;
    if hdr.format != Format::Entropy {
        return Err(Error::InvalidFlags(hdr.format.flags()));
    }
    let n = hdr.uncompressed_len_usize()?;
    if dst.len() < n {
        return Err(Error::OutputBufferTooSmall {
            needed: n,
            available: dst.len(),
        });
    }

    if hdr.is_small() {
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

    if src.len() < HEADER_SIZE + RAW_SIZE {
        return Err(Error::InputTooShort {
            needed: HEADER_SIZE + RAW_SIZE,
            actual: src.len(),
        });
    }

    let pend = src.len() - RAW_SIZE;
    // Matches, SUB literals, and DELTA strides in the first block can read from the prefix.
    dst[..PREFIX_SIZE].copy_from_slice(&src[pend..pend + PREFIX_SIZE]);

    let mut p = HEADER_SIZE;
    let mut out = PREFIX_SIZE;
    let body_end = n - SUFFIX_SIZE;
    let mut repeat = INITIAL_DIS;
    let max_block_cap = BLOCK_SIZE.min(n - RAW_SIZE);

    while out < body_end {
        crate::zone!("entropy.decode.block");
        let len = block_len(out, body_end);
        if p >= pend {
            return Err(Error::InputTooShort {
                needed: p + 1,
                actual: pend,
            });
        }
        let mode = src[p];
        if mode == MODE_STORED {
            if pend - p < 1 + len {
                return Err(Error::InputTooShort {
                    needed: p + 1 + len,
                    actual: pend,
                });
            }
            dst[out..out + len].copy_from_slice(&src[p + 1..p + 1 + len]);
            p += 1 + len;
        } else if mode <= MODE_SUB_DELTA {
            scratch.ensure_capacity(max_block_cap);
            p = decode_coded_block::<FAST>(src, p, pend, dst, out, len, &mut repeat, scratch)?;
        } else {
            return Err(Error::Corrupt(CorruptKind::InvalidBlockMode(mode)));
        }
        out += len;
    }

    if p != pend {
        return Err(Error::TrailingInput {
            consumed: p + RAW_SIZE,
            total: src.len(),
        });
    }

    dst[body_end..n].copy_from_slice(&src[src.len() - SUFFIX_SIZE..]);
    Ok(n)
}

#[derive(Copy, Clone)]
enum StreamLoc {
    Src(usize, usize),
    ScratchCmd(usize),
    ScratchLit(usize),
    ScratchPlane(usize, usize),
}

impl StreamLoc {
    #[inline(always)]
    fn as_slice<'a>(self, src: &'a [u8], scratch: &'a EntropyScratch) -> &'a [u8] {
        match self {
            Self::Src(s, e) => &src[s..e],
            Self::ScratchCmd(len) => &scratch.cmd[..len],
            Self::ScratchLit(len) => &scratch.lit[..len],
            Self::ScratchPlane(s, e) => &scratch.planes[s..e],
        }
    }
}

/// Exact scalar command execution oracle for one coded block (after offset merge, before DELTA).
#[allow(clippy::too_many_arguments)]
pub fn run_commands_scalar(
    cmds: &[u8],
    lits: &[u8],
    offsets: &[u32],
    dst: &mut [u8],
    out_start: usize,
    out_end: usize,
    is_sub: bool,
    repeat: &mut usize,
) -> Result<(), Error> {
    let mut lp = 0usize;
    let mut op = 0usize;
    let mut out = out_start;
    let mut r = *repeat;

    for &c in cmds {
        let entry = ENTROPY_CODEBOOK[c as usize];
        let lit = entry.lit as usize;
        let mlen = entry.len as usize;

        if lit > lits.len() - lp {
            return Err(Error::Corrupt(CorruptKind::InvalidBlockCounts));
        }
        if lit + mlen > out_end - out {
            return Err(Error::Corrupt(CorruptKind::OutputSizeMismatch));
        }

        if lit > 0 {
            if is_sub {
                if r > out {
                    return Err(Error::Corrupt(CorruptKind::DistanceOutOfBounds));
                }
                sub_copy_scalar(dst, out, &lits[lp..lp + lit], r);
            } else {
                dst[out..out + lit].copy_from_slice(&lits[lp..lp + lit]);
            }
            lp += lit;
            out += lit;
        }

        if entry.kind == EntropyKind::N {
            r = offsets[op] as usize;
            op += 1;
        }

        if mlen > 0 {
            if r > out {
                return Err(Error::Corrupt(CorruptKind::DistanceOutOfBounds));
            }
            copy_match_non_overlapping(dst, out, r, mlen);
            out += mlen;
        }
    }

    if out != out_end {
        return Err(Error::Corrupt(CorruptKind::OutputSizeMismatch));
    }
    if lp != lits.len() {
        return Err(Error::Corrupt(CorruptKind::UnusedBlockBytes));
    }
    debug_assert_eq!(op, offsets.len());

    *repeat = r;
    Ok(())
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn run_commands_fast_with<const SUB: bool, const CHECK_DIST: bool, K: CmdKernel>(
    cmds: &[u8],
    lits_padded: &[u8],
    lit_cnt: usize,
    offsets_padded: &[u32],
    dst: &mut [u8],
    out_start: usize,
    out_end: usize,
    repeat: &mut usize,
    kernel: K,
) -> Result<(), Error> {
    debug_assert!(out_end + SUFFIX_SIZE <= dst.len());
    debug_assert!(lits_padded.len() >= (out_end - out_start) + DEC_LITERAL_COPY);
    debug_assert!(*repeat <= out_start);

    let pack = &ENTROPY_TABLES.pack;
    let mut cp = 0usize;
    let cp_end = cmds.len();
    let mut lp = 0usize;
    let mut op = 0usize;
    let mut out = out_start;
    let mut r = *repeat;

    // Phase 1a: Fixed 64 KiB prefix window (`out <= 65_536 - 256`, `dst.len() >= 65_536`).
    // Covers 99.6% of `walk64k` and the first 64 KiB of block 0 with zero inner bounds checks.
    if dst.len() >= WIN_64K {
        let prefix_end = out_end
            .saturating_sub(3 * MAX_CMD_OUT + 1)
            .min(WIN_64K - CMD_DST_SLACK);
        if out <= prefix_end {
            let dst64k: &mut [u8; WIN_64K] = (&mut dst[..WIN_64K]).try_into().unwrap();
            loop {
                if out > prefix_end || cp + CMD_GROUP > cp_end {
                    break;
                }
                let max_out_cmds = (prefix_end - out) / MAX_CMD_OUT + 1;
                let max_lit_cmds = (lits_padded.len() - lp)
                    .saturating_sub(CMD_LIT_WIN)
                    / MAX_LIT
                    + usize::from(lits_padded.len() - lp >= CMD_LIT_WIN);
                let max_off_cmds = offsets_padded.len() - op;
                let groups = ((cp_end - cp)
                    .min(max_out_cmds)
                    .min(max_lit_cmds)
                    .min(max_off_cmds))
                    / CMD_GROUP;
                if groups == 0 {
                    break;
                }
                let batch_cmds = groups * CMD_GROUP;
                for &cmd4 in cmds[cp..cp + batch_cmds].as_chunks::<CMD_GROUP>().0 {
                    let c4 = u32::from_le_bytes(cmd4);
                    let lit_win: &[u8; CMD_LIT_WIN] =
                        lits_padded[lp..lp + CMD_LIT_WIN].try_into().unwrap();
                    let off_win: &[u32; CMD_GROUP] =
                        offsets_padded[op..op + CMD_GROUP].try_into().unwrap();

                    let base_o = out.min(WIN_64K - CMD_DST_SLACK);
                    let mut lp_rel = 0usize;
                    let mut op_rel = 0usize;
                    let mut out_rel = 0usize;

                    macro_rules! step_64k {
                        ($shift:literal) => {{
                            let c = ((c4 >> $shift) & 0xFF) as usize;
                            let lit_len = (pack[2 * c] & 0x0F) as usize;
                            let total = (pack[2 * c + 1] & 0x3F) as usize;
                            let o = base_o + out_rel;

                            let lit16: &[u8; DEC_LITERAL_COPY] =
                                lit_win[lp_rel..lp_rel + DEC_LITERAL_COPY]
                                    .try_into()
                                    .unwrap();
                            if SUB {
                                let sub_src = o.saturating_sub(r);
                                kernel.sub_copy16(lit16, dst64k, sub_src, o);
                            } else {
                                kernel.copy16(
                                    lit16,
                                    (&mut dst64k[o..o + DEC_LITERAL_COPY]).try_into().unwrap(),
                                );
                            }
                            lp_rel += lit_len;

                            let is_new = usize::from(c >= ENTROPY_FIRST_NEW);
                            let next_d = off_win[op_rel] as usize;
                            let mask = 0usize.wrapping_sub(is_new);
                            r ^= (r ^ next_d) & mask;
                            op_rel += is_new;

                            let match_pos = o + lit_len;
                            let msrc = if CHECK_DIST {
                                let Some(s) = match_pos.checked_sub(r) else {
                                    return Err(Error::Corrupt(CorruptKind::DistanceOutOfBounds));
                                };
                                s
                            } else {
                                match_pos.saturating_sub(r)
                            };
                            kernel.copy32_within(dst64k, msrc, match_pos);
                            out_rel += total;
                        }};
                    }

                    step_64k!(0);
                    step_64k!(8);
                    step_64k!(16);
                    step_64k!(24);

                    lp += lp_rel;
                    op += op_rel;
                    out += out_rel;
                }
                cp += batch_cmds;
            }
        }
    }

    // Bridge any small gap between `WIN_64K - CMD_DST_SLACK` and `WIN_64K` before entering
    // the sliding 64 KiB window.
    if dst.len() >= WIN_64K_FULL && out < WIN_64K {
        let bridge_end = out_end.min(WIN_64K);
        while cp < cp_end && out < bridge_end {
            let c = cmds[cp] as usize;
            cp += 1;
            let lit_len = pack[2 * c] as usize;
            let total = pack[2 * c + 1] as usize;
            let lit16: &[u8; DEC_LITERAL_COPY] = lits_padded[lp..lp + DEC_LITERAL_COPY]
                .try_into()
                .unwrap();
            if SUB {
                let sub_src = out - r;
                kernel.sub_copy16(lit16, dst, sub_src, out);
            } else {
                kernel.copy16(
                    lit16,
                    (&mut dst[out..out + DEC_LITERAL_COPY]).try_into().unwrap(),
                );
            }
            lp += lit_len;
            let is_new = usize::from(c >= ENTROPY_FIRST_NEW);
            let next_d = offsets_padded[op] as usize;
            let mask = 0usize.wrapping_sub(is_new);
            r ^= (r ^ next_d) & mask;
            op += is_new;
            let match_pos = out + lit_len;
            if CHECK_DIST && r > match_pos {
                return Err(Error::Corrupt(CorruptKind::DistanceOutOfBounds));
            }
            kernel.copy32_within(dst, match_pos - r, match_pos);
            out += total;
        }
    }

    // Phase 1b: Sliding 64 KiB window (`out >= 65_536`, `out + 256 <= dst.len()`) when
    // distances stay <= 65_535 (zero inner bounds checks and zero distance checks!).
    if out >= WIN_64K
        && let (Some(out_lim_end), Some(out_lim_dst)) = (
            out_end.checked_sub(3 * MAX_CMD_OUT + 1),
            dst.len().checked_sub(CMD_DST_SLACK),
        )
    {
        let win_end = out_lim_end.min(out_lim_dst);
        loop {
            if out > win_end || cp + CMD_GROUP > cp_end {
                break;
            }
            let max_out_cmds = (win_end - out) / MAX_CMD_OUT + 1;
            let max_lit_cmds = (lits_padded.len() - lp)
                .saturating_sub(CMD_LIT_WIN)
                / MAX_LIT
                + usize::from(lits_padded.len() - lp >= CMD_LIT_WIN);
            let max_off_cmds = offsets_padded.len() - op;
            let groups = ((cp_end - cp)
                .min(max_out_cmds)
                .min(max_lit_cmds)
                .min(max_off_cmds))
                / CMD_GROUP;
            if groups == 0 {
                break;
            }
            let batch_cmds = groups * CMD_GROUP;
            for &cmd4 in cmds[cp..cp + batch_cmds].as_chunks::<CMD_GROUP>().0 {
                let c4 = u32::from_le_bytes(cmd4);
                let lit_win: &[u8; CMD_LIT_WIN] =
                    lits_padded[lp..lp + CMD_LIT_WIN].try_into().unwrap();
                let off_win: &[u32; CMD_GROUP] =
                    offsets_padded[op..op + CMD_GROUP].try_into().unwrap();

                let or_off = (off_win[0] | off_win[1] | off_win[2] | off_win[3]) as usize;
                if (r | or_off) <= WIN_64K_MASK {
                    let dst_win: &mut [u8; WIN_64K_FULL] =
                        (&mut dst[out - WIN_64K..out + CMD_DST_SLACK])
                            .try_into()
                            .unwrap();
                    let mut lp_rel = 0usize;
                    let mut op_rel = 0usize;
                    let mut o = WIN_64K;
                    let mut r16 = r & WIN_64K_MASK;

                    macro_rules! step_win {
                        ($shift:literal) => {{
                            let c = ((c4 >> $shift) & 0xFF) as usize;
                            let lit_len = (pack[2 * c] & 0x0F) as usize;
                            let total = (pack[2 * c + 1] & 0x3F) as usize;

                            let lit16: &[u8; DEC_LITERAL_COPY] =
                                lit_win[lp_rel..lp_rel + DEC_LITERAL_COPY]
                                    .try_into()
                                    .unwrap();
                            if SUB {
                                kernel.sub_copy16(lit16, dst_win, o - r16, o);
                            } else {
                                kernel.copy16(
                                    lit16,
                                    (&mut dst_win[o..o + DEC_LITERAL_COPY])
                                        .try_into()
                                        .unwrap(),
                                );
                            }
                            lp_rel += lit_len;

                            let is_new = usize::from(c >= ENTROPY_FIRST_NEW);
                            let next_d = (off_win[op_rel] as usize) & WIN_64K_MASK;
                            let mask = 0usize.wrapping_sub(is_new);
                            r16 ^= (r16 ^ next_d) & mask;
                            op_rel += is_new;

                            let match_pos = o + lit_len;
                            kernel.copy32_within(dst_win, match_pos - r16, match_pos);
                            o += total;
                        }};
                    }

                    step_win!(0);
                    step_win!(8);
                    step_win!(16);
                    step_win!(24);

                    r = r16;
                    lp += lp_rel;
                    op += op_rel;
                    out += o - WIN_64K;
                } else {
                    // Long-distance (>64 KiB) 4-command fallback on full `dst`.
                    let mut lp_rel = 0usize;
                    let mut op_rel = 0usize;
                    let mut o = out;

                    macro_rules! step_far {
                        ($shift:literal) => {{
                            let c = ((c4 >> $shift) & 0xFF) as usize;
                            let lit_len = (pack[2 * c] & 0x0F) as usize;
                            let total = (pack[2 * c + 1] & 0x3F) as usize;

                            let lit16: &[u8; DEC_LITERAL_COPY] =
                                lit_win[lp_rel..lp_rel + DEC_LITERAL_COPY]
                                    .try_into()
                                    .unwrap();
                            if SUB {
                                kernel.sub_copy16(lit16, dst, o - r, o);
                            } else {
                                kernel.copy16(
                                    lit16,
                                    (&mut dst[o..o + DEC_LITERAL_COPY]).try_into().unwrap(),
                                );
                            }
                            lp_rel += lit_len;

                            let is_new = usize::from(c >= ENTROPY_FIRST_NEW);
                            let next_d = off_win[op_rel] as usize;
                            let mask = 0usize.wrapping_sub(is_new);
                            r ^= (r ^ next_d) & mask;
                            op_rel += is_new;

                            let match_pos = o + lit_len;
                            if CHECK_DIST && r > match_pos {
                                return Err(Error::Corrupt(CorruptKind::DistanceOutOfBounds));
                            }
                            kernel.copy32_within(dst, match_pos - r, match_pos);
                            o += total;
                        }};
                    }

                    step_far!(0);
                    step_far!(8);
                    step_far!(16);
                    step_far!(24);

                    lp += lp_rel;
                    op += op_rel;
                    out = o;
                }
            }
            cp += batch_cmds;
        }
    }

    // Phase 2: Checked single-command tail for remaining commands near block end.
    while cp < cp_end {
        if out >= out_end {
            return Err(Error::Corrupt(CorruptKind::OutputSizeMismatch));
        }
        let batch = (cp_end - cp).min((out_end - out) / MAX_CMD_OUT + 1);
        let batch_end = cp + batch;

        for &cmd_byte in &cmds[cp..batch_end] {
            let c = cmd_byte as usize;
            let lit_len = pack[2 * c] as usize;
            let total = pack[2 * c + 1] as usize;

            let lit16: &[u8; DEC_LITERAL_COPY] = lits_padded[lp..lp + DEC_LITERAL_COPY]
                .try_into()
                .unwrap();
            if SUB {
                let sub_src = out - r;
                kernel.sub_copy16(lit16, dst, sub_src, out);
            } else {
                kernel.copy16(
                    lit16,
                    (&mut dst[out..out + DEC_LITERAL_COPY]).try_into().unwrap(),
                );
            }
            lp += lit_len;

            // Branchless repeat-distance and offset-cursor update (avoids mispredicting branches).
            let is_new = usize::from(c >= ENTROPY_FIRST_NEW);
            let next_d = offsets_padded[op] as usize;
            let mask = 0usize.wrapping_sub(is_new);
            r ^= (r ^ next_d) & mask;
            op += is_new;

            let match_pos = out + lit_len;
            if CHECK_DIST && r > match_pos {
                return Err(Error::Corrupt(CorruptKind::DistanceOutOfBounds));
            }
            let msrc = match_pos - r;
            kernel.copy32_within(dst, msrc, match_pos);
            out += total;
        }
        cp = batch_end;
    }

    if out != out_end {
        return Err(Error::Corrupt(CorruptKind::OutputSizeMismatch));
    }
    if lp != lit_cnt {
        return Err(Error::Corrupt(CorruptKind::UnusedBlockBytes));
    }

    *repeat = r;
    Ok(())
}

/// Fast batched fixed-width command execution kernel for one coded block.
///
/// Dispatches ONCE per block via `fearless_simd::dispatch!` when compiled with
/// `--features simd` so the entire 4-command window loop executes with AVX2/SIMD
/// `u8x16` SUB literal reconstruction and 32-byte `u8x32` match copies (zero `vzeroupper`
/// inside the loop).
///
/// Uses unconditional 16-byte literal/SUB copies and 32-byte non-overlapping match
/// copies (safe because `out_end <= dst.len() - SUFFIX_SIZE`, `SUFFIX_SIZE = 48 > 47`,
/// `lits_padded.len() >= (out_end - out_start) + 16`, and `offsets_padded.len() >= off_cnt + 1`).
/// When `CHECK_DIST` is `false`, all block distances were pre-verified `<= out_start`.
#[inline(never)]
#[allow(clippy::too_many_arguments)]
pub fn run_commands_fast<const SUB: bool, const CHECK_DIST: bool>(
    cmds: &[u8],
    lits_padded: &[u8],
    lit_cnt: usize,
    offsets_padded: &[u32],
    dst: &mut [u8],
    out_start: usize,
    out_end: usize,
    repeat: &mut usize,
) -> Result<(), Error> {
    #[cfg(feature = "simd")]
    {
        let level = fearless_simd::Level::new();
        fearless_simd::dispatch!(
            level,
            simd => run_commands_fast_with::<SUB, CHECK_DIST, _>(
                cmds,
                lits_padded,
                lit_cnt,
                offsets_padded,
                dst,
                out_start,
                out_end,
                repeat,
                SimdCmdKernel(simd),
            )
        )
    }
    #[cfg(not(feature = "simd"))]
    {
        run_commands_fast_with::<SUB, CHECK_DIST, _>(
            cmds,
            lits_padded,
            lit_cnt,
            offsets_padded,
            dst,
            out_start,
            out_end,
            repeat,
            ScalarCmdKernel,
        )
    }
}

#[allow(clippy::too_many_arguments)]
fn decode_coded_block<const FAST: bool>(
    src: &[u8],
    mut p: usize,
    pend: usize,
    dst: &mut [u8],
    out: usize,
    len: usize,
    repeat: &mut usize,
    scratch: &mut EntropyScratch,
) -> Result<usize, Error> {
    if pend - p < BLOCK_HEADER_SIZE {
        return Err(Error::InputTooShort {
            needed: p + BLOCK_HEADER_SIZE,
            actual: pend,
        });
    }

    let mode = src[p];
    let cmd_cnt = read_u24_le(src, p + 1);
    let lit_cnt = read_u24_le(src, p + 4);
    let o1_cnt = read_u24_le(src, p + 7);
    let o2_cnt = read_u24_le(src, p + 10);
    let o3_cnt = read_u24_le(src, p + 13);
    let coded = read_u16_le(src, p + 16);
    p += BLOCK_HEADER_SIZE;

    let wide_cnt = o2_cnt + o3_cnt;
    let off_cnt = o1_cnt + wide_cnt;

    if cmd_cnt < 1
        || cmd_cnt > len
        || lit_cnt > len
        || off_cnt > cmd_cnt
        || MIN_NEW_TOK_MATCH_LEN * off_cnt > len
        || mode > MODE_SUB_DELTA
        || (coded >> STREAM_CNT) != 0
    {
        return Err(Error::Corrupt(CorruptKind::InvalidBlockCounts));
    }

    let bs = out;
    let be = out + len;
    let strides_range: Range<usize> = if (mode & MODE_DELTA) != 0 {
        let cells = cell_count(bs, be);
        if pend - p < cells {
            return Err(Error::InputTooShort {
                needed: p + cells,
                actual: pend,
            });
        }
        let s_range = p..p + cells;
        for &stride in &src[s_range.clone()] {
            if stride as usize > MAX_STRIDE {
                return Err(Error::Corrupt(CorruptKind::InvalidDeltaStride(stride)));
            }
        }
        p += cells;
        s_range
    } else {
        0..0
    };

    let plain_size: [usize; STREAM_CNT] = [
        cmd_cnt,
        lit_cnt,
        o1_cnt,
        o2_cnt,
        o2_cnt,
        o3_cnt,
        o3_cnt,
        o3_cnt,
        off_cnt.div_ceil(8),
        wide_cnt.div_ceil(8),
    ];

    let mut stored_size = plain_size;
    for (s, &plain) in plain_size.iter().enumerate() {
        if ((coded >> s) & 1) != 0 {
            if plain == 0 {
                return Err(Error::Corrupt(CorruptKind::InvalidBlockCounts));
            }
            if pend - p < CODED_SIZE_BYTES {
                return Err(Error::InputTooShort {
                    needed: p + CODED_SIZE_BYTES,
                    actual: pend,
                });
            }
            stored_size[s] = read_u24_le(src, p);
            p += CODED_SIZE_BYTES;
        }
    }

    let mut locs = [StreamLoc::Src(0, 0); STREAM_CNT];
    {
        crate::zone!("entropy.decode.huffman");
        let mut plane_off = 0usize;
        let huff_table = scratch.huff.as_mut().expect("scratch initialized");
        for s in 0..STREAM_CNT {
            let sz = stored_size[s];
            if pend - p < sz {
                return Err(Error::InputTooShort {
                    needed: p + sz,
                    actual: pend,
                });
            }
            let raw_slice = &src[p..p + sz];
            if ((coded >> s) & 1) != 0 {
                let plain = plain_size[s];
                let decode_huff = if FAST {
                    huffman::decode_fast
                } else {
                    huffman::decode_scalar
                };
                match s {
                    S_CMD => {
                        decode_huff(&mut scratch.cmd[..plain], raw_slice, huff_table)?;
                        locs[s] = StreamLoc::ScratchCmd(plain);
                    }
                    S_LIT => {
                        decode_huff(&mut scratch.lit[..plain], raw_slice, huff_table)?;
                        locs[s] = StreamLoc::ScratchLit(plain);
                    }
                    _ => {
                        let start = plane_off;
                        let end = start + plain;
                        decode_huff(&mut scratch.planes[start..end], raw_slice, huff_table)?;
                        locs[s] = StreamLoc::ScratchPlane(start, end);
                        plane_off = end + STREAM_PAD;
                    }
                }
            } else {
                locs[s] = StreamLoc::Src(p, p + sz);
            }
            p += sz;
        }
    }

    // Validate flags and merge offsets into `scratch.offsets[..off_cnt]`.
    let max_dist = {
        crate::zone!("entropy.decode.offset_merge");
        let q_cmd = locs[S_CMD].as_slice(src, scratch);
        let q_f1 = locs[S_F1].as_slice(src, scratch);
        let q_f2 = locs[S_F2].as_slice(src, scratch);

        if !flags_ok(q_f1, off_cnt, wide_cnt) || !flags_ok(q_f2, wide_cnt, o3_cnt) {
            return Err(Error::Corrupt(CorruptKind::InvalidFlagBits));
        }
        if count_new_commands(q_cmd) != off_cnt {
            return Err(Error::Corrupt(CorruptKind::InvalidBlockCounts));
        }

        if FAST && o2_cnt > 0 && o3_cnt > 0 {
            let need = merge_tmp_len(wide_cnt);
            if scratch.merge_tmp.len() < need {
                scratch.merge_tmp.resize(need, 0);
            }
        }

        // Extract immutable plane slices via local bindings on individual scratch fields
        // so `scratch.offsets` and `scratch.merge_tmp` can be mutably borrowed simultaneously.
        let slice_of = |loc: StreamLoc| -> &[u8] {
            match loc {
                StreamLoc::Src(s, e) => &src[s..e],
                StreamLoc::ScratchCmd(l) => &scratch.cmd[..l],
                StreamLoc::ScratchLit(l) => &scratch.lit[..l],
                StreamLoc::ScratchPlane(s, e) => &scratch.planes[s..e],
            }
        };
        let md = if FAST {
            merge_offsets_with_scratch(
                slice_of(locs[S_O1]),
                slice_of(locs[S_O2L]),
                slice_of(locs[S_O2H]),
                slice_of(locs[S_O3L]),
                slice_of(locs[S_O3M]),
                slice_of(locs[S_O3H]),
                slice_of(locs[S_F1]),
                slice_of(locs[S_F2]),
                &mut scratch.merge_tmp,
                &mut scratch.offsets[..off_cnt],
            )
        } else {
            merge_offsets_scalar(
                slice_of(locs[S_O1]),
                slice_of(locs[S_O2L]),
                slice_of(locs[S_O2H]),
                slice_of(locs[S_O3L]),
                slice_of(locs[S_O3M]),
                slice_of(locs[S_O3H]),
                slice_of(locs[S_F1]),
                slice_of(locs[S_F2]),
                &mut scratch.offsets[..off_cnt],
            )
        };
        scratch.offsets[off_cnt..off_cnt + CMD_GROUP].fill(INITIAL_DIS as u32);
        md
    };

    {
        crate::zone!("entropy.decode.commands");
        let is_sub = (mode & MODE_SUB) != 0;
        if FAST {
            // Ensure at least `len + CMD_LIT_WIN` readable bytes at the literal slice
            // so the 4-command window loop can run right up to the end of the block.
            let lit_need = len + CMD_LIT_WIN;
            if let StreamLoc::Src(s, e) = locs[S_LIT]
                && src.len() - s < lit_need
            {
                scratch.lit[..lit_cnt].copy_from_slice(&src[s..e]);
                locs[S_LIT] = StreamLoc::ScratchLit(lit_cnt);
            }
            let q_cmd = locs[S_CMD].as_slice(src, scratch);
            let lits_padded: &[u8] = match locs[S_LIT] {
                StreamLoc::Src(s, _) => &src[s..s + lit_need],
                StreamLoc::ScratchLit(_) => &scratch.lit[..lit_need],
                _ => unreachable!(),
            };
            let offsets_padded = &scratch.offsets[..off_cnt + CMD_GROUP];
            let check_dist = (max_dist as usize) > bs;
            match (is_sub, check_dist) {
                (false, false) => run_commands_fast::<false, false>(
                    q_cmd,
                    lits_padded,
                    lit_cnt,
                    offsets_padded,
                    dst,
                    bs,
                    be,
                    repeat,
                )?,
                (false, true) => run_commands_fast::<false, true>(
                    q_cmd,
                    lits_padded,
                    lit_cnt,
                    offsets_padded,
                    dst,
                    bs,
                    be,
                    repeat,
                )?,
                (true, false) => run_commands_fast::<true, false>(
                    q_cmd,
                    lits_padded,
                    lit_cnt,
                    offsets_padded,
                    dst,
                    bs,
                    be,
                    repeat,
                )?,
                (true, true) => run_commands_fast::<true, true>(
                    q_cmd,
                    lits_padded,
                    lit_cnt,
                    offsets_padded,
                    dst,
                    bs,
                    be,
                    repeat,
                )?,
            }
        } else {
            let q_cmd = locs[S_CMD].as_slice(src, scratch);
            let q_lit = locs[S_LIT].as_slice(src, scratch);
            run_commands_scalar(
                q_cmd,
                q_lit,
                &scratch.offsets[..off_cnt],
                dst,
                bs,
                be,
                is_sub,
                repeat,
            )?;
        }
    }

    if (mode & MODE_DELTA) != 0 {
        crate::zone!("entropy.decode.delta_restore");
        if FAST {
            delta_restore_block(dst, bs, be, &src[strides_range]);
        } else {
            delta_restore_block_scalar(dst, bs, be, &src[strides_range]);
        }
    }

    Ok(p)
}

/// Inspect a raw Entropy stream without producing decoded output.
///
/// Validates stream framing, block modes, headers, DELTA strides, and coded-stream sizes,
/// returning per-block structural statistics.
pub fn inspect_stream(src: &[u8]) -> Result<EntropyStats, Error> {
    let hdr = Header::parse(src)?;
    if hdr.format != Format::Entropy {
        return Err(Error::InvalidFlags(hdr.format.flags()));
    }
    let n = hdr.uncompressed_len_usize()?;
    let mut stats = EntropyStats {
        uncompressed_len: n,
        compressed_len: src.len(),
        is_small: hdr.is_small(),
        ..EntropyStats::default()
    };

    if hdr.is_small() {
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
        return Ok(stats);
    }

    if src.len() < HEADER_SIZE + RAW_SIZE {
        return Err(Error::InputTooShort {
            needed: HEADER_SIZE + RAW_SIZE,
            actual: src.len(),
        });
    }

    let pend = src.len() - RAW_SIZE;
    let mut p = HEADER_SIZE;
    let mut out = PREFIX_SIZE;
    let body_end = n - SUFFIX_SIZE;
    let mut index = 0usize;

    while out < body_end {
        let len = block_len(out, body_end);
        if p >= pend {
            return Err(Error::InputTooShort {
                needed: p + 1,
                actual: pend,
            });
        }
        let mode = src[p];
        if mode == MODE_STORED {
            if pend - p < 1 + len {
                return Err(Error::InputTooShort {
                    needed: p + 1 + len,
                    actual: pend,
                });
            }
            p += 1 + len;
            stats.stored_blocks += 1;
            stats.blocks.push(EntropyBlockStats {
                index,
                output_len: len,
                mode,
                ..EntropyBlockStats::default()
            });
        } else if mode <= MODE_SUB_DELTA {
            if pend - p < BLOCK_HEADER_SIZE {
                return Err(Error::InputTooShort {
                    needed: p + BLOCK_HEADER_SIZE,
                    actual: pend,
                });
            }
            let cmd_cnt = read_u24_le(src, p + 1);
            let lit_cnt = read_u24_le(src, p + 4);
            let o1_cnt = read_u24_le(src, p + 7);
            let o2_cnt = read_u24_le(src, p + 10);
            let o3_cnt = read_u24_le(src, p + 13);
            let coded = read_u16_le(src, p + 16);
            p += BLOCK_HEADER_SIZE;

            let wide_cnt = o2_cnt + o3_cnt;
            let off_cnt = o1_cnt + wide_cnt;
            if cmd_cnt < 1
                || cmd_cnt > len
                || lit_cnt > len
                || off_cnt > cmd_cnt
                || MIN_NEW_TOK_MATCH_LEN * off_cnt > len
                || (coded >> STREAM_CNT) != 0
            {
                return Err(Error::Corrupt(CorruptKind::InvalidBlockCounts));
            }

            let delta_strides = if (mode & MODE_DELTA) != 0 {
                let cells = cell_count(out, out + len);
                if pend - p < cells {
                    return Err(Error::InputTooShort {
                        needed: p + cells,
                        actual: pend,
                    });
                }
                let strides = src[p..p + cells].to_vec();
                for &s in &strides {
                    if s as usize > MAX_STRIDE {
                        return Err(Error::Corrupt(CorruptKind::InvalidDeltaStride(s)));
                    }
                }
                p += cells;
                strides
            } else {
                Vec::new()
            };

            let plain_size: [usize; STREAM_CNT] = [
                cmd_cnt,
                lit_cnt,
                o1_cnt,
                o2_cnt,
                o2_cnt,
                o3_cnt,
                o3_cnt,
                o3_cnt,
                off_cnt.div_ceil(8),
                wide_cnt.div_ceil(8),
            ];
            let mut stored_size = plain_size;
            for (s, &plain) in plain_size.iter().enumerate() {
                if ((coded >> s) & 1) != 0 {
                    if plain == 0 {
                        return Err(Error::Corrupt(CorruptKind::InvalidBlockCounts));
                    }
                    if pend - p < CODED_SIZE_BYTES {
                        return Err(Error::InputTooShort {
                            needed: p + CODED_SIZE_BYTES,
                            actual: pend,
                        });
                    }
                    stored_size[s] = read_u24_le(src, p);
                    p += CODED_SIZE_BYTES;
                }
            }
            for &sz in &stored_size {
                if pend - p < sz {
                    return Err(Error::InputTooShort {
                        needed: p + sz,
                        actual: pend,
                    });
                }
                p += sz;
            }

            stats.coded_blocks += 1;
            stats.total_cmds += cmd_cnt as u64;
            stats.total_lits += lit_cnt as u64;
            stats.total_o1 += o1_cnt as u64;
            stats.total_o2 += o2_cnt as u64;
            stats.total_o3 += o3_cnt as u64;
            stats.blocks.push(EntropyBlockStats {
                index,
                output_len: len,
                mode,
                coded_mask: coded,
                cmd_cnt,
                lit_cnt,
                o1_cnt,
                o2_cnt,
                o3_cnt,
                delta_strides,
            });
        } else {
            return Err(Error::Corrupt(CorruptKind::InvalidBlockMode(mode)));
        }

        out += len;
        index += 1;
    }

    if p != pend {
        return Err(Error::TrailingInput {
            consumed: p + RAW_SIZE,
            total: src.len(),
        });
    }

    Ok(stats)
}

#[cfg(test)]
mod tests {
    use alloc::{vec, vec::Vec};

    use super::*;
    use crate::{
        Decoder,
        codebook::{ENTROPY_CODEBOOK_SIZE, EntropyKind},
        entropy::{
            MIN_DIS, MODE_VANILLA,
            huffman::{PAYLOAD_SPLIT, TABLE_FLAT},
        },
        fixtures,
    };

    fn prng_byte(state: &mut u32) -> u8 {
        *state = state.wrapping_mul(1_103_515_245).wrapping_add(12_345);
        (*state >> 16) as u8
    }

    /// Direct port of upstream `tests/roundtrip.cpp`'s `entropy_builder`.
    struct EntropyBuilder {
        n: usize,
        seed: u32,
        out: Vec<u8>,
        body: Vec<u8>,
        rep: usize,
        mode: u8,
        coded: u32,
        start: usize,
        strides: Vec<u8>,
        st: [Vec<u8>; STREAM_CNT],
        f1: Vec<u8>,
        f2: Vec<u8>,
        o_cnt: [u32; 3],
    }

    impl EntropyBuilder {
        fn new(n: usize, mut seed: u32) -> Self {
            let mut out = Vec::with_capacity(n);
            for _ in 0..PREFIX_SIZE {
                out.push(prng_byte(&mut seed));
            }
            Self {
                n,
                seed,
                out,
                body: Vec::new(),
                rep: MIN_DIS,
                mode: 0,
                coded: 0,
                start: 0,
                strides: Vec::new(),
                st: core::array::from_fn(|_| Vec::new()),
                f1: Vec::new(),
                f2: Vec::new(),
                o_cnt: [0; 3],
            }
        }

        fn block_end(&self) -> usize {
            ((self.out.len() / BLOCK_SIZE + 1) * BLOCK_SIZE).min(self.n - SUFFIX_SIZE)
        }

        fn open_end(&self) -> usize {
            ((self.start / BLOCK_SIZE + 1) * BLOCK_SIZE).min(self.n - SUFFIX_SIZE)
        }

        fn begin(&mut self, mode: u8, coded: u32, mut strides: Vec<u8>) {
            self.mode = mode;
            self.coded = coded;
            self.start = self.out.len();
            if (mode & MODE_DELTA) != 0 {
                let cells = (self.open_end() - 1) / CELL_SIZE - self.start / CELL_SIZE + 1;
                strides.resize(cells, 0);
            }
            self.strides = strides;
            for v in &mut self.st {
                v.clear();
            }
            self.f1.clear();
            self.f2.clear();
            self.o_cnt = [0; 3];
        }

        fn tok(&mut self, kind: EntropyKind, lit: u8, len: u8, dis: usize) -> bool {
            let Some(c) = (0..ENTROPY_CODEBOOK_SIZE).find(|&i| {
                let e = ENTROPY_CODEBOOK[i];
                e.kind == kind && e.lit == lit && e.len == len
            }) else {
                return false;
            };
            let eff_dis = if kind == EntropyKind::N { dis } else { self.rep };
            if len > 0 && eff_dis > self.out.len() + lit as usize {
                return false;
            }
            self.st[0].push(c as u8);
            for _ in 0..lit {
                let v = prng_byte(&mut self.seed);
                self.st[1].push(v);
                let byte = if (self.mode & MODE_SUB) != 0 {
                    v.wrapping_add(self.out[self.out.len() - self.rep])
                } else {
                    v
                };
                self.out.push(byte);
            }
            if kind == EntropyKind::N {
                self.rep = dis;
                let v = dis - MIN_DIS;
                let w = if v < 256 {
                    0
                } else if v < 65_536 {
                    1
                } else {
                    2
                };
                self.o_cnt[w] += 1;
                self.f1.push(u8::from(w > 0));
                if w > 0 {
                    self.f2.push(u8::from(w > 1));
                }
                let first = match w {
                    0 => 2,
                    1 => 3,
                    _ => 5,
                };
                for b in 0..=w {
                    self.st[first + b].push((v >> (8 * b)) as u8);
                }
            }
            for _ in 0..len {
                let b = self.out[self.out.len() - self.rep];
                self.out.push(b);
            }
            true
        }

        fn pad(&mut self) {
            while self.out.len() < self.open_end() {
                let take = (self.open_end() - self.out.len()).min(15) as u8;
                assert!(self.tok(EntropyKind::R, take, 0, 0));
            }
        }

        fn put(v: &mut Vec<u8>, x: u64, bytes: usize) {
            for b in 0..bytes {
                v.push((x >> (8 * b)) as u8);
            }
        }

        fn huffman_8bit(plain: &[u8]) -> Vec<u8> {
            let mut p = vec![TABLE_FLAT];
            p.extend(core::iter::repeat_n(0x88u8, 128));
            let m = plain.len();
            let mut sizes = Vec::new();
            for k in 0..PAYLOAD_SPLIT {
                let mut cnt = 0u64;
                let mut j = k;
                while j < m {
                    p.push(plain[m - 1 - j].reverse_bits());
                    j += PAYLOAD_SPLIT;
                    cnt += 1;
                }
                if k + 1 < PAYLOAD_SPLIT {
                    Self::put(&mut sizes, cnt, 2);
                }
            }
            p.extend_from_slice(&sizes);
            p
        }

        fn end(&mut self) {
            let be = self.out.len();
            if (self.mode & MODE_DELTA) != 0 {
                let c0 = self.start / CELL_SIZE;
                let mut c = c0;
                while c * CELL_SIZE < be {
                    let s = self.strides[c - c0] as usize;
                    if s > 0 {
                        for i in self.start.max(c * CELL_SIZE)..be.min((c + 1) * CELL_SIZE) {
                            self.out[i] = self.out[i].wrapping_add(self.out[i - s]);
                        }
                    }
                    c += 1;
                }
            }

            let pack = |flags: &[u8]| -> Vec<u8> {
                let mut v = vec![0u8; flags.len().div_ceil(8)];
                for (i, &bit) in flags.iter().enumerate() {
                    v[i >> 3] |= bit << (i & 7);
                }
                v
            };
            self.st[8] = pack(&self.f1);
            self.st[9] = pack(&self.f2);

            self.body.push(self.mode);
            Self::put(&mut self.body, self.st[0].len() as u64, 3);
            Self::put(&mut self.body, self.st[1].len() as u64, 3);
            for c in self.o_cnt {
                Self::put(&mut self.body, c as u64, 3);
            }
            let mut stored: [Vec<u8>; STREAM_CNT] = core::array::from_fn(|_| Vec::new());
            let mut map = 0u32;
            for s in 0..STREAM_CNT {
                let code = ((self.coded >> s) & 1) != 0 && !self.st[s].is_empty();
                stored[s] = if code {
                    Self::huffman_8bit(&self.st[s])
                } else {
                    self.st[s].clone()
                };
                map |= u32::from(code) << s;
            }
            Self::put(&mut self.body, map as u64, 2);
            if (self.mode & MODE_DELTA) != 0 {
                self.body.extend_from_slice(&self.strides);
            }
            for (s, v) in stored.iter().enumerate() {
                if ((map >> s) & 1) != 0 {
                    Self::put(&mut self.body, v.len() as u64, 3);
                }
            }
            for v in &stored {
                self.body.extend_from_slice(v);
            }
        }

        fn stored_block(&mut self) {
            let be = self.block_end();
            self.body.push(MODE_STORED);
            while self.out.len() < be {
                let b = prng_byte(&mut self.seed);
                self.out.push(b);
                self.body.push(b);
            }
        }

        fn finish(&mut self) -> (Vec<u8>, Vec<u8>) {
            assert_eq!(self.out.len(), self.n - SUFFIX_SIZE);
            while self.out.len() < self.n {
                self.out.push(prng_byte(&mut self.seed));
            }
            let mut s = Vec::new();
            Self::put(&mut s, (self.n as u64) | (2u64 << 56), 8);
            s.extend_from_slice(&self.body);
            s.extend_from_slice(&self.out[..PREFIX_SIZE]);
            s.extend_from_slice(&self.out[self.n - SUFFIX_SIZE..]);
            (s, self.out.clone())
        }
    }

    fn verify_handbuilt(b: &mut EntropyBuilder, name: &str) {
        let (stream, expected) = b.finish();
        let n = expected.len();
        let mut dst = vec![0xCCu8; n];
        let written = decode_into(&stream, &mut dst)
            .unwrap_or_else(|e| panic!("[{name}] decode_into failed: {e:?}"));
        assert_eq!(written, n, "[{name}] written len");
        assert_eq!(dst, expected, "[{name}] decoded bytes");

        // Differential check against the scalar oracle.
        let mut dst_scalar = vec![0x55u8; n];
        let written_s = decode_scalar(&stream, &mut dst_scalar)
            .unwrap_or_else(|e| panic!("[{name}] decode_scalar failed: {e:?}"));
        assert_eq!(written_s, n);
        assert_eq!(dst, dst_scalar, "[{name}] fast vs scalar mismatch");

        // Verify inspect_stream succeeds on valid stream.
        let stats = inspect_stream(&stream)
            .unwrap_or_else(|e| panic!("[{name}] inspect_stream failed: {e:?}"));
        assert_eq!(stats.uncompressed_len, n);

        // Verify exact stream length enforcement and dst_cap check.
        assert!(decode_into(&stream[..stream.len() - 1], &mut dst).is_err());
        let mut extended = stream.clone();
        extended.push(0);
        assert!(decode_into(&extended, &mut dst).is_err());
        assert!(decode_into(&stream, &mut dst[..n - 1]).is_err());
    }

    #[test]
    fn roundtrip_cpp_handbuilt_stored_and_all_modes() {
        // Smallest input with a block: one stored block of 49 bytes (n = 129)
        {
            let mut b = EntropyBuilder::new(129, 1);
            b.stored_block();
            verify_handbuilt(&mut b, "stored-49");
        }
        // Two stored blocks (n = 300_000)
        {
            let mut b = EntropyBuilder::new(300_000, 2);
            b.stored_block();
            b.stored_block();
            verify_handbuilt(&mut b, "stored-two-blocks");
        }
        // Every mode (0..=3) x coded masks (0, 0x3FF, 0x003)
        for mode in 0..=3u8 {
            for coded in [0u32, 0x3FF, 0x003] {
                let mut b = EntropyBuilder::new(20_000, 3 + u32::from(mode));
                let strides = vec![0, 1, 32, 3, 0];
                b.begin(mode, coded, strides);
                let mut ok = b.tok(EntropyKind::R, 0, 5, 0)
                    && b.tok(EntropyKind::N, 0, 3, 32)
                    && b.tok(EntropyKind::R, 4, 32, 0)
                    && b.tok(EntropyKind::R, 15, 0, 0)
                    && b.tok(EntropyKind::N, 15, 3, 47)
                    && b.tok(EntropyKind::R, 0, 32, 0)
                    && b.tok(EntropyKind::R, 0, 1, 0);
                for _ in 0..40 {
                    ok = ok && b.tok(EntropyKind::R, 15, 0, 0);
                }
                ok = ok
                    && b.tok(EntropyKind::N, 4, 32, 287)
                    && b.tok(EntropyKind::N, 0, 4, 288)
                    && b.tok(EntropyKind::N, 1, 3, 40)
                    && b.tok(EntropyKind::N, 0, 32, 700)
                    && b.tok(EntropyKind::R, 1, 1, 0);
                for i in 0..300usize {
                    if !ok {
                        break;
                    }
                    let at = b.out.len();
                    let dis = 32 + (at * 7 + i * 131) % (at - 40);
                    ok = b.tok(EntropyKind::N, 1, 3, dis)
                        && b.tok(EntropyKind::R, (1 + i % 15) as u8, 0, 0);
                    if i % 3 == 0 {
                        ok = ok && b.tok(EntropyKind::R, 0, (1 + i % 32) as u8, 0);
                    }
                }
                assert!(ok);
                b.pad();
                b.end();
                verify_handbuilt(&mut b, "mode-coded");
            }
        }
    }

    #[test]
    fn roundtrip_cpp_three_blocks_repeat_carries_across_stored() {
        let mut b = EntropyBuilder::new(2 * BLOCK_SIZE + 30_000, 9);
        b.begin(MODE_VANILLA, 0x3FF, Vec::new());
        let mut ok = true;
        for _ in 0..6000 {
            ok = ok && b.tok(EntropyKind::R, 15, 0, 0);
        }
        for i in 0..2000usize {
            if !ok {
                break;
            }
            let at = b.out.len();
            let dis = if i % 3 == 0 {
                65_568 + (i * 37) % (at - 65_600)
            } else if i % 3 == 1 {
                288 + (i * 91) % 60_000
            } else {
                32 + i % 256
            };
            ok = b.tok(EntropyKind::N, 0, 4, dis)
                && b.tok(EntropyKind::R, (1 + i % 5) as u8, 0, 0);
        }
        ok = ok && b.tok(EntropyKind::N, 0, 32, 70_001);
        b.pad();
        b.end();

        // Block 1: stored (must preserve repeat distance = 70_001)
        b.stored_block();

        // Block 2: SUB + DELTA starting with R(4, 32) at carried distance 70_001
        b.begin(MODE_SUB_DELTA, 0x002, vec![4u8; 8]);
        ok = ok && b.tok(EntropyKind::R, 4, 32, 0);
        for i in 0..500usize {
            if !ok {
                break;
            }
            ok = b.tok(EntropyKind::N, 15, 3, 262_144 + i * 500)
                && b.tok(EntropyKind::R, 0, 7, 0);
        }
        assert!(ok);
        b.pad();
        b.end();

        verify_handbuilt(&mut b, "three-blocks");
    }

    #[test]
    fn worked_ramp256_l11_hand_constructed() {
        // Exact 148-byte ramp256 L11 stream documented in design/port/codec0.gpt62a.md §4:
        // 8B header + 18B block header + 8 cmds + 32 lits + 1 o1 + 1 f1 + 80B raw edges.
        let plain = fixtures::ramp256();
        let mut s = Vec::with_capacity(148);
        // Header: n=256, flags=0x02
        s.extend_from_slice(&(256u64 | (0x02u64 << 56)).to_le_bytes());
        // Block header: mode=0, cmd_cnt=8, lit_cnt=32, o1=1, o2=0, o3=0, coded=0
        s.push(MODE_VANILLA);
        for cnt in [8u32, 32, 1, 0, 0] {
            s.extend_from_slice(&cnt.to_le_bytes()[..3]);
        }
        s.extend_from_slice(&0u16.to_le_bytes());
        // 8 commands: R(15,0)=14, R(2,0)=1, R(15,0)=14, N(0,32)=253 (0xfd),
        // R(0,16)=90, R(0,32)=129, R(0,32)=129, R(0,32)=129
        s.extend_from_slice(&[14, 1, 14, 0xfd, 90, 129, 129, 129]);
        // 32 literals: 0x20..0x3f
        for b in 32..64u8 {
            s.push(b);
        }
        // 1 o1 byte: 0x20 => dist = 32 + 32 = 64
        s.push(0x20);
        // 1 f1 byte: 0x00 => 1-byte offset
        s.push(0x00);
        // 32B raw prefix: 0x00..0x1f
        s.extend_from_slice(&plain[..PREFIX_SIZE]);
        // 48B raw suffix: 0x10..0x3f
        s.extend_from_slice(&plain[256 - SUFFIX_SIZE..]);
        assert_eq!(s.len(), 148);

        let mut dst = vec![0u8; 256];
        let mut decoder = Decoder::new();
        let written = decoder.decode_into(&s, &mut dst).unwrap();
        assert_eq!(written, 256);
        assert_eq!(dst, plain);

        let stats = inspect_stream(&s).unwrap();
        assert_eq!(stats.coded_blocks, 1);
        assert_eq!(stats.stored_blocks, 0);
        assert_eq!(stats.blocks[0].mode, MODE_VANILLA);
        assert_eq!(stats.blocks[0].coded_mask, 0);
    }

    #[test]
    fn small_mode_boundaries_and_reusable_scratch() {
        let mut decoder = Decoder::new();
        for n in [0usize, 1, 32, 127, 128] {
            let plain: Vec<u8> = (0..n).map(|i| (i * 13 + 7) as u8).collect();
            let mut s = Vec::with_capacity(HEADER_SIZE + n);
            s.extend_from_slice(&((n as u64) | (0x02u64 << 56)).to_le_bytes());
            s.extend_from_slice(&plain);

            let mut dst = vec![0xAAu8; n];
            assert_eq!(decoder.decode_into(&s, &mut dst).unwrap(), n);
            assert_eq!(dst, plain);

            // Trailing byte rejected in small mode
            s.push(0);
            assert!(matches!(
                decoder.decode_into(&s, &mut dst),
                Err(Error::TrailingInput { .. })
            ));
        }

        // Reuse the same Decoder across multiple coded blocks of growing and shrinking sizes.
        for &n in &[200usize, 20_000, 500, 15_000] {
            let mut b = EntropyBuilder::new(n, n as u32);
            b.begin(MODE_SUB_DELTA, 0x3FF, vec![4u8; cell_count(32, n - 48)]);
            b.pad();
            b.end();
            let (s, expected) = b.finish();
            let mut dst = vec![0u8; n];
            assert_eq!(decoder.decode_into(&s, &mut dst).unwrap(), n);
            assert_eq!(dst, expected);
        }
    }

    #[test]
    fn rejects_malformed_entropy_streams() {
        // Too short for normal mode trailer
        let mut s = vec![0u8; HEADER_SIZE + RAW_SIZE - 1];
        s[..8].copy_from_slice(&(129u64 | (0x02u64 << 56)).to_le_bytes());
        assert!(matches!(
            decode_into(&s, &mut [0u8; 129]),
            Err(Error::InputTooShort { .. })
        ));

        // Invalid block mode (5)
        let mut b = EntropyBuilder::new(200, 42);
        b.stored_block();
        let (mut valid, _) = b.finish();
        valid[HEADER_SIZE] = 5;
        assert_eq!(
            decode_into(&valid, &mut [0u8; 200]),
            Err(Error::Corrupt(CorruptKind::InvalidBlockMode(5)))
        );

        // Invalid DELTA stride (33 > 32)
        let mut b = EntropyBuilder::new(200, 43);
        b.begin(MODE_DELTA, 0, vec![4]);
        b.pad();
        b.end();
        let (mut bad_stride, _) = b.finish();
        bad_stride[HEADER_SIZE + BLOCK_HEADER_SIZE] = 33;
        assert_eq!(
            decode_into(&bad_stride, &mut [0u8; 200]),
            Err(Error::Corrupt(CorruptKind::InvalidDeltaStride(33)))
        );

        // Coded bit set for empty stream (o2_cnt == 0, bit S_O2L set)
        let mut b = EntropyBuilder::new(200, 44);
        b.begin(MODE_VANILLA, 0, Vec::new());
        b.pad();
        b.end();
        let (mut bad_mask, _) = b.finish();
        bad_mask[HEADER_SIZE + 16] |= 1 << S_O2L;
        assert_eq!(
            decode_into(&bad_mask, &mut [0u8; 200]),
            Err(Error::Corrupt(CorruptKind::InvalidBlockCounts))
        );

        // High unused bits set in coded mask (>= bit 10)
        let mut b = EntropyBuilder::new(200, 45);
        b.begin(MODE_VANILLA, 0, Vec::new());
        b.pad();
        b.end();
        let (mut bad_hi, _) = b.finish();
        bad_hi[HEADER_SIZE + 17] |= 0x04; // bit 10
        assert_eq!(
            decode_into(&bad_hi, &mut [0u8; 200]),
            Err(Error::Corrupt(CorruptKind::InvalidBlockCounts))
        );

        // Non-zero padding bit in f1 flag byte
        let mut b = EntropyBuilder::new(200, 46);
        b.begin(MODE_VANILLA, 0, Vec::new());
        assert!(b.tok(EntropyKind::N, 0, 3, 32));
        b.pad();
        b.end();
        let (mut bad_flags, _) = b.finish();
        // f1 is the last byte before the 80-byte raw trailer (since wide_cnt == 0, f2 is empty)
        let f1_pos = bad_flags.len() - RAW_SIZE - 1;
        bad_flags[f1_pos] = 0x80; // padding bit set
        assert_eq!(
            decode_into(&bad_flags, &mut [0u8; 200]),
            Err(Error::Corrupt(CorruptKind::InvalidFlagBits))
        );
    }

    #[test]
    fn mutation_safety_never_panics_on_corrupted_or_truncated_streams() {
        let mut b = EntropyBuilder::new(10_000, 77);
        b.begin(MODE_SUB_DELTA, 0x3FF, vec![0, 4, 16]);
        for i in 0..80usize {
            let at = b.out.len();
            let dis = 32 + (i * 37) % (at - 31).max(1);
            assert!(b.tok(EntropyKind::N, 1, 3, dis));
            assert!(b.tok(EntropyKind::R, (1 + i % 15) as u8, 0, 0));
            assert!(b.tok(EntropyKind::R, 0, (1 + i % 32) as u8, 0));
        }
        b.pad();
        b.end();
        let (stream, expected) = b.finish();
        let n = expected.len();
        let mut dst = vec![0u8; n];
        let mut dst_s = vec![0u8; n];
        let mut decoder = Decoder::new();
        let mut scratch_s = EntropyScratch::new();

        let mut seed = 0x1928_3746u32;
        let mut rnd = || -> usize {
            seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            (seed >> 8) as usize
        };

        for trial in 0..500usize {
            let mut m = stream.clone();
            if trial % 4 == 3 {
                let new_len = rnd() % m.len();
                m.truncate(new_len);
            }
            if !m.is_empty() {
                let flips = 1 + (rnd() % 3);
                for _ in 0..flips {
                    let pos = if rnd() % 2 == 0 {
                        rnd() % m.len().min(96)
                    } else {
                        rnd() % m.len()
                    };
                    m[pos] ^= 1u8 << (rnd() & 7);
                }
            }
            let r_fast = decoder.decode_into(&m, &mut dst);
            let r_scalar = decode_scalar_with_scratch(&m, &mut dst_s, &mut scratch_s);
            assert_eq!(r_fast.is_ok(), r_scalar.is_ok(), "trial {trial} ok mismatch");
            if let Ok(w) = r_fast {
                assert_eq!(w, n);
                assert_eq!(dst, dst_s, "trial {trial} decoded bytes mismatch");
            }
        }
    }

    #[test]
    fn run_commands_fast_matches_scalar_across_batch_and_sub_boundaries() {
        // Exercise exact MAX_CMD_OUT=47 batch boundaries (n >= 129 => body_len >= 49:
        // 49, 93, 94, 95, 140, 141, 142, 256), lit_cnt == 0, and both SUB=false and SUB=true.
        for mode in [MODE_VANILLA, MODE_SUB] {
            for &body_len in &[49usize, 93, 94, 95, 140, 141, 142, 256] {
                let n = PREFIX_SIZE + body_len + SUFFIX_SIZE;
                let mut b = EntropyBuilder::new(n, (body_len as u32) ^ (u32::from(mode) * 97));
                b.begin(mode, 0, Vec::new());
                // Emit a mix of R(0,32) and N(0,3) / R(15,0) right up to body_len.
                if body_len >= 47 {
                    assert!(b.tok(EntropyKind::N, 15, 3, 32));
                }
                while b.out.len() + 32 <= b.open_end() {
                    assert!(b.tok(EntropyKind::R, 0, 32, 0));
                }
                b.pad();
                b.end();
                verify_handbuilt(&mut b, "cmd-batch-boundary");
            }
            // All-matches block (lit_cnt == 0) exercising literal slack with zero literals.
            let n = PREFIX_SIZE + 128 + SUFFIX_SIZE;
            let mut b = EntropyBuilder::new(n, 555 + u32::from(mode));
            b.begin(mode, 0, Vec::new());
            for _ in 0..4 {
                assert!(b.tok(EntropyKind::R, 0, 32, 0));
            }
            b.end();
            verify_handbuilt(&mut b, "cmd-zero-lits");
        }
    }

    #[test]
    fn run_commands_windowed_64k_bridge_far_and_oob_match_scalar_all_modes() {
        // Exercise Phase 1a (dst64k prefix), the 64 KiB bridge, Phase 1b sliding 64 KiB window
        // (<= 65_535), Phase 1b long-distance fallback (> 65_535) with transitions back and forth,
        // and Phase 2 tail across all 4 block modes (0..=3: VANILLA, SUB, DELTA, SUB+DELTA).
        for mode in 0..=3u8 {
            for &n in &[65_536usize, 65_600, 70_000, 150_000] {
                let mut b = EntropyBuilder::new(n, 0xA100 + (n as u32) + u32::from(mode) * 17);
                let strides = if (mode & MODE_DELTA) != 0 {
                    vec![4u8; cell_count(PREFIX_SIZE, n - SUFFIX_SIZE)]
                } else {
                    Vec::new()
                };
                b.begin(mode, 0x003, strides);

                let r_entries: Vec<(u8, u8)> = ENTROPY_CODEBOOK
                    .iter()
                    .filter(|e| e.kind == EntropyKind::R)
                    .map(|e| (e.lit, e.len))
                    .collect();
                let n_entries: Vec<(u8, u8)> = ENTROPY_CODEBOOK
                    .iter()
                    .filter(|e| e.kind == EntropyKind::N)
                    .map(|e| (e.lit, e.len))
                    .collect();

                let mut i = 0usize;
                while b.out.len() + 64 < b.open_end() {
                    let at = b.out.len();
                    // Alternate between short distances (<= 65_535), exact 65_535 / 65_536 boundary,
                    // and far (> 65_535) 3-byte distances once past 70 KiB.
                    let dis = if at > 70_000 && i % 11 == 0 {
                        65_536 + (i * 137) % (at - 65_536)
                    } else if at > 65_536 && i % 11 == 5 {
                        65_535
                    } else {
                        32 + (i * 251 + at * 3) % (at - 31).min(65_500)
                    };
                    if i % 3 == 0 {
                        let (lit, mlen) = n_entries[i % n_entries.len()];
                        assert!(b.tok(EntropyKind::N, lit, mlen, dis));
                    } else {
                        let (lit, mlen) = r_entries[i % r_entries.len()];
                        assert!(b.tok(EntropyKind::R, lit, mlen, 0));
                    }
                    i += 1;
                }
                b.pad();
                b.end();
                verify_handbuilt(&mut b, "windowed-64k-bridge-far");
            }
        }

        // Direct differential check of out-of-bounds distance rejection inside Phase 1a (dst64k)
        // and Phase 1b (step_far) for both SUB=false and SUB=true.
        for is_sub in [false, true] {
            for &out_start in &[32usize, 70_000] {
                let body_len = 512usize;
                let out_end = out_start + body_len;
                let mut dst_f = vec![0x33u8; out_end + SUFFIX_SIZE];
                let mut dst_s = dst_f.clone();
                // 4 commands: N(0, 32) with OOB distance `out_start + 500` on command #2!
                let n_cmd = ENTROPY_CODEBOOK
                    .iter()
                    .position(|e| e.kind == EntropyKind::N && e.lit == 0 && e.len == 32)
                    .unwrap() as u8;
                let r_cmd = ENTROPY_CODEBOOK
                    .iter()
                    .position(|e| e.kind == EntropyKind::R && e.lit == 0 && e.len == 32)
                    .unwrap() as u8;
                let mut cmds = vec![r_cmd; body_len / 32];
                cmds[2] = n_cmd;
                let lits = vec![0u8; body_len + CMD_LIT_WIN];
                let offsets = vec![(out_start + 500) as u32, 32, 32, 32, 32];
                let mut rep_f = INITIAL_DIS;
                let mut rep_s = INITIAL_DIS;

                let res_f = if is_sub {
                    run_commands_fast::<true, true>(
                        &cmds,
                        &lits,
                        0,
                        &offsets,
                        &mut dst_f,
                        out_start,
                        out_end,
                        &mut rep_f,
                    )
                } else {
                    run_commands_fast::<false, true>(
                        &cmds,
                        &lits,
                        0,
                        &offsets,
                        &mut dst_f,
                        out_start,
                        out_end,
                        &mut rep_f,
                    )
                };
                let res_s = run_commands_scalar(
                    &cmds,
                    &lits[..0],
                    &offsets[..1],
                    &mut dst_s,
                    out_start,
                    out_end,
                    is_sub,
                    &mut rep_s,
                );
                assert_eq!(res_f, Err(Error::Corrupt(CorruptKind::DistanceOutOfBounds)));
                assert_eq!(res_s, Err(Error::Corrupt(CorruptKind::DistanceOutOfBounds)));
            }
        }
    }
}
