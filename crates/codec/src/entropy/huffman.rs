//! Canonical 11-bit, 12-way interleaved Huffman decoder for the Entropy format.
//!
//! Format layout:
//! `[table (flat or sparse)][bit string 0]...[bit string 11][u16 size 0]...[u16 size 10]`
//!
//! Symbol `j` (0-indexed from the END of the decoded stream, written at `out[n - 1 - j]`)
//! is decoded from bit string `j % 12`. Bits are stored LSB-first within each byte, and
//! each canonical codeword's MSB is transmitted first (so low-bit table lookup uses
//! bit-reversed codes).
//!
//! # Upstream Compatibility
//!
//! Wire-compatible with upstream `src/entropy/huffman_decoder.h` (`8abad1d`), matching
//! `MAX_CODE_LEN = 11`, `PAYLOAD_SPLIT = 12`, flat (`0`) and sparse (`1`) table formats,
//! singleton length-1 validation, Kraft-sum checks, and bit-63 marker refills.
//!
//! Implementation divergences:
//! - Replaces upstream's hand-written x86-64/AArch64 `.S` Huffman kernels with a safe
//!   128-round L1-tiled two-pass (6 + 6 bit-string) loop (`TILE_ROUNDS = 128`) keeping
//!   all 6 active bit buffers register-resident under `#![forbid(unsafe_code)]`, with an
//!   x86-64 BMI1/BMI2/LZCNT-targeted specialization under `feature = "simd"`.
//! - Retains [`build_table_scalar`], [`decode_streams_scalar`], and [`decode_scalar`]
//!   permanently as exact semantic oracles.

use crate::error::{CorruptKind, Error};

/// Number of byte symbols (`0..=255`).
pub const SYMBOL_CNT: usize = 256;
/// Maximum canonical Huffman code length (`11` bits).
pub const MAX_CODE_LEN: usize = 11;
/// Direct lookup table size (`2^11 = 2048` entries).
pub const TABLE_SIZE: usize = 1 << MAX_CODE_LEN;
/// Number of interleaved independent bit strings per coded stream.
pub const PAYLOAD_SPLIT: usize = 12;
/// Byte width of each bit-string length field (`u16`).
pub const SPLIT_SIZE_BYTES: usize = 2;
/// Trailing size-fields byte count (`(12 - 1) * 2 = 22`).
pub const SIZE_FIELDS: usize = (PAYLOAD_SPLIT - 1) * SPLIT_SIZE_BYTES;

/// Table tag: flat 128-byte nibble array.
pub const TABLE_FLAT: u8 = 0;
/// Table tag: 32-byte presence bitmap + packed nibbles for present symbols.
pub const TABLE_SPARSE: u8 = 1;
/// Presence bitmap byte count (`256 / 8 = 32`).
pub const BITMAP_BYTES: usize = SYMBOL_CNT / 8;
/// Total byte size of a flat table (`1 + 128 = 129`).
pub const FLAT_TABLE_SIZE: usize = 1 + SYMBOL_CNT / 2;

/// Symbols decoded per bit string between refills (`5 * 11 = 55 <= 56` bits).
const SYMBOLS_PER_REFILL: usize = 5;
/// Symbols written per full 12-way round (`5 * 12 = 60`).
const ROUND_SIZE: usize = SYMBOLS_PER_REFILL * PAYLOAD_SPLIT;
/// Maximum bytes a bit-string cursor advances on a 5-symbol refill (`(7 + 55) >> 3 = 7`).
const MAX_REFILL_ADVANCE: usize = 7;
/// Bit-63 sentinel marker: `leading_zeros(bits)` equals bits consumed since `p`.
pub(crate) const MARKER: u64 = 1u64 << 63;
/// Index mask for 11-bit direct lookup.
pub(crate) const TABLE_MASK: u64 = (TABLE_SIZE - 1) as u64;

/// Reusable 11-bit direct Huffman lookup table (`entry = (symbol << 8) | code_len`).
#[derive(Clone, Debug)]
#[repr(C, align(64))]
pub struct DecodeTable {
    /// Lookup entries indexed by the next `MAX_CODE_LEN` (11) LSB-first bits.
    pub entries: [u16; TABLE_SIZE],
}

impl Default for DecodeTable {
    fn default() -> Self {
        Self::new()
    }
}

impl DecodeTable {
    /// Allocate a zero-initialized decode table.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            entries: [0u16; TABLE_SIZE],
        }
    }
}

/// Compile-time 11-bit reversal lookup table.
const REVERSE_11: [u16; TABLE_SIZE] = {
    let mut table = [0u16; TABLE_SIZE];
    let mut i = 0usize;
    while i < TABLE_SIZE {
        let mut v = 0usize;
        let mut b = 0usize;
        while b < MAX_CODE_LEN {
            v |= ((i >> b) & 1) << (MAX_CODE_LEN - 1 - b);
            b += 1;
        }
        table[i] = v as u16;
        i += 1;
    }
    table
};

/// Parse a flat or sparse Huffman code-length table from `src` into `lengths`.
///
/// Returns the number of bytes consumed from `src`.
pub fn read_table(src: &[u8], lengths: &mut [u8; SYMBOL_CNT]) -> Result<usize, Error> {
    if src.is_empty() {
        return Err(Error::Corrupt(CorruptKind::InvalidHuffmanTable));
    }
    match src[0] {
        TABLE_FLAT => {
            if src.len() < FLAT_TABLE_SIZE {
                return Err(Error::Corrupt(CorruptKind::InvalidHuffmanTable));
            }
            let packed: &[u8; SYMBOL_CNT / 2] = src[1..FLAT_TABLE_SIZE].try_into().unwrap();
            for (dst_pair, &b) in lengths.as_chunks_mut::<2>().0.iter_mut().zip(packed.iter()) {
                dst_pair[0] = b & 0x0F;
                dst_pair[1] = b >> 4;
            }
            Ok(FLAT_TABLE_SIZE)
        }
        TABLE_SPARSE => {
            if src.len() < 1 + BITMAP_BYTES {
                return Err(Error::Corrupt(CorruptKind::InvalidHuffmanTable));
            }
            let bitmap: &[u8; BITMAP_BYTES] = src[1..1 + BITMAP_BYTES].try_into().unwrap();
            let mut words = [0u64; 4];
            let mut present = 0usize;
            for (w, chunk) in words.iter_mut().zip(bitmap.as_chunks::<8>().0) {
                let word = u64::from_le_bytes(*chunk);
                *w = word;
                present += word.count_ones() as usize;
            }
            let nibble_bytes = present.div_ceil(2);
            let total = 1 + BITMAP_BYTES + nibble_bytes;
            if src.len() < total {
                return Err(Error::Corrupt(CorruptKind::InvalidHuffmanTable));
            }
            let nibbles = &src[1 + BITMAP_BYTES..total];
            let mut unpacked = [0u8; SYMBOL_CNT];
            for (dst_pair, &b) in unpacked
                .as_chunks_mut::<2>()
                .0
                .iter_mut()
                .zip(nibbles.iter())
            {
                dst_pair[0] = b & 0x0F;
                dst_pair[1] = b >> 4;
            }
            lengths.fill(0);
            let mut nib_idx = 0usize;
            for (w_idx, &word) in words.iter().enumerate() {
                let mut m = word;
                let base = w_idx * 64;
                while m != 0 {
                    let bit = m.trailing_zeros() as usize;
                    lengths[base + bit] = unpacked[nib_idx & (SYMBOL_CNT - 1)];
                    nib_idx += 1;
                    m &= m - 1;
                }
            }
            Ok(total)
        }
        _ => Err(Error::Corrupt(CorruptKind::InvalidHuffmanTable)),
    }
}

/// Build the 2048-entry canonical lookup table from 256 symbol code lengths (oracle).
///
/// Validates:
/// - every code length is in `0..=11`
/// - Kraft sum equals `2^11` (complete prefix code), OR exactly one symbol has
///   non-zero length and that length is `1`.
pub fn build_table_scalar(
    lengths: &[u8; SYMBOL_CNT],
    table: &mut DecodeTable,
) -> Result<(), Error> {
    let mut counts = [0u32; MAX_CODE_LEN + 1];
    let mut single_sym = 0u16;
    let mut non_zero = 0u32;

    for (sym, &l) in lengths.iter().enumerate() {
        if l as usize > MAX_CODE_LEN {
            return Err(Error::Corrupt(CorruptKind::InvalidHuffmanTable));
        }
        if l > 0 {
            counts[l as usize] += 1;
            single_sym = sym as u16;
            non_zero += 1;
        }
    }

    let mut kraft = 0u32;
    for (l, &cnt) in counts.iter().enumerate().skip(1) {
        kraft += cnt << (MAX_CODE_LEN - l);
    }

    if kraft != TABLE_SIZE as u32 {
        // Singleton length-1 special case.
        if non_zero == 1 && counts[1] == 1 {
            let entry = (single_sym << 8) | 1;
            table.entries.fill(entry);
            return Ok(());
        }
        return Err(Error::Corrupt(CorruptKind::InvalidHuffmanTable));
    }

    // Canonical code assignment in increasing (length, symbol) order.
    let mut code = 0usize;
    for (l, &cnt) in counts.iter().enumerate().skip(1) {
        let step = 1usize << l;
        let shift = MAX_CODE_LEN - l;
        if cnt > 0 {
            for (sym, &sym_len) in lengths.iter().enumerate() {
                if sym_len as usize == l {
                    let rev = (REVERSE_11[code] as usize) >> shift;
                    let entry = ((sym as u16) << 8) | (l as u16);
                    let mut idx = rev;
                    while idx < TABLE_SIZE {
                        table.entries[idx] = entry;
                        idx += step;
                    }
                    code += 1;
                }
            }
        }
        code <<= 1;
    }

    Ok(())
}

/// Build the 2048-entry canonical lookup table using fixed depth-bucketing (`1..=11`)
/// and power-of-two doubling fills.
///
/// Semantically identical to [`build_table_scalar`]: validates `l <= 11`, complete
/// Kraft sum `== 2048` or singleton length-1 special case, ascending symbol tie order,
/// and produces bit-for-bit identical 2048-entry decode tables.
pub fn build_table_fast(
    lengths: &[u8; SYMBOL_CNT],
    table: &mut DecodeTable,
) -> Result<(), Error> {
    // Pass 1: 4-way unrolled length histogram (breaks STLF chains on runs of zeros)
    // and branchless `l <= 11` validation (`hi_bits` catches `>= 16`, buckets `12..=15` catch `12..=15`).
    let mut c0 = [0u16; 16];
    let mut c1 = [0u16; 16];
    let mut c2 = [0u16; 16];
    let mut c3 = [0u16; 16];
    let mut hi_bits = 0u8;
    for chunk in lengths.as_chunks::<4>().0 {
        let l0 = chunk[0];
        let l1 = chunk[1];
        let l2 = chunk[2];
        let l3 = chunk[3];
        hi_bits |= l0 | l1 | l2 | l3;
        c0[(l0 & 15) as usize] += 1;
        c1[(l1 & 15) as usize] += 1;
        c2[(l2 & 15) as usize] += 1;
        c3[(l3 & 15) as usize] += 1;
    }
    let too_long = (hi_bits & 0xF0) as u16
        | c0[12] | c1[12] | c2[12] | c3[12]
        | c0[13] | c1[13] | c2[13] | c3[13]
        | c0[14] | c1[14] | c2[14] | c3[14]
        | c0[15] | c1[15] | c2[15] | c3[15];
    if too_long != 0 {
        return Err(Error::Corrupt(CorruptKind::InvalidHuffmanTable));
    }

    // Prefix offsets for buckets `1..=11` and Kraft sum check.
    let mut start = [0u16; MAX_CODE_LEN + 2];
    let mut kraft = 0u32;
    let mut total = 0u16;
    for l in 1..=MAX_CODE_LEN {
        let cnt = (c0[l] + c1[l] + c2[l] + c3[l]) as u32;
        kraft += cnt << (MAX_CODE_LEN - l);
        start[l] = total;
        total += cnt as u16;
    }
    start[MAX_CODE_LEN + 1] = total;

    if kraft != TABLE_SIZE as u32 {
        // Singleton length-1 special case (`total == 1 && counts[1] == 1`).
        if total == 1 && start[2] == 1 {
            let single_sym = lengths.iter().position(|&l| l == 1).unwrap() as u16;
            table.entries.fill((single_sym << 8) | 1);
            return Ok(());
        }
        return Err(Error::Corrupt(CorruptKind::InvalidHuffmanTable));
    }

    // Pass 2: scatter active `(symbol << 8) | length` entries into depth buckets in
    // ascending symbol order. `u64 == 0` fast-skips 8 absent symbols at once; within
    // non-zero words, absent symbols (`l == 0`) scatter harmlessly into `order[256..512]`
    // so there are no per-byte branches.
    let mut cursor = [0u16; 16];
    cursor[0] = SYMBOL_CNT as u16;
    cursor[1..=MAX_CODE_LEN].copy_from_slice(&start[1..=MAX_CODE_LEN]);
    let mut order = [0u16; SYMBOL_CNT * 2];
    for (w_idx, chunk) in lengths.as_chunks::<8>().0.iter().enumerate() {
        if u64::from_le_bytes(*chunk) == 0 {
            continue;
        }
        let base = w_idx * 8;
        for (k, &l_byte) in chunk.iter().enumerate() {
            let l = (l_byte & 15) as usize;
            let pos = cursor[l] as usize;
            cursor[l] = (pos + 1) as u16;
            order[pos & (SYMBOL_CNT * 2 - 1)] = (((base + k) as u16) << 8) | (l as u16);
        }
    }

    // Pass 3: grow the 2048-entry table by power-of-two doubling. At depth `l`,
    // `entries[0..2^(l-1)]` already replicates every shorter code, so copying it into
    // `entries[2^(l-1)..2^l]` extends all shorter codes before placing each length-`l`
    // entry once at its bit-reversed `l`-bit slot.
    let entries = &mut table.entries;
    let mut i = 0usize;
    let mut code = 0usize;
    let mut size = 1usize;
    for l in 1..=MAX_CODE_LEN {
        if i > 0 {
            let (lo, hi) = entries[..size * 2].split_at_mut(size);
            if size >= 16 {
                for (dst_c, src_c) in hi
                    .as_chunks_mut::<16>()
                    .0
                    .iter_mut()
                    .zip(lo.as_chunks::<16>().0)
                {
                    *dst_c = *src_c;
                }
            } else {
                for (d, &s) in hi.iter_mut().zip(lo.iter()) {
                    *d = s;
                }
            }
        }
        size <<= 1;
        code <<= 1;
        let end_l = start[l + 1] as usize;
        let shift = MAX_CODE_LEN - l;
        while i < end_l {
            let rev = (REVERSE_11[code & (TABLE_SIZE - 1)] as usize) >> shift;
            entries[rev & (TABLE_SIZE - 1)] = order[i & (SYMBOL_CNT - 1)];
            code += 1;
            i += 1;
        }
    }

    Ok(())
}

/// Split a Huffman payload (immediately after the table) into its 12 bit strings.
#[inline]
pub fn split_bitstrings(payload: &[u8]) -> Result<[&[u8]; PAYLOAD_SPLIT], Error> {
    if payload.len() < SIZE_FIELDS {
        return Err(Error::Corrupt(CorruptKind::InvalidHuffmanStream));
    }
    let fields_start = payload.len() - SIZE_FIELDS;
    let fields = &payload[fields_start..];
    let mut strings: [&[u8]; PAYLOAD_SPLIT] = [&[]; PAYLOAD_SPLIT];
    let mut at = 0usize;
    for k in 0..(PAYLOAD_SPLIT - 1) {
        let sz = u16::from_le_bytes([fields[2 * k], fields[2 * k + 1]]) as usize;
        if sz > fields_start - at {
            return Err(Error::Corrupt(CorruptKind::InvalidHuffmanStream));
        }
        strings[k] = &payload[at..at + sz];
        at += sz;
    }
    strings[PAYLOAD_SPLIT - 1] = &payload[at..fields_start];
    Ok(strings)
}

/// Peek the next `MAX_CODE_LEN` (11) LSB-first bits starting at `bit_pos`,
/// zero-padding past the end of `bytes`.
#[inline(always)]
fn peek_11_checked(bytes: &[u8], bit_pos: usize) -> usize {
    let byte_idx = bit_pos >> 3;
    let bit_off = bit_pos & 7;
    let b0 = bytes.get(byte_idx).copied().unwrap_or(0) as u32;
    let b1 = bytes.get(byte_idx + 1).copied().unwrap_or(0) as u32;
    let b2 = bytes.get(byte_idx + 2).copied().unwrap_or(0) as u32;
    let word = b0 | (b1 << 8) | (b2 << 16);
    ((word >> bit_off) as usize) & (TABLE_SIZE - 1)
}

/// Exact scalar oracle for decoding the 12 bit strings of a Huffman payload into `out`.
///
/// Never reads outside `payload` or writes outside `out`. Enforces exact consumption
/// of every bit string (last codeword ends inside the bit string's last byte).
pub fn decode_streams_scalar(
    out: &mut [u8],
    payload: &[u8],
    table: &DecodeTable,
) -> Result<(), Error> {
    let strings = split_bitstrings(payload)?;
    let n = out.len();
    let mut bit_pos = [0usize; PAYLOAD_SPLIT];
    let max_bits: [usize; PAYLOAD_SPLIT] = core::array::from_fn(|k| strings[k].len() * 8);

    for j in 0..n {
        let k = j % PAYLOAD_SPLIT;
        let bp = bit_pos[k];
        let idx = peek_11_checked(strings[k], bp);
        let entry = table.entries[idx];
        let code_len = (entry & 0x0F) as usize;
        let sym = (entry >> 8) as u8;
        let next_bp = bp + code_len;
        if next_bp > max_bits[k] {
            return Err(Error::Corrupt(CorruptKind::InvalidHuffmanStream));
        }
        bit_pos[k] = next_bp;
        out[n - 1 - j] = sym;
    }

    for k in 0..PAYLOAD_SPLIT {
        if bit_pos[k].div_ceil(8) != strings[k].len() {
            return Err(Error::Corrupt(CorruptKind::InvalidHuffmanStream));
        }
    }
    Ok(())
}

/// Decode a complete Huffman-coded stream (`table + 12 bit strings + 11 u16 sizes`)
/// into `out` using the scalar oracle.
///
/// Precondition: `!out.is_empty()`.
pub fn decode_scalar(out: &mut [u8], src: &[u8], table: &mut DecodeTable) -> Result<(), Error> {
    debug_assert!(!out.is_empty());
    let mut lengths = [0u8; SYMBOL_CNT];
    let table_bytes = read_table(src, &mut lengths)?;
    build_table_scalar(&lengths, table)?;
    decode_streams_scalar(out, &src[table_bytes..], table)
}

#[inline(always)]
fn load_u64_le(bytes: &[u8], off: usize) -> u64 {
    let arr: [u8; 8] = bytes[off..off + 8].try_into().unwrap();
    u64::from_le_bytes(arr)
}

#[inline]
fn load_checked_u64(bytes: &[u8], off: usize) -> u64 {
    if bytes.len().saturating_sub(off) >= 8 {
        return load_u64_le(bytes, off);
    }
    let mut buf = [0u8; 8];
    if off < bytes.len() {
        let rem = bytes.len() - off;
        buf[..rem].copy_from_slice(&bytes[off..]);
    }
    u64::from_le_bytes(buf)
}

#[inline(always)]
pub(crate) fn decode_rounds_interleaved_body<const USE_ANDN: bool>(
    work: &mut [u8],
    payload: &[u8],
    entries: &[u16; TABLE_SIZE],
    p: &mut [usize; PAYLOAD_SPLIT],
    bits: &mut [u64; PAYLOAD_SPLIT],
    not_mask: u64,
    marker: u64,
) {
    let Some(p_lim) = payload.len().checked_sub(8) else {
        return;
    };
    // Prove `!not_mask <= TABLE_MASK` to LLVM so `entries[(b & !not_mask) as usize]`
    // elides all 60 bounds checks while still lowering to 1-uop BMI1 `andn`.
    if USE_ANDN && (not_mask | TABLE_MASK) != u64::MAX {
        return;
    }

    let mut p_loc = *p;
    let mut b_loc = *bits;

    macro_rules! idx_of {
        ($b:expr) => {
            if USE_ANDN {
                (($b) & !not_mask) as usize
            } else {
                (($b) & TABLE_MASK) as usize
            }
        };
    }

    macro_rules! refill_reg {
        ($idx:expr, $b:expr) => {{
            let lz = $b.leading_zeros() as usize;
            let pk = (p_loc[$idx] + (lz >> 3)).min(p_lim);
            p_loc[$idx] = pk;
            let arr: [u8; 8] = payload[pk..pk + 8].try_into().unwrap();
            let mk = if USE_ANDN { marker } else { MARKER };
            $b = (u64::from_le_bytes(arr) | mk) >> (lz & 7);
        }};
    }

    macro_rules! run_tile_half {
        ($tile:expr, $g:literal, $last_overlap:expr) => {{
            let mut b0 = b_loc[$g];
            let mut b1 = b_loc[$g + 1];
            let mut b2 = b_loc[$g + 2];
            let mut b3 = b_loc[$g + 3];
            let mut b4 = b_loc[$g + 4];
            let mut b5 = b_loc[$g + 5];

            for chunk in $tile.iter_mut().rev() {
                for r in 0..SYMBOLS_PER_REFILL {
                    let base = ROUND_SIZE - 1 - (r * PAYLOAD_SPLIT + $g);
                    let e0 = entries[idx_of!(b0)];
                    let e1 = entries[idx_of!(b1)];
                    let e2 = entries[idx_of!(b2)];
                    let e3 = entries[idx_of!(b3)];
                    let e4 = entries[idx_of!(b4)];
                    let e5 = entries[idx_of!(b5)];

                    b0 >>= e0 & 0x3F;
                    b1 >>= e1 & 0x3F;
                    b2 >>= e2 & 0x3F;
                    b3 >>= e3 & 0x3F;
                    b4 >>= e4 & 0x3F;
                    b5 >>= e5 & 0x3F;

                    chunk[base - 1..base + 1].copy_from_slice(&e0.to_le_bytes());
                    chunk[base - 2..base].copy_from_slice(&e1.to_le_bytes());
                    chunk[base - 3..base - 1].copy_from_slice(&e2.to_le_bytes());
                    chunk[base - 4..base - 2].copy_from_slice(&e3.to_le_bytes());
                    chunk[base - 5..base - 3].copy_from_slice(&e4.to_le_bytes());
                    if $last_overlap {
                        chunk[base - 6..base - 4].copy_from_slice(&e5.to_le_bytes());
                    } else {
                        chunk[base - 5] = (e5 >> 8) as u8;
                    }
                }

                refill_reg!($g, b0);
                refill_reg!($g + 1, b1);
                refill_reg!($g + 2, b2);
                refill_reg!($g + 3, b3);
                refill_reg!($g + 4, b4);
                refill_reg!($g + 5, b5);
            }

            b_loc[$g] = b0;
            b_loc[$g + 1] = b1;
            b_loc[$g + 2] = b2;
            b_loc[$g + 3] = b3;
            b_loc[$g + 4] = b4;
            b_loc[$g + 5] = b5;
        }};
    }

    // Process L1-resident tiles of 128 rounds (7.5 KiB) in two independent 6-stream
    // passes so all 6 bit buffers remain permanently register-resident across the tile.
    const TILE_ROUNDS: usize = 128;
    for tile in work.as_chunks_mut::<ROUND_SIZE>().0.rchunks_mut(TILE_ROUNDS) {
        run_tile_half!(tile, 0, true);
        run_tile_half!(tile, 6, false);
    }

    *p = p_loc;
    *bits = b_loc;
}

#[cfg(not(all(feature = "simd", target_arch = "x86_64")))]
#[inline(never)]
fn decode_rounds_interleaved_portable(
    work: &mut [u8],
    payload: &[u8],
    entries: &[u16; TABLE_SIZE],
    p: &mut [usize; PAYLOAD_SPLIT],
    bits: &mut [u64; PAYLOAD_SPLIT],
) {
    decode_rounds_interleaved_body::<false>(work, payload, entries, p, bits, !TABLE_MASK, MARKER);
}

#[inline]
fn decode_rounds_interleaved(
    out: &mut [u8],
    out_pos: usize,
    rounds: usize,
    payload: &[u8],
    entries: &[u16; TABLE_SIZE],
    p: &mut [usize; PAYLOAD_SPLIT],
    bits: &mut [u64; PAYLOAD_SPLIT],
) -> usize {
    let next_pos = out_pos - rounds * ROUND_SIZE;
    let work = &mut out[next_pos..out_pos];
    #[cfg(all(feature = "simd", target_arch = "x86_64"))]
    {
        crate::simd::huffman_decode_rounds(work, payload, entries, p, bits);
    }
    #[cfg(not(all(feature = "simd", target_arch = "x86_64")))]
    {
        decode_rounds_interleaved_portable(work, payload, entries, p, bits);
    }
    next_pos
}

/// Fast 12-way interleaved 64-bit Huffman bit-string decoder with checked scalar tail.
///
/// Semantically identical to [`decode_streams_scalar`], never reads outside `payload`
/// or writes outside `out`, and enforces exact consumption of every bit string.
pub fn decode_streams_fast(
    out: &mut [u8],
    payload: &[u8],
    table: &DecodeTable,
) -> Result<(), Error> {
    if payload.len() < SIZE_FIELDS {
        return Err(Error::Corrupt(CorruptKind::InvalidHuffmanStream));
    }
    let fields_start = payload.len() - SIZE_FIELDS;
    let fields = &payload[fields_start..];

    let mut p = [0usize; PAYLOAD_SPLIT];
    let mut bits = [0u64; PAYLOAD_SPLIT];
    let mut string_end = [0usize; PAYLOAD_SPLIT];
    let mut at = 0usize;
    for k in 0..PAYLOAD_SPLIT {
        p[k] = at;
        bits[k] = load_checked_u64(payload, at) | MARKER;
        if k + 1 < PAYLOAD_SPLIT {
            let sz = u16::from_le_bytes([fields[2 * k], fields[2 * k + 1]]) as usize;
            if sz > fields_start - at {
                return Err(Error::Corrupt(CorruptKind::InvalidHuffmanStream));
            }
            at += sz;
            string_end[k] = at;
        } else {
            string_end[k] = fields_start;
        }
    }

    let n = out.len();
    let mut out_pos = n;
    let payload_len = payload.len();

    // Run whole 60-symbol rounds while every reader is guaranteed to stay within
    // `payload_len - 8` after `rounds * MAX_REFILL_ADVANCE` advance.
    loop {
        let mut rounds = out_pos / ROUND_SIZE;
        if rounds == 0 {
            break;
        }
        for &pk in &p {
            let avail = payload_len - pk;
            let max_r = if avail >= 8 {
                (avail - 8) / MAX_REFILL_ADVANCE
            } else {
                0
            };
            if max_r < rounds {
                rounds = max_r;
            }
        }
        if rounds == 0 {
            break;
        }
        out_pos = decode_rounds_interleaved(
            out,
            out_pos,
            rounds,
            payload,
            &table.entries,
            &mut p,
            &mut bits,
        );
    }

    // Checked scalar tail for remaining symbols.
    let entries = &table.entries;
    for j in (n - out_pos)..n {
        let k = j % PAYLOAD_SPLIT;
        let e = entries[(bits[k] & TABLE_MASK) as usize];
        bits[k] >>= e & 0x0F;
        out[n - 1 - j] = (e >> 8) as u8;
        let lz = bits[k].leading_zeros() as usize;
        p[k] += lz >> 3;
        if p[k] > payload_len {
            return Err(Error::Corrupt(CorruptKind::InvalidHuffmanStream));
        }
        bits[k] = (load_checked_u64(payload, p[k]) | MARKER) >> (lz & 7);
    }

    // Every bit string must be consumed exactly (partly used last byte counts as used).
    for k in 0..PAYLOAD_SPLIT {
        let consumed = p[k] + usize::from(bits[k].leading_zeros() != 0);
        if consumed != string_end[k] {
            return Err(Error::Corrupt(CorruptKind::InvalidHuffmanStream));
        }
    }
    Ok(())
}

/// Decode a complete Huffman-coded stream into `out` using the 12-way interleaved fast path.
///
/// Precondition: `!out.is_empty()`.
pub fn decode_fast(out: &mut [u8], src: &[u8], table: &mut DecodeTable) -> Result<(), Error> {
    debug_assert!(!out.is_empty());
    let mut lengths = [0u8; SYMBOL_CNT];
    let table_bytes = read_table(src, &mut lengths)?;
    build_table_fast(&lengths, table)?;
    decode_streams_fast(out, &src[table_bytes..], table)
}

#[cfg(test)]
mod tests {
    use alloc::{vec, vec::Vec};

    use super::*;

    fn build_sparse_table(present: &[(u8, u8)]) -> Vec<u8> {
        let mut out = vec![TABLE_SPARSE];
        let mut bitmap = [0u8; BITMAP_BYTES];
        let mut sorted = present.to_vec();
        sorted.sort_by_key(|&(sym, _)| sym);
        for &(sym, _) in &sorted {
            bitmap[(sym >> 3) as usize] |= 1u8 << (sym & 7);
        }
        out.extend_from_slice(&bitmap);
        let mut idx = 0usize;
        while idx < sorted.len() {
            let lo = sorted[idx].1 & 0x0F;
            let hi = if idx + 1 < sorted.len() {
                sorted[idx + 1].1 & 0x0F
            } else {
                0
            };
            out.push(lo | (hi << 4));
            idx += 2;
        }
        out
    }

    #[test]
    fn format_md_worked_example_abcd() {
        // From docs/format.md:
        // A(0)=0 (len 1), B(1)=10 (len 2), C(2)=110 (len 3), D(3)=111 (len 3)
        // Stream B, C, A, D -> 0xCD, 0x01 in bitstring 0 (Wait: symbols are reversed and
        // distributed mod 12; to put 4 symbols all into bitstring 0 we need 37 symbols, or
        // directly test the table entries and bitstring decoding on a 4-symbol stream across
        // bitstrings 0..3).
        let table_bytes = build_sparse_table(&[(b'A', 1), (b'B', 2), (b'C', 3), (b'D', 3)]);
        let mut lengths = [0u8; SYMBOL_CNT];
        let consumed = read_table(&table_bytes, &mut lengths).unwrap();
        assert_eq!(consumed, table_bytes.len());
        let mut tbl = DecodeTable::new();
        build_table_scalar(&lengths, &mut tbl).unwrap();

        // Simulate reading 0xCD, 0x01 sequentially from one bitstring (4 symbols).
        let bs = [0xCDu8, 0x01u8];
        let mut bp = 0usize;
        let mut decoded = Vec::new();
        for _ in 0..4 {
            let e = tbl.entries[peek_11_checked(&bs, bp)];
            decoded.push((e >> 8) as u8);
            bp += (e & 0x0F) as usize;
        }
        assert_eq!(decoded, b"BCAD");
        assert_eq!(bp, 9);
        assert_eq!(bp.div_ceil(8), 2);
    }

    #[test]
    fn singleton_length_1_sparse_and_flat() {
        let mut payload = build_sparse_table(&[(0x5A, 1)]);
        // Decode 25 copies of 0x5A:
        // bitstring 0 gets j = 0, 12, 24 -> 3 bits -> 1 byte
        // bitstrings 1..12 get 2 bits each -> 1 byte each
        payload.extend(core::iter::repeat_n(0x00u8, PAYLOAD_SPLIT));
        for _ in 0..(PAYLOAD_SPLIT - 1) {
            payload.extend_from_slice(&1u16.to_le_bytes());
        }
        let mut out = vec![0u8; 25];
        let mut tbl = DecodeTable::new();
        decode_scalar(&mut out, &payload, &mut tbl).unwrap();
        assert!(out.iter().all(|&b| b == 0x5A));

        // Reject singleton with length 2
        let bad = build_sparse_table(&[(0x5A, 2)]);
        let mut lengths = [0u8; SYMBOL_CNT];
        read_table(&bad, &mut lengths).unwrap();
        assert_eq!(
            build_table_scalar(&lengths, &mut tbl),
            Err(Error::Corrupt(CorruptKind::InvalidHuffmanTable))
        );
    }

    #[test]
    fn rejects_bad_kraft_and_extra_bitstring_bytes() {
        let mut tbl = DecodeTable::new();
        // Incomplete tree: two symbols of length 2 (Kraft = 1024 != 2048)
        let mut lengths = [0u8; SYMBOL_CNT];
        lengths[0] = 2;
        lengths[1] = 2;
        assert_eq!(
            build_table_scalar(&lengths, &mut tbl),
            Err(Error::Corrupt(CorruptKind::InvalidHuffmanTable))
        );

        // Length > 11 rejected
        lengths = [0u8; SYMBOL_CNT];
        lengths[0] = 12;
        assert_eq!(
            build_table_scalar(&lengths, &mut tbl),
            Err(Error::Corrupt(CorruptKind::InvalidHuffmanTable))
        );

        // Extra unused byte in bitstring 0 rejected
        let mut payload = build_sparse_table(&[(b'X', 1)]);
        payload.push(0x00);
        payload.push(0x00); // 2 bytes for 1 symbol (1 bit) -> byte 1 unused!
        payload.extend_from_slice(&2u16.to_le_bytes());
        for _ in 1..(PAYLOAD_SPLIT - 1) {
            payload.extend_from_slice(&0u16.to_le_bytes());
        }
        let mut out = [0u8; 1];
        assert_eq!(
            decode_scalar(&mut out, &payload, &mut tbl),
            Err(Error::Corrupt(CorruptKind::InvalidHuffmanStream))
        );
        assert_eq!(
            decode_fast(&mut out, &payload, &mut tbl),
            Err(Error::Corrupt(CorruptKind::InvalidHuffmanStream))
        );
    }

    #[test]
    fn fast_interleaved_matches_scalar_oracle_across_sizes_and_codes() {
        // Test variable-length canonical codes (1..=11 bits) across sizes 1..=360
        // covering tail-only (<60), exact multiples of 60, multi-batch refills, and edge tails.
        let mut lengths = [0u8; SYMBOL_CNT];
        // Build a complete canonical tree with lengths 1, 2, 3, ..., 10, 11, 11:
        // Kraft sum = 2^10 + 2^9 + ... + 2^1 + 1 + 1 = 2048.
        let syms: [u8; 12] = [10, 20, 30, 40, 50, 60, 70, 80, 90, 100, 110, 120];
        for i in 0..11 {
            lengths[syms[i] as usize] = (i + 1) as u8;
        }
        lengths[syms[11] as usize] = 11;

        let mut tbl = DecodeTable::new();
        build_table_scalar(&lengths, &mut tbl).unwrap();

        // Compute canonical MSB-first codewords matching build_table_scalar.
        let mut code_of = [(0u16, 0u8); SYMBOL_CNT];
        let mut c = 0u16;
        for l in 1..=MAX_CODE_LEN {
            for (sym, &sl) in lengths.iter().enumerate() {
                if sl as usize == l {
                    code_of[sym] = (c, l as u8);
                    c += 1;
                }
            }
            c <<= 1;
        }

        // Encode helper producing payload (12 bit strings + 11 u16 sizes)
        let encode_payload = |plain: &[u8]| -> Vec<u8> {
            let m = plain.len();
            let mut out = Vec::new();
            let mut sizes = Vec::new();
            for k in 0..PAYLOAD_SPLIT {
                let mut stream = Vec::new();
                let mut cur = 0u8;
                let mut bit_in_byte = 0u8;
                let mut j = k;
                while j < m {
                    let sym = plain[m - 1 - j] as usize;
                    let (code, clen) = code_of[sym];
                    for b in (0..clen).rev() {
                        if ((code >> b) & 1) != 0 {
                            cur |= 1u8 << bit_in_byte;
                        }
                        bit_in_byte += 1;
                        if bit_in_byte == 8 {
                            stream.push(cur);
                            cur = 0;
                            bit_in_byte = 0;
                        }
                    }
                    j += PAYLOAD_SPLIT;
                }
                if bit_in_byte > 0 {
                    stream.push(cur);
                }
                if k + 1 < PAYLOAD_SPLIT {
                    sizes.extend_from_slice(&(stream.len() as u16).to_le_bytes());
                }
                out.extend_from_slice(&stream);
            }
            out.extend_from_slice(&sizes);
            out
        };

        let mut seed = 0xCAFE_BABEu32;
        for &n in &[
            1usize, 5, 11, 12, 13, 59, 60, 61, 119, 120, 121, 359, 360, 1024, 7679, 7680, 7681,
            7740, 15_421,
        ] {
            let mut plain = Vec::with_capacity(n);
            for _ in 0..n {
                seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                // Bias toward shorter codes while still hitting length-11 symbols.
                let idx = ((seed >> 24) as usize) % syms.len();
                plain.push(syms[idx]);
            }
            let payload = encode_payload(&plain);
            let mut out_scalar = vec![0xAAu8; n];
            let mut out_fast = vec![0x55u8; n];
            decode_streams_scalar(&mut out_scalar, &payload, &tbl).unwrap();
            decode_streams_fast(&mut out_fast, &payload, &tbl).unwrap();
            assert_eq!(out_scalar, plain, "scalar mismatch n={n}");
            assert_eq!(out_fast, out_scalar, "fast vs scalar mismatch n={n}");
        }

        // Singleton length-1 differential check across sizes > 60
        let mut s_len = [0u8; SYMBOL_CNT];
        s_len[0x77] = 1;
        let mut s_tbl = DecodeTable::new();
        build_table_scalar(&s_len, &mut s_tbl).unwrap();
        let n = 200usize;
        let mut payload = Vec::new();
        let mut sizes = Vec::new();
        for k in 0..PAYLOAD_SPLIT {
            let cnt = (n - 1 - k) / PAYLOAD_SPLIT + 1;
            let bytes = cnt.div_ceil(8);
            payload.extend(core::iter::repeat_n(0x00u8, bytes));
            if k + 1 < PAYLOAD_SPLIT {
                sizes.extend_from_slice(&(bytes as u16).to_le_bytes());
            }
        }
        payload.extend_from_slice(&sizes);
        let mut out_s = vec![0u8; n];
        let mut out_f = vec![0u8; n];
        decode_streams_scalar(&mut out_s, &payload, &s_tbl).unwrap();
        decode_streams_fast(&mut out_f, &payload, &s_tbl).unwrap();
        assert_eq!(out_f, out_s);
        assert!(out_f.iter().all(|&b| b == 0x77));
    }

    #[test]
    fn build_table_fast_matches_scalar_oracle_across_valid_and_invalid_tables() {
        let mut tbl_s = DecodeTable::new();
        let mut tbl_f = DecodeTable::new();

        // 1. All 256 singleton length-1 tables + bad singleton lengths (2..=255).
        for sym in 0..SYMBOL_CNT {
            let mut lengths = [0u8; SYMBOL_CNT];
            lengths[sym] = 1;
            tbl_s.entries.fill(0xAAAA);
            tbl_f.entries.fill(0x5555);
            assert_eq!(build_table_scalar(&lengths, &mut tbl_s), Ok(()));
            assert_eq!(build_table_fast(&lengths, &mut tbl_f), Ok(()));
            assert_eq!(tbl_f.entries, tbl_s.entries, "singleton sym={sym}");
        }
        for bad_len in [2u8, 3, 11, 12, 15, 16, 17, 127, 255] {
            let mut lengths = [0u8; SYMBOL_CNT];
            lengths[42] = bad_len;
            assert_eq!(
                build_table_fast(&lengths, &mut tbl_f),
                build_table_scalar(&lengths, &mut tbl_s),
                "bad singleton len={bad_len}"
            );
            assert!(build_table_fast(&lengths, &mut tbl_f).is_err());
        }

        // 2. Structured edge trees: 2-symbol len=1, uniform 256 len=8, skewed 1..=11, min_depth > 1.
        let mut structured: Vec<[u8; SYMBOL_CNT]> = Vec::new();
        {
            let mut l = [0u8; SYMBOL_CNT];
            l[0] = 1;
            l[255] = 1;
            structured.push(l);
        }
        structured.push([8u8; SYMBOL_CNT]);
        {
            let mut l = [0u8; SYMBOL_CNT];
            for i in 0..11 {
                l[i * 17] = (i + 1) as u8;
            }
            l[250] = 11;
            structured.push(l);
        }
        {
            // All codes at length 4 (16 symbols) -> min_len = 4, max_len = 4.
            let mut l = [0u8; SYMBOL_CNT];
            for i in 0..16 {
                l[i * 15 + 3] = 4;
            }
            structured.push(l);
        }
        {
            // All codes at length 6 or 7 (32 at len 6, 64 at len 7 -> 32*32 + 64*16 = 2048).
            let mut l = [0u8; SYMBOL_CNT];
            for i in 0..32 {
                l[i * 2] = 6;
            }
            for i in 0..64 {
                l[128 + i * 2] = 7;
            }
            structured.push(l);
        }
        for (idx, lengths) in structured.iter().enumerate() {
            tbl_s.entries.fill(0xDEAD);
            tbl_f.entries.fill(0xBEEF);
            assert_eq!(build_table_scalar(lengths, &mut tbl_s), Ok(()));
            assert_eq!(build_table_fast(lengths, &mut tbl_f), Ok(()));
            assert_eq!(tbl_f.entries, tbl_s.entries, "structured case {idx}");
        }

        // 3. 300 randomized valid complete canonical trees (depths 1..=11) + sparse/flat read_table roundtrip.
        let mut seed = 0x1234_5678u64;
        let mut rnd = || -> usize {
            seed = seed.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
            (seed >> 33) as usize
        };
        for trial in 0..300usize {
            // Start with 1 leaf at depth 0, split until 2..=256 leaves with max depth <= 11.
            let target_leaves = 2 + (rnd() % 255);
            let mut depths = vec![0u8];
            while depths.len() < target_leaves {
                let candidates: Vec<usize> = depths
                    .iter()
                    .enumerate()
                    .filter(|&(_, &d)| (d as usize) < MAX_CODE_LEN)
                    .map(|(i, _)| i)
                    .collect();
                if candidates.is_empty() {
                    break;
                }
                let pick = candidates[rnd() % candidates.len()];
                let d = depths[pick] + 1;
                depths[pick] = d;
                depths.push(d);
            }
            // Assign to distinct random symbols via Fisher-Yates prefix.
            let mut perm: [u8; SYMBOL_CNT] = core::array::from_fn(|i| i as u8);
            for i in 0..depths.len() {
                let j = i + (rnd() % (SYMBOL_CNT - i));
                perm.swap(i, j);
            }
            let mut lengths = [0u8; SYMBOL_CNT];
            let mut present = Vec::with_capacity(depths.len());
            for (&sym, &d) in perm.iter().zip(depths.iter()) {
                lengths[sym as usize] = d;
                present.push((sym, d));
            }

            // Roundtrip through sparse and flat table encodings.
            let sparse = build_sparse_table(&present);
            let mut parsed_sparse = [0xFFu8; SYMBOL_CNT];
            assert_eq!(read_table(&sparse, &mut parsed_sparse), Ok(sparse.len()));
            assert_eq!(parsed_sparse, lengths, "sparse read_table trial {trial}");

            let mut flat = Vec::with_capacity(FLAT_TABLE_SIZE);
            flat.push(TABLE_FLAT);
            for pair in lengths.as_chunks::<2>().0 {
                flat.push((pair[0] & 0x0F) | ((pair[1] & 0x0F) << 4));
            }
            let mut parsed_flat = [0xFFu8; SYMBOL_CNT];
            assert_eq!(read_table(&flat, &mut parsed_flat), Ok(FLAT_TABLE_SIZE));
            assert_eq!(parsed_flat, lengths, "flat read_table trial {trial}");

            tbl_s.entries.fill(0xCAFE);
            tbl_f.entries.fill(0xBABE);
            assert_eq!(build_table_scalar(&lengths, &mut tbl_s), Ok(()));
            assert_eq!(build_table_fast(&lengths, &mut tbl_f), Ok(()));
            assert_eq!(tbl_f.entries, tbl_s.entries, "random tree trial {trial}");

            // Mutate one symbol length to make the table invalid (under/over Kraft or > 11).
            let mut bad = lengths;
            let sym = rnd() % SYMBOL_CNT;
            bad[sym] = match trial % 4 {
                0 => 12,
                1 => 16,
                2 => 255,
                _ => bad[sym].wrapping_add(1) % 12,
            };
            let res_s = build_table_scalar(&bad, &mut tbl_s);
            let res_f = build_table_fast(&bad, &mut tbl_f);
            assert_eq!(res_f.is_ok(), res_s.is_ok(), "mutated trial {trial}");
            if res_f.is_ok() {
                assert_eq!(tbl_f.entries, tbl_s.entries, "mutated valid trial {trial}");
            }
        }

        // 4. All-zero table rejected by both.
        let zeros = [0u8; SYMBOL_CNT];
        assert_eq!(
            build_table_fast(&zeros, &mut tbl_f),
            Err(Error::Corrupt(CorruptKind::InvalidHuffmanTable))
        );
        assert_eq!(
            build_table_scalar(&zeros, &mut tbl_s),
            Err(Error::Corrupt(CorruptKind::InvalidHuffmanTable))
        );
    }
}
