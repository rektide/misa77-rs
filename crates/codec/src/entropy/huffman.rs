//! Canonical 11-bit, 12-way interleaved Huffman decoder for the Entropy format.
//!
//! Format layout:
//! `[table (flat or sparse)][bit string 0]...[bit string 11][u16 size 0]...[u16 size 10]`
//!
//! Symbol `j` (0-indexed from the END of the decoded stream, written at `out[n - 1 - j]`)
//! is decoded from bit string `j % 12`. Bits are stored LSB-first within each byte, and
//! each canonical codeword's MSB is transmitted first (so low-bit table lookup uses
//! bit-reversed codes).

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
            for a in 0..(SYMBOL_CNT / 2) {
                let b = src[1 + a];
                lengths[2 * a] = b & 0x0F;
                lengths[2 * a + 1] = b >> 4;
            }
            Ok(FLAT_TABLE_SIZE)
        }
        TABLE_SPARSE => {
            if src.len() < 1 + BITMAP_BYTES {
                return Err(Error::Corrupt(CorruptKind::InvalidHuffmanTable));
            }
            let bitmap = &src[1..1 + BITMAP_BYTES];
            let mut present = 0usize;
            for &byte in bitmap {
                present += byte.count_ones() as usize;
            }
            let nibble_bytes = present.div_ceil(2);
            let total = 1 + BITMAP_BYTES + nibble_bytes;
            if src.len() < total {
                return Err(Error::Corrupt(CorruptKind::InvalidHuffmanTable));
            }
            let nibbles = &src[1 + BITMAP_BYTES..total];
            lengths.fill(0);
            let mut nib_idx = 0usize;
            for (byte_idx, &mask_byte) in bitmap.iter().enumerate() {
                let mut m = mask_byte;
                while m != 0 {
                    let bit = m.trailing_zeros() as usize;
                    let sym = byte_idx * 8 + bit;
                    let packed = nibbles[nib_idx >> 1];
                    let val = if (nib_idx & 1) == 0 {
                        packed & 0x0F
                    } else {
                        packed >> 4
                    };
                    lengths[sym] = val;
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
    }
}
