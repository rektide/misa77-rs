//! Length-limited (`<= 11`-bit) canonical Huffman encoder and 12-way reverse
//! bit-string writer for the Entropy wire format.
//!
//! Port of upstream `misa77` `src/entropy/huffman_encoder.h` under
//! `#![forbid(unsafe_code)]` and `#![no_std]`.
//!
//! Payload layout:
//! `[table (flat 129 B or sparse 33 + ceil(k/2) B)][12 bit strings][11 u16 sizes]`
//!
//! Symbol `j` (0-indexed from the end of `s`, i.e. `s[n - 1 - j]`) is written to
//! bit string `j % 12`, LSB-first within each byte, using bit-reversed canonical
//! codewords assigned in `(length, symbol)` order.
//!
//! # Upstream Compatibility
//!
//! Produces **100% byte-for-byte identical** Huffman tables, code lengths (via
//! identical tie-breaking package-merge), and 12-way bit-strings to upstream
//! `huffman_encoder.h` (`8abad1d`), implemented with zero `unsafe` slice writes
//! instead of raw-pointer `storeu8` over-writes.

use crate::entropy::huffman::{
    BITMAP_BYTES, FLAT_TABLE_SIZE, MAX_CODE_LEN, PAYLOAD_SPLIT, SIZE_FIELDS, SYMBOL_CNT,
    TABLE_FLAT, TABLE_SPARSE,
};

/// Slack bytes matching upstream `huffman_encoder::write_slack` for [`bound`].
pub const WRITE_SLACK: usize = 8;

/// Maximum encoded payload byte length (including [`WRITE_SLACK`]) for `n` symbols.
#[must_use]
pub const fn bound(n: usize) -> usize {
    FLAT_TABLE_SIZE + SIZE_FIELDS + (n * MAX_CODE_LEN).div_ceil(8) + PAYLOAD_SPLIT + WRITE_SLACK
}

/// Compute optimal canonical Huffman code lengths limited to [`MAX_CODE_LEN`] (11 bits)
/// via package-merge.
///
/// Absent symbols (`cnt[a] == 0`) receive `len[a] = 0`. If only a single symbol is
/// present, it receives `len[a] = 1` (matching the Entropy wire format singleton rule).
/// Returns the total coded bit count across all symbols.
pub fn code_lengths(cnt: &[u32; SYMBOL_CNT], len: &mut [u8; SYMBOL_CNT]) -> u64 {
    // Pack present symbols as `(count << 8) | symbol`, sorted by (count, symbol).
    let mut key = [0u64; SYMBOL_CNT];
    let mut m = 0usize;
    for a in 0..SYMBOL_CNT {
        len[a] = 0;
        if cnt[a] != 0 {
            key[m] = (u64::from(cnt[a]) << 8) | (a as u64);
            m += 1;
        }
    }
    if m == 0 {
        return 0;
    }
    if m == 1 {
        len[(key[0] & 0xFF) as usize] = 1;
        return key[0] >> 8;
    }
    key[..m].sort_unstable();

    // Leaf weights in ascending order, terminated with a sentinel.
    let mut leaf_w = [0u64; SYMBOL_CNT + 1];
    for i in 0..m {
        leaf_w[i] = key[i] >> 8;
    }
    leaf_w[m] = u64::MAX;

    // Each level's list merges the sorted leaves with pairs (packages) from the
    // previous level, preferring a leaf on weight ties.
    // `leaves[l][k]` = count of leaves among level `l`'s first `k` items.
    const MAX_ITEMS: usize = 2 * SYMBOL_CNT + 2;
    let mut w_a = [0u64; MAX_ITEMS];
    let mut w_b = [0u64; MAX_ITEMS];
    let mut leaves = [[0u16; MAX_ITEMS]; MAX_CODE_LEN];
    let mut prev: &mut [u64; MAX_ITEMS] = &mut w_a;
    let mut cur: &mut [u64; MAX_ITEMS] = &mut w_b;
    let mut prev_cnt = 0usize;

    for leaves_l in &mut leaves {
        let pkg_cnt = prev_cnt / 2;
        let total = m + pkg_cnt;
        let mut i = 0usize;
        let mut j = 0usize;
        leaves_l[0] = 0;
        for k in 0..total {
            let pkg_w = if j < pkg_cnt {
                prev[2 * j].saturating_add(prev[2 * j + 1])
            } else {
                u64::MAX
            };
            let is_leaf = j >= pkg_cnt || (i < m && leaf_w[i] <= pkg_w);
            if is_leaf {
                cur[k] = leaf_w[i];
                i += 1;
            } else {
                cur[k] = pkg_w;
                j += 1;
            }
            leaves_l[k + 1] = i as u16;
        }
        core::mem::swap(&mut prev, &mut cur);
        prev_cnt = total;
    }

    // Backtrack from the top level's first `2m - 2` items using a difference array.
    let mut add = [0u16; SYMBOL_CNT + 1];
    let mut k = 2 * m - 2;
    for l in (0..MAX_CODE_LEN).rev() {
        if k == 0 {
            break;
        }
        let a = usize::from(leaves[l][k]);
        add[0] = add[0].wrapping_add(1);
        add[a] = add[a].wrapping_sub(1);
        k = 2 * (k - a);
    }

    let mut bits = 0u64;
    let mut cur_len = 0u16;
    for i in 0..m {
        cur_len = cur_len.wrapping_add(add[i]);
        len[(key[i] & 0xFF) as usize] = cur_len as u8;
        bits += (key[i] >> 8) * u64::from(cur_len);
    }
    bits
}

/// Assign canonical Huffman codewords in `(length, symbol)` order, stored
/// bit-reversed so bit 0 is emitted first (LSB-first).
pub fn codewords(len: &[u8; SYMBOL_CNT], code: &mut [u16; SYMBOL_CNT]) {
    code.fill(0);
    let mut c = 0u32;
    for l in 1..=MAX_CODE_LEN {
        let shift = 32 - l;
        for s in 0..SYMBOL_CNT {
            if usize::from(len[s]) == l {
                code[s] = (c.reverse_bits() >> shift) as u16;
                c += 1;
            }
        }
        c <<= 1;
    }
}

/// Serialized byte size of the Huffman code-length table for `len`
/// (sparse if strictly smaller than flat `129` bytes, else flat).
#[must_use]
pub fn table_size(len: &[u8; SYMBOL_CNT]) -> usize {
    let mut present = 0usize;
    for &l in len {
        present += usize::from(l != 0);
    }
    (1 + BITMAP_BYTES + present.div_ceil(2)).min(FLAT_TABLE_SIZE)
}

/// Serialize `len` into `dst` using the smaller of sparse or flat table formats.
///
/// Returns the exact number of bytes written (`<= FLAT_TABLE_SIZE`).
pub fn write_table(dst: &mut [u8], len: &[u8; SYMBOL_CNT]) -> usize {
    let size = table_size(len);
    if size < FLAT_TABLE_SIZE {
        dst[0] = TABLE_SPARSE;
        dst[1..size].fill(0);
        let mut j = 0usize;
        for (a, &l) in len.iter().enumerate() {
            if l != 0 {
                dst[1 + (a >> 3)] |= 1u8 << (a & 7);
                dst[1 + BITMAP_BYTES + (j >> 1)] |= l << (4 * (j & 1));
                j += 1;
            }
        }
        size
    } else {
        dst[0] = TABLE_FLAT;
        dst[1..FLAT_TABLE_SIZE].fill(0);
        for (a, &l) in len.iter().enumerate() {
            dst[1 + (a >> 1)] |= l << (4 * (a & 1));
        }
        FLAT_TABLE_SIZE
    }
}

/// Encode `s` back-to-front into 12 round-robin LSB-first bit strings followed by
/// 11 little-endian `u16` byte-length fields.
///
/// Decode index `j` (`0..s.len()`) encodes `s[s.len() - 1 - j]` into bit string
/// `j % 12`. Returns the exact number of bytes written.
pub fn write_streams(dst: &mut [u8], s: &[u8], len: &[u8; SYMBOL_CNT]) -> usize {
    let mut code = [0u16; SYMBOL_CNT];
    codewords(len, &mut code);

    let n = s.len();
    let dst_len = dst.len();
    let mut out = 0usize;
    let mut sz = [0usize; PAYLOAD_SPLIT];

    for (k, sz_k) in sz.iter_mut().enumerate() {
        let start = out;
        let mut acc = 0u64;
        let mut nb = 0u32;
        let mut j = k;

        // Fast 5-symbol batching: 7 residual + 5 * 11 = 62 <= 64 bits per flush.
        let step5 = 5 * PAYLOAD_SPLIT;
        while j + step5 <= n && out + 8 <= dst_len {
            let a0 = s[n - 1 - j] as usize;
            let a1 = s[n - 1 - (j + PAYLOAD_SPLIT)] as usize;
            let a2 = s[n - 1 - (j + 2 * PAYLOAD_SPLIT)] as usize;
            let a3 = s[n - 1 - (j + 3 * PAYLOAD_SPLIT)] as usize;
            let a4 = s[n - 1 - (j + 4 * PAYLOAD_SPLIT)] as usize;

            acc |= u64::from(code[a0]) << nb;
            nb += u32::from(len[a0]);
            acc |= u64::from(code[a1]) << nb;
            nb += u32::from(len[a1]);
            acc |= u64::from(code[a2]) << nb;
            nb += u32::from(len[a2]);
            acc |= u64::from(code[a3]) << nb;
            nb += u32::from(len[a3]);
            acc |= u64::from(code[a4]) << nb;
            nb += u32::from(len[a4]);

            dst[out..out + 8].copy_from_slice(&acc.to_le_bytes());
            let bytes = (nb >> 3) as usize;
            out += bytes;
            acc >>= bytes * 8;
            nb &= 7;
            j += step5;
        }

        // Exact-byte scalar tail (handles remaining <5 symbols and tight buffers).
        while j < n {
            let a = s[n - 1 - j] as usize;
            acc |= u64::from(code[a]) << nb;
            nb += u32::from(len[a]);
            while nb >= 8 {
                dst[out] = acc as u8;
                out += 1;
                acc >>= 8;
                nb -= 8;
            }
            j += PAYLOAD_SPLIT;
        }

        if nb > 0 {
            dst[out] = acc as u8;
            out += 1;
        }
        *sz_k = out - start;
        debug_assert!(*sz_k <= usize::from(u16::MAX));
    }

    for &len_k in &sz[..PAYLOAD_SPLIT - 1] {
        let le = (len_k as u16).to_le_bytes();
        dst[out] = le[0];
        dst[out + 1] = le[1];
        out += 2;
    }

    out
}

/// Exact encoded byte size produced by [`write_table`] + [`write_streams`] for `s` under `len`.
#[must_use]
pub fn coded_size(s: &[u8], len: &[u8; SYMBOL_CNT]) -> usize {
    let mut b0 = 0usize;
    let mut b1 = 0usize;
    let mut b2 = 0usize;
    let mut b3 = 0usize;
    let mut b4 = 0usize;
    let mut b5 = 0usize;
    let mut b6 = 0usize;
    let mut b7 = 0usize;
    let mut b8 = 0usize;
    let mut b9 = 0usize;
    let mut b10 = 0usize;
    let mut b11 = 0usize;

    // Decode index `j` processes `s[n - 1 - j]` into stream `j % 12`.
    // Walking 12-byte chunks from the end keeps `j % 12` constant per lane:
    // `chunk[11]` -> lane 0, `chunk[10]` -> lane 1, ..., `chunk[0]` -> lane 11.
    let rem_len = s.len() % PAYLOAD_SPLIT;
    let (head, tail) = s.split_at(rem_len);
    let (chunks, _) = tail.as_chunks::<PAYLOAD_SPLIT>();
    for c in chunks.iter().rev() {
        b0 += usize::from(len[c[11] as usize]);
        b1 += usize::from(len[c[10] as usize]);
        b2 += usize::from(len[c[9] as usize]);
        b3 += usize::from(len[c[8] as usize]);
        b4 += usize::from(len[c[7] as usize]);
        b5 += usize::from(len[c[6] as usize]);
        b6 += usize::from(len[c[5] as usize]);
        b7 += usize::from(len[c[4] as usize]);
        b8 += usize::from(len[c[3] as usize]);
        b9 += usize::from(len[c[2] as usize]);
        b10 += usize::from(len[c[1] as usize]);
        b11 += usize::from(len[c[0] as usize]);
    }
    let mut bits = [b0, b1, b2, b3, b4, b5, b6, b7, b8, b9, b10, b11];
    for (k, &b) in head.iter().rev().enumerate() {
        bits[k] += usize::from(len[b as usize]);
    }
    let mut size = table_size(len) + SIZE_FIELDS;
    for b in bits {
        size += b.div_ceil(8);
    }
    size
}

/// Encode `s` into `dst` using precomputed code lengths `len`.
///
/// Returns exact bytes written.
pub fn encode_with_lengths(dst: &mut [u8], s: &[u8], len: &[u8; SYMBOL_CNT]) -> usize {
    let tb = write_table(dst, len);
    tb + write_streams(&mut dst[tb..], s, len)
}

/// Count symbol frequencies in `s`, build optimal `<= 11`-bit canonical code lengths,
/// and encode `s` into `dst`.
///
/// `dst.len()` must be at least [`bound`]`(s.len())`. Returns exact bytes written.
pub fn encode(dst: &mut [u8], s: &[u8]) -> usize {
    let mut cnt = [0u32; SYMBOL_CNT];
    for &b in s {
        cnt[b as usize] += 1;
    }
    let mut len = [0u8; SYMBOL_CNT];
    code_lengths(&cnt, &mut len);
    encode_with_lengths(dst, s, &len)
}

#[cfg(test)]
mod tests {
    use alloc::{vec, vec::Vec};

    use super::*;
    use crate::entropy::huffman::{DecodeTable, TABLE_SIZE, decode_fast, decode_scalar, read_table};

    fn assert_roundtrip(input: &[u8]) {
        assert!(!input.is_empty());
        let mut cnt = [0u32; SYMBOL_CNT];
        for &b in input {
            cnt[b as usize] += 1;
        }
        let mut len = [0u8; SYMBOL_CNT];
        let total_bits = code_lengths(&cnt, &mut len);

        // Verify length cap and Kraft invariant.
        let mut non_zero = 0usize;
        let mut kraft = 0u32;
        let mut check_bits = 0u64;
        for a in 0..SYMBOL_CNT {
            assert!(usize::from(len[a]) <= MAX_CODE_LEN);
            if cnt[a] > 0 {
                assert!(len[a] > 0);
                non_zero += 1;
                kraft += 1u32 << (MAX_CODE_LEN - usize::from(len[a]));
                check_bits += u64::from(cnt[a]) * u64::from(len[a]);
            } else {
                assert_eq!(len[a], 0);
            }
        }
        assert_eq!(total_bits, check_bits);
        if non_zero == 1 {
            assert_eq!(kraft, (TABLE_SIZE / 2) as u32);
        } else {
            assert_eq!(kraft, TABLE_SIZE as u32);
        }

        let expected_size = coded_size(input, &len);
        assert!(expected_size <= bound(input.len()));

        // Encode into bounded buffer.
        let mut encoded = vec![0xCCu8; bound(input.len())];
        let written = encode(&mut encoded, input);
        assert_eq!(written, expected_size);
        encoded.truncate(written);

        // Also verify encoding into an exact-sized buffer (no slack).
        let mut exact = vec![0xAAu8; expected_size];
        let written_exact = encode_with_lengths(&mut exact, input, &len);
        assert_eq!(written_exact, expected_size);
        assert_eq!(exact, encoded);

        // Verify table roundtrip.
        let mut decoded_len = [0u8; SYMBOL_CNT];
        let tb = read_table(&encoded, &mut decoded_len).unwrap();
        assert_eq!(tb, table_size(&len));
        assert_eq!(decoded_len, len);

        // Roundtrip through both scalar oracle and fast 12-way decoder.
        let mut out_scalar = vec![0u8; input.len()];
        let mut out_fast = vec![0u8; input.len()];
        let mut table = DecodeTable::new();
        decode_scalar(&mut out_scalar, &encoded, &mut table).unwrap();
        decode_fast(&mut out_fast, &encoded, &mut table).unwrap();
        assert_eq!(out_scalar, input, "scalar decode mismatch len={}", input.len());
        assert_eq!(out_fast, input, "fast decode mismatch len={}", input.len());
    }

    #[test]
    fn empty_counts_produces_zero_lengths() {
        let cnt = [0u32; SYMBOL_CNT];
        let mut len = [0xFFu8; SYMBOL_CNT];
        assert_eq!(code_lengths(&cnt, &mut len), 0);
        assert!(len.iter().all(|&l| l == 0));
    }

    #[test]
    fn singleton_and_two_symbol_streams() {
        for n in 1..=24 {
            assert_roundtrip(&vec![0x42u8; n]);
        }
        assert_roundtrip(&vec![0xFFu8; 4096]);

        for n in 1..=24 {
            let two: Vec<u8> = (0..n).map(|i| if i % 3 == 0 { 0x11 } else { 0xEE }).collect();
            assert_roundtrip(&two);
        }
        let two_big: Vec<u8> = (0..2048).map(|i| if i % 5 == 0 { 0 } else { 255 }).collect();
        assert_roundtrip(&two_big);
    }

    #[test]
    fn fibonacci_skewed_forces_11_bit_cap() {
        // 16 symbols with Fibonacci counts: unbounded Huffman would assign lengths up to 15,
        // so package-merge must clamp every code length to <= 11 while keeping exact Kraft sum.
        let mut fib = [1u32; 16];
        for i in 2..16 {
            fib[i] = fib[i - 1] + fib[i - 2];
        }
        let mut input = Vec::new();
        for (sym, &count) in fib.iter().enumerate() {
            input.extend(core::iter::repeat_n((sym * 13) as u8, count as usize));
        }
        // Check that length 11 is actually hit.
        let mut cnt = [0u32; SYMBOL_CNT];
        for &b in &input {
            cnt[b as usize] += 1;
        }
        let mut len = [0u8; SYMBOL_CNT];
        code_lengths(&cnt, &mut len);
        let max_l = len.iter().copied().max().unwrap();
        assert_eq!(max_l, MAX_CODE_LEN as u8);
        assert_roundtrip(&input);
    }

    #[test]
    fn sparse_vs_flat_table_threshold() {
        // 190 present symbols: 1 + 32 + 95 = 128 < 129 -> sparse
        let mut len = [0u8; SYMBOL_CNT];
        for l in &mut len[..190] {
            *l = 8;
        }
        assert_eq!(table_size(&len), 128);
        let mut buf = [0u8; FLAT_TABLE_SIZE];
        assert_eq!(write_table(&mut buf, &len), 128);
        assert_eq!(buf[0], TABLE_SPARSE);

        // 191 present symbols: 1 + 32 + 96 = 129 == FLAT_TABLE_SIZE -> flat
        len[190] = 8;
        assert_eq!(table_size(&len), FLAT_TABLE_SIZE);
        assert_eq!(write_table(&mut buf, &len), FLAT_TABLE_SIZE);
        assert_eq!(buf[0], TABLE_FLAT);
    }

    #[test]
    fn uniform_256_symbols_and_256k_random() {
        // Uniform 256 symbols -> every symbol gets length 8, flat table (129 bytes).
        let uniform: Vec<u8> = (0..4096).map(|i| (i & 0xFF) as u8).collect();
        let mut cnt = [0u32; SYMBOL_CNT];
        for &b in &uniform {
            cnt[b as usize] += 1;
        }
        let mut len = [0u8; SYMBOL_CNT];
        code_lengths(&cnt, &mut len);
        assert!(len.iter().all(|&l| l == 8));
        assert_eq!(table_size(&len), FLAT_TABLE_SIZE);
        assert_roundtrip(&uniform);

        // 256 KiB skewed PRNG stream.
        let mut state = 0x1234_5678_9ABC_DEF0u64;
        let mut big = Vec::with_capacity(262_144);
        for _ in 0..262_144 {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            let r = (state >> 56) as u8;
            // Mild skew to exercise mixed code lengths across 256 symbols.
            let sym = if r < 128 { r & 15 } else { r };
            big.push(sym);
        }
        assert_roundtrip(&big);
    }

    #[test]
    fn worked_example_abcd_codewords() {
        // A=0 (len 1), B=10 (len 2), C=110 (len 3), D=111 (len 3)
        // Reversed: A=0, B=0b01=1, C=0b011=3, D=0b111=7.
        let mut len = [0u8; SYMBOL_CNT];
        len[b'A' as usize] = 1;
        len[b'B' as usize] = 2;
        len[b'C' as usize] = 3;
        len[b'D' as usize] = 3;
        let mut code = [0u16; SYMBOL_CNT];
        codewords(&len, &mut code);
        assert_eq!(code[b'A' as usize], 0b0);
        assert_eq!(code[b'B' as usize], 0b01);
        assert_eq!(code[b'C' as usize], 0b011);
        assert_eq!(code[b'D' as usize], 0b111);
    }
}
