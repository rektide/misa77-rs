---
type: Research
title: "misa77 0.9.0: from stream bytes to a Rust port"
description: "Three worked decodes, nine encoder strategies, and the format invariants behind misa77's SIMD kernels."
resource: /design/port/codec0.gpt62a.md
status: draft
generated: { by: "model:openai/gpt-6.2-astra", at: 2026-12-07 }
sources:
  - { resource: "opencode://ses_db148503fffe9m10Io2DWYKsmV", title: "Traced the C++ codec, decoded reference examples, exercised the Fearless row filter and commissioned the zxcide companion" }
  - { resource: "https://github.com/welcome-to-the-sunny-side/misa77/tree/8abad1d7ef6ba3a2ebac0277654f512f3334e017", title: "misa77 0.9.0 format, codebooks, encoders, decode kernels and reference tests" }
  - { resource: "https://docs.rs/fearless_simd/1.2.0/fearless_simd/", title: "Base Fearless version used for the candidate-filter experiment" }
  - { resource: "file:///home/rektide/src/zxcide/design/decode-throughput/optimization-practice0.sol.md", title: "Sol's companion on zxcide's optimization history, measurements and Fearless use, commit 773a877172c1af008c8062513fe643017e8965e7" }
verification:
  method: "Built the pinned reference on x86-64, ran its roundtrip test, and traced valid CLI streams. Compared a Fearless row mask with wrapping scalar arithmetic."
  limits: "No Rust codec or new throughput measurements. A conforming encoder may choose different commands."
---

# misa77 0.9.0: from stream bytes to a Rust port

**Start with a scalar light decoder.** It reads the output of five encoders, including the default level 3. One sequence explains much of the design: collect literals, then copy at most 32 bytes from at least 33 bytes back. Those limits let the reference copy a whole register even for a short match. Heavy and entropy keep a similar fast path, but change how commands arrive and what state survives between them.

This walkthrough targets [upstream commit `8abad1d`][upstream]. The **format** determines what a decoder must understand; the **parser** is the encoder's choice of which matches and literals to emit. A search window, speed preset, or CPU tier does not create a new format. Keep the [format description][format], [constants][constants] and [command tables][books] beside the examples.

- [Identify the stream](#identify) → [Light](#light) · [Heavy](#heavy) · [Entropy](#entropy)
- [Compare the nine encoders](#encode) → [SIMD opportunities](#simd) → [Base Fearless example](#fearless)
- [Rust port sequence](#port) · [Reproduce the examples](#reproduce)
- Companion: [Sol’s zxcide optimization report][zxcide], especially its [measured effects][z-measured] and [experiments that did not land][z-trials].

<a id="identify"></a>
## 1. Identify the stream

The library takes **one exact compressed slice**, not a file or a buffer capacity. Read eight bytes: `n = LE_u56(bytes[0..7])` is the output length; `bytes[7]` is the flags byte. All multibyte integers below are little-endian. Validate the whole flags byte:

| Flags (hex) | Wire format | Encoder levels | If small, the entire payload after the header is raw |
|---|---|---|---|
| `00` | Light | 1–5 (default 3) | `n ≤ 32` |
| `01`, `05` | Heavy, codebook A or S respectively | 6 | `n ≤ 32` |
| `02` | Entropy | 11–13 | `n ≤ 128` |

The [CLI container][container] adds **six** bytes *before* the library stream: `MSA7`, version 1 (light), 3 (heavy) or 4 (entropy), and a zero container-flags byte. Version 2 was an older heavy format. There is no checksum. Keep unwrapping a file separate from interpreting byte 7 of the inner stream.

For Rust, check length, flags, the documented `n ≤ 10¹⁵`, conversion to `usize`, and the caller's output limit before allocating or slicing. The [C++ API][api] takes a decode destination of `n` bytes; the encoder's `compress_bound` instead depends on **both** level and `n`. A slice-to-slice `Result<usize, _>` can distinguish `Ok(0)` for a valid empty stream from an error; C++ returns zero for both.

<a id="light"></a>
## 2. Decode light: two cursors meet

1. For `n > 32`, read a `u64` suffix length `s` at byte 8. Reserve the final `s` input bytes for raw output; `32 ≤ s ≤ n` and the suffix must fit after the 16-byte header. Set `front = 16`, `back = input.len() - s`, `out = 0`.
2. While `front < back`, read a token and a `u16` offset from `front`. The high 3 bits give literal length `l`; if they are 7, add extension bytes until one is below 255 (including a terminating zero for an exact multiple of 255 extra bytes). The low 5 bits give `m = low5 + 3`; valid match lengths are **4..=32**, so valid low fields are **1..=29**. Distance is `d = 33 + offset`, up to 65,568.
3. Subtract `l` from `back`, append the `l` bytes there **in forward order**, then append `m` bytes from `out - d`, measured *after* the literals. Literal **runs** lie in reverse sequence order; bytes within a run are never reversed. Check the input cursors do not cross, `d ≤ out`, and the sequence finishes by `n - s`.
4. When the cursors meet, the sequences must have produced exactly `n - s` bytes. Append the raw suffix. There need not be a sequence: all the input can be in the suffix. See [the safe decoder][light-dec].

**Worked stream.** Use `bytes(range(64)) * 4` as the original 256 bytes. Level 3 produces a **128-byte raw stream** on the pinned build (134 with the CLI wrapper), with `s = 32`. Here is its entire control stream:

```text
fd 1f 00 39 | 1d 1f 00 | 1d 5f 00 | 1d 5f 00 | 1d 5f 00
```

`fd` means `l = 7 + 0x39 = 64`, `m = 29 + 3 = 32`; `1f 00` means `d = 33 + 31 = 64`. The literal run is the first ramp `00..3f`. Copy it, then copy output `[0,32)` to `[64,96)`. The remaining commands have no literals: one 32-byte match at distance 64, then three at distance 128. Output positions are `96 → 128 → 160 → 192 → 224`; both compressed cursors end at raw-stream byte 32. The raw suffix `20..3f` finishes the fourth ramp.

<a id="heavy"></a>
## 3. Decode heavy: the command is a table index

1. Select the exact 256-entry A or S [codebook][books] from the header. For `n > 32`, read each block's three `u24` counts: **command bytes, offset bytes, literal bytes**. Slice the three streams in that order. All advance forwards. The block header does not contain a decompressed byte count.
2. Look up each command to get `(kind, literal_length, match_length)`. Append its literals, then handle the match. `L` has no match. `S`, `N` and `F` consume 1, 2 and 3 offset bytes respectively and set `repeat = 33 + value`. `R` consumes no offset and reuses `repeat`; it must already have been set. The S *codebook* has no `F` entries; the S *token kind* means a short offset.
3. Check each distance against the output produced so far and copy forwards. **A whole-match `copy_within` is wrong when `length > distance`:** it copies as if by `memmove`, but part of the source has yet to be produced. The scalar definition is `out[p] = out[p - d]; p += 1` repeated `length` times. Forward chunks of at most `d` bytes preserve that definition.
4. After the commands, append all remaining bytes in this block's literal stream. Keep repeat distance and output history for the next block. Tokens must end at or before the **stream's** `n - 32`; trailing literals can span blocks. A strict reader accounts for every offset and block byte and finishes at `n`. See [heavy decode: batches and exact step][heavy-dec].

**Same ramp, level 6.** The raw stream is **119 bytes**, flags `05`. Its block has 4 commands (`06 af 13 10`), 1 offset byte (`1f`), and 97 literal bytes. In table S:

| Command | Action | Output position after |
|---|---|---:|
| `06` | `L(64)`: append `00..3f` | 64 |
| `af` | `S(1,15)`: append `00`, set distance 64, copy 15 | 80 |
| `13` | `R(0,128)`: copy 128 at distance 64, including bytes produced by this command | 208 |
| `10` | `R(0,16)`: reuse 64 once more | 224 |
| End of block | Append the 32 unused literals | 256 |

This is a useful first test of an optimized match copy: the distance is large enough for a 32-byte operation, but **not** for a single 128-byte snapshot.

<a id="entropy"></a>
## 4. Decode entropy: rebuild the streams before running commands

1. **Recover the edges.** For `n > 128`, the *end of the input* holds `[32 raw prefix bytes][48 raw suffix bytes]`. Seed output with the prefix; the repeat distance starts at **32**. The blocks before this trailer produce `[32, n - 48)`. Cut at absolute output multiples of 256 KiB; the first and last blocks are clipped. The block's output extent is known before reading its mode.
2. **Read the mode.** `4` stores exactly those body bytes raw and leaves repeat unchanged. Modes `0`, `1`, `2`, `3` are coded: plain, SUB, DELTA, or both. Read an 18-byte header including mode, five `u24` counts (`cmd, lit, o1, o2, o3`), and a `u16` coded-stream mask (low ten bits only). DELTA adds one stride per intersected 4 KiB cell (cuts also absolute); each set mask bit then contributes a `u24` payload size. Zero-length streams cannot be coded.
3. **Read ten streams in wire order.** Commands; literals; one plane for 1-byte offsets; low/high planes for 2-byte offsets; low/middle/high planes for 3-byte offsets; flags `f1`, `f2`. A raw stream can borrow input. For a coded stream, expand exactly its declared plain count to scratch.
4. **Huffman, when selected.** Read 256 code lengths as flat nibbles or a sparse bitmap plus nibbles. Assign canonical codes by `(length, symbol)`, maximum length 11. Require a complete tree or the specified single-symbol length-1 case. There are **12** bit strings and eleven trailing `u16` byte lengths; infer the last length. Decode symbol `j` from string `j % 12` into byte `plain_len - 1 - j`. The most significant bit of each canonical code is transmitted first, into the next low-order bit of the byte. A low-bit lookup uses bit-reversed codes. Each reader must consume exactly its bytes, allowing a partly used last byte. See [Huffman decoder][huff-dec].
5. **Merge offsets.** Take the next LSB-first `f1` bit: zero selects one byte; one consumes the next `f2` bit (zero: two bytes; one: three). Assemble bytes from the selected planes, then add **32**, not heavy's 33. Require one offset for every `N` command, exact flag populations (`o2+o3`, `o3`) and zero spare flag bits. Counts must fit the block: for example `1 ≤ cmd ≤ len`, `lit ≤ len`, `3*(o1+o2+o3) ≤ len`.
6. **Run the entropy codebook.** A command is `R` or `N` with at most 15 literals and 32 match bytes. Append literals first. In SUB, reconstruct each with wrapping byte addition to output at the **incoming** repeat distance. *Then* an `N` installs its new distance; copy the match at the resulting distance. Check distances, exact literal consumption and exact block output. The raw prefix makes an initial `R` valid here.
7. **Restore DELTA, then advance.** Within each nonzero-stride cell, in increasing output order, do `out[i] = out[i].wrapping_add(out[i - stride])`, `1 ≤ stride ≤ 32`. Matches and SUB see **pre-restoration** bytes from this block and **restored** bytes from older blocks. Finish the current cell and block before a dependent one; blocks are not independent jobs. After the last block the input cursor must meet the 80-byte trailer. Copy the raw suffix to its final position. [The block reader][entropy-dec] shows the order and scratch lifetime.

**Same ramp, level 11.** The raw stream is **148 bytes**: 8 header + 18 block header + 8 commands + 32 literals + 1 offset + 1 flag byte + 80 raw edges. Mode `0`, coded mask zero: an *entropy-format* block need not Huffman-code anything. The prefix gives output `[0,32)`; the first three commands emit `15 + 2 + 15` literals. Command `fd` consumes `o1=0x20` (`f1=0`), so distance is 64; it copies 32. Four repeats copy `16 + 32 + 32 + 32`. Output has reached 208; append the last 48 bytes. Levels 12 and 13 emitted different commands for the same data and stream length.

**An input that exercises the transforms.** On a 65,536-byte four-channel random walk ([recipe below](#reproduce)), the same build produced:

| Level | Raw stream bytes | Block mode | Huffman mask | Meaning |
|---|---:|---|---|---|
| 11 | 32,790 | 1 (SUB) | `0x107` | Code commands, literal residuals, one-byte offsets and `f1` |
| 12 | 30,056 | 1 (SUB) | `0x007` | Code commands, literal residuals and one-byte offsets |
| 13 | 16,542 | 2 (DELTA) | `0x203` | All 16 cells use stride 4; code commands, literals and `f2` |

Each channel moves by only −1, 0, or +1 from its previous sample. Stride 4 therefore creates a small difference alphabet. This explains the value of trying DELTA on *this* input.

<a id="encode"></a>
## 5. Follow the encoder in the other direction

Start at [`compress()`][c-dispatch] and the [per-ISA entry point][targets]. After level validation and dispatch, follow four decisions: **which earlier positions to inspect → how long they match → which matches are worth emitting → how to lay out the bytes**. Finding the longest match is not by itself a parse: a shorter or later match may save a command, a literal-length extension or a new distance.

| Level / implementation in the [encoder directory][zoo] | How it spends encode time |
|---|---|
| 1 `light_blitz` | Probe every other position in a single-slot 6-byte hash table, skip further on misses, back-extend hits. Cheap candidate discovery. |
| 2 `light_swift` | Primary 6-byte and fallback 4-byte tables, one slot each. The fallback can avoid a long literal run even when the primary misses. |
| 3 `light_loose` | A cache-line row holds sixteen packed position/tag slots. Filter for window and 4/5/7-byte tags before loading candidate text. Try a remembered full-length match at a suitable distance, extend hits backwards, and avoid a literal-length extension when a short match will do. The decoder sees no special repeat token. |
| 4 `light_keen` | Probe a wider 20-slot hash bucket, look ahead up to two positions, and adapt the length required to take a hit. |
| 5 `light_optimal` | Sort suffixes over history + block + lookahead, maintain eligible suffix ranks, find bounded matches, then minimize byte cost by dynamic programming over boundaries. Backtrack and emit. The 384 KiB parse blocks are not wire blocks. |
| 6 `heavy_optimal` | Suffix-array matches for different distance classes feed a block parse over actual codebook entries. Price includes token and near-distance penalties for decode cost. Uses 256 KiB parse blocks and limits far search to 1 MiB; an A-stream decoder still accepts the full 3-byte offset range. Select S for inputs ≤256 KiB, A above; decoders select by flag, never by size. |
| 11 `entropy_fast` | Three hash tables (3/4/8-byte keys), greedy scoring, lookahead and back-extension. Prices use the preceding block when available. Produces plain/SUB or stored, without DELTA. |
| 12 `entropy_mid` | Adds a 16-byte table, gathers candidates before parsing, and keeps two arrivals at a position with distinct repeat distances. A locally costlier path may make the next match a cheap repeat. Uses the same block writer as 11. |
| 13 `entropy_optimal` | A bounded binary-tree finder supplies match lists. Propose cell strides; when useful compare plain and DELTA forms. First parse keeps one path/position, reprice from its streams, then parse the selected form with three paths/position. Its block writer and cost model are in the level implementation. |

**Inside the default encoder.** To port [`light_loose_cimpl`][loose-encoder], follow one input position through four steps:

1. Reserve the last 32 input bytes for literals. Track the start of pending literals, the current probe position, and the next position to insert into the table. Insert past positions in batches of eight, far enough behind the probe to respect the distance floor. A bucket is a ring of sixteen slots; each holds 20 low position bits and three four-bit tags.
2. Try the remembered distance first if the last match was 32 bytes and sufficiently far away (at least 128). Otherwise test the bucket: an empty 4-byte mask skips all text loads. Inspect the 7-byte-tag survivors for a long match; if none reaches seven bytes, try at most two weaker candidates. Count actual equal bytes, capped at 32. The packed position and tags screen candidates; only the byte comparison establishes a match.
3. Take a match of at least seven immediately. A 4–6 byte match can be remembered and used near the six-pending-literal threshold, before a seventh literal would cost an extension byte. On misses the probe step grows. Back-extend the selected match into pending literals where the bytes agree, without rewinding the table's insertion state.
4. Emit the token, biased offset and literal-length extras forwards, and the literal run backwards as a unit. For the ramp's first sequence this gives `(7 << 5) | (32 - 3) = fd`, offset `64 - 33 = 31`, extra `64 - 7 = 57`: the four control bytes in [step 2](#light). At end, close the gap between the two streams and append the pending raw suffix. A simpler first Rust writer could instead collect controls and literal runs separately and concatenate them in wire order.

**What changes for the other formats?** Heavy backtracks chosen table entries, totals stream counts, writes the 9-byte header, then emits commands, offsets and literals to separate cursors. Entropy 11/12's [block coder][block-coder] turns abstract LZ instructions into representable codebook commands, collects plain and SUB literals, and weighs raw versus Huffman **per stream**, including table and decode costs. [Package-merge][huff-enc] supplies length-limited Huffman lengths. If the coded block isn't worth keeping, store the original bytes; only actually emitted new-distance commands change the repeat carried to the next block.

<a id="simd"></a>
## 6. Choose SIMD work by contract

Upstream [dispatches decode once per call][d-dispatch]. x86-64 selects SSE2 or AVX2; its AVX2 entropy path also requires BMI1, BMI2 and LZCNT. AArch64 uses NEON; other targets have a portable policy. On supported builds the safe outer readers call [light][light-asm], [heavy][heavy-asm] and [entropy][entropy-asm] assembly kernels. `MISA77_ASM=OFF` selects C++ decoder loops; it does **not** disable SIMD or runtime dispatch. [Portable primitives][portable] give the clearest definitions for a Rust equivalent.

| Work | What to try after the scalar version passes | What constrains it |
|---|---|---|
| Encoder: candidate filtering and longest common prefix | Level 3 row arithmetic on eight `u32` lanes at a time (below); compare 32 bytes of actual text, then find the first differing lane. Reuse the query bytes across candidates. | A tag hit is only a candidate. Preserve lane-to-slot order, wrapping arithmetic, and the all-equal result `32`. Use bounded or scalar comparisons at the tail. |
| Decoder: literals and matches | Compare exact slice copies against fixed 16-byte literal and 32-byte match copies. The latter remove length-dependent branches. Light x86 groups four sequences; heavy groups eight *small* tokens with a single group budget. | Logical production is `lit + match`. For **each** physical load/store prove the whole width accessible, including the input side. The suffix gives space under the format's bounds; it is not permission to access beyond a Rust allocation or read uninitialized capacity. Keep an exact path near edges and for long runs. |
| Entropy: SUB and DELTA | SUB's independent byte additions fit a vector. For DELTA stride ≥16 a 16-byte chunk can use prior restored bytes; for stride <16 the x86 kernel uses a strided prefix sum within the register plus carry from the prior chunk. | At small strides later lanes depend on earlier restored lanes. A plain vector add against the old buffer is wrong. Test strides 1, 4, 15, 16, 31, 32 and partial edge cells. |
| Entropy: offset merge | Validate flag counts, then reconstruct separate offset planes in batches. AVX2 uses byte shuffles selected by a flag byte; SSE2 uses a different weave. One-byte-only streams skip a pass. | Preserve **command order** and handle a partial flag byte. Reuse scratch: the C++ reader allocates it on the first coded block and retains it for the call. |
| Entropy: Huffman | Interleave the 12 independent bit readers to hide lookup latency. Upstream x86 decodes five symbols per reader per full round, then uses a checked tail. | This is instruction-level parallelism across readers. Bits within one reader still have a serial length dependency. Compare a scalar interleaved loop before attempting gathers. |
| Encoder: higher-level parse | Level 12 compares costs and blends updates for eight candidate lengths together. Level 13 uses masks in its parse and overlaps independent tree descents, prefetching nodes. | Preserve cost comparisons, tie order, repeat distance and backtracking. The C++ signed lane compare relies on costs staying below `2³¹`. Compare candidate selections as well as run time. |

The grouped decoders still execute commands **in order**. Many of the optimizations reduce the work per command: predictable branches, predecoded tables, fewer cursor checks and fixed copies. Increasing register width doesn't remove a history dependency.

<a id="fearless"></a>
### A base Fearless experiment: filter a level-3 row

With `fearless_simd = "=1.2.0"` (the version in zxcide's lockfile), one generic helper can express the [reference `submask8`][avx2] without platform intrinsics. For a prepared query word `key`, slot `j` survives if `((key.wrapping_sub(slot[j])) & keep) == 0`. The high bits test the window; selected low bits test tags. This is only the filter. In the [actual finder][loose], `key` includes the lag-adjusted position and sets unused low tag bits so a borrow does not affect the selected tag.

```rust
use fearless_simd::{Level, dispatch, prelude::*, u32x8};

#[inline(always)]
fn row_mask<S: Simd>(simd: S, row: &[u32; 16], key: u32, keep: u32) -> u16 {
    let key = u32x8::splat(simd, key);
    let half = |slots: &[u32]| {
        let diff = key - u32x8::from_slice(simd, slots);
        (diff & keep).simd_eq(0).to_bitmask() as u16
    };
    half(&row[..8]) | (half(&row[8..]) << 8)
}

fn main() {
    let level = Level::new();
    dispatch!(level, simd => {
        let row = core::array::from_fn(|i| if i == 15 { 42 } else { i as u32 });
        assert_eq!(row_mask(simd, &row, 42, u32::MAX), 1 << 15);
    });
}
```

To run it, use the dependency above in an edition 2024 scratch crate, put the example in `src/main.rs` and run `cargo run --release`. Dispatch around the **finder loop** in a real encoder and pass the token into the inlined helper. Iterate set bits from the low end and confirm the bytes at each surviving position. `u32x8` is the logical width of half a row; Fearless can lower it to narrower operations. This predicate agreed with scalar wrapping arithmetic on 4,096 generated rows with five masks each, on the forced fallback, SSE2 and detected AVX2 levels. Feature `force_support_fallback` enables the explicit fallback for tests. This verifies mask equivalence, not finder speed.

**What to borrow from zxcide.** [Sol’s report][zxcide] distinguishes the base library's proof tokens, `dispatch!`, `vectorize` and `kernel!` from the codec's own table layout, load bounds, eligibility checks and scalar tails. The [worked gather][z-example] shows the split with one bitmap byte. Two lessons apply here:

- A scalar layout change can beat instruction tuning: on zxcide’s fixed wide-Huffman fixture, bottom-up merging took scalar throughput from **29.7 to 134.6 MiB/s**. misa77 uses split canonical bit strings rather than that bitmap tree. Its *offset-width flags* are the closer analogue to a bitmap merge: try removing per-offset decisions there first.
- Check how much work survives each measurement boundary. In the [zxcide measurements][z-measured], six-bit unpack used about **83% fewer cycles on saved runs**, but only **6.7–7.0% fewer across whole literal sections**, with no conclusive CLI gain. A later 32-output bitmap merge raised throughput **7.9–10.2% at one worker** on its fixed C7 frame. For misa77, replay real candidate rows or offset mixes, then whole blocks, then the ordinary encode/decode call. None of those ZXC percentages predicts a misa77 speedup.

<a id="port"></a>
## 7. Port in testable slices

| Slice | Rust boundary to build | Evidence before moving on |
|---|---|---|
| 1. Header and scalar light reader | `format` (little-endian fields, checked cursors, size bounds); `light::decode_into(src, dst)`. Keep the exact-copy loop as an oracle. | Decode upstream levels 1–5, including `n=0/32/33`, all-suffix, extended literals, minimum/maximum distance and the ramp. Return errors for truncated fields, crossed cursors and matches before output. |
| 2. Light writer and finder | One light emitter and a scalar candidate scan. Add the level-3 selection policy if level-3 parity is wanted. Keep the row filter behind the same predicate. | Rust→C++ as well as C++→Rust. For byte-identical level 3, compare emitted controls and positions at the **first divergent match**. Valid format alone does not require identical compressed bytes. |
| 3. Heavy reader, then writer | Store both codebooks as exact indexed data. Carry `Option<distance>` across blocks; implement forward match expansion once. Add suffix-array finding and DP separately from emission. | Decode both flags, long repeats, literal-only blocks, repeat across blocks and table A far offsets beyond the encoder's search window. Use upstream's [hand-built streams][tests]. |
| 4. Entropy reader | Separate block reading, Huffman expansion, offset merge, command execution and cell restore. Reuse bounded scratch. Keep the scalar command executor callable independently. | Stored and modes 0–3; mixed raw/coded streams, both table forms, one-symbol streams, partial flag/bit bytes, distance carried through a stored block, short cells and multiple blocks. Compare intermediate commands, distances and pre/post-DELTA bytes to locate discrepancies. |
| 5. Entropy writers and remaining levels | First emit valid stored/raw-stream blocks, then introduce plain/SUB pricing and Huffman choices. Follow 11 → 12 → 13 for finder, parse and DELTA. Other light parsers reuse the light writer. Add the six-byte container separately for CLI interop. | Cross-decode every supported level. Track compressed size and decode rate as well as encode rate; a parser change can move all three. Keep experimental `compress_tuned` separate from the nine public levels. |

Target the **documented valid language**. For instance, the C++ small-mode checks establish *at least* enough bytes, although the API asks for the exact stream slice. Do not infer a requirement to accept trailing bytes from that path. For valid inputs compare decoded output and consumed counts; for invalid inputs check the Rust reader's declared error behavior and bounds.

**Performance decision.** Benchmark a fixed upstream-produced stream with C++ assembly on, C++ assembly off, scalar Rust and each candidate Rust path. Then hold the decoder fixed while varying encoders. Use the same input bytes, CPU features and allocation policy; report plaintext MB/s and compressed size. Include small independent inputs and large streams. Count tokens per KiB, literal-run lengths, distance/offset widths and DELTA strides to explain *why* a result changed. For scale, [upstream’s Silesia run][bench] on an i7-14650HX reports L3 at 71.9 MB/s encode / 5909 MB/s decode and L13 at 1.39 / 2633, with compressed sizes 42.59% and 24.82% of input. Those are C++ codec measurements, not estimates of a Rust kernel's gain.

<a id="reproduce"></a>
### Reproduce the reference traces

On x86-64 Linux (Ryzen 7 5800X, GCC 16.2, Release, assembly enabled) the upstream CTest `roundtrip` passed, reporting **754/754** internal cases. Both inputs below round-tripped at all five listed levels. To reproduce in a fresh scratch directory, with `ref` pointing at the pinned checkout:

```sh
ref=~/archive/welcome-to-the-sunny-side/misa77
cmake -S "$ref" -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --parallel 3 && ctest --test-dir build --output-on-failure
python3 - <<'PY'
from pathlib import Path
from random import Random
Path("ramp").write_bytes(bytes(range(64)) * 4)
r = Random(77)
walk = bytearray(range(4))
for i in range(4, 65536):
    walk.append((walk[i-4] + r.randrange(3) - 1) % 256)
Path("walk").write_bytes(walk)
PY
for f in ramp walk; do
    for l in 3 6 11 12 13; do
        build/misa compress -l "$l" "$f" -o "$f.$l.misa77" &&
        build/misa decompress "$f.$l.misa77" -o "$f.$l.out" &&
        cmp "$f" "$f.$l.out" || exit 1
    done
done
xxd -g1 ramp.3.misa77       # omit the first six bytes for raw-stream offsets
```

[upstream]: https://github.com/welcome-to-the-sunny-side/misa77/tree/8abad1d7ef6ba3a2ebac0277654f512f3334e017
[zoo]: https://github.com/welcome-to-the-sunny-side/misa77/tree/8abad1d7ef6ba3a2ebac0277654f512f3334e017/src/compressor_zoo
[format]: https://github.com/welcome-to-the-sunny-side/misa77/blob/8abad1d7ef6ba3a2ebac0277654f512f3334e017/docs/format.md
[container]: https://github.com/welcome-to-the-sunny-side/misa77/blob/8abad1d7ef6ba3a2ebac0277654f512f3334e017/docs/cli-format.md
[api]: https://github.com/welcome-to-the-sunny-side/misa77/blob/8abad1d7ef6ba3a2ebac0277654f512f3334e017/include/misa77/misa77.h
[constants]: https://github.com/welcome-to-the-sunny-side/misa77/blob/8abad1d7ef6ba3a2ebac0277654f512f3334e017/src/format.h
[books]: https://github.com/welcome-to-the-sunny-side/misa77/blob/8abad1d7ef6ba3a2ebac0277654f512f3334e017/src/codebook.h
[light-dec]: https://github.com/welcome-to-the-sunny-side/misa77/blob/8abad1d7ef6ba3a2ebac0277654f512f3334e017/src/decompressor_zoo/light_safe_dimpl.h
[heavy-dec]: https://github.com/welcome-to-the-sunny-side/misa77/blob/8abad1d7ef6ba3a2ebac0277654f512f3334e017/src/decompressor_zoo/heavy_safe_dimpl.h
[entropy-dec]: https://github.com/welcome-to-the-sunny-side/misa77/blob/8abad1d7ef6ba3a2ebac0277654f512f3334e017/src/decompressor_zoo/entropy_safe_dimpl.h
[huff-dec]: https://github.com/welcome-to-the-sunny-side/misa77/blob/8abad1d7ef6ba3a2ebac0277654f512f3334e017/src/entropy/huffman_decoder.h
[huff-enc]: https://github.com/welcome-to-the-sunny-side/misa77/blob/8abad1d7ef6ba3a2ebac0277654f512f3334e017/src/entropy/huffman_encoder.h
[c-dispatch]: https://github.com/welcome-to-the-sunny-side/misa77/blob/8abad1d7ef6ba3a2ebac0277654f512f3334e017/src/compress.cpp
[d-dispatch]: https://github.com/welcome-to-the-sunny-side/misa77/blob/8abad1d7ef6ba3a2ebac0277654f512f3334e017/src/decompress.cpp
[targets]: https://github.com/welcome-to-the-sunny-side/misa77/blob/8abad1d7ef6ba3a2ebac0277654f512f3334e017/src/isa/target_avx2.cpp
[loose]: https://github.com/welcome-to-the-sunny-side/misa77/blob/8abad1d7ef6ba3a2ebac0277654f512f3334e017/src/compressor_zoo/light_loose_cimpl.h#L235-L300
[loose-encoder]: https://github.com/welcome-to-the-sunny-side/misa77/blob/8abad1d7ef6ba3a2ebac0277654f512f3334e017/src/compressor_zoo/light_loose_cimpl.h
[block-coder]: https://github.com/welcome-to-the-sunny-side/misa77/blob/8abad1d7ef6ba3a2ebac0277654f512f3334e017/src/entropy/block_coder.h#L660-L856
[portable]: https://github.com/welcome-to-the-sunny-side/misa77/blob/8abad1d7ef6ba3a2ebac0277654f512f3334e017/src/isa/lib_portable.h
[avx2]: https://github.com/welcome-to-the-sunny-side/misa77/blob/8abad1d7ef6ba3a2ebac0277654f512f3334e017/src/isa/lib_avx2.h#L146-L157
[light-asm]: https://github.com/welcome-to-the-sunny-side/misa77/blob/8abad1d7ef6ba3a2ebac0277654f512f3334e017/src/decompressor_zoo/light_safe_kernels/x86_64.inc
[heavy-asm]: https://github.com/welcome-to-the-sunny-side/misa77/blob/8abad1d7ef6ba3a2ebac0277654f512f3334e017/src/decompressor_zoo/heavy_safe_kernels/x86_64.inc
[entropy-asm]: https://github.com/welcome-to-the-sunny-side/misa77/blob/8abad1d7ef6ba3a2ebac0277654f512f3334e017/src/decompressor_zoo/entropy_safe_kernels/x86_64.inc
[tests]: https://github.com/welcome-to-the-sunny-side/misa77/blob/8abad1d7ef6ba3a2ebac0277654f512f3334e017/tests/roundtrip.cpp
[bench]: https://github.com/welcome-to-the-sunny-side/misa77/blob/8abad1d7ef6ba3a2ebac0277654f512f3334e017/misc/lzbench-results-archive/0.9.0/intel-silesia.md
[zxcide]: file:///home/rektide/src/zxcide/design/decode-throughput/optimization-practice0.sol.md
[z-example]: file:///home/rektide/src/zxcide/design/decode-throughput/optimization-practice0.sol.md#worked-fearless-example
[z-measured]: file:///home/rektide/src/zxcide/design/decode-throughput/optimization-practice0.sol.md#measured-effects
[z-trials]: file:///home/rektide/src/zxcide/design/decode-throughput/optimization-practice0.sol.md#historical-experiments
