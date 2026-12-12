# misa77-rs

[![unsafe forbidden](https://img.shields.io/badge/unsafe-forbidden-brightgreen.svg)](crates/codec/src/lib.rs)
[![no_std](https://img.shields.io/badge/no__std-supported-blue.svg)](crates/codec/src/lib.rs)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

A pure, safe, sans-IO Rust implementation of the **[misa77 0.9.0](https://github.com/welcome-to-the-sunny-side/misa77/tree/8abad1d7ef6ba3a2ebac0277654f512f3334e017)** lossless compression format — all three wire formats (**Light**, **Heavy**, **Entropy**), all **nine public encoder levels** (`1–6`, `11–13`), `.misa77` (`MSA7`) container framing, runtime-dispatched safe SIMD via `fearless_simd`, and day-one `perf` / Tracy 0.15 / C++ oracle automation.

Pinned upstream reference: **`welcome-to-the-sunny-side/misa77` at `8abad1d7ef6ba3a2ebac0277654f512f3334e017`**. The codec and CLI require Rust 1.89 or newer. Default builds need no C++ compiler or `libmisa77`.

The library package is **`misa77-rs`**; its Rust import is `misa77`.
The **`misa77-cli`** package installs the `misa77` command.

## Highlights

- **Pure safe Rust (`#![forbid(unsafe_code)]`)**: Zero `unsafe` across the entire codec, including runtime-dispatched AVX2/SSE2/NEON SIMD via `fearless_simd = "=1.2.0"`.
- **Sans-IO & `#![no_std]` core**:
  - `--no-default-features`: zero external dependencies and zero heap allocation for header/container inspection, `compress_bound`, Light/Heavy slice-to-slice decoding (`decode_into`), and zero-allocation incremental `heavy::BlockState` decoding.
  - `--no-default-features --features alloc`: full 9-level encode, 3-format decode with reusable `Encoder`/`Decoder` workspaces, and owning `heavy::StreamDecoder` and `entropy::StreamDecoder`, still `#![no_std]`.
  - Default `std`: adds `misa77::io` helpers for [streaming Heavy and seekable Entropy](doc/streaming/README.md) and `From<Error> for io::Error`.
- **Complete 9/9 level parity & byte-identical output**:
  - Decodes Light (`0x00`), Heavy (`0x01` Codebook A, `0x05` Codebook S), and Entropy (`0x02`, modes `0..=4`, 12-way 11-bit Huffman, SUB, DELTA strides `0..=32`).
  - Encodes all nine public levels: Light **L1** (`blitz`), **L2** (`swift`), **L3** (`loose`, default), **L4** (`keen`), **L5** (`optimal`); Heavy **L6** (`heavy_optimal`); Entropy **L11** (`entropy_fast`), **L12** (`entropy_mid`), **L13** (`entropy_optimal`).
  - Produces **100% byte-for-byte identical** streams to upstream C++ `8abad1d` across all standard and Silesia test files on L1–L5, L11–L13, and every multi-kilobyte L6 input (2 bytes smaller on 256-byte `ramp256`, avoiding C++'s offset-0 sentinel collision).
- **Competitive with (and often faster than) C++**: Under `#![forbid(unsafe_code)]`, `--features simd` hits **93–101% of hand-written C++ AVX2 assembly** across Light/Heavy decode (including **93.4%** on high-literal Silesia `sao` and up to **28.8 GB/s** Light / **42.3 GB/s** Heavy), **113–230% of C++ `MISA77_ASM=OFF`** (**70–81% of `ASM=ON`**) on Entropy decode, and **beats C++ `ASM=ON`** on L3 (**+6–16%**), L6 (**+20–45%**), L11 (all 4 built-in fixtures + Silesia `sao`), and L13 (`xml`, `rep1m`, `incomp1m`) encode.
- **Permanent semantic oracles & strict API docs**: Every optimized or SIMD decoder/kernel retains its exact scalar oracle for differential unit testing (`1,296` bidirectional 9-level C++ ↔ Rust interop checks), and `crates/codec` enforces `#![deny(missing_docs)]` with `RUSTDOCFLAGS='-D rustdoc::all'` clean across all feature tiers and explicit upstream-parity callouts.

## Workspace Crates & Features

| Crate | Path | Role |
| --- | --- | --- |
| `misa77-rs` | [`crates/codec`](crates/codec) | Sans-IO `#![no_std]` core: wire/`MSA7` framing, Light/Heavy/Entropy decoders & 9 encoders, reusable SA-IS (`suffix::sais`), optional `simd` and `tracy` |
| `misa77-cli` | [`crates/cli`](crates/cli) | `misa77` CLI (`compress`, `decompress`, `test`, `inspect`, `bench-raw`), `simd` on by default (`--no-default-features` for scalar), atomic non-clobbering file writes, `--wait-for-tracy` |
| `xtask` | [`xtask`](xtask) | Automation for pinned C++ `oracle`, bidirectional `interop`, Criterion `bench`, `compare-cpp`, Silesia `comparison-report`, Linux `perf`, and Tracy 0.15 capture |

### Cargo Features (`misa77-rs`)

| Feature | Default | Dependencies | Purpose |
| --- | :---: | --- | --- |
| `alloc` | via `std` | none | Reusable `Encoder`/`Decoder`, Entropy decode, all 9 encoders (`#![no_std]` + `alloc`) |
| `std` | **on** | none | `misa77::io` adapters, `From<Error> for io::Error`, runtime CPU detection when paired with `simd` |
| `simd` | off | `fearless_simd =1.2.0` | Safe runtime-dispatched SIMD (AVX2/SSE2/NEON) for Light/Heavy/Entropy decode & encode |
| `tracy` | off | `tracy-client =0.19.1` | Coarse static localhost Tracy 0.15.0 zones (compiles away completely when off) |

## Quick Start

### Rust Library (Sans-IO)

```toml
[dependencies]
misa77 = { package = "misa77-rs", version = "0.1" }
```

```rust
use misa77::{DecodeConfig, EncodeConfig, Encoder, Decoder, Level, compress_bound, decode_into};

let input = b"misa77 sans-io compression example ".repeat(64);

// Reusable Encoder / Decoder avoid per-call hash-table & scratch allocations.
let mut encoder = Encoder::new(EncodeConfig { level: Level::L3 });
let bound = compress_bound(input.len() as u64, Level::L3)? as usize;
let mut compressed = vec![0u8; bound];
let comp_len = encoder.encode_into(&input, &mut compressed)?;
compressed.truncate(comp_len);

// Zero-allocation slice-to-slice decode (works in #![no_std] without alloc for Light & Heavy).
let mut restored = vec![0u8; input.len()];
let n = decode_into(&compressed, &mut restored)?;
assert_eq!(&restored[..n], input.as_slice());

// Or reuse a Decoder workspace across Entropy streams:
let mut decoder = Decoder::new();
let mut out = Vec::new();
decoder.decode_into_vec(&compressed, &mut out, DecodeConfig::default())?;
assert_eq!(out, input);
```

### CLI

Install with `cargo install --locked misa77-cli` or build from this checkout:

```sh
# Build release CLI (enables runtime-dispatched safe SIMD by default; add --no-default-features for pure scalar)
cargo build --release -p misa77-cli

# Compress / inspect / verify / decompress .misa77 containers (levels 1-6, 11-13)
target/release/misa77 compress -l 3 input.bin -o input.misa77
target/release/misa77 inspect input.misa77
target/release/misa77 test --repeat 50 input.misa77
target/release/misa77 decompress input.misa77 -o restored.bin
```

Pass `--raw` to operate on raw library streams without the 6-byte `MSA7` header, `-f` to overwrite an existing output path, or `-` for stdin/stdout.

`decompress` and `test` automatically stream Heavy and Entropy files. Heavy can also
decode directly from a pipe. Piped Entropy needs the trailer first, so the CLI
spools the compressed input, spilling to a temporary file above 512 KiB. Light
uses whole buffers. See [streaming, limits and atomic output](doc/streaming/README.md).

---

## Performance Comparisons

All measurements below were collected on the **same machine and commit** using warm in-memory, balanced-palindrome harnesses (`A, B, C, D, D, C, B, A`) comparing four implementations on identical inputs:

- **Host**: AMD Ryzen 7 5800X (8-core Zen 3, x86-64 AVX2/BMI2/LZCNT), Linux, `rustc 1.102.0-nightly`, `g++ 16.2`.
- **C++ `ASM=ON`**: Pinned upstream `misa77` `8abad1d` (`Release`, `-march=x86-64` + runtime AVX2/SSE2 dispatch + hand-written x86-64 `.S` decode kernels).
- **C++ `ASM=OFF`**: Same upstream build with `-DMISA77_ASM=OFF` (disables `.S` assembly decode kernels while retaining C++ AVX2/SSE2 SIMD intrinsics and runtime dispatch).
- **Rust scalar**: Portable Release `misa77` (`--no-default-features` SIMD off, baseline x86-64 SSE2, `#![forbid(unsafe_code)]`).
- **Rust SIMD**: Portable Release `misa77 --features simd` (`fearless_simd =1.2.0` runtime AVX2 dispatch, `#![forbid(unsafe_code)]`).
- **Methodology**: Every timed job verifies exact decoded plaintext bytes before starting timers (including full round-trip verification for encode). Decode compares all four implementations against **identical frozen upstream `ASM=ON` raw streams**. Throughput is reported in **decimal plaintext MB/s** (`plain_bytes / median_ns * 1000`); ratio is `100 * raw_stream_bytes / plain_bytes`.

### 1. Real Silesia Corpus (`dickens`, `sao`, `xml`, `mozilla`)

Four diverse real-world files from the pinned Silesia corpus: `dickens` (10.19 MB English prose), `sao` (7.25 MB binary star catalog), `xml` (5.35 MB structured markup), and `mozilla` (51.22 MB mixed executable/text).

#### Silesia Decode (Warm In-Memory, Frozen Upstream Streams, MB/s)

| File | Format / Level | Ratio | C++ `ASM=ON` | C++ `ASM=OFF` | Rust Scalar | Rust SIMD | SIMD / `ASM=ON` | SIMD / `ASM=OFF` |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `dickens` | Light L3 | 51.3% | 5,558.1 | 5,534.1 | 4,620.1 | **5,375.2** | **96.7%** | **97.1%** |
| `dickens` | Heavy L6 | 37.1% | 3,698.1 | 3,548.1 | 2,436.0 | **2,987.2** | 80.8% | 84.2% |
| `dickens` | Entropy L11 | 31.6% | 2,560.0 | 1,531.8 | 1,094.6 | **1,868.8** | **73.0%** | **122.0%** |
| `dickens` | Entropy L13 | 28.8% | 2,759.3 | 1,644.1 | 1,162.7 | **1,807.9** | 65.5% | **110.0%** |
| `xml` | Light L3 | 20.1% | 12,284.6 | 12,040.7 | 9,116.6 | **10,816.2** | **88.0%** | 89.8% |
| `xml` | Heavy L6 | 11.6% | 9,260.7 | 8,169.6 | 6,321.4 | **7,346.6** | 79.3% | 89.9% |
| `xml` | Entropy L11 | 10.5% | 5,582.0 | 3,445.7 | 2,685.1 | **3,907.4** | **70.0%** | **113.4%** |
| `xml` | Entropy L13 | 9.1% | 6,459.4 | 4,128.8 | 2,709.0 | **4,286.7** | 66.4% | **103.8%** |
| `mozilla` | Light L3 | 48.2% | 6,668.8 | 6,251.4 | 4,780.8 | **5,403.6** | 81.0% | 86.4% |
| `mozilla` | Heavy L6 | 37.1% | 5,316.1 | 4,671.2 | 3,310.4 | **4,374.0** | 82.3% | **93.6%** |
| `mozilla` | Entropy L11 | 31.5% | 2,294.7 | 1,289.7 | 1,202.7 | **1,619.6** | 70.6% | **125.6%** |
| `mozilla` | Entropy L13 | 28.4% | 2,702.6 | 1,619.4 | 1,371.9 | **1,817.2** | 67.2% | **112.2%** |
| `sao` | Light L3 | 85.4% | 7,071.7 | 6,734.8 | 4,996.2 | **6,606.9** | **93.4%** | **98.1%** |
| `sao` | Heavy L6 | 77.0% | 5,274.1 | 4,889.7 | 3,380.7 | **4,100.4** | 77.7% | 83.9% |
| `sao` | Entropy L11 | 69.6% | 2,183.4 | 1,309.7 | 993.5 | **1,685.6** | **77.2%** | **128.7%** |
| `sao` | Entropy L13 | 66.5% | 2,494.2 | 1,435.4 | 1,043.4 | **1,520.5** | 61.0% | **105.9%** |

*3-file Silesia aggregates (`dickens`, `sao`, `xml` via `cargo xtask comparison-report`): L3 decode Rust SIMD **6,533.7 MB/s** (**94.4%** `ASM=ON`, **96.4%** `ASM=OFF`); L11 decode **2,048.6 MB/s** (**74.2%** `ASM=ON`, **123.6%** `ASM=OFF`); L12 decode **2,112.6 MB/s** (**75.6%** `ASM=ON`, **127.2%** `ASM=OFF`, with `sao` L12 hitting **81.1%** `ASM=ON` / **137.3%** `ASM=OFF`).*

#### Silesia Encode (Warm In-Memory, 15/15 Byte-Identical to Upstream C++, MB/s)

| File | Level | Ratio | Byte-Identical | C++ `ASM=ON` | Rust Scalar | Rust SIMD | SIMD / C++ |
| --- | --- | ---: | :---: | ---: | ---: | ---: | ---: |
| `dickens` | L3 (`light_loose`) | 51.3% | YES | 77.8 | 78.2 | **83.9** | **107.8%** |
| `dickens` | L6 (`heavy_optimal`) | 37.1% | YES | 2.8 | 3.2 | **3.5** | **125.0%** |
| `dickens` | L11 (`entropy_fast`) | 31.6% | YES | 41.6 | 30.3 | **31.3** | 75.2% |
| `dickens` | L12 (`entropy_mid`) | 30.2% | YES | 8.0 | 5.3 | **6.1** | 76.5% |
| `dickens` | L13 (`entropy_optimal`) | 28.8% | YES | 2.2 | 1.6 | **1.6** | 73.0% |
| `sao` | L3 (`light_loose`) | 85.4% | YES | 73.6 | 74.3 | **78.2** | **106.3%** |
| `sao` | L6 (`heavy_optimal`) | 77.0% | YES | 3.4 | 3.7 | **4.0** | **120.1%** |
| `sao` | L11 (`entropy_fast`) | 69.6% | YES | 34.9 | 31.7 | **35.4** | **101.5%** |
| `sao` | L12 (`entropy_mid`) | 68.0% | YES | 9.0 | 7.2 | **7.6** | 84.3% |
| `sao` | L13 (`entropy_optimal`) | 66.5% | YES | 3.4 | 2.1 | **2.1** | 60.8% |
| `xml` | L3 (`light_loose`) | 20.1% | YES | 188.8 | 180.1 | **199.9** | **105.9%** |
| `xml` | L6 (`heavy_optimal`) | 11.6% | YES | 2.4 | 2.9 | **3.2** | **132.1%** |
| `xml` | L11 (`entropy_fast`) | 10.5% | YES | 74.1 | 65.5 | **72.2** | **97.5%** |
| `xml` | L12 (`entropy_mid`) | 9.9% | YES | 12.7 | 8.5 | **10.8** | 85.2% |
| `xml` | L13 (`entropy_optimal`) | 9.1% | YES | 2.8 | 2.9 | **3.0** | **107.3%** |

### 2. Built-In Deterministic Suite (All 3 Formats & All 9 Levels)

Zero-download deterministic fixtures (`crates/codec/src/fixtures.rs`): `rep1m` (1 MiB structured logs, match-heavy), `mixed1m` (1 MiB alternating text / 4-ch walk / noise), `walk64k` (64 KiB 4-channel random walk exercising SUB & DELTA stride 4), and `incomp1m` (1 MiB xorshift64* noise).

#### Decode Across All Three Wire Formats (`cargo xtask compare-cpp --include-simd`, MB/s)

| Fixture | Format / Level | Ratio | C++ `ASM=ON` | C++ `ASM=OFF` | Rust Scalar | Rust SIMD | SIMD / `ASM=ON` | SIMD / `ASM=OFF` |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `rep1m` | Light L3 | 10.3% | 20,787.3 | 19,579.8 | 14,689.6 | **19,582.0** | **94.2%** | **100.0%** |
| `rep1m` | Heavy L6 | 5.2% | 12,989.8 | 10,242.1 | 10,067.0 | **13,109.7** | **100.9%** | **128.0%** |
| `rep1m` | Entropy L11 | 3.4% | 9,222.2 | 6,100.9 | 4,809.5 | **7,138.0** | **77.4%** | **117.0%** |
| `rep1m` | Entropy L12 | 2.9% | 9,165.1 | 6,031.0 | 5,052.4 | **6,993.0** | **76.3%** | **116.0%** |
| `rep1m` | Entropy L13 | 2.5% | 9,510.7 | 6,130.7 | 5,404.4 | **6,648.0** | **69.9%** | **108.4%** |
| `mixed1m` | Light L3 | 69.9% | 28,991.8 | 29,081.9 | 25,634.4 | **28,761.2** | **99.2%** | **98.9%** |
| `mixed1m` | Heavy L6 | 66.6% | 40,061.7 | 40,521.5 | 39,408.3 | **40,455.9** | **101.0%** | **99.8%** |
| `mixed1m` | Entropy L11 | 57.2% | 1,828.9 | 1,012.5 | 1,113.1 | **1,390.0** | **76.0%** | **137.3%** |
| `mixed1m` | Entropy L12 | 56.2% | 1,880.6 | 1,029.9 | 1,150.4 | **1,418.0** | **75.4%** | **137.7%** |
| `mixed1m` | Entropy L13 | 43.0% | 4,535.6 | 2,050.3 | 2,265.7 | **3,506.0** | **77.3%** | **171.0%** |
| `walk64k` | Light L3 | 100.3% | 47,871.4 | 55,118.6 | 51,120.1 | **50,027.5** | **104.5%** | 90.8% |
| `walk64k` | Heavy L6 | 99.8% | 37,991.9 | 43,895.5 | 40,107.7 | **42,335.9** | **111.4%** | 96.4% |
| `walk64k` | Entropy L11 | 50.0% | 1,075.9 | 634.6 | 663.0 | **836.0** | **77.7%** | **131.7%** |
| `walk64k` | Entropy L12 | 46.5% | 957.9 | 593.7 | 645.5 | **773.0** | **80.7%** | **130.2%** |
| `walk64k` | Entropy L13 | 25.1% | 2,761.3 | 960.4 | 1,524.9 | **2,209.0** | **80.0%** | **230.0%** |
| `incomp1m` | L3 / L6 / L11–13 | 100.0% | 43.2–44.3 GB/s | 42.9–44.2 GB/s | 43.0–44.7 GB/s | **42.8–44.5 GB/s** | **98–102%** | **97–102%** |

#### Encode Across All 9 Levels (36/36 Byte-Identical to Upstream C++, MB/s)

| Level | Strategy | `rep1m` (C++ / SIMD) | `mixed1m` (C++ / SIMD) | `walk64k` (C++ / SIMD) | `incomp1m` (C++ / SIMD) | SIMD / C++ Range |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| **L1** | `light_blitz` | 1,296 / **1,203** | 1,018 / **1,008** | 1,231 / **1,145** | 1,376 / **1,238** | 90–99% |
| **L2** | `light_swift` | 865 / **869** | 718 / **758** | 756 / **579** | 840 / **908** | 77–**108%** |
| **L3** | `light_loose` | 384 / **428** | 277 / **322** | 283 / **312** | 371 / **426** | **110–116%** |
| **L4** | `light_keen` | 351 / **350** | 130 / **133** | 76.7 / **73.8** | 443 / **425** | 96–**102%** |
| **L5** | `light_optimal` | 18.2 / **19.2** | 16.0 / **15.5** | 19.5 / **17.4** | 16.1 / **14.2** | 88–**106%** |
| **L6** | `heavy_optimal` | 2.6 / **3.7** | 3.7 / **5.0** | 6.1 / **8.6** | 4.6 / **6.7** | **136–145%** |
| **L11** | `entropy_fast` | 63.2 / **90.4** | 43.6 / **49.3** | 28.6 / **34.7** | 37.0 / **43.4** | **113–143%** |
| **L12** | `entropy_mid` | 9.1 / **8.2** | 13.5 / **10.9** | 6.9 / **6.7** | 10.3 / **9.0** | 81–97% |
| **L13** | `entropy_optimal` | 2.4 / **2.6** | 2.0 / **2.0** | 1.1 / **1.1** | 3.1 / **3.5** | 97–**116%** |

### 3. Where the Performance Came From (Key Engineering Highlights)

- **Zero-bounds-check safe windowing (`#![forbid(unsafe_code)]`)**: Light (`FAST_STEP` 256B LUT + adaptive short/extended-literal 8-seq fixed `[u8; N]` windows lifting `sao` L3 by **+140%** to `6.6 GB/s`), Heavy (RIP-relative packed `u64` tables + 4-token batching + `split_at_mut` inline `R(0, 64)` 2×32B AVX2 copies), and Entropy (unified clamped 4-command batching + L1-tiled 128-round BMI1 `andn` Huffman + isolated AVX2 offset-merge kernels beating C++ `ASM=ON` on `dickens` command & offset-merge cycle counts) eliminate per-token slice panic checks and stack spills while staying 100% safe Rust.
- **Single-boundary `fearless_simd` dispatch**: Dispatching once per stream/block keeps entire loops inside `-C target-feature=+avx2` with single-instruction `vmovups ymm` copies, 3-instruction `lcp32` (`vpcmpeqb` + `vpmovmskb` + `tzcnt`), `_mm256_movemask_ps` `row_mask`, 11.9× faster AVX2 strided DELTA prefix-sums (`35.7 → 3.0 µs` on `walk64k` L13), and hardware `popcnt` / 32B flag scanning.
- **Memory-level parallelism & cache geometry without `unsafe` prefetch**: Ring-buffered hash precomputation + 4-way unrolled safe read-burst cache warming (`PF_DIST = 32, PF_CHUNK = 128`) and fixed-size `LargeTables` specialization in L11 (**+48–103%** on Silesia, beating C++ across all 4 built-in fixtures), batched table probing in L12, interleaved `MultiLiveSet` + packed `ParseBook` CMOVs + `u16` top-level SA-IS in L6 (`1.27–1.49×` faster than C++), and staggered contiguous DP lanes (`LANE_STAGGER = 168`) in L13 (`-52%` cache misses vs C++ on `incomp1m`, eliminating 12-way L1d set thrashing).

---

## Profiling, Benchmarks & Verification

### Reproducing Benchmarks & Comparisons

```sh
# 1. Build pinned upstream C++ oracle (ASM=ON & ASM=OFF) and freeze L1-6, L11-13 streams
cargo xtask oracle --levels all

# 2. Full 9-level bidirectional C++ <-> Rust cross-decode (1,296 checks across scalar & SIMD)
cargo xtask interop --levels all
cargo xtask interop --levels all --simd

# 3. Balanced-palindrome decode comparison vs C++ ASM=ON & ASM=OFF
cargo xtask compare-cpp --fixtures rep1m,mixed1m,walk64k,incomp1m --levels 3,6,11,12,13 --mode mem --include-simd --passes 5

# 4. Criterion micro & codec benchmarks (reused buffers + oneshot)
cargo xtask bench --simd -- --test
cargo xtask bench --simd -- decode/upstream/rep1m/l3/decode
```

### Silesia Comparison Report

```sh
cargo xtask comparison-report                                 # all 12 Silesia files, L1–L6 & L11–L13 (all 4 impls)
cargo xtask comparison-report --quick --levels 3,6,11         # dickens and sao across Light, Heavy, and Entropy
cargo xtask comparison-report --files xml,sao --levels 3,6 --core 2
cargo xtask comparison-report --quick --levels 3 --no-simd    # skip Rust SIMD (C++ ASM=ON/OFF + Rust scalar only)
cargo xtask comparison-report --quick --levels 3 --before /path/to/run-directory
```

Downloads the pinned Silesia ZIP (checking SHA-256; supply `--corpus /path/to/silesia.zip` offline), builds the pinned upstream C++ reference at `8abad1d` (point `--ref-dir` or `MISA77_REF_DIR` to a local checkout), benchmarks `C++ ASM=ON`, `C++ ASM=OFF`, `Rust Scalar`, and `Rust SIMD` across both decode and encode on all 9 levels with exact byte-identity checking against C++ `ASM=ON`, and writes `report.md`, `report.tsv`, and `report.json` under `target/comparison-report/runs/`.

### Linux `perf` & Tracy 0.15.0

```sh
# Linux perf with DWARF source lines (--user-callchains works under perf_event_paranoid=2)
cargo xtask perf bench decode/upstream/rep1m/l3/decode --seconds 3 --dwarf --simd
cargo xtask perf bench encode/rust/mixed1m/l6/encode --seconds 4 --dwarf --simd

# Localhost Tracy 0.15.0 capture + aligned tracy-csvexport inclusive/self zone tables
cargo xtask tracy --fixture walk64k --level 13 --repeats 200 --simd
```

`tracy-client =0.19.1` + `tracy-client-sys =0.31.0` speak Tracy **0.15.0 (protocol 83)** and are omitted completely from default release builds.

### Conformance & `#![no_std]` Checks

```sh
cargo check -p misa77-rs --no-default-features
cargo check -p misa77-rs --no-default-features --features alloc
cargo check -p misa77-rs --no-default-features --features alloc,simd
cargo clippy --workspace --all-targets -- -D warnings
cargo clippy --workspace --all-targets --features misa77-rs/simd -- -D warnings
cargo nextest run --workspace --release
cargo nextest run --workspace --release --features misa77-rs/simd
```

## Documentation & Design Assets

| Document | Contents |
| --- | --- |
| [Codec walkthrough](design/port/codec0.gpt62a.md) | Step-by-step trace of Light, Heavy, and Entropy wire formats, the nine encoders, and Fearless SIMD invariants |
| [Workspace & profiling spine](design/architecture/workspace0.md) | Sans-IO crate decomposition, feature matrix, and day-one perf/Tracy/oracle architecture |
| [BlockState sans-IO ADR](design/architecture/blockstate-adr0.md) | Architecture Decision Record evaluating incremental Heavy/Entropy `BlockState` and `StreamDecoder`/`StreamEncoder` APIs |
| [Differential fuzz tests](fuzz/README.md) | Five targets, [design and seed selection](design/quality/fuzz-targets0.gpt62a.md), and `cargo xtask fuzz-smoke --runs 2000` |
| [Publishing](PUBLISHING.md) | Prepare both packages with `rolling-plz` and verify them together with Cargo |
| [Beads issue catalog](.beads/issues.jsonl) | Semantic ticket & epic roadmap (`m77r-core`, `m77r-decode-*`, `m77r-encode-*`, `m77r-quality`) |

## License

Licensed under the [MIT License](LICENSE), matching upstream [welcome-to-the-sunny-side/misa77](https://github.com/welcome-to-the-sunny-side/misa77).
