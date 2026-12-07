---
type: Design
title: "misa77-rs workspace layout, sans-IO boundary, and day-one profiling spine"
description: "Package decomposition adapted from zxcide to misa77 0.9.0 wire constraints, sans-IO core contract, and day-one perf/Tracy/oracle tooling."
resource: /design/architecture/workspace0.md
status: draft
---

# `misa77-rs` Architecture & Profiling Spine

This design synthesizes the wire-format walkthrough ([codec0.gpt62a.md](../port/codec0.gpt62a.md)) and lessons from `zxcide` into a workspace layout built for fast measurement-driven iteration from Slice 1 onward.

## 1. Workspace Decomposition (What Transfers from `zxcide` and What Does Not)

`zxcide` split into `codec`, `seek`, `parallel`, `cli`, `component`, and `xtask` because ZXC v9 has block-local windows, checksums, and a seek table. `misa77` 0.9.0 has fundamentally different wire dependencies:

- **Light (L1–5):** single unblocked stream with forward controls and a **reverse-growing literal stream** before the trailing raw suffix (`s >= 32`). Requires the full compressed slice up front.
- **Heavy (L6):** forward blocks (`[u24 tok][u24 off][u24 lit]`), no per-block output length, cross-block `repeat` state, and 16 MiB (`2^24 + 32`) output history. Strictly sequential across blocks.
- **Entropy (L11–13):** fixed 256 KiB output cuts, cross-block `repeat` (init 32), cross-block post-DELTA history, and an **end-of-stream `[32B prefix][48B suffix]` trailer** needed before decoding block 0. Parallelism is intra-block ILP (12 interleaved Huffman bitstrings), not block-level threading.
- **CLI container (`MSA7`):** 6-byte prefix wrapper (`magic`, `version` 1/3/4, `flags = 0`), no checksum, no seek index, no concatenation.

Therefore `misa77-rs` uses **three day-one workspace members** and omits `seek` / single-stream `parallel` permanently:

| Crate | Path | Role |
|---|---|---|
| `misa77` | `crates/codec` | Pure **sans-IO** core (`#![no_std]`, `#![forbid(unsafe_code)]`), wire/container framing, scalar oracles, SIMD kernels (`fearless_simd`), reusable `Decoder`/`Encoder` scratch, optional `std` (`misa77::io`) and `tracy` features. |
| `misa77-cli` | `crates/cli` | Thin CLI (`misa77`): `compress`, `decompress`, `test [--repeat N]`, `inspect`, `bench-raw`, atomic temp-file output, and `--wait-for-tracy`. |
| `xtask` | `xtask` | Day-one automation: `oracle` (builds pinned C++ `MISA77_ASM=ON` & `OFF`), `interop`, `bench`, `perf`, `tracy` (with `tracy-csvexport` summary), and `compare-cpp`. |

Future crates (`crates/component` for Wasm/WIT or `crates/capi`) sit cleanly on top of the `#![no_std]` sans-IO core when needed.

## 2. Sans-IO Core Contract

- **No `std::io` in core:** `misa77` compiles with `--no-default-features` (`#![no_std]`, zero dependencies) for header inspection, `MSA7` container unwrap/wrap, `compress_bound`, and zero-heap `light::decode_into` / `heavy::decode_into`.
- **`alloc` feature:** adds `decode_vec`, `encode_vec`, reusable `Decoder`/`Encoder` workspaces (retaining entropy scratch / encoder tables across calls), and full entropy/encoder support while remaining `#![no_std]`.
- **`std` feature (default):** adds thin `misa77::io` (`Read`/`Write` helpers + `From<Error> for io::Error`) and forwards `fearless_simd?/std` for runtime CPU detection.
- **`Result<usize, Error>` everywhere:** distinguishes valid empty stream `Ok(0)` from errors (fixing C++'s `0` return ambiguity), with a compact typed `Error` + `CorruptKind` implementing `core::error::Error`.
- **Honest incremental boundaries:** expose `Header::parse` / `ContainerHeader::parse` for fail-fast framing before buffering, keep `heavy::BlockState` and `entropy::BlockState` cleanly factored internally, and do not fake streaming on light/entropy formats whose trailers mandate whole-buffer access.
- **Scalar oracles stay permanent:** every optimized or SIMD path (`light::decode_fast`, `copy`, `row_mask`, `huffman`, `offset_merge`, `delta_restore`) retains its exact scalar oracle for differential unit tests and fuzzing.

## 3. Day-One Perf, Tracy 0.15, and C++ Oracle Spine

- **Tracy 0.15.0 protocol match:** pinned `tracy-client = "=0.19.1"` + `tracy-client-sys = "=0.31.0"` (Tracy 0.15.0, protocol 83) matches host `tracy-capture 0.15.0` and `tracy-csvexport 0.15.0`. Disabled by default (`tracy-client` omitted from release builds).
- **Coarse static `zone!("...")` taxonomy:** stream, block, parse/emit, huffman, offset-merge, commands, delta-restore — never per-token or per-symbol.
- **`[profile.profiling]`:** `inherits = "release"`, `debug = 1`, `strip = false` for both `perf` (with optional `--dwarf`) and `tracy`.
- **4-tier attribution ladder:**
  - Tier 0: isolated micro-kernels (`benches/kernels.rs`)
  - Tier 1: warm in-memory whole-stream on frozen upstream `.raw` bytes (`upstream/<fixture>/l<L>/decode`, `xtask compare-cpp --mode mem`)
  - Tier 2: one-shot API (`oneshot/upstream/...`) to catch allocation/zero-fill overhead
  - Tier 3: end-to-end CLI (`xtask compare-cpp --mode cli`, using tmpfs because upstream `misa` uses `ftruncate` + `mmap`)
- **Fixed deterministic fixtures:** `ramp256`, `walk64k`, `rep1m`, `mixed1m`, `incomp1m`, plus boundary `edges` (`0, 1, 31, 32, 33, 34, 64, 65, 127, 128, 129, 255, 256, 262, 65568, ...`), and optional `MISA77_BENCH_INPUT` for real corpora.

## 4. Incremental Worker Queue (Upcoming Design Challenges)

1. **Slice 1 (now):** Workspace scaffold, sans-IO `wire` + `container`, scalar `light::decode_into`, `misa77-cli`, and full `xtask` (`oracle`, `interop`, `bench`, `perf`, `tracy`, `compare-cpp`).
2. **Slice 1b (optimization loop):** Safe fast `light::decode` (16B literal / 32B match copies + prefix/fast/tail split like `light_safe_dimpl.h` under `#![forbid(unsafe_code)]`), measured immediately against C++ ASM=ON/OFF via `perf` + `compare-cpp`.
3. **Slice 2:** `light::writer` + Level 3 `light_loose` encoder + `fearless_simd` row filter (`row_mask`).
4. **Slice 3:** Heavy codebooks A/S (`const` tables), scalar + fast `heavy::decode_into`, then L6 suffix-array + DP encoder.
5. **Slice 4:** Entropy decoder (12-way Huffman, offset merge, SUB, DELTA restore with reusable `Scratch`), then SIMD SUB/DELTA/offset-merge.
6. **Slice 5:** Entropy encoders (L11 → L12 → L13) and remaining light parsers (L1, L2, L4, L5).
