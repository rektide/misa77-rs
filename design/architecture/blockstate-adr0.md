---
type: ADR
title: "Public incremental Heavy and Entropy BlockState sans-IO APIs"
description: "Evaluates promoting incremental Heavy and Entropy block state machines to a public sans-IO streaming API versus keeping whole-stream slice-to-slice and reusable Decoder/Encoder canonical."
resource: /design/architecture/blockstate-adr0.md
status: proposed
ticket: m77r-api-blockstate
---

# ADR-0001: Incremental `BlockState` & Windowed Sans-IO Streaming APIs for Heavy and Entropy

- **Status:** Proposed
- **Ticket:** `m77r-api-blockstate`
- **Scope:** `crates/codec` (`misa77`), `misa77::io`, and downstream `misa77-cli` streaming behavior
- **Related:** [workspace0.md](workspace0.md), upstream `misa77/docs/format.md`, `zxcide/doc/architecture/README.md`

---

## Decision Summary

1. **Keep whole-stream slice-to-slice APIs (`decode_into`, `encode_into`, reusable `Decoder`/`Encoder`) as the canonical, zero-overhead fast path** for in-memory buffers and permanently for **Light** (L1–5).
2. **Adopt Option B (two-layer, format-honest, block-level sans-IO state machines)** for **Heavy** (L6) and **Entropy** (L11–13) behind staged follow-up tickets:
   - **Layer 1 (caller-owned window):** `heavy::BlockState` (`#![no_std]`, zero-alloc) and `entropy::BlockState` (`#![no_std]` + `alloc`, taking `&mut EntropyScratch`).
   - **Layer 2 (library-managed contiguous shift window):** `heavy::StreamDecoder`, `entropy::StreamDecoder` (requiring the 80-byte EOF trailer up front in the type system), and bounded-window `StreamEncoder` counterparts (`#[cfg(feature = "alloc")]`).
   - **Layer 3 (`misa77::io`, `#[cfg(feature = "std")]`):** Bounded-RAM `Read`/`Write` adapters for Heavy, `Read + Seek`/`Write` adapters for Entropy, and streaming CLI support.
3. **Reject Option C** (a uniform `flate2`/`zstd`-style byte-by-byte `push`/`pull` trait with hidden staging) because it either fakes streaming on Light and unseekable Entropy with unbounded hidden buffers or adds extra full-stream `memcpy` traffic on top of a **13–41 GB/s** memory-bandwidth-bound decoder.
4. **Preserve 100% of existing zero-bounds-check `fearless_simd` / AVX2 fast kernels** by using a **contiguous shift-window buffer** (never a modulo-wrapped ring buffer in the hot loop) sized to avoid `copy_within` write amplification (default `32 MiB` = `16 MiB` history + `16 MiB` output slab for Codebook A / Entropy; `~1.1 MiB` for Codebook S), plus an intra-block resumable cursor for Heavy to defeat zip-bomb blocks with unbounded output length.

---

## 1. Context & Current State

### 1.1 Existing Sans-IO Surface

`misa77` (`crates/codec`) enforces `#![forbid(unsafe_code)]` and `#![no_std]` with three feature tiers (`crates/codec/src/lib.rs`, `wire.rs`, `codec.rs`, `io.rs`):

| Feature tier | Available surface | Allocation profile |
|---|---|---|
| `--no-default-features` | `Header::parse` (8 B), `ContainerHeader::parse` (6 B `MSA7`), `unwrap_container_checked`, `compress_bound`, `decompressed_buffer_bound`, `decode_into` / `decode_container_into` (Light & Heavy), `heavy::HeavyWriter` (`&mut [u8]`) | **Zero heap allocation** |
| `alloc` (still `#![no_std]`) | `Decoder` (reuses `entropy::EntropyScratch`), `Encoder` (reuses `light::EncodeScratch`, `heavy::HeavyEncodeScratch`, `entropy::EntropyEncodeScratch`), `decode_vec`, `encode_vec`, `entropy::decode_into_with_scratch`, `entropy::writer::EntropyBlockCoder` | Heap scratch reused across whole-stream calls |
| `std` (default) | `misa77::io::{decode_reader, decode_container_reader, encode_reader, encode_container_reader}`, `From<Error> for io::Error`, runtime SIMD dispatch | Buffers full compressed & uncompressed payloads in `Vec<u8>` |

Note a key implementation fact relative to [workspace0.md](workspace0.md): no internal `heavy::BlockState` or `entropy::BlockState` structs exist yet. Today:
- `heavy::decode_fast_with_header` (`crates/codec/src/heavy/decode.rs`) holds cross-block state in local variables `(pos, out, repeat_v)` and loops directly over `&[u8]` / `&mut [u8]`.
- `entropy::decode_with_mode` (`crates/codec/src/entropy/decode.rs`) holds cross-block state in local variables `(p, out, repeat)` alongside `&mut EntropyScratch`.
- On the write side, `heavy::writer::HeavyWriter<'a>` (`crates/codec/src/heavy/writer.rs`) and `entropy::writer::EntropyBlockCoder` (`crates/codec/src/entropy/writer.rs`) already encapsulate block-level emission state, but both assume whole-buffer slices (`&mut [u8]` destination for `HeavyWriter`; full `&[u8]` plaintext source for `EntropyBlockCoder::finish` and `frame_entropy_stream`).

### 1.2 What Real Callers Cannot Do Today

Because `crates/codec` only exposes whole-stream slice-to-slice entry points, `misa77::io` (`crates/codec/src/io.rs`) and `misa77-cli` (`crates/cli/src/main.rs`) must call `r.read_to_end(&mut input)` and allocate the entire `uncompressed_len` output buffer up front:

1. **Multi-GB Heavy streams exhaust RAM unnecessarily:** Decompressing a 4 GiB Heavy file from a pipe, socket, or disk requires `~5–6 GiB` RAM (compressed + full plaintext) even though Heavy's wire format is forward-framed with a `<= 16 MiB + 32 B` history window (`<= 65,568 B` for Codebook S).
2. **Multi-GB seekable Entropy files exhaust RAM unnecessarily:** Decompressing a 4 GiB `.misa77` Entropy archive on disk (`File: Read + Seek`) requires `~5–6 GiB` RAM even though seeking `-80` bytes from EOF yields the `[32B prefix][48B suffix]` trailer up front and the decoder only needs a `16 MiB + 32 B` post-DELTA history window.
3. **Multi-GB Heavy/Entropy encoding exhausts RAM:** Compressing a 4 GiB file with known size (`stat().len()`) loads all 4 GiB plus the full `compress_bound` output buffer into RAM, even though L6 (`heavy/encode.rs`) already parses in `1 MiB` segments with `1 MiB` history and L11–13 (`entropy/encode/*`) already emit `256 KiB` blocks with an `8 MiB` (`ENC_WINDOW` / `SPAN_HISTORY`) history window.
4. **Async I/O, `io_uring`, and Wasm component consumers are blocked:** Callers running under `tokio`/`futures`, custom ring buffers, or memory-capped Wasm linear memory (`crates/component`) cannot drive incremental decode/encode without a pure sans-IO state machine.

### 1.3 Why This Differs from `zxcide`

In `zxcide/doc/architecture/README.md`, peer review deferred a public frameless push/pull API because `zxcide`'s core already streamed `Read` to `Write` one block at a time (ZXC v9 blocks have block-local windows and no cross-block history). In `misa77-rs`, **no bounded-memory streaming path exists at all today** — our own `misa77::io` and `misa77-cli` are immediate, concrete consumers with real multi-GB RAM limits. At the same time, we preserve `zxcide`'s discipline: never invent a leaky generic trait or fake streaming where the wire format forbids it.

---

## 2. Wire-Format Reality Check: What Can and Cannot Stream

Every `misa77` 0.9.0 stream begins with an 8-byte little-endian `Header` (`56-bit uncompressed_len` + `8-bit flags`, `MAX_SRC_SIZE = 10^15`). Beyond that shared header, the three formats have fundamentally different dependency graphs:

| Format (`flags`) | Decode: non-seekable pipe | Decode: seekable (`Read + Seek` / out-of-band trailer) | Encode: known `n` (or seek-backpatch header) | Max decoder history window | Cross-block state | Per-block output length known from header? |
|---|---|---|---|---|---|---|
| **Light** (`0x00`, L1–5) | **No** (reverse literal stream starts before EOF suffix) | **No** (control & reverse-literal cursors meet in the middle; still needs full stream or two opposing readers) | **No** (control grows forward, literals written in reverse after unknown control length) | `65,568 B` (`33 + 65535`) | Single unblocked stream | N/A |
| **Heavy** (`0x05` S / `0x01` A, L6) | **Yes** (forward 9 B block headers) | **Yes** | **Yes** (`1 MiB` L6 segment / `1 MiB` history; `65,568 B` for S) | `65,568 B` (S) / `16 MiB + 32 B` (A) | `repeat_v: Option<usize>`, `produced: u64` | **No!** (Only `u24` compressed stream sizes; adversarial block can expand up to ~1 TiB!) |
| **Entropy** (`0x02`, L11–13) | **No** (`[32B prefix][48B suffix]` sits at EOF, needed before block 0) | **Yes** (read 80 B trailer via `SeekFrom::End(-80)` or transport framing) | **Yes** (hold 32 B prefix + 48 B tail; emit 256 KiB blocks; append 80 B trailer at `finish()`; `8 MiB` encoder history) | `16 MiB + 31 B` (`MAX_DIS = (1<<24)-1+32`), post-DELTA | `repeat: usize` (init `32`), `produced: u64`, `EntropyScratch` | **Yes!** Fixed `256 KiB` cuts over `[32, n - 48)` |

### 2.1 Light (`0x00`): Permanently Whole-Stream

In Light (`docs/format.md`), `[u64 literal_suffix_cnt][forward control stream][reverse literal stream][raw suffix >= 32 B]` puts the very first sequence's literals right before the trailing suffix at EOF. Decoding sequence 0 requires the end of the compressed buffer, and encoding cannot lay out the reverse literal stream until the final control stream length is known. **We must never fake streaming for Light.**

### 2.2 Heavy (`0x01`, `0x05`): Forward-Streamable, With One Critical Trap

Heavy (`crates/codec/src/heavy/decode.rs`, `codebook.rs`) frames blocks sequentially as:
```text
[u24 tok_cnt][u24 off_cnt][u24 lit_cnt]   (BLOCK_HEADER_SIZE = 9 bytes)
[cmd: tok_cnt][off: off_cnt][lit: lit_cnt]
```
- **Small mode (`n <= 32`):** 8 B header + `n` raw bytes (trivial single step).
- **History window:** `TABLES_S.max_dis = 65,568 B` (`Codebook S`, no 3-byte `F` tokens) and `TABLES_A.max_dis = 16,777,248 B` (`16 MiB + 32 B`, `Codebook A`).
- **Cross-block invariants:** `repeat_v: Option<usize>` starts as `None`, carries across blocks, and is unchanged by raw blocks (`tok_cnt == 0, off_cnt == 0`). Every token across the entire stream must end at `<= n - 32` (`LITERAL_SUFFIX_MIN = 32`); only trailing literals (`lit_cnt` remainder or raw blocks) may write into the final 32 bytes.
- **The Critical Trap (unbounded per-block output):** Although the L6 encoder caps blocks at `BLOCK_SIZE = 256 KiB` (`HEAVY_MAX_BLOCK_OUTPUT = 1 MiB` in `codebook.rs` is only an encoder sanity check), the **wire specification imposes no per-block output cap**:
  1. Each `u24` count can reach `2^24 - 1 = 16,777,215`, so a single wire-legal block can occupy up to `9 + 3 * (2^24 - 1) = 50,331,654 B` (~48 MiB) compressed.
  2. Both `CODEBOOK_A[28]` and `CODEBOOK_S[28]` are `R(0, 65536)` — **one command byte expands to 64 KiB of output**. A valid 109-byte adversarial block (`100` bytes of `0x1c`) produces `6.4 MiB`, and a single maximum-sized block can legally expand to `~1 TiB`!
  - **Consequence:** A Heavy streaming decoder **cannot** assume an entire block fits into a fixed output slab in one atomic call. It must either grow the output buffer (unbounded RAM / OOM DoS) or **pause and resume mid-block** via a lightweight token cursor `(cp, op, lp)` whenever the next token would exceed the slab. We design for **mid-block resumption** so memory stays strictly bounded without rejecting any spec-valid stream.

### 2.3 Entropy (`0x02`): Trailer-Gated Streaming Decode & Bounded Streaming Encode

Entropy (`crates/codec/src/entropy/mod.rs`, `decode.rs`) lays out:
```text
[8 B Header][Block 0 .. Block k-1 covering [32, n - 48)][32 B raw prefix][48 B raw suffix]
```
- **Small mode (`n <= 128`):** 8 B header + `n` raw bytes.
- **Fixed `256 KiB` output cuts:** Block 0 outputs `[32, min(256 KiB, n - 48))`, interior blocks output exact `256 KiB`, and the final block ends at `n - 48`. Output length `len` is known in `O(1)` from `(abs_out, n)`.
- **Why decode requires the trailer up front:** Block 0's matches, SUB literals, and DELTA cells (`stride <= 32`) may immediately read from `[0..32]` (`raw prefix`). Without the 80-byte EOF trailer, block 0 cannot be decoded.
  - Therefore, Entropy streaming decode is valid **if and only if** the caller supplies `[u8; 80]` (`[raw_prefix; 32] || [raw_suffix; 48]`) up front — e.g. from `Read + Seek` (`seek(SeekFrom::End(-80))`), `pread`/`ReadAt`, HTTP Range, or an outer framing protocol.
- **Compressed block framing:** `mode == 4` (`MODE_STORED`) takes `1 + len <= 256 KiB + 1 B`. Coded blocks (`mode in 0..=3`) start with an 18-byte `BLOCK_HEADER_SIZE` header, `0..=64` DELTA stride bytes (`CELL_SIZE = 4 KiB`), `0..=10` `u24` coded stream sizes (`<= 30 B`), and 10 streams. All compressed sizes are known after parsing at most `18 + 64 + 30 = 112` bytes of block header!
- **History window:** Post-DELTA restored plaintext up to `MAX_DIS = (1 << 24) - 1 + 32 = 16,777,247 B` (`16 MiB + 31 B`), plus `MAX_STRIDE = 32 B` for DELTA restore (strictly inside `16 MiB + 32 B`).
- **Streaming encode:** Needs no trailer up front! Save the first 32 plaintext bytes (`raw_prefix`), maintain a sliding `8 MiB` (`ENC_WINDOW = (1 << 23) - 2` for L11/L12; `SPAN_HISTORY = 8 MiB` for L13) history + `256 KiB` active block + `48 B` lookahead reserve (`raw_suffix`), emit each block immediately via `EntropyBlockCoder`, and append the 80-byte trailer on `finish()`.
- **Header length on encode:** Both Heavy and Entropy streaming encoders need `uncompressed_len` in bytes `0..8`. Callers either pass known `uncompressed_len: u64` up front (non-seekable `Write` works!) or use `new_unknown_len()` and backpatch bytes `0..8` on a `Write + Seek` sink at `finish()` (buffering the first `<= 128 B` so small-mode streams stay canonical).

---

## 3. Concrete Sans-IO API Design Options Compared

### Option A: Status Quo (Whole-Stream Slice-to-Slice + Reusable `Decoder`/`Encoder` Only)

Keep `decode_into`, `decode_vec`, `Decoder`, `Encoder`, and `io` whole-buffer adapters as the sole public surface.

- **Pros:** Minimal API surface; zero window-sliding overhead; simplest lifetime story; matches upstream C++ `misa` (`mmap` whole file).
- **Cons:** `misa77::io` and `misa77-cli` OOM on multi-GB files on typical machines/containers; cannot integrate with bounded-RAM async/Wasm pipelines; leaves Heavy's genuine forward streaming and Entropy's seekable streaming completely unexploited.

### Option B: Explicit Block-Level Sans-IO State Machines (`BlockState` + `StreamDecoder`/`StreamEncoder`) — **RECOMMENDED**

Expose two cleanly separated layers, strictly per format where streaming is wire-honest (Heavy & Entropy; never Light):

- **Layer 1 (`heavy::BlockState`, `entropy::BlockState`):** Small, zero-window-ownership state machines operating on a caller-provided contiguous history+output slice `&mut [u8]`. `heavy::BlockState` compiles under `--no-default-features` (**zero `alloc`**).
- **Layer 2 (`heavy::StreamDecoder`, `entropy::StreamDecoder`, `heavy::StreamEncoder`, `entropy::StreamEncoder`, `#[cfg(feature = "alloc")]`):** Ergonomic sans-IO wrappers owning a contiguous shift-window `Vec<u8>` (and `EntropyScratch` for Entropy), returning an explicit `Copy` step enum (`Step::NeedInput { min_bytes }`, `Step::Output`, `Step::Done`) with zero `std::io` dependency and zero hidden unbounded input staging.

- **Pros:**
  - **100% honest to the wire format:** `entropy::StreamDecoder::new(hdr, trailer: [u8; 80])` encodes the EOF-trailer requirement in the type signature — impossible to misuse on an unseekable pipe.
  - **Zero `std::io` in core:** Works in `#![no_std]` + `alloc` (and pure `#![no_std]` for `heavy::BlockState`), Wasm components, `tokio`, `io_uring`, and custom arenas.
  - **Zero hidden input copying:** Caller presents a contiguous slice of buffered wire bytes; `step()` returns `consumed` + `Step::NeedInput { min_bytes }`, letting `misa77::io` issue exact bulk `read()` calls instead of byte-by-byte staging.
  - **Zero hot-loop perf regression:** Reuses existing contiguous-slice AVX2/`fearless_simd` kernels verbatim (Section 4).
  - **Explicit backpressure & borrow-checker friendliness:** Returning `Step::Output` (no borrowed `&[u8]` inside the enum!) avoids NLL/Polonius lifetime traps; callers drain `dec.output() -> &[u8]` in arbitrary chunks and call `dec.consume_output(n)`.
- **Cons:**
  - Moderately larger public API surface in `misa77::heavy` and `misa77::entropy`.
  - Window sliding (`copy_within`) introduces a tunable RAM-vs-bandwidth tradeoff for Codebook A and Entropy (analyzed quantitatively in Section 4.2).

### Option C: Generic Byte-by-Byte `push`/`pull` Trait (a la `flate2` / `zstd` Raw Streams)

Define a single `trait StreamDecode { fn step(&mut self, src: &[u8], dst: &mut [u8]) -> Result<(usize, usize, Status), Error>; }` across Light, Heavy, and Entropy with hidden internal input/output staging buffers.

- **Pros:** Single uniform trait across all formats; familiar to callers of C-wrapped streaming crates.
- **Cons:**
  - **Violates wire honesty:** To implement the trait for Light or unseekable Entropy, the implementation must secretly buffer the entire compressed stream in an unbounded internal `Vec<u8>` — directly violating [workspace0.md](workspace0.md) (*"do not fake streaming on light/entropy formats whose trailers mandate whole-buffer access"*).
  - **Bandwidth killer on Heavy:** Heavy decodes at **13–41 GB/s** (already near L3/DRAM bandwidth). Copying input slices into an internal staging `Vec` and copying decoded bytes out of the internal history window into the caller's `dst: &mut [u8]` adds two full-stream `memcpy` passes — cutting Heavy throughput by **40–60%** even before window sliding.
  - **Poor framing visibility:** Callers cannot see `min_bytes` needed for the next block header/payload, forcing repeated `(0, 0)` stall loops and extra copies in `async` / `BufRead` drivers.

### Summary Comparison Matrix

| Criterion | Option A (Status Quo) | Option B (Block-Level Sans-IO) | Option C (Generic `push`/`pull`) |
|---|---|---|---|
| Bounded-RAM multi-GB Heavy decode | No | **Yes** (~1.1 MiB S / ~32 MiB A) | Yes, with 2x extra `memcpy` |
| Bounded-RAM seekable Entropy decode | No | **Yes** (~33 MiB) | Hidden unbounded buffer or awkward side-channel |
| Bounded-RAM Heavy/Entropy encode | No | **Yes** (~16–32 MiB) | Awkward header/trailer lifecycle |
| Wire-format honesty (no fake streaming) | Yes | **Yes (type-enforced)** | **No** |
| Preserves 13–41 GB/s Heavy / 1.4–6.5 GB/s Entropy kernels | Yes (0% overhead) | **Yes (0% whole-stream, low tunable slide overhead)** | **No (double-copy tax)** |
| `#![no_std]` / zero-alloc Heavy support | Yes | **Yes (`heavy::BlockState`)** | No (requires internal staging `Vec`) |
| Async / Wasm / backpressure ergonomics | Poor (whole-buffer only) | **Excellent (`Copy` `Step` + `output()`/`consume_output()`)** | Fair (stall-loop boilerplate) |

---

## 4. Performance, Safety & Memory-Bandwidth Analysis

### 4.1 Why Existing Kernels Are Fast (and What Must Not Break)

Our measured fast paths (`13–41 GB/s` Heavy = `101–115%` of C++ ASM; `1.4–6.5 GB/s` Entropy = `102–214%` of C++ ASM=OFF) rely on four structural invariants under `#![forbid(unsafe_code)]`:

1. **Contiguous output slice with exact slack:**
   - **Heavy (`heavy/decode.rs`):** `decode_fast_block_with` executes a single `fearless_simd::dispatch!` per block, then runs a 4-small-token single-budget loop (`GROUP_TOKS = 4`, `GROUP_OFF_WIN = 16`, `GROUP_LIT_WIN = 112`, `GROUP_OUT_SLACK = 376`) with unconditional 16 B literal copies (`copy16`) and 32 B match copies (`copy32_within`), plus call-free inline 64 B / 128 B big-token copies. Zero bounds checks survive inside the loop because `dst_inner` is contiguous with `>= GROUP_OUT_SLACK` (376 B) ahead of `out` (and `>= 48 B` in Phase 2).
   - **Entropy (`entropy/decode.rs`):** `run_commands_fast_with` dispatches SIMD once per block and runs Phase 1a (fixed `WIN_64K = 65,536` prefix) and Phase 1b (sliding `WIN_64K_FULL = 65_536 + 256` window with `CMD_DST_SLACK = 256 >= SUFFIX_SIZE = 48`). Because `max_dist <= bs` is pre-checked once per block via `merge_offsets_with_scratch`, `CHECK_DIST = false` eliminates per-command distance checks too.
2. **Why a classic modulo ring buffer (`dst[pos & MASK]`) is disqualified:** Replacing contiguous slices with ring-buffer wrap indexing would force wrap checks or split-copy branches into every `copy16`, `sub_copy16`, and `copy32_within` inside the 4-command inner loop, destroying LLVM's KnownBits bounds-check elimination and wrecking IPC.

### 4.2 Contiguous Shift-Window Buffer & Write-Amplification Math

Instead of a modulo ring buffer, Layer 2 (`StreamDecoder`) allocates **one contiguous shift window** `win: Vec<u8>` of size `H + S + SLACK`:

```text
|<-------- H (retained history) -------->|<------- S (output slab) ------->|<SLACK>|
0                                        H                                 H+S    cap
                                         ^ read_pos        write_pos ^
                                         |<-- pending output -->|
```

- **History `H`:**
  - Heavy Codebook S: `H = 65_568` (round up to `68 KiB` for cache-line/page alignment; `>= TABLES_S.max_dis`).
  - Heavy Codebook A: `H = 16_777_248` (`16 MiB + 32 B`; round up to `16 MiB + 4 KiB` = `16,781,312 B`).
  - Entropy: `H = 16_777_248` (exceeds both `MAX_DIS = 16,777,247` and `MAX_STRIDE = 32`; round up to `16 MiB + 4 KiB` so `H` is an exact multiple of `CELL_SIZE = 4 KiB`).
- **Slack `SLACK`:** `512 B` (`> GROUP_OUT_SLACK = 376` for Heavy, `> CMD_DST_SLACK = 256` and `SUFFIX_SIZE = 48` for Entropy).
- **Compaction (slide):** Triggered **only** when `write_pos` cannot fit the next output chunk AND `read_pos == write_pos` (caller has drained all pending output):
  ```rust
  let keep = write_pos.min(H);
  win.copy_within(write_pos - keep..write_pos, 0);
  win_base += (write_pos - keep) as u64;
  write_pos = keep;
  read_pos = keep;
  ```
- **Crucial bandwidth calculation (why `S = 1 MiB` is a trap!):**
  Each slide copies `H` bytes (`16 MiB` for Codebook A / Entropy) after producing `S` bytes of new output. The write-amplification factor is **`H / S`**. Assuming single-core DRAM `copy_within` bandwidth of ~20 GB/s (~0.8 ms to move 16 MiB across DRAM since 16 MiB exceeds L2 and stresses L3):

| Profile | `H` | Output slab `S` | Total `win` RAM | Slide ratio `H / S` | Amortized slide ceiling | Impact on Entropy (`1.4–6.5 GB/s`) | Impact on Heavy (`13–41 GB/s`) |
|---|---|---|---|---|---|---|---|
| **Codebook S (default)** | `68 KiB` | `1 MiB` | **`~1.1 MiB`** | `0.06x` (L2-resident!) | `> 300 GB/s` | N/A | **< 1%** |
| **Low-RAM (trap if default!)** | `16 MiB` | `1 MiB` | `~17 MiB` | **`16.0x`** | **`~1.25 GB/s`** | **-53% to -84%!** | **-91% to -97%!** |
| **Compact streaming** | `16 MiB` | `4 MiB` | `~20 MiB` | `4.0x` | `~5.0 GB/s` | -22% to -56% | -72% to -89% |
| **Balanced default** | `16 MiB` | **`16 MiB`** | **`~32 MiB`** | **`1.0x`** | `~20 GB/s` | **-6% to -24%** | -39% to -67% (still ~8–13 GB/s, faster than NVMe!) |
| **High-throughput** | `16 MiB` | **`48 MiB`** | **`~64 MiB`** | **`0.33x`** | `~60 GB/s` | **-2% to -10%** | **-18% to -40%** (~11–24 GB/s) |
| **Whole-stream (`uncompressed_len <= H + S`)** | — | — | `<= 32 MiB` | **`0.0x` (0 slides)** | `∞` | **0%** | **0%** |

**Takeaway:** A naive `16 MiB + 1 MiB` buffer would incur **16x write amplification** and collapse a 30 GB/s Heavy decoder to ~1.2 GB/s. Defaulting to **`S = 16 MiB` (`32 MiB` total window)** for Codebook A / Entropy (and `S = 1 MiB` for Codebook S) keeps RAM trivially small (`32 MiB` is negligible on any host decompressing multi-GB files) while staying faster than Gen4/Gen5 NVMe I/O (~7–14 GB/s). Exposing `StreamConfig::slab_size` lets memory-tight callers choose `4 MiB` (`~20 MiB` total) and throughput-focused callers choose `48–64 MiB` (`~64–80 MiB` total). (Note: OS virtual-memory double-mapping would eliminate slides entirely but requires `unsafe` syscalls and is intentionally out of scope for `#![forbid(unsafe_code)]` `#![no_std]` core.)

### 4.3 Exact Kernel Adaptations (Zero Regression for Whole-Stream APIs)

1. **Heavy (`crates/codec/src/heavy/decode.rs`):**
   - Generalize `decode_fast_block_with` with a `const RESUMABLE: bool` parameter (or dedicated `decode_fast_block_chunk_with`) taking mutable cursors `(&mut cp, cp_end, &mut op, op_end, &mut lp, lp_end, &mut out, slab_out_lim, stream_out_lim, &mut repeat_v)`:
     - When `RESUMABLE == false` (existing `decode_fast_with_header`), `slab_out_lim == stream_out_lim`, so LLVM constant-folds away every `SlabFull` branch — **0.0% overhead on whole-stream benchmarks**.
     - When `RESUMABLE == true`:
       - Phase 1 (`4`-small-token batch) and Phase 2 (`1`-small-token tail) stop naturally at `slab_out_lim - GROUP_OUT_SLACK` / `slab_out_lim - 48`.
       - In big-token handling (`L(32..=32768)` / `R(0, 64..=65536)`) and `decode_exact_step`: distinguish **`stream_out_lim` violation** (`Error::Corrupt(CorruptKind::TokenPastSuffixBoundary)`) from **`slab_out_lim` saturation**! If a token fits within `stream_out_lim` (`out + tok_out <= stream_out_lim`) but exceeds `slab_out_lim` (`out + tok_out > slab_out_lim`), **rewind `cp` by 1** (do not consume the token or its `off`/`lit` bytes) and return `ChunkOutcome::SlabFull`.
       - As long as `S >= 65_536 + GROUP_OUT_SLACK` (enforced minimum `slab_size >= 128 KiB`), every valid single token (`max 65,536 B`) is guaranteed to make progress after a slide!
       - Trailing literals (`lp_end - lp`) also chunk cleanly across `slab_out_lim` using `let take = (lp_end - lp).min(slab_avail);` so even a `16 MiB` raw literal block (`tok_cnt == 0, lit_cnt = 16_777_215`) streams out cleanly in bounded slab chunks!
   - **Compressed block size guard (`StreamConfig::max_block_compressed_bytes`):** Because Heavy's `[cmd][off][lit]` streams are stored sequentially rather than interleaved, the decoder needs the current block's compressed bytes contiguous in `input`. Honest L6 blocks are `<= 256 KiB + 9 B`, while the wire format allows up to `~48 MiB`. Default `max_block_compressed_bytes` to **`50_331_654` (full wire spec compliance)** in `StreamConfig::default()` or a lower opt-in DoS cap (e.g., `4 MiB` via `StreamConfig::with_max_block_compressed_bytes`), returning a typed error before asking the caller to buffer an oversized block.

2. **Entropy (`crates/codec/src/entropy/decode.rs` & `transform.rs`):**
   - **Zero hot-loop changes in `run_commands_fast_with`!**
     - `out_start` and `out_end` are buffer indices inside `win`.
     - Before the first slide (`win_base == 0`), `out_start == abs_out`, so `check_dist = (max_dist as usize) > out_start` and Phase 1a (`WIN_64K`) behave identically to whole-stream decode.
     - After any slide (`win_base > 0`), `out_start >= H >= MAX_DIS >= max_dist`, so `check_dist` is **always `false`** and `out_start >= WIN_64K` enters Phase 1b directly with zero distance checks!
     - Because `win.len() >= out_end + SLACK` (`512 B >= CMD_DST_SLACK = 256 B >= SUFFIX_SIZE = 48 B`), Phase 1b and Phase 2 execute verbatim!
   - **One targeted fix in `delta_restore_block` (`crates/codec/src/entropy/transform.rs:50`):**
     - Currently `delta_restore_block(dst, bs, be, strides)` uses `bs` both as the slice index into `dst` and as the absolute stream position for `CELL_SIZE = 4 KiB` cell cuts (`c0 = bs / CELL_SIZE`).
     - Add `delta_restore_block_at(dst: &mut [u8], buf_bs: usize, abs_bs: u64, len: usize, strides: &[u8])` so cell boundaries always align to `abs_bs % CELL_SIZE` while indexing `dst[buf_bs..buf_bs + len]`. (And existing `delta_restore_block(dst, bs, be, strides)` becomes a 1-line delegation with `abs_bs = bs as u64`.)
   - **64-bit stream counters:** Keep `total_len: u64`, `produced: u64`, `win_base: u64`, and `body_end: u64` so `> 4 GiB` streams work seamlessly on 32-bit targets (including `wasm32`).

### 4.4 Safety, Lifetime & Backpressure Analysis

1. **No borrowed slices in `Step` (zero Polonius / borrow-checker pain):**
   Returning `Step::Output` (or `Step::Output { available: usize }`) as a `Copy` value lets callers write a clean, natural loop:
   ```rust
   loop {
       let progress = dec.step(in_slice)?;
       in_cursor += progress.consumed;
       match progress.status {
           Step::NeedInput { min_bytes } => refill_input(min_bytes)?,
           Step::Output => {
               // Supports partial / async non-blocking writes!
               while !dec.output().is_empty() {
                   let n = writer.write(dec.output())?;
                   dec.consume_output(n);
               }
           }
           Step::Done => break,
       }
   }
   ```
   - `dec.output() -> &[u8]` borrows `&dec` immutably; `dec.consume_output(n)` advances `read_pos += n`.
   - Backpressure is native: if an async sink returns `Poll::Pending` after writing 8 KiB of a 256 KiB output chunk, the caller calls `dec.consume_output(8192)` and yields. Calling `dec.step(...)` again while `!dec.output().is_empty()` either decodes more blocks if slab space remains or immediately returns `Progress { consumed: 0, status: Step::Output }` without overwriting unread bytes.
2. **Input contract during Heavy mid-block pauses:**
   - When Heavy yields `Step::Output` mid-block (`SlabFull`), `progress.consumed` is **`0`** — the caller retains the current block bytes at the front of `in_slice` and re-presents them on the next `step()` call after draining output. Once the block completes, `progress.consumed` reports the exact `BLOCK_HEADER_SIZE + tok_cnt + off_cnt + lit_cnt`.
   - To remain 100% panic-free under `#![forbid(unsafe_code)]` even if a buggy caller shrinks `in_slice` between mid-block resumes, `step()` checks `in_slice.len() >= active_block_wire_len` (one branch per slab) and returns `Err(Error::InputTooShort { .. })` on contract violation.
3. **Strict EOF & trailing-input enforcement:**
   - Both `StreamDecoder`s provide `finish(remaining_input: &[u8]) -> Result<(), Error>` (or `step_eof`) to verify `produced == total_len` and `remaining_input.is_empty()` (preserving the exact `Error::TrailingInput` / `Error::InputTooShort` semantics of whole-stream `decode_into`).
4. **Error poison semantics:**
   - Any `Err(Error::Corrupt(..))` transitions the state machine into a poisoned terminal state so subsequent `step()` calls cannot observe partially-decoded garbage or violate distance invariants.

---

## 5. Recommended API Signatures & Staged Implementation Plan

### 5.1 Shared Step & Configuration Types (`misa77::stream` or re-exported under `heavy` / `entropy`)

```rust
/// Configuration for bounded-memory windowed streaming decoders.
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub struct StreamConfig {
    /// Output slab size above the retained history window (bytes).
    ///
    /// Clamped to at least `128 KiB` (covers Heavy's max single token `R(0, 65536)`
    /// plus slack) and rounded up to `256 KiB` for Entropy.
    /// Defaults to `16 MiB` for Heavy Codebook A / Entropy (`~32 MiB` total window)
    /// and `1 MiB` for Heavy Codebook S (`~1.1 MiB` total window).
    pub slab_size: Option<usize>,

    /// Optional hard cap on compressed bytes required for a single block.
    ///
    /// Honest L6 and L11-13 blocks are `<= 256 KiB + 9 B`, while the Heavy wire
    /// format permits up to `~48 MiB` (`9 + 3 * (2^24 - 1)`). `None` allows any
    /// spec-valid block size.
    pub max_block_compressed_bytes: Option<usize>,

    /// Optional safety cap on declared `Header::uncompressed_len` (mirrors `DecodeConfig`).
    pub max_output_size: Option<u64>,
}

/// Result of one incremental sans-IO step.
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub struct StepProgress {
    /// Bytes consumed from the front of the caller's `input` slice.
    pub consumed: usize,
    /// Next action required from the caller.
    pub status: Step,
}

/// Caller action returned by a sans-IO streaming decoder.
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub enum Step {
    /// Caller must provide at least `min_bytes` contiguous bytes at the front of `input`.
    NeedInput { min_bytes: usize },
    /// Plaintext bytes are ready in `decoder.output()`; drain via `consume_output(n)`.
    Output,
    /// All `Header::uncompressed_len` bytes have been decoded (drain any remaining `output()`).
    Done,
}
```

### 5.2 Layer 1: Zero-Ownership `BlockState` (Power Users & `#![no_std]` Zero-Alloc)

```rust
// crates/codec/src/heavy/stream.rs — compiles with `--no-default-features` (zero alloc!)
pub struct BlockState { /* codebook, total_len: u64, produced: u64, repeat_v: Option<usize>, cursor */ }

impl BlockState {
    /// Create a block state machine from a validated Heavy `Header` (after the 8-byte header).
    pub fn new(hdr: Header) -> Result<Self, Error>;

    /// Required retained history window (`65_568` for Codebook S, `16_777_248` for Codebook A).
    pub const fn history_len(&self) -> usize;

    /// Minimum slack required past `slab_end` in caller's `win` (`>= 512`).
    pub const SLACK: usize = 512;

    /// Decode forward into caller-owned contiguous window `win` starting at `*win_pos`.
    ///
    /// Caller is responsible for draining `win[old_pos..*win_pos]` and sliding the last
    /// `history_len()` bytes to `win[0..]` when `Step::Output` indicates the slab is full.
    pub fn step_into(
        &mut self,
        input: &[u8],
        win: &mut [u8],
        win_pos: &mut usize,
    ) -> Result<StepProgress, Error>;

    pub const fn produced(&self) -> u64;
    pub const fn total_len(&self) -> u64;
    pub const fn is_done(&self) -> bool;
}

// crates/codec/src/entropy/stream.rs — `#[cfg(feature = "alloc")]`
pub struct BlockState { /* total_len: u64, produced: u64, repeat: usize, raw_prefix: [u8; 32], raw_suffix: [u8; 48], phase */ }

impl BlockState {
    /// Create an Entropy block state machine for normal mode (`n > 128`).
    ///
    /// The caller MUST supply the 80-byte EOF trailer (`[32B raw prefix][48B raw suffix]`)
    /// up front (e.g. via `SeekFrom::End(-80)` or transport framing).
    pub fn new(hdr: Header, trailer: [u8; crate::entropy::RAW_SIZE]) -> Result<Self, Error>;

    /// Create an Entropy block state machine for small mode (`n <= 128`, no trailer).
    pub fn new_small(hdr: Header) -> Result<Self, Error>;

    /// Required retained post-DELTA history window (`16_777_248` bytes).
    pub const HISTORY_LEN: usize = crate::entropy::MAX_DIS + 1;
    pub const SLACK: usize = 512;

    /// Decode one 256 KiB block (or prefix/suffix/small payload) into `win`, reusing `scratch`.
    pub fn step_into(
        &mut self,
        input: &[u8],
        win: &mut [u8],
        win_pos: &mut usize,
        scratch: &mut crate::entropy::EntropyScratch,
    ) -> Result<StepProgress, Error>;
}
```

### 5.3 Layer 2: Owning Windowed `StreamDecoder` & `StreamEncoder` (`#[cfg(feature = "alloc")]`)

```rust
// heavy::StreamDecoder (and identically structured entropy::StreamDecoder)
#[cfg(feature = "alloc")]
pub struct StreamDecoder {
    state: BlockState,
    cfg: StreamConfig,
    win: alloc::vec::Vec<u8>,
    read_pos: usize,
    write_pos: usize,
    // entropy::StreamDecoder also embeds `scratch: EntropyScratch`
}

#[cfg(feature = "alloc")]
impl StreamDecoder {
    /// Heavy: construct from parsed 8-byte header (stream starts at byte 8).
    pub fn new(hdr: Header, cfg: StreamConfig) -> Result<Self, Error>;

    /// Entropy: construct from parsed 8-byte header + optional 80B EOF trailer
    /// (`Some(trailer)` required iff `!hdr.is_small()`, enforced at construction).
    // pub fn new(hdr: Header, trailer: Option<[u8; RAW_SIZE]>, cfg: StreamConfig) -> Result<Self, Error>;

    /// Advance decoding using compressed bytes in `input` (starting after the 8-byte header).
    /// Automatically slides the internal contiguous window when drained output reaches slab end.
    pub fn step(&mut self, input: &[u8]) -> Result<StepProgress, Error>;

    /// Currently decoded, unconsumed plaintext bytes (zero-copy slice into internal window).
    pub fn output(&self) -> &[u8];

    /// Mark the first `n` bytes of `self.output()` as consumed by the caller.
    pub fn consume_output(&mut self, n: usize);

    /// Verify stream completion and reject unexpected trailing wire bytes.
    pub fn finish(&self, remaining_input: &[u8]) -> Result<(), Error>;

    /// Reset for a new stream while reusing the allocated window (and `EntropyScratch`).
    pub fn reset(&mut self, hdr: Header, /* trailer for Entropy */) -> Result<(), Error>;
}
```

**Streaming Encoders (`heavy::StreamEncoder`, `entropy::StreamEncoder`, `#[cfg(feature = "alloc")]`):**
```rust
#[cfg(feature = "alloc")]
pub struct StreamEncoder { /* sliding plaintext window, segment/block scratch, header/trailer state */ }

#[cfg(feature = "alloc")]
impl StreamEncoder {
    /// Stream-encode a plaintext of known exact length `total_len` (emits 8B header immediately;
    /// works with any non-seekable `Write` sink).
    pub fn new(total_len: u64, cfg: EncodeConfig) -> Result<Self, Error>;

    /// Stream-encode a plaintext of unknown length (emits placeholder header once `> small_lim`;
    /// caller backpatches bytes `0..8` on a `Write + Seek` sink using the header returned by `finish()`).
    pub fn new_unknown_len(cfg: EncodeConfig) -> Result<Self, Error>;

    /// Push plaintext bytes; returns `(input_consumed, OutputReady)` when a segment/block is emitted.
    pub fn push(&mut self, input: &[u8]) -> Result<usize, Error>;

    /// Drain encoded wire bytes (zero-copy slice into internal block output buffer).
    pub fn output(&self) -> &[u8];
    pub fn consume_output(&mut self, n: usize);

    /// Flush final block (+ 80B `[prefix][suffix]` trailer for Entropy) and return the final
    /// canonical 8-byte stream header (for verification or seek-backpatching).
    pub fn finish(&mut self) -> Result<[u8; HEADER_SIZE], Error>;
}
```

### 5.4 Layer 3: How `misa77::io` and `misa77-cli` Wrap the State Machines

With Layer 2 in place, `misa77::io` (`crates/codec/src/io.rs`) gains bounded-RAM streaming with zero format logic duplication:

1. **Non-seekable `decode_reader<R: Read, W: Write>`:**
   - Parses 8 B `Header` first.
   - `Format::Heavy(_)` -> drives `heavy::StreamDecoder` with a reusable `in_buf` (~512 KiB, growing only if a block's `min_bytes` exceeds it up to `max_block_compressed_bytes`), streaming output to `w` in `<= 32 MiB` RAM!
   - `Format::Light` / `Format::Entropy` -> keeps the existing whole-stream `read_to_end` + `Decoder` path (wire-mandated on non-seekable `Read`).
2. **New seekable `decode_seekable<R: Read + Seek, W: Write>` (and `decode_container_seekable`):**
   - `Format::Heavy(_)` -> uses `heavy::StreamDecoder` directly.
   - `Format::Entropy` -> computes stream end via `r.seek(SeekFrom::End(0))`, reads the final 80 bytes at `end - 80` (for `!hdr.is_small()`), seeks back to payload start (`6 + 8` or `8`), wraps `r` with `r.take(body_wire_len)` so the trailer is never fed as block data, and drives `entropy::StreamDecoder` in **`~33 MiB` RAM regardless of file size!**
   - `Format::Light` -> falls back cleanly to whole-stream decode.
3. **`encode_seekable<R: Read, W: Write + Seek>` and `encode_sized<R: Read, W: Write>`:**
   - Uses `heavy::StreamEncoder` (L6) and `entropy::StreamEncoder` (L11–13) in bounded `~16–32 MiB` RAM; falls back to whole-stream `Encoder` for L1–5 (Light).
4. **`misa77-cli` (`crates/cli/src/main.rs`):**
   - When input is a regular file (`!= "-"`), `decompress` and `test` automatically use `decode_container_seekable` / `decode_seekable` (bounded ~33 MiB RAM for Heavy & Entropy, zero extra RAM on multi-GB files).
   - When input is `stdin` (`"-"`), Heavy still streams in bounded RAM while Light/Entropy gracefully buffer as required by the wire format.
   - When compressing a regular file with known metadata length (or writing to a regular seekable temp file), L6 and L11–13 stream in bounded RAM.

---

## 6. Staged Implementation Plan & Proposed Follow-Up Tickets

To keep changes tightly scoped, benchmark-gated, and differential-tested against the scalar oracles and C++ oracle at every step, execute in **three independent stages** (proposed follow-up semantic tickets — to be created after coordinator review):

1. **`m77r-api-heavy-stream` — Heavy `BlockState` (`no_std` zero-alloc) & `StreamDecoder`:**
   - Add `const RESUMABLE: bool` chunked loop to `heavy/decode.rs` with zero regression verified on `xtask bench` / `compare-cpp`.
   - Implement `heavy::BlockState` (`no_std`, zero-alloc) and `heavy::StreamDecoder` (`alloc`, contiguous shift window, `StreamConfig`).
   - Add differential tests (streaming vs `decode_scalar` across all standard fixtures, edge sizes, 1-byte/random input chunks, partial output draining, adversarial `R(0, 65536)` multi-MiB single-block zip-bomb tests, and multi-block >32 MiB slide boundary tests).
2. **`m77r-api-entropy-stream` — Entropy `BlockState` & `StreamDecoder` (trailer-up-front):**
   - Add `delta_restore_block_at(dst, buf_bs, abs_bs, len, strides)` in `entropy/transform.rs`.
   - Implement `entropy::BlockState` and `entropy::StreamDecoder` (`alloc`, mandatory 80 B trailer for normal mode, contiguous shift window + reused `EntropyScratch`).
   - Differential test across L11/L12/L13 streams (including DELTA + SUB + STORED mixes, small-mode `<= 128 B`, >32 MiB slide boundary crossings, and corrupt/truncated/trailing-input fuzz cases).
3. **`m77r-io-streaming-cli` — Seekable `misa77::io` Streaming & Bounded-RAM CLI (+ Streaming Encoders follow-up):**
   - Wire `heavy::StreamDecoder` into `misa77::io::decode_reader` and add `decode_seekable` / `decode_container_seekable` for Entropy + Heavy.
   - Upgrade `misa77-cli` `decompress` and `test` to use bounded-RAM streaming on regular files (and Heavy on pipes).
   - Evaluate and schedule `m77r-api-stream-encoders` (`heavy::StreamEncoder` & `entropy::StreamEncoder` with `8 MiB`/`1 MiB` sliding history + hash-table rebasing) as Stage 4 once decoder ergonomics are battle-tested in `misa77::io` and `misa77-cli`.

---

## 7. Verification Gates Before Stabilizing Public Streaming APIs

Before marking any follow-up streaming ticket complete:
- **Zero regression on whole-stream benchmarks:** `cargo xtask compare-cpp --mode mem` on Heavy and Entropy must remain within measurement noise (`<= 1%`) of baseline.
- **Bounded-RAM proof test:** Decode a synthetic `>= 64 MiB` Heavy (Codebook A) and Entropy (L11/L13 with DELTA+SUB) stream through `StreamDecoder` verifying peak allocation stays `<= 40 MiB` and output is bit-for-bit identical to plaintext.
- **Adversarial zip-bomb test:** Decode a `< 1 KiB` Heavy block using `R(0, 65536)` that expands to `> 32 MiB` through `StreamDecoder` with a `256 KiB` slab, verifying zero panic, bounded memory, and exact output.
- **`#![no_std]` matrix green:** `cargo check -p misa77 --no-default-features` (verifying `heavy::BlockState` zero-alloc), `cargo check -p misa77 --no-default-features --features alloc` (verifying `StreamDecoder`s without `std`), and full `cargo test --workspace`.
