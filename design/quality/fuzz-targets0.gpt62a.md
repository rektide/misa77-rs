---
type: Design
title: "Five differential fuzz targets for misa77"
description: "Input contracts, independent expected results, bounded corpora, and an offline-seeded nightly smoke gate for m77r-fuzz-targets."
resource: /design/quality/fuzz-targets0.gpt62a.md
status: proposed
generated: { by: "model:openai/gpt-6.2-astra", at: 2026-12-12 }
sources:
  - { resource: "opencode://ses_d9663faa5ffeHDuL0RC49z8SPg", title: "Designed the fuzz contracts against the public APIs, inspected frozen reference streams, and checked the zxcide smoke precedent" }
  - { resource: "/design/port/codec0.gpt62a.md", title: "Wire invariants and worked reference streams" }
  - { resource: "/crates/codec/src/fixtures.rs", title: "Deterministic fixture constructors and edge sizes" }
  - { resource: "/xtask/src/oracle.rs", title: "Pinned C++ freeze procedure and manifest fields" }
  - { resource: "file:///home/rektide/src/zxcide/xtask/src/smoke.rs", title: "Nightly preflight, one writable temporary corpus per target, fixed seed" }
verification:
  method: "Read APIs and differential tests at e50e19b5; checked cached raw lengths, header flags, and SHA-256 values against the 8abad1d upstream manifest."
  limits: "Design only. No targets built or run; timing and sanitizer RSS limits below are proposed budgets."
---

# Five differential fuzz targets for misa77

**Decision proposed for `m77r-fuzz-targets`:** give libFuzzer four targets that take ordinary on-disk wire bytes and one that takes a level selector plus plaintext. Keep the scalar and production decoders in the **same process**, on the **same input**. Seed with known-answer cases so two implementations making the same mistake cannot turn an empty or universally rejecting decoder into a passing smoke test. No reference binary, CLI subprocess, Silesia download, or pre-existing `target/oracle` cache should be needed to run the finished smoke command.

## Target contracts

| Binary | Input (the entire file unless stated) | Calls and assertion |
| --- | --- | --- |
| `decode_light` | Raw stream, including its 8-byte header | [`light::decode_fast` and `light::decode_scalar`](../../crates/codec/src/light/decode.rs). Compare acceptance and decoded bytes; run even on bad headers. |
| `decode_heavy` | Raw stream; codebook comes from flags, never inferred from size | [`heavy::decode_fast` and `heavy::decode_scalar`](../../crates/codec/src/heavy/decode.rs). Same comparison for A and S. Also drive the existing `StreamDecoder` on matching in-budget headers as described below. |
| `decode_entropy` | Raw stream including its small payload or its normal-mode trailer | [`entropy::decode_into` and `entropy::decode_scalar`](../../crates/codec/src/entropy/decode.rs). There is **no** public `entropy::decode_fast`; `decode_into` selects `decode_with_mode::<true>`. Compare final post-DELTA output. This pair also exercises Huffman decode, offset merge and command execution where the block calls for them. |
| `decode_container` | Entire 6-byte `MSA7` framing plus raw stream, or any incomplete/invalid candidate | [`decode_container_into` and `decode_container_vec`](../../crates/codec/src/codec.rs) against a separately composed expectation: `ContainerHeader::parse`, `Header::parse` on the remainder, version/format agreement, then the corresponding **raw scalar** decoder. The vec path receives a cap. Do not implement the expectation with `unwrap_container_checked` (both tested paths already use it). |
| `roundtrip` | `selector` byte followed by plaintext; empty file means L1, empty plaintext | Index `[L1,L2,L3,L4,L5,L6,L11,L12,L13]` by `selector % 9`; encode **one** level per invocation. Call `Encoder::encode_into` into exactly `compress_bound` bytes; require success and an in-range written count. Parse the written prefix, check format family and declared plaintext length, decode with both the production and scalar raw decoders, require **both** to recover the input exactly. A selector alone tests that level on empty plaintext. |

The unit-test contract in the three format modules is the useful definition of parity: `Ok`/`Err` must agree; on `Ok`, both lengths must equal the declared length and the bytes in the written prefixes must match. Initialize separate destinations with different fill bytes so two missing writes do not accidentally agree. On `Err`, partial output is unspecified; do not compare it. Different failing invariants can be detected first by a batched loop and an exact loop. Require exact typed errors for isolated documented cases (e.g. framing mismatch, output cap), not identical fields for every multiply-invalid payload. A Rust panic, sanitizer failure, unexpected acceptance/rejection, or plaintext mismatch fails the target; never catch a panic as a decode error.

For containers, compare all three results on a valid in-budget header. On an outer/inner parsing error or mismatch, both public entry points must reject with that framing error, before decoding. On valid framing but an over-cap declaration, require `OutputLimitExceeded` from the capped vec helper and rejection from the slice call with an empty destination. These are intentionally different caller contracts. Assert expected versions `1`→Light, `3`→Heavy A/S, `4`→Entropy in seed checks to give the shared header parsers independent known answers. The [wire definitions](../../crates/codec/src/wire.rs) fix the ordering of these checks. On roundtrip there is no requirement that encoded bytes equal C++ output: multiple encodings are valid (in particular L6 `ramp256`).

## Resource bounds belong in the callback

| Quantity | Initial smoke limit | Reason |
| --- | ---: | --- |
| Wire input, including framing | 131,072 B | Fits the selected upstream streams below, including a multiblock Heavy A stream. |
| Declared output for any decoder | 1,048,576 B | Covers `rep1m`, Light's 65,568-distance region and multiple absolute 256 KiB Entropy cuts. |
| Roundtrip plaintext | 4,096 B (+ 1 selector) | Exercises normal-mode L5/L6 suffix parsing and L12/L13 DP without paying their cost on a MiB per mutation. Larger decoder seeds come from frozen encodings. |
| libFuzzer per input / per process | `-timeout=30`, `-rss_limit_mb=2048` | Backstops for the instrumented native process, including compiler-inserted checks, encoder scratch and allocator quarantine. Run a single worker per target, sequentially. |

Reject *overlength input files* at callback entry (never silently truncate a seed); the runner must independently refuse over-budget checked-in seeds. For slice output, size the buffers only for a successfully parsed, matching header passing `DecodeConfig { max_output_size: Some(1 << 20) }.checked_len(hdr)`. On parse failure, wrong family or over-cap declaration, still call the real entry points with zero-length destinations and assert rejection. For containers use the independently checked inner header in this calculation. This keeps validation reachable while avoiding allocations from unchecked 56-bit lengths. For admitted roundtrip plaintext, `compress_bound`, encoding, parsing and decoding are obligations; do not turn any of their errors into an early return.

Use fresh codec state per input initially. Entropy scratch is bounded by the output block size (at most 256 KiB of block *output*, several separate scratch arrays); encoder table allocations also have fixed minima. Plaintext and wire limits alone are not peak-RSS estimates. Record peak RSS and elapsed time for the first instrumented 2,000-run gate. If roundtrip dominates, keep the one-level selector and all nine mandatory non-small seeds when tuning. Do not substitute an LLVM timeout for header validation.

## Seed inventory and provenance

Put read-only seeds under `fuzz/seeds/<target>/`, separate from cargo-fuzz's writable `fuzz/corpus/`. Use literal file bytes: a `decode_*` seed needs no prefix, length field added by the harness, or custom mutator. Keep a small reviewed manifest **outside** the input directories: target, filename, source fixture/revision or builder/test name, wire SHA-256, expected acceptance, and for positives the expected output length and plaintext SHA-256 or a named exact plaintext constructor. For roundtrip record selector and expected level. Keep seed names useful to humans; check unique paths, and deduplicate identical bytes *within* each target.

**Frozen upstream core.** Import the following from a clean pinned `cargo xtask oracle --levels all` freeze **when preparing seeds**, not on each smoke. The [oracle producer](../../xtask/src/oracle.rs) materializes `target/oracle/8abad1d/streams/{fixture}.l{level}.{raw,misa77}` and `manifest.json`. Check `upstream_rev == 8abad1d7ef6ba3a2ebac0277654f512f3334e017`, `raw_sha256`, and `plain_sha256`; a container must unwrap to those exact raw bytes (the standard manifest has no container SHA; record one on import). These actual cache entries illustrate the budget and coverage:

| Raw artifact | Bytes | Raw SHA-256 prefix | Why keep it |
| --- | ---: | --- | --- |
| `ramp256.l3.raw` | 128 | `93a16736d25d` | Light worked stream; exact plaintext from `ramp256()`. |
| `rep1m.l3.raw` | 108,326 | `35dc4c7caa32` | Reaches the Light main loop above its prefix window. |
| `ramp256.l6.raw` | 119 | `dc6031fa1886` | Worked Heavy S stream, independent of the Rust encoder. |
| `rep1m.l6.raw` | 54,838 | `6d80346a1068` | Heavy A from the encoder's large-input path, with multiple blocks. |
| `ramp256.l11.raw` | 148 | `56e20f1cdfba` | Compact normal Entropy, first mode `0`. |
| `walk64k.l12.raw` / `walk64k.l13.raw` | 30,481 / 16,460 | `d3b385b82aff` / `412f606ef34f` | Same plaintext; first mode `1` (SUB) / `2` (DELTA). |
| `rep1m.l13.raw` | 26,150 | `a6914a08abd8` | Valid multiblock Entropy; later blocks are reachable without a large input file. |

The prefixes identify selections for review; use **full** hashes for verification. Use the three small `ramp256` containers (L3/L6/L11) for v1/v3/v4 plus a Heavy A case. For independent reproduction, `worked_ramp256_l3_raw()` and `worked_ramp256_l6_raw()` in [fixtures.rs](../../crates/codec/src/fixtures.rs) construct the exact two worked streams without building C++.

**Hand-built complements.** Freeze a small selection from the existing unit-test recipes, recording their expected plaintext *before* encoding. Their builder types are test-private; persist the resulting bytes or factor a minimal seed constructor under the existing `test-fixtures` feature at implementation time. Do not copy the decoder into a generator or expose the private builders as ordinary public APIs.

| Family | Positive cases missing or easy to lose | Negative anchors (one defect per checked expectation) |
| --- | --- | --- |
| Light | Small `n=0,32`; `n=33` all suffix; extended literal lengths and grouped-slot transitions from `fast_matches_scalar_across_prefix_main_and_tail` | Incomplete 8-byte header, wrong flags, truncated literal extension, displaced suffix boundary, trailing byte on a valid small stream. |
| Heavy | Both codebooks on small payloads; `n=33` literal block; `fast_matches_scalar_on_batches_overlapping_and_mutations` for repeat and overlap; a compact S stream producing more than `history + 128 KiB` for a real slide | Truncated block header/payload, unused offset bytes, repeat before initialization, trailing small-mode input. |
| Entropy | Small `n=128`; first stored block at `n=129`; modes `0..3` with raw/coded substreams (in particular mode `3`); DELTA crossing a 4 KiB cell. Use `roundtrip_cpp_handbuilt_stored_and_all_modes` and select within the wire cap. | Incomplete 80-byte normal-mode trailer, unsupported mode, invalid coded mask or flag padding, truncated Huffman stream. |
| Container | Empty-plaintext container and all supported version/family pairs | Fewer than 6 bytes; outer header only; bad magic, v2, reserved flags; valid outer paired with the wrong inner family; over-cap header; trailing payload on small mode. |
| Roundtrip | Seed **each** selector index `0..8` with `fixtures::ramp256()` (all nine enter normal mode) and as a selector alone. Add a few `edge_payload` cases at `31/32/33`, `127/128/129`, `255/256/262`, plus short repetitive and noise inputs. | Arbitrary plaintext is always legal. A typed encoding error for an admitted case is a failure. |

`rep1m` covers larger decode paths; it is never a plaintext input to `roundtrip`. A compact Heavy S slide seed needs a declared output above the owning decoder's page-rounded history plus slab (68 KiB + 128 KiB); the existing [stream tests](../../crates/codec/src/heavy/stream.rs) provide builder examples. Heavy A's ~16 MiB history cannot actually slide within the smoke output cap. Keep that case in its existing dedicated tests. An Entropy block boundary is based on *absolute output* and the last 48 bytes are a raw suffix: a plaintext of just `262145` bytes does **not** by itself imply two coded blocks.

## Incremental decode in the Heavy target

Use the [shipped Heavy state machine](../../crates/codec/src/heavy/stream.rs) and [step contract](../../crates/codec/src/stream.rs). A single deterministic schedule derived from a few bytes of the unchanged input is sufficient; a varying test-run RNG makes a saved file an incomplete reproducer. Use `StreamConfig` with a 128 KiB slab, the same output cap, and a block-wire cap equal to the wire input limit (therefore no complete admitted block can exceed it).

1. Parse the header once for construction; offer `src[8..]` by growing a *visible end* into that same slice. Start with a short prefix (e.g. 1–9 bytes). Maintain an independent consumed cursor. Every `step` must report `consumed <= offered.len()`; only those bytes advance the cursor, including on `Output`.
2. On `NeedInput { min_bytes }`, retain the unconsumed prefix. If more bytes exist, extend the visible end to at least `cursor + min_bytes` when available (bounded arithmetic, clamped to EOF); do not allocate `min_bytes`. If the last short offer was made at EOF, use `finish(&body[cursor..])` to classify truncation. Drain pending output even when status is not `Output`.
3. On `Output`, require pending bytes; drain a positive prefix (e.g. half rounded up) and exercise backpressure by calling `step` again with retained input. On `Done`, drain everything and call `finish(&body[cursor..])` with the **entire** unconsumed suffix, including bytes not yet exposed. A terminal `Done` alone can conceal trailing input.
4. At each nonterminal iteration require at least one of: more input exposed, bytes consumed, or output drained. Cap cumulative drain at the declared size and steps at `2 * body.len() + declared_len + 4`: every counted iteration spends at least one of those monotone byte budgets. A stall or exceeded driver budget is a harness/test failure. Compare acceptance to whole-stream scalar and, on success, the drained byte sequence and total; diagnostic counts at EOF can be relative to the remaining block, and need not match whole-stream fields.

**Entropy extension:** `m77r-api-entropy-stream` is in progress at the design baseline. The five-target gate can ship with whole-stream Entropy today. When a public incremental API lands, use the same target and compare against its existing scalar result; for `n > 128`, check there are 80 trailer bytes after the header, supply the final `[32-byte prefix | 48-byte suffix]` up front and expose **only the intervening body** to `step`/`finish`. Small mode has no trailer. Take actual progress and constructor semantics from the landed code; the [BlockState ADR](../architecture/blockstate-adr0.md) explains why a Heavy-style forward reader cannot manufacture that trailer.

## Implementing and checking the smoke gate

1. Create an isolated `fuzz/Cargo.toml` following [zxcide's fuzz manifest](file:///home/rektide/src/zxcide/fuzz/Cargo.toml): own `[workspace]`, `publish = false`, `package.metadata.cargo-fuzz = true`, `libfuzzer-sys = "0.4"`, `misa77 = { path = "../crates/codec", default-features = false, features = ["std", "simd"] }`. Add the five explicit `[[bin]]` entries (`test/doc/bench = false`), `#![no_main]` callbacks and a shared local library for sizing/comparison. Commit the fuzz workspace lockfile. Ignore writable `fuzz/corpus/`, `fuzz/artifacts/`, `fuzz/target/` and coverage output, **not** `fuzz/seeds/`. Keep the ordinary workspace and its stable checks independent of libFuzzer/nightly. SIMD is opt-in for the codec; enabling it here is what compares host-dispatched fast kernels with the exact reference. This gate certifies the host run only.
2. Add `Task::FuzzSmoke { runs: NonZeroU32 }` (Clap `--runs`, default `2000`) to [xtask](../../xtask/src/main.rs). Model the runner on [zxcide `smoke::fuzz`](file:///home/rektide/src/zxcide/xtask/src/smoke.rs): preflight `cargo +nightly fuzz --version`, report the `cargo install --locked cargo-fuzz` prerequisite if missing. Use xtask's resolved workspace and Cargo target directory, including a custom `CARGO_TARGET_DIR`; create the temp parent if needed. Print nightly, cargo-fuzz version and effective options.
3. Before mutation, verify the tracked manifest against the exact files (including lengths, SHA-256, target membership, cap, no missing/extra seeds). With the existing xtask `misa77` dependency, check expected decoding and plaintext hashes on positives, isolated error expectations on negatives, and mandatory level/format coverage. This deterministic preflight is what proves the seeds represent their claimed cases; startup corpus deduplication and a fixed PRNG seed do not prove it. Keep manifest/README files out of libFuzzer's input path.
4. In fixed target order, use `tempfile::tempdir_in(&target)` per binary, copy only that target's checked seeds (stable names/order, ordinary file copies). From the workspace root run the equivalent of:

   ```text
   cargo +nightly fuzz run <target-name> <absolute-temp-corpus> -- -runs=<runs> -seed=42 -max_len=<target-limit> -timeout=30 -rss_limit_mb=2048
   ```

   Use `131072` for decoder `-max_len`, `4097` for roundtrip. `<runs>` applies **to each binary**, not to a shared total; libFuzzer includes corpus initialization in its run accounting. Use default address sanitizer; propagate build and child exit failures with the target name. Preserve cargo-fuzz's usual saved artifact outside the temporary corpus; report its path and the `cargo +nightly fuzz run <name> <artifact-file>` replay command on failure. Drop temporary corpus on completion. Fixed seeds and fresh inputs make runs comparable; exact mutation history may change with the compiler, CPU and libFuzzer version.
5. **Acceptance evidence:** from a checkout with the Rust dependencies/toolchains available but no C++ cache, check `cargo +nightly fuzz list` names exactly these five and `cargo +nightly fuzz build` builds all five. Run `cargo xtask fuzz-smoke --runs 2000` with all five exit statuses green; verify the seed directory and manifests have identical hashes before/after and no generated tracked changes. Run `cargo nextest run --workspace` and `cargo check -p misa77 --no-default-features` to verify isolation. Exercise the runner's failure paths with a missing seed or wrong expected hash in a disposable copy; it must fail before starting mutation. Save versions, counts, limits, host and outcomes with the implementation report. The smoke is a bounded correctness check, not exhaustive coverage or a replacement for the [bidirectional C++ interop suite](../../xtask/src/oracle.rs).

The only prerequisite observed missing on this design host was the `cargo-fuzz` subcommand (`cargo +nightly fuzz --version`); this design did not install it or execute a campaign. No change to production decoders is needed to start implementation.
