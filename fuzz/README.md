---
type: Guide
title: "Running the misa77 differential fuzz tests"
description: "Build, run and replay the five bounded cargo-fuzz targets."
resource: /fuzz/README.md
status: implemented
generated: { by: "model:openai/gpt-6.2-astra", at: 2026-12-12 }
sources:
  - { resource: "opencode://ses_d9663faa5ffeHDuL0RC49z8SPg", title: "Designed and implemented the target oracles, immutable seeds and smoke command" }
  - { resource: "/design/quality/fuzz-targets0.gpt62a.md", title: "Target and seed selection" }
  - { resource: "/doc/streaming/README.md", title: "Input, trailer and backpressure contracts" }
---

# Differential fuzz tests

Run from the repository root on a cargo-fuzz-supported host with a C++ toolchain:

```sh
rustup toolchain install nightly
cargo install --locked cargo-fuzz
cargo +nightly fuzz build
cargo xtask fuzz-smoke --runs 2000
```

The smoke command checks the frozen seeds, copies them into a fresh writable directory under Cargo's target directory for each binary, and runs each with AddressSanitizer and `-seed=42`. `--runs` is **per target** (default 2,000, including corpus initialization). It does not require a C++ misa77 checkout, a prior oracle run, or a developer fuzz corpus. The input and toolchain versions matter when comparing runs.

| Target | File bytes | Checks |
| --- | --- | --- |
| `decode_light` | Whole raw stream | Optimized vs exact scalar decoding |
| `decode_heavy` | Whole raw stream, A or S | Optimized vs scalar and fragmented, partially drained stream decoding |
| `decode_entropy` | Whole raw stream, including any EOF trailer | Same three paths; normal-mode streaming receives the trailer before the blocks |
| `decode_container` | Whole `MSA7` container | Slice and capped allocating APIs vs checked framing and raw scalar decode |
| `roundtrip` | One selector byte, then plaintext | Encode at `[1,2,3,4,5,6,11,12,13][selector % 9]`; both production and scalar decoders must recover the input |

The decoder targets bound wire input to 128 KiB and plaintext to 1 MiB. Roundtrip bounds plaintext to 4 KiB; an empty input selects L1 with no plaintext. Decode failures can leave different partial bytes or detect a different invalid field first. The differential checks require agreement on acceptance, and identical declared length and plaintext on success. Smoke limits each input to 30 seconds and each process to 2,048 MiB RSS.

**Replay one input:** `cargo +nightly fuzz run decode_heavy fuzz/seeds/decode_heavy/slide-s.raw`. Use the saved `fuzz/artifacts/<target>/<file>` path from a failed run in the same command. For a longer campaign, pass a writable directory **first** and the tracked seeds second:

```sh
mkdir -p fuzz/corpus/decode_entropy
cargo +nightly fuzz run decode_entropy fuzz/corpus/decode_entropy fuzz/seeds/decode_entropy -- -max_len=131072
```

[seeds.tsv](seeds.tsv) records each seed's path, input SHA-256, expected result (`ok:length:plaintext-sha256`, `err:typed error` or `level:N`), and origin. `oracle:` entries are from the pinned upstream [xtask freeze](../xtask/src/oracle.rs); `hand:` entries encode a particular wire case, and `fixture:` entries use known plaintexts. When adding a seed, record its expected answer from the fixture or wire contract. See the [design](../design/quality/fuzz-targets0.gpt62a.md) for selection rationale and the [streaming guide](../doc/streaming/README.md) for the state-machine contract.
