---
type: Guide
title: "Streaming decode in misa77"
description: "Choose a decoder for files, pipes or caller-managed windows; understand memory, output publication and the Entropy trailer."
resource: /doc/streaming/README.md
status: implemented
generated: { by: "model:openai/gpt-6.3-astra", at: 2026-12-12 }
sources:
  - { resource: "opencode://ses_d9664472affec709YPT7Hx6Imu", title: "Implemented incremental Entropy, seekable I/O and CLI streaming; measured release CLI memory on files and pipes" }
  - { resource: "/design/architecture/blockstate-adr0.md", title: "Wire constraints, shift-window design and proposed stages" }
  - { resource: "/crates/codec/src/io.rs", title: "Reader and seekable adapters" }
  - { resource: "/crates/cli/src/main.rs", title: "CLI file, replay and output paths" }
---

# Streaming decode

Use `decompress` to restore data and `test` to decode it to a sink. Both
choose the input strategy automatically. The same rules apply to `.misa77`
containers and `--raw` streams.

```sh
target/release/misa77 decompress archive.misa77 -o restored.bin
target/release/misa77 test --max-output 1073741824 archive.misa77
target/release/misa77 decompress --raw - -o - < input.raw > restored.bin
```

| Input | Regular file | `-` (stdin) or named pipe |
| --- | --- | --- |
| Heavy (L6) | Decode forward | Decode forward as blocks arrive |
| Entropy (L11–13) | Read the last 80 bytes, then decode forward | Spool compressed input until EOF, then decode like a file |
| Light (L1–5) | Buffer compressed input and plaintext | Same |

Small Entropy streams (up to 128 plaintext bytes) have no trailer and decode
directly. `test --repeat N` rewinds a regular file for each pass. For multiple
passes over a pipe it spools the compressed input once. Both spooling cases
keep up to 512 KiB in memory, then use a temporary file (set `TMPDIR` on
Unix to choose storage). `bench-raw` remains the warm in-memory benchmark.
`compress` and `inspect` still use whole inputs.

`--max-output` rejects an oversized declaration before decoding or spooling.
For a file destination, output goes to a temporary file in the destination
directory. Only a successful decode and flush publishes it; `--force` permits
replacement at that point. With `-o -`, bytes already sent cannot be recalled
if a later block or the final input-length check fails. Check the exit status.

## Library entry points

- For a `File` or other `Read + Seek`, use
  [`io::decode_container_seekable` or `io::decode_seekable`](../../crates/codec/src/io.rs).
  The stream runs from the current cursor to EOF. Only normal Entropy needs
  seeks. After success the cursor is at EOF.
- For `Read` alone, `io::decode_container_reader` and `io::decode_reader`
  stream Heavy. They buffer normal Entropy **compressed bytes** in RAM to
  get its trailer. To bound RAM as the CLI does, supply a seekable spool.
- For `no_std + alloc`, use [`heavy::StreamDecoder`](../../crates/codec/src/heavy/stream.rs)
  or [`entropy::StreamDecoder`](../../crates/codec/src/entropy/stream.rs).
  For normal Entropy, pass `[prefix; 32] || [suffix; 48]` to `new` and
  only the intervening blocks to `step`. Use `new_small` for raw payloads.
  Both formats also expose `BlockState` for caller-managed windows.

Advance the input by `progress.consumed` and drain `output()` on **every**
step, including `NeedInput` and `Done`. A Heavy step may decode several
blocks and request more input, or pause partway through one block and
consume none of its wire bytes. Preserve unconsumed bytes, provide at least
`min_bytes` total on refill, and call `finish` with everything left at EOF.
The [block-state ADR](../../design/architecture/blockstate-adr0.md) explains
why a sliding contiguous window preserves the fast slice kernels.

## Memory

Heavy A and Entropy normally use a 32 MiB output window; Heavy S uses about
1.1 MiB. Smaller outputs use smaller windows. Allow for scratch and compressed
block staging as well: ordinary encoder blocks fit the 512 KiB staging buffer,
but a legal Heavy wire block can approach 48 MiB. Sans-IO callers can set
`StreamConfig::max_block_compressed_bytes` separately from the output limit.

On Linux x86-64, release CLI runs restoring a 65 MiB mix of structured data
and noise at L6, L11 and L13 matched the input byte-for-byte. `decompress`
and `test --repeat 2` peaked at 35–37 MiB RSS under a 48 MiB address-space
limit. These are process measurements, not a worst-case block limit. The
[CLI tests](../../crates/cli/tests/streaming.rs) cover replay and late failure;
the [Entropy tests](../../crates/codec/src/entropy/stream.rs) exercise maximum
match distance and absolute DELTA cuts across multiple window shifts.
