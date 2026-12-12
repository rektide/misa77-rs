# misa77-cli

`misa77` compresses, decompresses, verifies and inspects `.misa77` files
and raw streams. It uses the [misa77-rs](https://crates.io/crates/misa77-rs)
Rust codec with SIMD enabled by default.

```sh
cargo install --locked misa77-cli

misa77 compress -l 11 input.bin -o input.misa77
misa77 inspect input.misa77
misa77 test input.misa77
misa77 decompress input.misa77 -o restored.bin
```

Choose Light (`-l 1` through `-l 5`, default `3`), Heavy (`-l 6`), or
Entropy (`-l 11` through `-l 13`). Decompression detects the format.
Pass `--raw` on both sides to omit the six-byte `MSA7` container header.

## Streaming and limits

`decompress` and `test` stream Heavy and Entropy files in bounded memory.
Use `-` for stdin or stdout. Heavy decodes directly from a pipe; Entropy
needs its trailer first, so piped input above 512 KiB spills to a temporary
file. Light, `compress` and `inspect` use whole buffers.

```sh
misa77 test --max-output 1073741824 archive.misa77
misa77 decompress - -o - < archive.misa77 > restored.bin
```

`--max-output` caps the declared plaintext size in bytes. File output is
published only after successful decoding; use `--force` to replace an
existing file. If a stream fails late, stdout can contain partial output.

Run `misa77 --help` for all commands. See the
[streaming guide](https://github.com/rektide/misa77-rs/blob/main/doc/streaming/README.md)
and [source repository](https://github.com/rektide/misa77-rs) for details.
Licensed under [MIT](https://github.com/rektide/misa77-rs/blob/main/LICENSE).
