# misa77-rs

Compress and decompress [misa77 0.9.0](https://github.com/welcome-to-the-sunny-side/misa77/tree/8abad1d7ef6ba3a2ebac0277654f512f3334e017)
data in safe Rust. The codec supports Light (levels 1–5), Heavy (6), Entropy
(11–13), and `.misa77` containers. It needs no native library or C++ compiler.

The Cargo package is **`misa77-rs`**. Import it as **`misa77`** in Rust:

```toml
[dependencies]
misa77 = { package = "misa77-rs", version = "0.1" }
```

```rust
use misa77::{DecodeConfig, EncodeConfig, Level, decode_container_vec, encode_container_vec};

fn main() -> Result<(), misa77::Error> {
    let input = b"safe lossless compression\n".repeat(256);
    let encoded = encode_container_vec(&input, EncodeConfig { level: Level::L11 })?;
    let limit = DecodeConfig { max_output_size: Some(1 << 20) };
    assert_eq!(decode_container_vec(&encoded, limit)?, input);
    Ok(())
}
```

Use `encode_vec` and `decode_vec` for raw streams. For repeated calls,
`Encoder` and `Decoder` reuse their working buffers.

## Streaming files

```rust
use std::{fs::File, io};
use misa77::{DecodeConfig, io::decode_container_seekable};

fn verify(file: File) -> io::Result<u64> {
    decode_container_seekable(file, io::sink(), DecodeConfig::default())
}
```

Heavy decodes forward from any `Read`. Entropy can stream from a seekable
file because the decoder can read the 80-byte trailer before the first block.
Light needs the whole input. See the
[streaming guide](https://github.com/rektide/misa77-rs/blob/main/doc/streaming/README.md)
for window sizing, non-seekable inputs and partial output on error.

## Features

- **`std`** (default) enables `Read`/`Write` adapters and `alloc`.
- **`alloc`** enables all levels, Entropy, reusable workspaces and owning
  stream decoders without requiring `std`.
- **`simd`** enables safe SIMD kernels with runtime dispatch under `std`
  and the target's baseline instruction set under `no_std`.
- **`tracy`** enables profiling zones.
- With all features disabled, the `no_std` core still supports header
  inspection, Light and Heavy slice decoding, and `heavy::BlockState`
  without heap allocation.

[API docs](https://docs.rs/misa77-rs) · [Command-line tool](https://crates.io/crates/misa77-cli) · [Source and benchmarks](https://github.com/rektide/misa77-rs) · [MIT license](https://github.com/rektide/misa77-rs/blob/main/LICENSE)
