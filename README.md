# misa77-rs

Research for a Rust port of misa77. The [step-by-step codec walkthrough](design/port/codec0.gpt62a.md) follows the same input through all three wire formats, maps the nine encoders, and proposes a [port and verification sequence](design/port/codec0.gpt62a.md#port).

For SIMD, start with the [tested level-3 row filter in base Fearless](design/port/codec0.gpt62a.md#fearless). The companion [zxcide optimization report](file:///home/rektide/src/zxcide/design/decode-throughput/optimization-practice0.sol.md) traces which scalar and SIMD changes improved real decode throughput and which only improved a kernel.

## Silesia comparison report

```sh
cargo xtask comparison-report                                 # all 12 files, L1–L6 and L11–L13
cargo xtask comparison-report --quick --levels 3              # dickens and sao
cargo xtask comparison-report --files xml,sao --levels 3,6 --core 2
cargo xtask comparison-report --quick --levels 3 --before /path/to/run-directory
```

The command downloads the pinned Silesia ZIP and checks its SHA-256. Use `--corpus /path/to/silesia.zip` to supply the same ZIP offline. It builds the [upstream C++ reference at `8abad1d`](https://github.com/welcome-to-the-sunny-side/misa77/tree/8abad1d7ef6ba3a2ebac0277654f512f3334e017) in both assembly configurations. Put a clean reference checkout at `~/archive/welcome-to-the-sunny-side/misa77`, or point `--ref-dir` or `MISA77_REF_DIR` to it. The runner needs Git, CMake, a C++ compiler (`g++`), `unzip`, `curl` for downloads, and `taskset` if using `--core`.

Each decoder uses the same frozen upstream ASM=ON stream. The freeze cache records and rechecks SHA-256 for both the `.misa77` container and raw stream. Each timing job verifies exact plaintext before measurement, including a round trip for encode jobs. The palindrome runs implementations in forward and reverse order; elapsed time excludes process startup and file I/O. Rust is measured in scalar mode. Rust encode covers L1–L6; both C++ builds also encode L11–L13.

The command prints a run directory under `target/comparison-report/runs/` with `report.md`, `report.tsv`, and `report.json`. Throughput is decimal plaintext MB/s; compressed percentages use raw stream bytes. `--before` compares saved measurements for matching file, level, operation, and implementation, and requires the same CPU model, pin, pass settings, and matching input and archive hashes. Throughput changes are relative percentages; compressed-size changes are percentage points.
