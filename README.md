# misa77-rs

Research for a Rust port of misa77. The [step-by-step codec walkthrough](design/port/codec0.gpt62a.md) follows the same input through all three wire formats, maps the nine encoders, and proposes a [port and verification sequence](design/port/codec0.gpt62a.md#port).

For SIMD, start with the [tested level-3 row filter in base Fearless](design/port/codec0.gpt62a.md#fearless). The companion [zxcide optimization report](file:///home/rektide/src/zxcide/design/decode-throughput/optimization-practice0.sol.md) traces which scalar and SIMD changes improved real decode throughput and which only improved a kernel.
