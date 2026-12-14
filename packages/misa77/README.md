# misa77

Fast, pure-safe-Rust WebAssembly (`+simd128`) compression and decompression for the **[misa77 0.9.0](https://github.com/rektide/misa77-rs)** lossless format:

- All three wire formats: **Light** (levels `1–5`), **Heavy** (level `6`), and **Entropy** (levels `11–13`)
- Raw library streams (`header: false` / omitted) and `.misa77` (`MSA7`) CLI containers (`header: "msa7"`)
- Zero runtime dependencies, works in browsers, Vite/Webpack/esbuild, Node.js, Deno, Bun, and edge workers (no bundler plugins required)

## Quick Start

```js
import { init, compress, decompress, inspect, Encoder, Decoder } from "misa77";

await init();

const input = new TextEncoder().encode("misa77 webassembly compression ".repeat(64));

// Raw stream (default: falsy / omitted `header` = no container header)
const raw = compress(input, { level: 3 });
const restored = decompress(raw);

// `.misa77` (`MSA7`) container (compatible with the `misa77` CLI)
const container = compress(input, { level: 6, header: "msa7" });
const info = inspect(container, { header: "msa7" });
const restoredFromContainer = decompress(container, {
  header: "msa7",
  maxOutputSize: 16 * 1024 * 1024,
});

// Reusable handles (avoids reallocating hash tables & Entropy scratch in loops)
const encoder = new Encoder({ level: 11, header: "msa7" });
const decoder = new Decoder({ header: "msa7" });
try {
  const c = encoder.compress(input);
  const d = decoder.decompress(c);
} finally {
  encoder.free();
  decoder.free();
}
```

## Custom WASM loading (Workers / non-standard bundlers)

```js
import { init } from "misa77";
import wasmModule from "misa77/wasm";

await init(wasmModule);
```
