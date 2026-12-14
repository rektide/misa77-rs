import { readFile } from "node:fs/promises";
import { initWithLoader } from "./core.js";

export {
  Decoder,
  Encoder,
  Misa77Error,
  compress,
  decompress,
  inspect,
} from "./core.js";

/**
 * Initialize the `misa77` WebAssembly module in Node.js (idempotent).
 *
 * When called with no arguments, reads `dist/misa77_wasm_bg.wasm` from disk.
 * Pass a `URL`, `Response`, `BufferSource`, or `WebAssembly.Module` to override.
 *
 * @param {RequestInfo | URL | Response | BufferSource | WebAssembly.Module} [input]
 * @returns {Promise<void>}
 */
export function init(input) {
  return initWithLoader(
    () => readFile(new URL("../dist/misa77_wasm_bg.wasm", import.meta.url)),
    input,
  );
}
