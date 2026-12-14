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
 * Initialize the `misa77` WebAssembly module (idempotent).
 *
 * When called with no arguments in browsers, bundlers (Vite/Webpack/esbuild),
 * Deno, or Bun, loads `misa77_wasm_bg.wasm` relative to `import.meta.url`.
 * Pass a `URL`, `Response`, `BufferSource`, or `WebAssembly.Module` for custom
 * hosts such as Cloudflare Workers.
 *
 * @param {RequestInfo | URL | Response | BufferSource | WebAssembly.Module} [input]
 * @returns {Promise<void>}
 */
export function init(input) {
  return initWithLoader(async () => undefined, input);
}
