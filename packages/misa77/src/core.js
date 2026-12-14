import initWasm, {
  WasmDecoder,
  WasmEncoder,
  compressRawOrContainer,
  decompressRawOrContainer,
  inspectRawOrContainer,
} from "../dist/misa77_wasm.js";

const DISPOSE = Symbol.dispose ?? Symbol.for("Symbol.dispose");

let initialized = false;
let initPromise = null;

/**
 * Structured error thrown by `misa77` codec operations and option validation.
 */
export class Misa77Error extends Error {
  /**
   * @param {string} code
   * @param {string} message
   */
  constructor(code, message) {
    super(message);
    this.name = "Misa77Error";
    this.code = code;
  }
}

/**
 * Normalize a user-supplied `header` option into a boolean:
 * - Falsy (`false`, `null`, `undefined`, `""`, `0`) or `"raw"` / `"none"` -> `false` (no container header)
 * - `true`, `"msa7"`, `"container"` -> `true` (6-byte `.misa77` / `MSA7` container header)
 *
 * @param {unknown} header
 * @returns {boolean}
 */
function normalizeHeader(header) {
  if (!header) {
    return false;
  }
  if (header === true) {
    return true;
  }
  if (typeof header === "string") {
    const lower = header.toLowerCase();
    if (lower === "msa7" || lower === "container") {
      return true;
    }
    if (lower === "raw" || lower === "none") {
      return false;
    }
  }
  throw new Misa77Error(
    "INVALID_OPTION",
    `unsupported header option: ${String(header)} (expected "msa7", "container", true, or a falsy/"raw"/"none" value)`,
  );
}

/**
 * @param {unknown} level
 * @returns {number}
 */
function normalizeLevel(level) {
  if (level === undefined) {
    return 3;
  }
  if (typeof level !== "number" || !Number.isInteger(level)) {
    throw new Misa77Error(
      "INVALID_LEVEL",
      `invalid compression level: ${String(level)} (expected 1-6 or 11-13)`,
    );
  }
  return level;
}

/**
 * @param {unknown} maxOutputSize
 * @returns {number | undefined}
 */
function normalizeMaxOutputSize(maxOutputSize) {
  if (maxOutputSize === undefined || maxOutputSize === null) {
    return undefined;
  }
  if (
    typeof maxOutputSize !== "number" ||
    !Number.isSafeInteger(maxOutputSize) ||
    maxOutputSize < 0
  ) {
    throw new Misa77Error(
      "INVALID_OPTION",
      `maxOutputSize must be a non-negative safe integer, got: ${String(maxOutputSize)}`,
    );
  }
  return maxOutputSize;
}

/**
 * @param {unknown} input
 * @returns {Uint8Array}
 */
function ensureBytes(input) {
  if (input instanceof Uint8Array) {
    return input;
  }
  if (ArrayBuffer.isView(input)) {
    return new Uint8Array(input.buffer, input.byteOffset, input.byteLength);
  }
  if (input instanceof ArrayBuffer) {
    return new Uint8Array(input);
  }
  throw new Misa77Error("INVALID_OPTION", "input must be a Uint8Array or ArrayBuffer");
}

function ensureInitialized() {
  if (!initialized) {
    throw new Misa77Error(
      "NOT_INITIALIZED",
      "misa77 WASM module is not initialized; call `await init()` first",
    );
  }
}

/**
 * Convert a `CODE\nmessage` string thrown by `misa77-wasm` into a `Misa77Error`.
 *
 * @param {unknown} err
 * @returns {never}
 */
function rethrowWasmError(err) {
  if (err instanceof Misa77Error) {
    throw err;
  }
  if (typeof err === "string") {
    const nl = err.indexOf("\n");
    if (nl > 0) {
      throw new Misa77Error(err.slice(0, nl), err.slice(nl + 1));
    }
    throw new Misa77Error("UNKNOWN", err);
  }
  throw err;
}

/**
 * Shared idempotent initializer used by browser (`index.js`) and Node (`node.js`) entries.
 *
 * @param {() => Promise<unknown>} defaultLoader
 * @param {unknown} [input]
 * @returns {Promise<void>}
 */
export function initWithLoader(defaultLoader, input) {
  if (initialized) {
    return Promise.resolve();
  }
  if (!initPromise) {
    initPromise = (async () => {
      const moduleOrPath = input !== undefined ? input : await defaultLoader();
      if (moduleOrPath !== undefined) {
        await initWasm({ module_or_path: moduleOrPath });
      } else {
        await initWasm();
      }
      initialized = true;
    })().catch((err) => {
      initPromise = null;
      throw err;
    });
  }
  return initPromise;
}

/**
 * Compress bytes into a raw `misa77` stream (default) or an `MSA7` `.misa77` container.
 *
 * @param {Uint8Array | ArrayBuffer | ArrayBufferView} input
 * @param {{ level?: number, header?: unknown }} [options]
 * @returns {Uint8Array}
 */
export function compress(input, options) {
  ensureInitialized();
  const bytes = ensureBytes(input);
  const level = normalizeLevel(options?.level);
  const container = normalizeHeader(options?.header);
  try {
    return compressRawOrContainer(bytes, level, container);
  } catch (err) {
    rethrowWasmError(err);
  }
}

/**
 * Decompress a raw `misa77` stream (default) or an `MSA7` `.misa77` container.
 *
 * @param {Uint8Array | ArrayBuffer | ArrayBufferView} input
 * @param {{ header?: unknown, maxOutputSize?: number }} [options]
 * @returns {Uint8Array}
 */
export function decompress(input, options) {
  ensureInitialized();
  const bytes = ensureBytes(input);
  const container = normalizeHeader(options?.header);
  const maxOutputSize = normalizeMaxOutputSize(options?.maxOutputSize);
  try {
    return decompressRawOrContainer(bytes, container, maxOutputSize);
  } catch (err) {
    rethrowWasmError(err);
  }
}

/**
 * Inspect stream metadata (and container metadata when `header` is `"msa7"` / truthy)
 * without decoding the payload.
 *
 * @param {Uint8Array | ArrayBuffer | ArrayBufferView} input
 * @param {{ header?: unknown }} [options]
 */
export function inspect(input, options) {
  ensureInitialized();
  const bytes = ensureBytes(input);
  const container = normalizeHeader(options?.header);
  let raw;
  try {
    raw = inspectRawOrContainer(bytes, container);
  } catch (err) {
    rethrowWasmError(err);
  }
  try {
    const flags = raw.formatFlags;
    /** @type {"light" | "heavy" | "entropy"} */
    let format;
    /** @type {"A" | "S" | undefined} */
    let codebook;
    if (flags === 0x00) {
      format = "light";
    } else if (flags === 0x01) {
      format = "heavy";
      codebook = "A";
    } else if (flags === 0x05) {
      format = "heavy";
      codebook = "S";
    } else if (flags === 0x02) {
      format = "entropy";
    } else {
      throw new Misa77Error("INVALID_FLAGS", `invalid stream flags: 0x${flags.toString(16)}`);
    }

    const result = {
      uncompressedLen: raw.uncompressedLen,
      format,
      ...(codebook !== undefined ? { codebook } : {}),
      isSmall: raw.isSmall,
      container: raw.hasContainer
        ? { version: raw.containerVersion, flags: raw.containerFlags }
        : null,
    };
    return result;
  } finally {
    raw.free();
  }
}

/**
 * Reusable encoder workspace retaining hash tables and scratch buffers across calls.
 */
export class Encoder {
  /** @type {WasmEncoder | null} */
  #inner;
  /** @type {boolean} */
  #container;

  /**
   * @param {{ level?: number, header?: unknown }} [options]
   */
  constructor(options) {
    ensureInitialized();
    const level = normalizeLevel(options?.level);
    this.#container = normalizeHeader(options?.header);
    try {
      this.#inner = new WasmEncoder(level);
    } catch (err) {
      rethrowWasmError(err);
    }
  }

  #assertOpen() {
    if (!this.#inner) {
      throw new Misa77Error("DISPOSED", "Encoder has been freed");
    }
    return this.#inner;
  }

  get level() {
    return this.#assertOpen().level;
  }

  /** @param {number} level */
  setLevel(level) {
    const inner = this.#assertOpen();
    const normalized = normalizeLevel(level);
    try {
      inner.setLevel(normalized);
    } catch (err) {
      rethrowWasmError(err);
    }
  }

  get header() {
    this.#assertOpen();
    return this.#container ? "msa7" : null;
  }

  /** @param {unknown} header */
  setHeader(header) {
    this.#assertOpen();
    this.#container = normalizeHeader(header);
  }

  /**
   * @param {Uint8Array | ArrayBuffer | ArrayBufferView} input
   * @param {{ header?: unknown }} [options]
   * @returns {Uint8Array}
   */
  compress(input, options) {
    const inner = this.#assertOpen();
    const bytes = ensureBytes(input);
    const container =
      options && Object.prototype.hasOwnProperty.call(options, "header")
        ? normalizeHeader(options.header)
        : this.#container;
    try {
      return inner.compress(bytes, container);
    } catch (err) {
      rethrowWasmError(err);
    }
  }

  free() {
    if (this.#inner) {
      this.#inner.free();
      this.#inner = null;
    }
  }

  [DISPOSE]() {
    this.free();
  }
}

/**
 * Reusable decoder workspace retaining Entropy scratch buffers across calls.
 */
export class Decoder {
  /** @type {WasmDecoder | null} */
  #inner;
  /** @type {boolean} */
  #container;
  /** @type {number | undefined} */
  #maxOutputSize;

  /**
   * @param {{ header?: unknown, maxOutputSize?: number }} [options]
   */
  constructor(options) {
    ensureInitialized();
    this.#container = normalizeHeader(options?.header);
    this.#maxOutputSize = normalizeMaxOutputSize(options?.maxOutputSize);
    this.#inner = new WasmDecoder();
  }

  #assertOpen() {
    if (!this.#inner) {
      throw new Misa77Error("DISPOSED", "Decoder has been freed");
    }
    return this.#inner;
  }

  get header() {
    this.#assertOpen();
    return this.#container ? "msa7" : null;
  }

  /** @param {unknown} header */
  setHeader(header) {
    this.#assertOpen();
    this.#container = normalizeHeader(header);
  }

  /**
   * @param {Uint8Array | ArrayBuffer | ArrayBufferView} input
   * @param {{ header?: unknown, maxOutputSize?: number }} [options]
   * @returns {Uint8Array}
   */
  decompress(input, options) {
    const inner = this.#assertOpen();
    const bytes = ensureBytes(input);
    const container =
      options && Object.prototype.hasOwnProperty.call(options, "header")
        ? normalizeHeader(options.header)
        : this.#container;
    const maxOutputSize =
      options && Object.prototype.hasOwnProperty.call(options, "maxOutputSize")
        ? normalizeMaxOutputSize(options.maxOutputSize)
        : this.#maxOutputSize;
    try {
      return inner.decompress(bytes, container, maxOutputSize);
    } catch (err) {
      rethrowWasmError(err);
    }
  }

  free() {
    if (this.#inner) {
      this.#inner.free();
      this.#inner = null;
    }
  }

  [DISPOSE]() {
    this.free();
  }
}
