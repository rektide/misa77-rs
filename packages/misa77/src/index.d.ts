export type InitInput =
  | RequestInfo
  | URL
  | Response
  | BufferSource
  | WebAssembly.Module;

/** Public `misa77` 0.9.0 compression levels: 1-5 Light, 6 Heavy, 11-13 Entropy. */
export type Level = 1 | 2 | 3 | 4 | 5 | 6 | 11 | 12 | 13;

/**
 * Container header framing to emit on compress or expect on decompress/inspect.
 *
 * - `"msa7"` / `"container"` / `true`: 6-byte `.misa77` (`MSA7`) CLI container header.
 * - Any falsy value (`false`, `null`, `undefined`, `""`, `0`) or `"raw"` / `"none"`:
 *   no container header (raw `misa77` library stream).
 */
export type HeaderFormat =
  | "msa7"
  | "MSA7"
  | "container"
  | "raw"
  | "none"
  | boolean
  | null
  | undefined
  | ""
  | 0;

/** Normalized header framing returned by `Encoder.header` / `Decoder.header`. */
export type NormalizedHeader = "msa7" | null;

export interface HeaderOptions {
  /**
   * Container header framing to emit or expect.
   * Omitted or any falsy value (`false`, `null`, `""`, `0`) means raw stream (no container header).
   */
  header?: HeaderFormat;
}

export interface CompressOptions extends HeaderOptions {
  /** Compression level (1-5 Light, 6 Heavy, 11-13 Entropy). Default: `3`. */
  level?: Level;
}

export interface DecompressOptions extends HeaderOptions {
  /** Pre-allocation safety cap on declared uncompressed output bytes. */
  maxOutputSize?: number;
}

export interface ContainerHeaderInfo {
  /** Container version byte (`1` = Light, `3` = Heavy, `4` = Entropy). */
  version: 1 | 3 | 4;
  /** Reserved container flags byte (`0` in misa77 0.9.0). */
  flags: number;
}

export interface StreamInfo {
  /** Declared uncompressed length in bytes (lossless JS integer; `MAX_SRC_SIZE = 10^15 < 2^53`). */
  uncompressedLen: number;
  /** Wire format encoded in the 8-byte stream header. */
  format: "light" | "heavy" | "entropy";
  /** Heavy codebook (`"A"` or `"S"`), present when `format === "heavy"`. */
  codebook?: "A" | "S";
  /** True when the stream uses small (raw payload) mode. */
  isSmall: boolean;
  /** Parsed `.misa77` (`MSA7`) container header when inspected with a container `header`, else `null`. */
  container: ContainerHeaderInfo | null;
}

export type Misa77ErrorCode =
  | "NOT_INITIALIZED"
  | "DISPOSED"
  | "INVALID_OPTION"
  | "INPUT_TOO_SHORT"
  | "INVALID_MAGIC"
  | "UNSUPPORTED_CONTAINER_VERSION"
  | "INVALID_CONTAINER_FLAGS"
  | "CONTAINER_FORMAT_MISMATCH"
  | "INVALID_FLAGS"
  | "INVALID_ENTROPY_TRAILER"
  | "UNCOMPRESSED_SIZE_TOO_LARGE"
  | "OUTPUT_LIMIT_EXCEEDED"
  | "BLOCK_TOO_LARGE"
  | "OUTPUT_BUFFER_TOO_SMALL"
  | "TRAILING_INPUT"
  | "INVALID_LEVEL"
  | "UNSUPPORTED_LEVEL"
  | "SOURCE_TOO_LARGE"
  | "UNSUPPORTED_FORMAT"
  | "CORRUPT"
  | "UNKNOWN";

export class Misa77Error extends Error {
  readonly code: Misa77ErrorCode;
  constructor(code: Misa77ErrorCode, message: string);
}

/**
 * Initialize the `misa77` WebAssembly module. Safe to call multiple times.
 */
export function init(input?: InitInput): Promise<void>;

/**
 * Compress bytes into a raw stream (default / falsy `header`) or `.misa77` (`MSA7`) container.
 */
export function compress(
  input: Uint8Array | ArrayBuffer | ArrayBufferView,
  options?: CompressOptions,
): Uint8Array;

/**
 * Decompress a raw stream (default / falsy `header`) or `.misa77` (`MSA7`) container.
 */
export function decompress(
  input: Uint8Array | ArrayBuffer | ArrayBufferView,
  options?: DecompressOptions,
): Uint8Array;

/**
 * Inspect stream (and optional `MSA7` container) metadata without decoding the payload.
 */
export function inspect(
  input: Uint8Array | ArrayBuffer | ArrayBufferView,
  options?: HeaderOptions,
): StreamInfo;

/**
 * Reusable encoder workspace retaining hash tables and scratch buffers across calls.
 */
export class Encoder {
  constructor(options?: CompressOptions);
  readonly level: Level;
  setLevel(level: Level): void;
  readonly header: NormalizedHeader;
  setHeader(header: HeaderFormat): void;
  compress(
    input: Uint8Array | ArrayBuffer | ArrayBufferView,
    options?: HeaderOptions,
  ): Uint8Array;
  free(): void;
  [Symbol.dispose](): void;
}

/**
 * Reusable decoder workspace retaining Entropy scratch buffers across calls.
 */
export class Decoder {
  constructor(options?: DecompressOptions);
  readonly header: NormalizedHeader;
  setHeader(header: HeaderFormat): void;
  decompress(
    input: Uint8Array | ArrayBuffer | ArrayBufferView,
    options?: DecompressOptions,
  ): Uint8Array;
  free(): void;
  [Symbol.dispose](): void;
}
