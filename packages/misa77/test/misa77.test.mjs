import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";
import test from "node:test";

import {
  Decoder,
  Encoder,
  Misa77Error,
  compress,
  decompress,
  init,
  inspect,
} from "../src/node.js";

const ALL_LEVELS = [1, 2, 3, 4, 5, 6, 11, 12, 13];

function makeSample(len) {
  const out = new Uint8Array(len);
  const phrase = new TextEncoder().encode("misa77-wasm-simd128-roundtrip-fixture!");
  for (let i = 0; i < len; i++) {
    out[i] = phrase[i % phrase.length] ^ ((i >> 8) & 0xff);
  }
  return out;
}

test("errors cleanly before init()", () => {
  assert.throws(
    () => compress(new Uint8Array([1, 2, 3])),
    (err) => err instanceof Misa77Error && err.code === "NOT_INITIALIZED",
  );
});

test("init() is idempotent and concurrency-safe", async () => {
  await Promise.all([init(), init()]);
  await init();
});

test("round-trips all 9 levels in raw mode and MSA7 container mode", () => {
  const sample = makeSample(16_384);
  for (const level of ALL_LEVELS) {
    const raw = compress(sample, { level });
    const rawInfo = inspect(raw);
    assert.equal(rawInfo.uncompressedLen, sample.length);
    assert.equal(rawInfo.container, null);
    assert.equal(rawInfo.isSmall, false);
    assert.deepEqual(decompress(raw), sample);

    const cont = compress(sample, { level, header: "msa7" });
    assert.equal(new TextDecoder().decode(cont.subarray(0, 4)), "MSA7");
    const contInfo = inspect(cont, { header: "msa7" });
    assert.equal(contInfo.uncompressedLen, sample.length);
    assert.ok(contInfo.container !== null);
    assert.equal(contInfo.container.flags, 0);
    assert.deepEqual(decompress(cont, { header: "msa7" }), sample);
  }
});

test("falsy header values all select raw (no container header) mode", () => {
  const sample = makeSample(2048);
  const expected = compress(sample, { level: 3 });

  for (const falsy of [false, null, undefined, "", 0, "raw", "none"]) {
    const encoded = compress(sample, { level: 3, header: falsy });
    assert.deepEqual(encoded, expected);
    assert.deepEqual(decompress(encoded, { header: falsy }), sample);
    assert.equal(inspect(encoded, { header: falsy }).container, null);
  }

  for (const truthy of ["msa7", "MSA7", "container", true]) {
    const encoded = compress(sample, { level: 3, header: truthy });
    assert.equal(new TextDecoder().decode(encoded.subarray(0, 4)), "MSA7");
    assert.deepEqual(decompress(encoded, { header: truthy }), sample);
    assert.equal(inspect(encoded, { header: truthy }).container?.version, 1);
  }

  assert.throws(
    () => compress(sample, { header: "gzip" }),
    (err) => err instanceof Misa77Error && err.code === "INVALID_OPTION",
  );
});

test("edge sizes including empty input and small-mode payloads", () => {
  for (const len of [0, 1, 31, 32, 33, 128, 129, 256]) {
    const data = makeSample(len);
    for (const level of [3, 6, 11]) {
      const raw = compress(data, { level });
      assert.deepEqual(decompress(raw), data);
      const cont = compress(data, { level, header: "msa7" });
      assert.deepEqual(decompress(cont, { header: "msa7" }), data);
    }
  }
});

test("reusable Encoder and Decoder handles support defaults, overrides, and disposal", () => {
  const sample = makeSample(8192);
  const encoder = new Encoder({ level: 3, header: "msa7" });
  const decoder = new Decoder({ header: "msa7" });
  try {
    assert.equal(encoder.level, 3);
    assert.equal(encoder.header, "msa7");
    assert.equal(decoder.header, "msa7");

    const cont = encoder.compress(sample);
    assert.deepEqual(decoder.decompress(cont), sample);

    // Explicit falsy override disables container header for a single call
    const raw = encoder.compress(sample, { header: false });
    assert.deepEqual(decoder.decompress(raw, { header: null }), sample);

    // Mutating level/header on reusable handle
    encoder.setLevel(11);
    encoder.setHeader(false);
    assert.equal(encoder.level, 11);
    assert.equal(encoder.header, null);
    const rawEntropy = encoder.compress(sample);
    assert.equal(inspect(rawEntropy).format, "entropy");
    assert.deepEqual(decoder.decompress(rawEntropy, { header: false }), sample);
  } finally {
    encoder.free();
    decoder.free();
  }

  assert.throws(
    () => encoder.compress(sample),
    (err) => err instanceof Misa77Error && err.code === "DISPOSED",
  );
  assert.throws(
    () => decoder.decompress(new Uint8Array(8)),
    (err) => err instanceof Misa77Error && err.code === "DISPOSED",
  );
});

test("enforces maxOutputSize and surfaces typed Misa77Error codes", () => {
  const sample = makeSample(4096);
  const raw = compress(sample, { level: 3 });

  assert.throws(
    () => decompress(raw, { maxOutputSize: 1024 }),
    (err) => err instanceof Misa77Error && err.code === "OUTPUT_LIMIT_EXCEEDED",
  );

  // Passing a raw stream when expecting MSA7 container fails with INVALID_MAGIC
  assert.throws(
    () => decompress(raw, { header: "msa7" }),
    (err) => err instanceof Misa77Error && err.code === "INVALID_MAGIC",
  );

  assert.throws(
    () => compress(sample, { level: 99 }),
    (err) => err instanceof Misa77Error && err.code === "INVALID_LEVEL",
  );

  // Corrupted Light stream (reverse literal stream shifted by extra byte) -> CORRUPT
  const corruptLight = new Uint8Array(raw.length + 1);
  corruptLight.set(raw);
  assert.throws(
    () => decompress(corruptLight),
    (err) => err instanceof Misa77Error && err.code === "CORRUPT",
  );

  // Trailing bytes past a Heavy (L6) stream are strictly rejected -> TRAILING_INPUT
  const heavy = compress(sample, { level: 6 });
  const withTrailing = new Uint8Array(heavy.length + 1);
  withTrailing.set(heavy);
  assert.throws(
    () => decompress(withTrailing),
    (err) => err instanceof Misa77Error && err.code === "TRAILING_INPUT",
  );
});

test("browser entry point works when initialized with raw WASM bytes", async () => {
  const browser = await import("../src/index.js");
  const wasmBytes = await readFile(new URL("../dist/misa77_wasm_bg.wasm", import.meta.url));
  await browser.init(wasmBytes);
  const sample = makeSample(1024);
  const cont = browser.compress(sample, { level: 6, header: "msa7" });
  assert.deepEqual(browser.decompress(cont, { header: "msa7" }), sample);
});
