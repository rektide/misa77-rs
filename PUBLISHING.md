---
type: Guide
title: Publishing misa77 (Rust crates, npm WASM, and WIT Component)
description: Prepare a lockstep release with rolling-plz and publish the Rust crates, npm misa77 package, and rektide:misa77 WIT component locally.
resource: /PUBLISHING.md
status: draft
updated: { at: 2026-12-12, by: "model:google/gemini-4-neon" }
sources:
  - { resource: "opencode://ses_d962d983effeLHPYLPO2S4eK1S", title: "Integrated the registry release of rolling-plz and verified the misa77-rs and misa77-cli release configuration" }
  - { resource: /rolling-plz.toml, title: "Release package selection and lockstep version group" }
  - { resource: /xtask/src/wasm.rs, title: "Local WASM npm and WIT component build and verification pipeline" }
  - { resource: /mise.toml, title: "mise tool declaration for wkg" }
---

# Publishing misa77

Release `misa77-rs` (codec), `misa77-cli` (CLI), the `misa77` npm package
(`packages/misa77`), and the `rektide:misa77` WIT component in lockstep from a
local checkout.

## 1. Prepare the release version

```sh
cargo install --locked rolling-plz --version '=0.1.0'
rolling-plz --version
```

Work from the clean, committed Git revision you intend to publish. Both public
Rust crates already inherit `0.1.0` from the workspace, so the first release
needs no version update. For later releases:

1. Run `rolling-plz update` locally to bump the Cargo workspace crates and
   changelogs (`crates/wasm`, `crates/component`, and `xtask` have
   `publish = false` and are excluded from crates.io).
2. Sync `packages/misa77/package.json` and `crates/component/wit/world.wit` to
   the new workspace version:
   ```sh
   cargo xtask wasm build --sync-version
   ```
3. Review the diff (`jj diff --git` or `git diff`) and commit the version bump.

## 2. Publish the Rust crates (`crates.io`)

Use explicit package names. Cargo can dry-run both crates together, building
the CLI against the packaged codec:

```sh
cargo publish --registry crates-io --dry-run --locked -p misa77-rs -p misa77-cli
```

After the dry run passes, authenticate with `cargo login` if needed. The
crates.io token needs `publish-new` for new crates and `publish-update` for
subsequent versions. Publish the same revision:

```sh
cargo publish --registry crates-io --locked -p misa77-rs -p misa77-cli
```

Cargo uploads the codec first. If only the codec succeeds, wait until that
version is visible in the crates.io index and retry with only `-p misa77-cli`.

## 3. Build and verify the WASM artifacts (`+simd128`)

Requirements on `PATH`: `wasm32-unknown-unknown` rustup target, `wasm-bindgen`
(matching `Cargo.lock`), `wasm-opt`, `wasm-tools`, `jco`, and `node`.

```sh
cargo xtask wasm test
```

This builds and verifies both artifacts locally (neither is committed to Git):
- `packages/misa77/dist/misa77_wasm.{js,_bg.wasm}` — `wasm-bindgen --target web`
  + `wasm-opt -O3` bundle tested via `node --test`.
- `target/wasm-dist/misa77-component.wasm` — zero-import `rektide:misa77` WIT
  component with embedded OCI metadata, validated via `wasm-tools` and
  end-to-end tested via `jco transpile` + `node`.

## 4. Publish the `misa77` npm package

Inspect the tarball contents before publishing (verifying `dist/` is included
and `test/` is excluded):

```sh
(cd packages/misa77 && npm pack --dry-run)
```

Authenticate (`npm login`) and publish from `packages/misa77`:

```sh
(cd packages/misa77 && npm publish --access public)
```

## 5. Publish the `rektide:misa77` WIT component (`ghcr.io` and `wa.dev`)

Install `wkg` via [mise.toml](mise.toml):

```sh
mise install
wkg --version
```

### GitHub Packages (`ghcr.io`)

Authenticate with a GitHub PAT having `write:packages`:

```sh
echo "$CR_PAT" | docker login ghcr.io -u rektide --password-stdin
```

Push the validated component (replace `0.1.0` with the release version):

```sh
wkg oci push ghcr.io/rektide/misa77:0.1.0 target/wasm-dist/misa77-component.wasm
```

After the first push, mark the `misa77` package public in GitHub Packages
settings (and link it to `rektide/misa77-rs`) if you want anonymous pulls.

### `wa.dev` (WebAssembly component registry)

Once you have a `wa.dev` account linked to the `rektide` namespace:

1. One-time registry setup:
   ```sh
   wkg config --default-registry wa.dev
   wkg config --edit
   ```
   (Configure your `wa.dev` credentials/key per `wa.dev` onboarding.)
2. Publish the same built component:
   ```sh
   wkg publish target/wasm-dist/misa77-component.wasm --package rektide:misa77@0.1.0
   ```

This local flow leaves release tags, GitHub Releases, and pushes to the operator.
