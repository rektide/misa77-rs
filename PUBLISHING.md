---
type: Guide
title: Publishing misa77 (Rust crates, npm WASM, and WIT Component)
description: Prepare a lockstep release with rolling-plz and cargo xtask release, then publish the Rust crates, GitHub Releases, npm misa77 package, and rektide:misa77 WIT component locally.
resource: /PUBLISHING.md
status: draft
updated: { at: 2026-12-14, by: "model:google/gemini" }
sources:
  - { resource: "opencode://ses_d962d983effeLHPYLPO2S4eK1S", title: "Integrated the registry release of rolling-plz and verified the misa77-rs and misa77-cli release configuration" }
  - { resource: "agy://753d3bca-da34-44c6-bb0d-73f3031e51fd", title: "Ported zxcide's rolling-plz xtask release workflow and changelog parsers into misa77-rs" }
  - { resource: /rolling-plz.toml, title: "Release package selection, lockstep version group, and changelog commit parsers" }
  - { resource: /xtask/src/release.rs, title: "Local rolling-plz release check, prepare, and publish automation" }
  - { resource: /xtask/src/wasm.rs, title: "Local WASM npm and WIT component build and verification pipeline" }
  - { resource: /mise.toml, title: "mise tool declaration for wkg" }
---

# Publishing misa77

Release `misa77-rs` (codec), `misa77-cli` (CLI), the `misa77` npm package
(`packages/misa77`), and the `rektide:misa77` WIT component in lockstep from a
local checkout using `cargo xtask release` (backed by
[`rolling-plz`](https://crates.io/crates/rolling-plz) and
[rolling-plz.toml](rolling-plz.toml)).

`crates/wasm`, `crates/component`, and `xtask` have `publish = false` and are
excluded from crates.io while sharing `[workspace.package].version`.

## Prerequisites

```sh
cargo install --locked rolling-plz
rolling-plz --version
```

For `cargo xtask release publish`, authenticate both Cargo (`cargo login` with
`publish-new` / `publish-update`) and GitHub (`gh auth login`, or set
`GIT_TOKEN` / `GITHUB_TOKEN`).

## 1. Prepare the release version and changelogs

Work from a clean, committed revision:

```sh
cargo xtask release prepare
```

This runs `rolling-plz update` to bump the lockstep Cargo crates (`misa77-rs`
and `misa77-cli`) and update `crates/*/CHANGELOG.md`, then automatically syncs
`packages/misa77/package.json` and `crates/component/wit/world.wit` to the new
workspace version (matching `cargo xtask wasm build --sync-version`) and prints
a categorized summary of modified files.

When workspace-level deliverables (such as the npm WASM package or WIT
component) warrant an explicit lockstep minor/major bump even if `crates/codec`
and `crates/cli` had no crate-local diffs since the last release, pass
`--version`:

```sh
cargo xtask release prepare --version 0.2.0
```

This invokes `rolling-plz set-version 0.2.0`, updates the `[workspace.dependencies]`
`misa77` version pin (`=0.2.0`), refreshes `Cargo.lock` with
`cargo update --workspace`, and syncs `packages/misa77/package.json` and
`crates/component/wit/world.wit`.

Review the diff (`jj diff --git` or `git diff`), hand-edit
`crates/*/CHANGELOG.md` as needed, and commit changelogs separately from the
version bump:

```sh
jj commit crates/*/CHANGELOG.md -m "Update changelogs for 0.2.0"
jj commit -m "Prepare 0.2.0 release"
```

## 2. Verify Rust crates and WASM artifacts

Run the full local pre-release gate (lockstep version parity across Cargo, npm,
and WIT; Clippy `--all-targets --all-features`; strict `rustdoc::all`;
`#![no_std]` feature tiers; release nextest/cargo tests + doctests; and
`cargo publish --registry crates-io --dry-run --locked -p misa77-rs -p misa77-cli`):

```sh
cargo xtask release check
```

Pass `--offline` to skip the networked crates.io dry-run, `--check-fmt` to also
enforce `cargo fmt --all --check`, or `--with-wasm` to run `cargo xtask wasm test`
in the same pass.

## 3. Push `main` and publish Rust crates + GitHub Releases

Push `main` first (`cargo xtask release publish` refuses to publish if `HEAD`
does not match `origin/main`):

```sh
jj bookmark set main -r @- && jj git push --bookmark main
cargo xtask release publish --dry-run   # optional dry-run
cargo xtask release publish
```

`cargo xtask release publish` resolves `GIT_TOKEN` from `GIT_TOKEN`,
`GITHUB_TOKEN`, or `gh auth token`, runs the pre-release check (unless
`--skip-checks` is passed), and invokes `rolling-plz release --forge github` to
publish `misa77-rs` and `misa77-cli` to crates.io, push crate tags, and create
GitHub Releases.

If only `misa77-rs` uploads before a transient failure, wait until that version
is visible in the crates.io index and retry `cargo xtask release publish` (or
`cargo publish --registry crates-io --locked -p misa77-cli`).

## 4. Build and verify the WASM artifacts (`+simd128`)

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

## 5. Publish the `misa77` npm package

Inspect the tarball contents before publishing (verifying `dist/` is included
and `test/` is excluded):

```sh
(cd packages/misa77 && npm pack --dry-run)
```

Authenticate (`npm login`) and publish from `packages/misa77`:

```sh
(cd packages/misa77 && npm publish --access public)
```

## 6. Publish the `rektide:misa77` WIT component (`ghcr.io` and `wa.dev`)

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

Push the validated component (replace `0.2.0` with the release version):

```sh
wkg oci push ghcr.io/rektide/misa77:0.2.0 target/wasm-dist/misa77-component.wasm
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
   wkg publish target/wasm-dist/misa77-component.wasm --package rektide:misa77@0.2.0
   ```
