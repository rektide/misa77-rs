---
type: Guide
title: Publishing the misa77 Rust crates
description: Prepare a lockstep release with rolling-plz and publish the codec and CLI locally with Cargo.
resource: /PUBLISHING.md
status: draft
updated: { at: 2026-12-12, by: "model:openai/gpt-6.2-sol" }
sources:
  - { resource: "opencode://ses_d962d983effeLHPYLPO2S4eK1S", title: "Integrated the registry release of rolling-plz and checked the crates.io names" }
  - { resource: /rolling-plz.toml, title: "Release package selection and lockstep version group" }
  - { resource: "https://crates.io/crates/misa77/0.1.0", title: "Existing crates.io release under the codec's intended name" }
---

# Publishing the misa77 Rust crates

**First publish is blocked on the codec name.** [`misa77@0.1.0` on
crates.io](https://crates.io/crates/misa77/0.1.0) is from
[`imazen/misa77`](https://github.com/imazen/misa77). A first release of this
project at `0.1.0` needs an available codec name. Update the Cargo package and
dependency declarations, [rolling-plz.toml](rolling-plz.toml), and the package
arguments below when the name is settled. Check the final names against the
registry from the checkout with `cargo info --registry crates-io <name>`.

## Prepare the release

```sh
cargo install --locked rolling-plz --version '=0.1.0'
rolling-plz --version
```

Work from the clean, committed Git revision you intend to publish. Both public
crates already inherit `0.1.0` from the workspace, so the first release needs
no version update. For later releases, run `rolling-plz update` locally, review
the versions, codec dependency, lockfile, and changelogs with `jj diff --git`,
then commit the changes. `xtask` is private and excluded from publication.

## Verify and publish

Use explicit package names. Cargo can dry-run both crates together, building
the CLI against the packaged codec:

```sh
cargo publish --registry crates-io --dry-run --locked -p misa77 -p misa77-cli
```

After the dry run passes, authenticate with `cargo login` if needed. The
crates.io token needs `publish-new` for new crates and `publish-update` for
subsequent versions. Publish the same revision:

```sh
cargo publish --registry crates-io --locked -p misa77 -p misa77-cli
```

Cargo uploads the codec first. If only the codec succeeds, wait until that
version is visible in the crates.io index and retry with only `-p misa77-cli`.
This local flow leaves release tags and pushes to the operator.
