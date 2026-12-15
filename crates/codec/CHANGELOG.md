# Changelog

All notable changes to `misa77-rs` will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.2.0] - 2026-12-14

### Added

- WebAssembly (`wasm32-unknown-unknown`, `+simd128`) bindings and ecosystem packaging alongside the Rust workspace: `misa77` npm package (`packages/misa77`) and zero-import `rektide:misa77` WIT component (`crates/component`), plus local `cargo xtask wasm` and `cargo xtask release` workflows.

## [0.1.0] - 2026-12-12

### Added

- Initial pure safe Rust (`#![forbid(unsafe_code)]`, `#![no_std]`) implementation of `misa77` 0.9.0 covering Light (L1–L5), Heavy (L6, Codebooks A & S), Entropy (L11–L13), `.misa77` (`MSA7`) container framing, streaming Heavy/Entropy decoders, and optional `fearless_simd` acceleration.
