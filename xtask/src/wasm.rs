//! Local WebAssembly build and verification pipeline for:
//! - `packages/misa77` (`crates/wasm`, `wasm-bindgen --target web`, `+simd128`)
//! - `target/wasm-dist/misa77-component.wasm` (`crates/component`, WIT `rektide:misa77`, `+simd128`)

use std::{
    fs,
    path::{Path, PathBuf},
};

use anyhow::{Context, Result, bail, ensure};
use clap::Subcommand;
use serde_json::Value;
use xshell::{Shell, cmd};

const WASM_TARGET: &str = "wasm32-unknown-unknown";
const WASM_PROFILE: &str = "wasm-release";
const SIMD128_RUSTFLAGS: &str = "-C target-feature=+simd128";
const COMPONENT_FILENAME: &str = "misa77-component.wasm";

#[derive(Subcommand)]
pub(crate) enum WasmAction {
    /// Build both the npm `misa77` WASM bundle and the `rektide:misa77` WIT component.
    Build {
        /// Skip running `wasm-opt` post-optimization.
        #[arg(long)]
        skip_opt: bool,
        /// Update `packages/misa77/package.json` and `crates/component/wit/world.wit` to match workspace version.
        #[arg(long)]
        sync_version: bool,
    },
    /// Build (unless --skip-build) and test both the npm package and the WIT component.
    Test {
        /// Reuse existing build outputs without rebuilding.
        #[arg(long)]
        skip_build: bool,
        /// Skip running `wasm-opt` when building.
        #[arg(long)]
        skip_opt: bool,
    },
}

pub(crate) fn run(
    sh: &Shell,
    workspace: &Path,
    target: &Path,
    meta: &Value,
    action: WasmAction,
) -> Result<()> {
    match action {
        WasmAction::Build {
            skip_opt,
            sync_version,
        } => {
            build(sh, workspace, target, meta, skip_opt, sync_version)?;
            Ok(())
        }
        WasmAction::Test {
            skip_build,
            skip_opt,
        } => {
            let component_path = if skip_build {
                target.join("wasm-dist").join(COMPONENT_FILENAME)
            } else {
                build(sh, workspace, target, meta, skip_opt, false)?
            };
            test_npm_package(sh, workspace)?;
            test_wit_component(sh, workspace, meta, &component_path)?;
            println!("All WASM npm + WIT component tests passed.");
            Ok(())
        }
    }
}

fn workspace_version(meta: &Value) -> Result<String> {
    let packages = meta["packages"]
        .as_array()
        .context("cargo metadata missing packages")?;
    for pkg in packages {
        if pkg["name"].as_str() == Some("misa77-rs") {
            return pkg["version"]
                .as_str()
                .map(ToOwned::to_owned)
                .context("misa77-rs missing version");
        }
    }
    bail!("misa77-rs package not found in cargo metadata")
}

pub(crate) fn check_or_sync_versions(workspace: &Path, version: &str, sync: bool) -> Result<()> {
    // 1. packages/misa77/package.json
    let pkg_json_path = workspace.join("packages/misa77/package.json");
    let pkg_json_text = fs::read_to_string(&pkg_json_path)
        .with_context(|| format!("failed reading {}", pkg_json_path.display()))?;
    let pkg_json: Value = serde_json::from_str(&pkg_json_text)?;
    let npm_version = pkg_json["version"]
        .as_str()
        .context("packages/misa77/package.json missing version")?
        .to_owned();
    if npm_version != version {
        if sync {
            let needle = format!("\"version\": \"{npm_version}\"");
            let replacement = format!("\"version\": \"{version}\"");
            ensure!(
                pkg_json_text.contains(&needle),
                "could not locate `{needle}` in {}",
                pkg_json_path.display()
            );
            let updated = pkg_json_text.replacen(&needle, &replacement, 1);
            fs::write(&pkg_json_path, updated)?;
            println!("Synced packages/misa77/package.json version: {npm_version} -> {version}");
        } else {
            bail!(
                "version mismatch: Cargo workspace is {version} but packages/misa77/package.json is {npm_version} (run `cargo xtask wasm build --sync-version`)"
            );
        }
    }

    // 2. crates/component/wit/world.wit
    let wit_path = workspace.join("crates/component/wit/world.wit");
    let wit_text = fs::read_to_string(&wit_path)
        .with_context(|| format!("failed reading {}", wit_path.display()))?;
    let expected_header = format!("package rektide:misa77@{version};");
    let first_line = wit_text.lines().next().unwrap_or("");
    if first_line != expected_header {
        if sync {
            ensure!(
                first_line.starts_with("package rektide:misa77@") && first_line.ends_with(';'),
                "unexpected first line in {}: {first_line}",
                wit_path.display()
            );
            let updated = wit_text.replacen(first_line, &expected_header, 1);
            fs::write(&wit_path, updated)?;
            println!("Synced crates/component/wit/world.wit header -> {expected_header}");
        } else {
            bail!(
                "version mismatch in {}: expected `{expected_header}`, found `{first_line}` (run `cargo xtask wasm build --sync-version`)",
                wit_path.display()
            );
        }
    }

    Ok(())
}

fn check_wasm_bindgen_cli_version(sh: &Shell, workspace: &Path) -> Result<()> {
    let lock_text = fs::read_to_string(workspace.join("Cargo.lock"))
        .context("Cargo.lock missing; run cargo build first")?;
    let mut locked_version: Option<String> = None;
    let mut in_wb_pkg = false;
    for line in lock_text.lines() {
        let trimmed = line.trim();
        if trimmed == "[[package]]" {
            in_wb_pkg = false;
        } else if trimmed == r#"name = "wasm-bindgen""# {
            in_wb_pkg = true;
        } else if in_wb_pkg && let Some(rest) = trimmed.strip_prefix("version = ") {
            locked_version = Some(rest.trim_matches('"').to_string());
            break;
        }
    }

    let cli_out = cmd!(sh, "wasm-bindgen --version")
        .read()
        .context("wasm-bindgen CLI not found on PATH (install with `cargo install --locked wasm-bindgen-cli`)")?;
    let cli_ver = cli_out.split_whitespace().nth(1).unwrap_or(cli_out.trim());

    if let Some(locked) = locked_version {
        ensure!(
            cli_ver == locked,
            "wasm-bindgen CLI version ({cli_ver}) does not match Cargo.lock ({locked}); install matching CLI with: cargo install --locked wasm-bindgen-cli --version '={locked}'"
        );
    }
    Ok(())
}

fn run_wasm_opt(sh: &Shell, wasm_path: &Path) -> Result<()> {
    let tmp = wasm_path.with_extension("opt.wasm");
    cmd!(
        sh,
        "wasm-opt -O3 --enable-simd --enable-bulk-memory --enable-sign-ext --enable-mutable-globals --enable-nontrapping-float-to-int --strip-debug {wasm_path} -o {tmp}"
    )
    .run()
    .context("wasm-opt failed (pass --skip-opt to bypass)")?;
    fs::rename(&tmp, wasm_path)?;
    Ok(())
}

fn build(
    sh: &Shell,
    workspace: &Path,
    target: &Path,
    meta: &Value,
    skip_opt: bool,
    sync_version: bool,
) -> Result<PathBuf> {
    let version = workspace_version(meta)?;
    check_or_sync_versions(workspace, &version, sync_version)?;

    let combined_rustflags = match std::env::var("RUSTFLAGS") {
        Ok(existing) if !existing.trim().is_empty() => format!("{existing} {SIMD128_RUSTFLAGS}"),
        _ => SIMD128_RUSTFLAGS.to_string(),
    };

    // 1. Compile both crates for wasm32-unknown-unknown (+simd128) in one invocation to share cache.
    println!("Building misa77-wasm and misa77-component ({WASM_TARGET}, +simd128)...");
    cmd!(
        sh,
        "cargo build --profile {WASM_PROFILE} --target {WASM_TARGET} -p misa77-wasm -p misa77-component"
    )
    .env("RUSTFLAGS", &combined_rustflags)
    .run()?;

    check_wasm_bindgen_cli_version(sh, workspace)?;

    let wasm_out_dir = target.join(WASM_TARGET).join(WASM_PROFILE);

    // 2. Package npm wasm-bindgen output into packages/misa77/dist/
    let npm_dist = workspace.join("packages/misa77/dist");
    fs::create_dir_all(&npm_dist)?;
    let core_wasm = wasm_out_dir.join("misa77_wasm.wasm");
    cmd!(
        sh,
        "wasm-bindgen --target web --no-typescript --out-dir {npm_dist} --out-name misa77_wasm {core_wasm}"
    )
    .run()?;

    let npm_wasm = npm_dist.join("misa77_wasm_bg.wasm");
    if !skip_opt {
        run_wasm_opt(sh, &npm_wasm)?;
    }

    // 3. Wrap zero-import WIT component into target/wasm-dist/misa77-component.wasm
    let comp_dist = target.join("wasm-dist");
    fs::create_dir_all(&comp_dist)?;
    let core_comp = wasm_out_dir.join("misa77_component.wasm");
    let comp_opt_stage = comp_dist.join("misa77-component.core.wasm");
    fs::copy(&core_comp, &comp_opt_stage)?;
    if !skip_opt {
        run_wasm_opt(sh, &comp_opt_stage)?;
    }
    let component_path = comp_dist.join(COMPONENT_FILENAME);
    let component_raw = comp_dist.join("misa77-component.untagged.wasm");
    cmd!(
        sh,
        "wasm-tools component new {comp_opt_stage} -o {component_raw}"
    )
    .run()
    .context("wasm-tools component new failed")?;
    let _ = fs::remove_file(&comp_opt_stage);

    cmd!(
        sh,
        "wasm-tools metadata add --name rektide:misa77 --version {version} --licenses MIT --source https://github.com/rektide/misa77-rs --description 'Safe Rust WebAssembly component for misa77 0.9.0 lossless compression and decompression.' {component_raw} -o {component_path}"
    )
    .run()
    .context("wasm-tools metadata add failed")?;
    let _ = fs::remove_file(&component_raw);

    cmd!(sh, "wasm-tools validate --features all {component_path}")
        .run()
        .context("wasm-tools validate failed")?;

    let npm_size = fs::metadata(&npm_wasm)?.len();
    let comp_size = fs::metadata(&component_path)?.len();
    println!(
        "Built npm WASM:       {} ({:.1} KiB)",
        npm_wasm.display(),
        npm_size as f64 / 1024.0
    );
    println!(
        "Built WIT component:  {} ({:.1} KiB)",
        component_path.display(),
        comp_size as f64 / 1024.0
    );

    Ok(component_path)
}

fn test_npm_package(sh: &Shell, workspace: &Path) -> Result<()> {
    let test_file = workspace.join("packages/misa77/test/misa77.test.mjs");
    println!("Running npm package tests via node --test...");
    cmd!(sh, "node --test {test_file}").run()?;
    Ok(())
}

fn test_wit_component(
    sh: &Shell,
    _workspace: &Path,
    meta: &Value,
    component_path: &Path,
) -> Result<()> {
    let version = workspace_version(meta)?;
    ensure!(
        component_path.exists(),
        "WIT component missing at {} (run `cargo xtask wasm build`)",
        component_path.display()
    );

    println!("Validating WIT component metadata & zero-import contract...");
    let wit_out = cmd!(sh, "wasm-tools component wit {component_path}").read()?;
    let expected_pkg = format!("package rektide:misa77@{version} {{");
    let expected_export = format!("export rektide:misa77/codec@{version};");
    ensure!(
        wit_out.contains(&expected_pkg) && wit_out.contains(&expected_export),
        "WIT component metadata missing `{expected_pkg}` / `{expected_export}`:\n{wit_out}"
    );
    ensure!(
        !wit_out.contains("import "),
        "WIT component unexpectedly contains host imports:\n{wit_out}"
    );

    // Execute the WIT component end-to-end via jco + Node (verifying zero WASI shims & wire parity).
    println!("Running end-to-end WIT component execution test via jco + node...");
    let tmp = tempfile::tempdir()?;
    let transpiled_dir = tmp.path().join("transpiled");
    cmd!(
        sh,
        "jco transpile {component_path} -o {transpiled_dir} --name misa77-component"
    )
    .run()
    .context("jco transpile failed")?;

    // Generate a Rust-encoded reference fixture on the fly to check byte-exact wire parity.
    let sample = misa77::fixtures::ramp256();
    let rust_raw = misa77::encode_vec(&sample, misa77::EncodeConfig { level: misa77::Level::L3 })?;
    let rust_container = misa77::encode_container_vec(
        &sample,
        misa77::EncodeConfig {
            level: misa77::Level::L6,
        },
    )?;

    let fixtures_path = tmp.path().join("fixtures.json");
    let fixtures_json = serde_json::json!({
        "sample": sample,
        "rust_raw_l3": rust_raw,
        "rust_container_l6": rust_container,
    });
    fs::write(&fixtures_path, serde_json::to_vec(&fixtures_json)?)?;

    let runner_path = tmp.path().join("test_component.mjs");
    let runner_script = r#"
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { codec } from "./transpiled/misa77-component.js";

const fixtures = JSON.parse(readFileSync(new URL("./fixtures.json", import.meta.url), "utf8"));
const sample = new Uint8Array(fixtures.sample);
const rustRawL3 = new Uint8Array(fixtures.rust_raw_l3);
const rustContainerL6 = new Uint8Array(fixtures.rust_container_l6);

// 1. Byte-exact parity with Rust misa77-rs (raw L3 and MSA7 container L6)
const compRawL3 = codec.compress(sample, { level: "l3", header: undefined });
assert.deepEqual(compRawL3, rustRawL3);
assert.deepEqual(codec.decompress(rustRawL3, { header: undefined, maxOutputSize: undefined }), sample);

const compContL6 = codec.compress(sample, { level: "l6", header: "msa7" });
assert.deepEqual(compContL6, rustContainerL6);
assert.deepEqual(codec.decompress(rustContainerL6, { header: "msa7", maxOutputSize: undefined }), sample);

// 2. Inspect both raw and MSA7 container
const rawInfo = codec.inspect(compRawL3, { header: undefined });
assert.equal(rawInfo.uncompressedLen, BigInt(sample.length));
assert.equal(rawInfo.format, "light");
assert.equal(rawInfo.container, undefined);

const contInfo = codec.inspect(compContL6, { header: "msa7" });
assert.equal(contInfo.uncompressedLen, BigInt(sample.length));
assert.equal(contInfo.format, "heavy-s");
assert.equal(contInfo.container?.version, 3);
assert.equal(contInfo.container?.flags, 0);

// 3. Reusable Encoder & Decoder resources across all 9 levels
const enc = new codec.Encoder({ level: "l1", header: undefined });
const dec = new codec.Decoder({ header: undefined, maxOutputSize: undefined });
for (const level of ["l1", "l2", "l3", "l4", "l5", "l6", "l11", "l12", "l13"]) {
  enc.setLevel(level);
  enc.setHeader(undefined);
  assert.equal(enc.level(), level);
  assert.equal(enc.header(), undefined);
  const raw = enc.compress(sample);
  assert.deepEqual(dec.decompress(raw), sample);

  enc.setHeader("msa7");
  assert.equal(enc.header(), "msa7");
  const cont = enc.compress(sample);
  assert.deepEqual(dec.decompressWith(cont, { header: "msa7", maxOutputSize: 1024n }), sample);
}

// 4. Structured error on max-output-size cap
assert.throws(
  () => codec.decompress(rustRawL3, { header: undefined, maxOutputSize: 16n }),
  (err) => err?.payload?.code === "output-limit-exceeded",
);
"#;
    fs::write(&runner_path, runner_script)?;

    cmd!(sh, "node {runner_path}").run()?;
    Ok(())
}
