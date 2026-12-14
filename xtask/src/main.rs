//! Day-one workspace automation for `misa77-rs`:
//! - `oracle`: build pinned upstream C++ `misa` (`MISA77_ASM=ON` & `OFF`) and freeze streams
//! - `interop`: cross-decode frozen + edge fixtures between C++ and Rust
//! - `bench`: run Criterion benchmarks with frozen upstream streams
//! - `perf`: capture `perf record` against Criterion cases or CLI invocations
//! - `tracy`: capture localhost Tracy 0.15.0 traces and print `tracy-csvexport` summary
//! - `compare-cpp`: paired warm-memory or tmpfs CLI comparison against C++ ASM=ON & ASM=OFF
//! - `comparison-report`: verified warm-memory Silesia scorecard and regression comparison
//! - `wasm`: build and verify the npm WASM bundle and `rektide:misa77` WIT component
//! - `release`: local `rolling-plz` release workflow (`check`, `prepare`, `publish`)

mod fuzz;
mod oracle;
mod profiling;
mod release;
mod wasm;

use std::{
    ffi::OsString,
    num::NonZeroU32,
    path::{Path, PathBuf},
};

use anyhow::{Context, Result, ensure};
use clap::{Parser, Subcommand, ValueEnum};
use serde_json::Value;
use xshell::{Shell, cmd};

#[derive(Parser)]
#[command(name = "cargo xtask", about = "misa77-rs oracle, bench, perf, and Tracy automation")]
enum Task {
    /// Check the frozen seeds and run all five nightly libFuzzer targets.
    FuzzSmoke {
        /// libFuzzer run budget per target (includes corpus initialization).
        #[arg(long, default_value = "2000")]
        runs: NonZeroU32,
    },
    /// Build pinned upstream C++ misa77 (ASM=ON & ASM=OFF) and materialize frozen streams.
    Oracle {
        /// Path to upstream misa77 C++ checkout (defaults to $MISA77_REF_DIR or ~/archive/...).
        #[arg(long)]
        ref_dir: Option<PathBuf>,
        /// Comma-separated upstream levels to generate (default: 1,2,3,4,5; use "all" for 1-6,11-13).
        #[arg(long, default_value = "1,2,3,4,5")]
        levels: String,
        /// Allow an upstream checkout at a different commit or with local edits.
        #[arg(long)]
        allow_unpinned: bool,
    },
    /// Verify bidirectional C++ <-> Rust cross-decode on frozen streams and edge sizes.
    Interop {
        /// Path to upstream misa77 C++ checkout.
        #[arg(long)]
        ref_dir: Option<PathBuf>,
        /// Comma-separated levels to cross-check (default: 1,2,3,4,5,6).
        #[arg(long, default_value = "1,2,3,4,5,6")]
        levels: String,
        /// Cross-check Rust encode -> C++ decode (ASM=ON & ASM=OFF) for supported levels (default: true).
        #[arg(long, default_value_t = true, num_args = 0..=1, default_missing_value = "true")]
        rust_encode: bool,
        /// Build Rust CLI with --features simd.
        #[arg(long)]
        simd: bool,
        #[arg(long)]
        allow_unpinned: bool,
    },
    /// Run Criterion benchmarks against frozen upstream streams (plus built-in worked fixture).
    Bench {
        /// Build codec with --features simd instead of pure scalar.
        #[arg(long)]
        simd: bool,
        /// Path to upstream misa77 C++ checkout (only needed if oracle streams not yet built).
        #[arg(long)]
        ref_dir: Option<PathBuf>,
        /// Extra arguments passed directly to Criterion.
        #[arg(last = true)]
        args: Vec<OsString>,
    },
    /// Capture Linux perf samples for an exact Criterion case or CLI invocation.
    Perf {
        #[command(subcommand)]
        target: PerfTarget,
    },
    /// Capture a Tracy 0.15.0 trace and print an immediate tracy-csvexport zone table.
    Tracy {
        /// Fixture name (default: mixed1m; falls back to built-in ramp256 if oracle missing).
        #[arg(long, default_value = "mixed1m")]
        fixture: String,
        /// Upstream level of the frozen stream.
        #[arg(long, default_value = "3")]
        level: u8,
        /// Repeat count for in-memory `misa77 test --repeat N`.
        #[arg(long, default_value = "50")]
        repeats: NonZeroU32,
        /// Localhost Tracy port.
        #[arg(long, default_value = "18086")]
        port: u16,
        /// Enable codec SIMD feature.
        #[arg(long)]
        simd: bool,
        /// Path to tracy-capture executable.
        #[arg(long, default_value = "tracy-capture")]
        capture: PathBuf,
        /// Path to tracy-csvexport executable.
        #[arg(long, default_value = "tracy-csvexport")]
        csvexport: PathBuf,
    },
    /// Paired decode comparison: C++ ASM=ON vs C++ ASM=OFF vs Rust scalar (and SIMD).
    CompareCpp {
        /// Comma-separated fixture names.
        #[arg(long, default_value = "rep1m,mixed1m,walk64k,incomp1m")]
        fixtures: String,
        /// Comma-separated upstream levels.
        #[arg(long, default_value = "3")]
        levels: String,
        /// Measurement mode: mem (warm in-memory) or cli (tmpfs file I/O).
        #[arg(long, value_enum, default_value = "mem")]
        mode: CompareMode,
        /// Timed passes per implementation.
        #[arg(long, default_value = "5")]
        passes: usize,
        /// Minimum duration per pass in ms (mem mode).
        #[arg(long, default_value = "25")]
        min_pass_ms: u64,
        /// Optional CPU core ID to pin with taskset -c.
        #[arg(long)]
        core: Option<usize>,
        /// Also include a Rust --features simd build.
        #[arg(long)]
        include_simd: bool,
        #[arg(long)]
        ref_dir: Option<PathBuf>,
        #[arg(long)]
        allow_unpinned: bool,
    },
    /// Compare Rust and pinned C++ encode/decode throughput on verified Silesia files.
    ComparisonReport(oracle::comparison_report::Options),
    /// Build and test the npm WASM bundle and `rektide:misa77` WIT component locally.
    Wasm {
        #[command(subcommand)]
        action: wasm::WasmAction,
    },
    /// Local release workflow backed by `rolling-plz` (check, prepare, publish).
    Release {
        #[command(subcommand)]
        action: release::ReleaseCmd,
    },
}

#[derive(Subcommand)]
pub(crate) enum PerfTarget {
    /// Sample one exact Criterion benchmark case.
    Bench {
        /// Exact Criterion case ID (e.g. decode/upstream/mixed1m/l3/decode or decode/worked/ramp256/l3/decode).
        case: String,
        #[arg(long, default_value = "5")]
        seconds: NonZeroU32,
        /// Collect DWARF call stacks.
        #[arg(long)]
        dwarf: bool,
        #[arg(long)]
        simd: bool,
    },
    /// Sample a `misa77` CLI command directly.
    Cli {
        #[arg(long)]
        dwarf: bool,
        #[arg(long)]
        simd: bool,
        #[arg(last = true, required = true)]
        args: Vec<OsString>,
    },
}

#[derive(Clone, Copy, ValueEnum, PartialEq, Eq)]
pub(crate) enum CompareMode {
    Mem,
    Cli,
}

pub(crate) fn parse_levels(s: &str) -> Result<Vec<u8>> {
    if s.trim().eq_ignore_ascii_case("all") {
        return Ok(vec![1, 2, 3, 4, 5, 6, 11, 12, 13]);
    }
    let mut out = Vec::new();
    for part in s.split(',') {
        let trimmed = part.trim();
        if trimmed.is_empty() {
            continue;
        }
        let v: u8 = trimmed
            .parse()
            .with_context(|| format!("invalid level: {trimmed}"))?;
        ensure!(
            matches!(v, 1..=6 | 11..=13),
            "unsupported misa77 level {v} (valid: 1..=6, 11..=13)"
        );
        if !out.contains(&v) {
            out.push(v);
        }
    }
    ensure!(!out.is_empty(), "empty level list");
    Ok(out)
}

fn rust_cli_cargo_args(profile: &str, features: &[&str]) -> Vec<String> {
    let mut args = vec![
        "build".to_string(),
        "--profile".to_string(),
        profile.to_string(),
        "-p".to_string(),
        "misa77-cli".to_string(),
        "--no-default-features".to_string(),
    ];
    if !features.is_empty() {
        args.push("--features".to_string());
        args.push(features.join(","));
    }
    args
}

pub(crate) fn build_rust_cli(
    sh: &Shell,
    target: &Path,
    profile: &str,
    features: &[&str],
) -> Result<PathBuf> {
    let args = rust_cli_cargo_args(profile, features);
    cmd!(sh, "cargo {args...}").run()?;
    let dir_name = if profile == "dev" { "debug" } else { profile };
    Ok(target
        .join(dir_name)
        .join(format!("misa77{}", std::env::consts::EXE_SUFFIX)))
}

fn main() -> Result<()> {
    let task = Task::parse();
    let sh = Shell::new()?;
    let workspace = Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .context("xtask missing workspace parent")?;
    sh.change_dir(workspace);

    let meta_str = cmd!(sh, "cargo metadata --no-deps --format-version 1").read()?;
    let meta: Value = serde_json::from_str(&meta_str)?;
    let target = PathBuf::from(
        meta["target_directory"]
            .as_str()
            .context("missing target_directory")?,
    );

    match task {
        Task::FuzzSmoke { runs } => fuzz::smoke(&sh, workspace, &target, runs),
        Task::Oracle {
            ref_dir,
            levels,
            allow_unpinned,
        } => {
            let levels = parse_levels(&levels)?;
            let dir = oracle::ensure_oracle(&sh, &target, ref_dir.as_deref(), &levels, allow_unpinned)?;
            println!("Oracle ready: {}", dir.display());
            Ok(())
        }
        Task::Interop {
            ref_dir,
            levels,
            rust_encode,
            simd,
            allow_unpinned,
        } => {
            let levels = parse_levels(&levels)?;
            oracle::run_interop(
                &sh,
                &target,
                ref_dir.as_deref(),
                &levels,
                rust_encode,
                simd,
                allow_unpinned,
            )
        }
        Task::Bench {
            simd,
            ref_dir,
            args,
        } => profiling::run_bench(&sh, &target, simd, ref_dir.as_deref(), &args),
        Task::Perf { target: pt } => profiling::run_perf(&sh, &target, pt),
        Task::Tracy {
            fixture,
            level,
            repeats,
            port,
            simd,
            capture,
            csvexport,
        } => profiling::run_tracy(
            &sh, &target, &fixture, level, repeats, port, simd, &capture, &csvexport,
        ),
        Task::CompareCpp {
            fixtures: fx,
            levels,
            mode,
            passes,
            min_pass_ms,
            core,
            include_simd,
            ref_dir,
            allow_unpinned,
        } => {
            let fx_list: Vec<String> = fx
                .split(',')
                .map(|s| s.trim().to_string())
                .filter(|s| !s.is_empty())
                .collect();
            let lv_list = parse_levels(&levels)?;
            oracle::run_compare_cpp(
                &sh,
                &target,
                &fx_list,
                &lv_list,
                mode,
                passes,
                min_pass_ms,
                core,
                include_simd,
                ref_dir.as_deref(),
                allow_unpinned,
            )
        }
        Task::ComparisonReport(options) => oracle::comparison_report::run(&sh, &target, options),
        Task::Wasm { action } => wasm::run(&sh, workspace, &target, &meta, action),
        Task::Release { action } => release::run(&sh, workspace, &target, &meta, action),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rust_cli_cargo_args_always_disables_default_simd_unless_requested() {
        assert_eq!(
            rust_cli_cargo_args("release", &[]),
            vec![
                "build",
                "--profile",
                "release",
                "-p",
                "misa77-cli",
                "--no-default-features",
            ]
        );
        assert_eq!(
            rust_cli_cargo_args("release", &["simd"]),
            vec![
                "build",
                "--profile",
                "release",
                "-p",
                "misa77-cli",
                "--no-default-features",
                "--features",
                "simd",
            ]
        );
        assert_eq!(
            rust_cli_cargo_args("profiling", &["tracy"]),
            vec![
                "build",
                "--profile",
                "profiling",
                "-p",
                "misa77-cli",
                "--no-default-features",
                "--features",
                "tracy",
            ]
        );
        assert_eq!(
            rust_cli_cargo_args("profiling", &["tracy", "simd"]),
            vec![
                "build",
                "--profile",
                "profiling",
                "-p",
                "misa77-cli",
                "--no-default-features",
                "--features",
                "tracy,simd",
            ]
        );
    }
}
