//! Upstream C++ oracle build (`MISA77_ASM=ON` & `OFF`), stream freezing,
//! cross-decode interop, custom corpus caching, and paired C++ vs Rust comparisons.

pub(crate) mod comparison_report;

use std::{
    collections::BTreeMap,
    env, fs,
    io::{self, Write},
    path::{Path, PathBuf},
    process::Command,
};

use anyhow::{Context, Result, ensure};
use misa77::fixtures;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use sha2::{Digest, Sha256};
use xshell::{Shell, cmd};

use crate::{CompareMode, build_rust_cli};

const PINNED_UPSTREAM_REV: &str = "8abad1d7ef6ba3a2ebac0277654f512f3334e017";
const SHORT_REV: &str = "8abad1d";

#[derive(Serialize, Deserialize)]
struct Manifest {
    upstream_rev: String,
    entries: Vec<ManifestEntry>,
}

#[derive(Clone, Serialize, Deserialize)]
struct ManifestEntry {
    fixture: String,
    level: u8,
    plain_bytes: usize,
    plain_sha256: String,
    raw_bytes: usize,
    raw_sha256: String,
    flags_hex: String,
}

#[derive(Serialize, Deserialize)]
struct CustomManifest {
    upstream_rev: String,
    entries: Vec<CustomManifestEntry>,
}

#[derive(Clone, Serialize, Deserialize)]
struct CustomManifestEntry {
    name: String,
    level: u8,
    plain_bytes: usize,
    plain_sha256: String,
    raw_bytes: usize,
    raw_sha256: String,
    container_sha256: String,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
struct BenchRawOutput {
    impl_name: String,
    plain_bytes: usize,
    compressed_bytes: usize,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    matches_reference: Option<bool>,
    reps_per_pass: usize,
    pass_ns: Vec<u64>,
    median_ns: u64,
    min_ns: u64,
    max_ns: u64,
    median_mb_s: f64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ImplKind {
    CppAsmOn,
    CppAsmOff,
    RustScalar,
    RustSimd,
}

impl ImplKind {
    const fn name(self) -> &'static str {
        match self {
            Self::CppAsmOn => "cpp-asm-on",
            Self::CppAsmOff => "cpp-asm-off",
            Self::RustScalar => "rust-scalar",
            Self::RustSimd => "rust-simd",
        }
    }

    const fn display_name(self) -> &'static str {
        match self {
            Self::CppAsmOn => "C++ ASM=ON",
            Self::CppAsmOff => "C++ ASM=OFF",
            Self::RustScalar => "Rust Scalar",
            Self::RustSimd => "Rust SIMD",
        }
    }

    const fn json_key(self) -> &'static str {
        match self {
            Self::CppAsmOn => "cpp_asm_on",
            Self::CppAsmOff => "cpp_asm_off",
            Self::RustScalar => "rust_scalar",
            Self::RustSimd => "rust_simd",
        }
    }
}

pub(crate) fn oracle_root(target: &Path) -> PathBuf {
    target.join("oracle").join(SHORT_REV)
}

fn resolve_ref_dir(override_dir: Option<&Path>) -> Result<PathBuf> {
    if let Some(p) = override_dir {
        return Ok(std::path::absolute(p)?);
    }
    if let Some(env_p) = env::var_os("MISA77_REF_DIR") {
        return Ok(std::path::absolute(PathBuf::from(env_p))?);
    }
    let home = env::var_os("HOME").context("HOME not set; pass --ref-dir")?;
    Ok(PathBuf::from(home).join("archive/welcome-to-the-sunny-side/misa77"))
}

fn sha256_hex(bytes: &[u8]) -> String {
    hex::encode(Sha256::digest(bytes))
}

fn detect_cpu_model() -> String {
    if let Ok(info) = fs::read_to_string("/proc/cpuinfo") {
        for key in ["model name", "Hardware", "Processor"] {
            for line in info.lines() {
                if let Some((lhs, rhs)) = line.split_once(':')
                    && lhs.trim() == key
                {
                    let val = rhs.trim();
                    if !val.is_empty() {
                        return val.to_string();
                    }
                }
            }
        }
    }
    std::env::consts::ARCH.to_string()
}

fn is_newer_than(candidate: &Path, reference: &Path) -> bool {
    let (Ok(cm), Ok(rm)) = (fs::metadata(candidate), fs::metadata(reference)) else {
        return true;
    };
    let (Ok(ct), Ok(rt)) = (cm.modified(), rm.modified()) else {
        return true;
    };
    ct > rt
}

fn compile_bench_raw(sh: &Shell, inc_dir: &Path, lib: &Path, bench_bin: &Path) -> Result<()> {
    let src = Path::new("xtask/cpp/bench_raw.cpp");
    if bench_bin.exists() && !is_newer_than(src, bench_bin) && !is_newer_than(lib, bench_bin) {
        return Ok(());
    }
    let scratch = tempfile::tempdir_in(bench_bin.parent().context("missing benchmark binary parent")?)?;
    let staged = scratch.path().join("bench_raw");
    cmd!(
        sh,
        "g++ -O3 -std=c++20 -march=x86-64 -Wall -Wextra -I{inc_dir} {src} {lib} -o {staged}"
    )
    .run()?;
    fs::rename(staged, bench_bin)?;
    Ok(())
}

fn build_cpp_variant(
    sh: &Shell,
    ref_dir: &Path,
    cached_inc_dir: &Path,
    build_dir: &Path,
    asm_on: bool,
) -> Result<()> {
    let misa_bin = build_dir.join("misa");
    let lib = build_dir.join("libmisa77.a");
    let bench_bin = build_dir.join("bench_raw");

    if !misa_bin.exists() || !lib.exists() {
        let asm_flag = if asm_on { "ON" } else { "OFF" };
        let cfg_out = cmd!(
            sh,
            "cmake -S {ref_dir} -B {build_dir} -DCMAKE_BUILD_TYPE=Release -DMISA77_ASM={asm_flag} -DMISA77_BUILD_TESTS=OFF"
        )
        .read()?;
        let expected = if asm_on {
            "misa77: assembly decode kernels: ON"
        } else {
            "misa77: assembly decode kernels: OFF"
        };
        ensure!(
            cfg_out.contains(expected),
            "unexpected CMake ASM state for {build_dir:?}; expected `{expected}`"
        );
        cmd!(sh, "cmake --build {build_dir} --parallel").run()?;
    }

    let inc = if cached_inc_dir.join("misa77/misa77.h").exists() {
        cached_inc_dir.to_path_buf()
    } else {
        ref_dir.join("include")
    };
    compile_bench_raw(sh, &inc, &lib, &bench_bin)?;
    Ok(())
}

fn read_cached_rev(root: &Path) -> Option<String> {
    if let Ok(s) = fs::read_to_string(root.join("oracle_rev.txt")) {
        let trimmed = s.trim();
        if !trimmed.is_empty() {
            return Some(trimmed.to_string());
        }
    }
    if let Ok(text) = fs::read_to_string(root.join("streams/manifest.json"))
        && let Ok(manifest) = serde_json::from_str::<Manifest>(&text)
        && !manifest.upstream_rev.is_empty()
    {
        return Some(manifest.upstream_rev);
    }
    None
}

fn ensure_oracle_binaries(
    sh: &Shell,
    target: &Path,
    ref_override: Option<&Path>,
    allow_unpinned: bool,
) -> Result<(PathBuf, String)> {
    let root = oracle_root(target);
    let asm_on_dir = root.join("build-asm-on");
    let asm_off_dir = root.join("build-asm-off");
    let cached_inc_dir = root.join("include");
    let cached_hdr = cached_inc_dir.join("misa77/misa77.h");

    let bins_present = asm_on_dir.join("misa").exists()
        && asm_on_dir.join("libmisa77.a").exists()
        && asm_off_dir.join("misa").exists()
        && asm_off_dir.join("libmisa77.a").exists();

    // Fast path: reuse already-built workspace oracle without touching external paths
    // (critical when running `interop`, `compare-cpp`, or `bench` inside a workspace sandbox).
    if ref_override.is_none()
        && bins_present
        && let Some(cached_rev) = read_cached_rev(&root)
        && (allow_unpinned || cached_rev == PINNED_UPSTREAM_REV)
    {
        let on_bench = asm_on_dir.join("bench_raw");
        let off_bench = asm_off_dir.join("bench_raw");
        if cached_hdr.exists() {
            compile_bench_raw(
                sh,
                &cached_inc_dir,
                &asm_on_dir.join("libmisa77.a"),
                &on_bench,
            )?;
            compile_bench_raw(
                sh,
                &cached_inc_dir,
                &asm_off_dir.join("libmisa77.a"),
                &off_bench,
            )?;
            return Ok((root, cached_rev));
        }
        if on_bench.exists() && off_bench.exists() {
            return Ok((root, cached_rev));
        }
    }

    let ref_dir = resolve_ref_dir(ref_override)?;
    ensure!(
        ref_dir.exists(),
        "upstream misa77 checkout not found at {} (set MISA77_REF_DIR or --ref-dir)",
        ref_dir.display()
    );
    let rev = cmd!(sh, "git -C {ref_dir} rev-parse HEAD")
        .read()?
        .trim()
        .to_string();
    if !allow_unpinned {
        ensure!(
            rev == PINNED_UPSTREAM_REV,
            "upstream misa77 at {rev}, expected pinned {PINNED_UPSTREAM_REV} (pass --allow-unpinned to override)"
        );
        ensure!(
            cmd!(sh, "git -C {ref_dir} status --porcelain").read()?.is_empty(),
            "upstream checkout {} has local changes (pass --allow-unpinned to override where supported)",
            ref_dir.display()
        );
    }

    fs::create_dir_all(cached_inc_dir.join("misa77"))?;
    let upstream_hdr = ref_dir.join("include/misa77/misa77.h");
    if upstream_hdr.exists() {
        fs::copy(&upstream_hdr, &cached_hdr)?;
    }

    build_cpp_variant(sh, &ref_dir, &cached_inc_dir, &asm_on_dir, true)?;
    build_cpp_variant(sh, &ref_dir, &cached_inc_dir, &asm_off_dir, false)?;
    fs::write(root.join("oracle_rev.txt"), format!("{rev}\n"))?;
    Ok((root, rev))
}

pub(crate) fn ensure_oracle(
    sh: &Shell,
    target: &Path,
    ref_override: Option<&Path>,
    levels: &[u8],
    allow_unpinned: bool,
) -> Result<PathBuf> {
    let (root, rev) = ensure_oracle_binaries(sh, target, ref_override, allow_unpinned)?;
    let plain_dir = root.join("plain");
    let streams_dir = root.join("streams");
    fs::create_dir_all(&plain_dir)?;
    fs::create_dir_all(&streams_dir)?;

    let misa_on = root.join("build-asm-on/misa");

    // Preserve any previously frozen levels in manifest.json when invoked with a subset of levels.
    let manifest_path = streams_dir.join("manifest.json");
    let mut entry_map: BTreeMap<(String, u8), ManifestEntry> = BTreeMap::new();
    if let Ok(text) = fs::read_to_string(&manifest_path)
        && let Ok(existing) = serde_json::from_str::<Manifest>(&text)
        && existing.upstream_rev == rev
    {
        for e in existing.entries {
            entry_map.insert((e.fixture.clone(), e.level), e);
        }
    }

    for spec in fixtures::STANDARD_FIXTURES {
        let plain_bytes = fixtures::generate_named(spec.name).unwrap();
        let plain_path = plain_dir.join(format!("{}.bin", spec.name));
        if !plain_path.exists() {
            fs::write(&plain_path, &plain_bytes)?;
        }
        let plain_sha = sha256_hex(&plain_bytes);

        for &level in levels {
            let cont_path = streams_dir.join(format!("{}.l{level}.misa77", spec.name));
            let raw_path = streams_dir.join(format!("{}.l{level}.raw", spec.name));
            if !cont_path.exists() || !raw_path.exists() {
                let lv_str = level.to_string();
                cmd!(
                    sh,
                    "{misa_on} compress -l {lv_str} -f {plain_path} -o {cont_path}"
                )
                .quiet()
                .run()?;
                let cont = fs::read(&cont_path)?;
                ensure!(cont.len() >= 14, "compressed container too short");
                fs::write(&raw_path, &cont[6..])?;
            }
            let raw = fs::read(&raw_path)?;
            ensure!(raw.len() >= 8, "frozen raw stream too short");
            entry_map.insert(
                (spec.name.to_string(), level),
                ManifestEntry {
                    fixture: spec.name.to_string(),
                    level,
                    plain_bytes: plain_bytes.len(),
                    plain_sha256: plain_sha.clone(),
                    raw_bytes: raw.len(),
                    raw_sha256: sha256_hex(&raw),
                    flags_hex: format!("0x{:02x}", raw[7]),
                },
            );
        }
    }

    let manifest = Manifest {
        upstream_rev: rev,
        entries: entry_map.into_values().collect(),
    };
    fs::write(&manifest_path, serde_json::to_string_pretty(&manifest)?)?;
    Ok(root)
}

fn write_atomic(path: &Path, data: &[u8]) -> Result<()> {
    let mut staged = tempfile::NamedTempFile::new_in(path.parent().context("missing output parent")?)?;
    staged.write_all(data)?;
    staged.persist(path)?;
    Ok(())
}

/// Freeze selected members from a verified corpus and check existing freezes against their
/// recorded digests. The caller holds the cache lock. The layout also serves Criterion.
fn prepare_custom_corpus(
    sh: &Shell,
    root: &Path,
    corpus_name: &str,
    input_dir: &Path,
    names: &[&str],
    levels: &[u8],
) -> Result<(PathBuf, Vec<CustomManifestEntry>)> {
    let misa_on = root.join("build-asm-on/misa");
    let corpus_dir = root.join("custom").join(corpus_name);
    let plain_dir = corpus_dir.join("plain");
    let streams_dir = corpus_dir.join("streams");
    fs::create_dir_all(&plain_dir)?;
    fs::create_dir_all(&streams_dir)?;
    let manifest_path = corpus_dir.join("manifest.json");
    let mut manifest: CustomManifest = match fs::read(&manifest_path) {
        Ok(data) => serde_json::from_slice(&data).with_context(|| format!("invalid freeze manifest {}", manifest_path.display()))?,
        Err(err) if err.kind() == io::ErrorKind::NotFound => CustomManifest {
            upstream_rev: PINNED_UPSTREAM_REV.to_string(),
            entries: Vec::new(),
        },
        Err(err) => return Err(err.into()),
    };
    ensure!(
        manifest.upstream_rev == PINNED_UPSTREAM_REV,
        "unexpected upstream revision in {}",
        manifest_path.display()
    );

    let mut selected = Vec::new();
    for &name in names {
        let file_name = name.to_string();
        let plain = fs::read(input_dir.join(name))?;
        let plain_sha = sha256_hex(&plain);
        let cached_plain = plain_dir.join(format!("{file_name}.bin"));
        if cached_plain.exists() {
            ensure!(
                sha256_hex(&fs::read(&cached_plain)?) == plain_sha,
                "plaintext SHA-256 mismatch: {}",
                cached_plain.display()
            );
        } else {
            write_atomic(&cached_plain, &plain)?;
        }

        for &level in levels {
            let cont_path = streams_dir.join(format!("{file_name}.l{level}.misa77"));
            let raw_path = streams_dir.join(format!("{file_name}.l{level}.raw"));
            if let Some(entry) = manifest.entries.iter().find(|entry| entry.name == name && entry.level == level) {
                ensure!(
                    entry.plain_bytes == plain.len() && entry.plain_sha256 == plain_sha,
                    "frozen plaintext identity mismatch for {name} L{level}"
                );
                let container = fs::read(&cont_path).with_context(|| format!("reading {}", cont_path.display()))?;
                ensure!(
                    sha256_hex(&container) == entry.container_sha256,
                    "archive SHA-256 mismatch: {}",
                    cont_path.display()
                );
                let raw = fs::read(&raw_path).with_context(|| format!("reading {}", raw_path.display()))?;
                ensure!(
                    raw.len() == entry.raw_bytes && sha256_hex(&raw) == entry.raw_sha256,
                    "archive SHA-256 or size mismatch: {}",
                    raw_path.display()
                );
                ensure!(
                    misa77::unwrap_container_checked(&container)?.2 == raw,
                    "raw/container mismatch: {}",
                    cont_path.display()
                );
                selected.push(entry.clone());
            } else {
                eprintln!("Freezing {name} L{level} with upstream {SHORT_REV}");
                let scratch = tempfile::tempdir_in(&streams_dir)?;
                let staged_container = scratch.path().join("stream.misa77");
                let lv_str = level.to_string();
                cmd!(sh, "{misa_on} compress -l {lv_str} -f {cached_plain} -o {staged_container}")
                    .quiet()
                    .run()?;
                let cont = fs::read(&staged_container)?;
                let (container, hdr, raw) = misa77::unwrap_container_checked(&cont)?;
                ensure!(
                    container.version == misa77::Level::from_i32(level.into())?.container_version(),
                    "unexpected archive format for {name} L{level}"
                );
                ensure!(hdr.uncompressed_len_usize()? == plain.len(), "invalid archive length for {name} L{level}");
                let entry = CustomManifestEntry {
                    name: file_name.clone(),
                    level,
                    plain_bytes: plain.len(),
                    plain_sha256: plain_sha.clone(),
                    raw_bytes: raw.len(),
                    raw_sha256: sha256_hex(raw),
                    container_sha256: sha256_hex(&cont),
                };
                write_atomic(&raw_path, raw)?;
                fs::rename(staged_container, cont_path)?;
                selected.push(entry.clone());
                manifest.entries.push(entry);
                // Publish the manifest last; unrecorded files from interrupted freezes are rebuilt.
                write_atomic(&manifest_path, &serde_json::to_vec_pretty(&manifest)?)?;
            }
        }
    }
    Ok((corpus_dir, selected))
}

pub(crate) fn run_interop(
    sh: &Shell,
    target: &Path,
    ref_override: Option<&Path>,
    levels: &[u8],
    rust_encode: bool,
    simd: bool,
    allow_unpinned: bool,
) -> Result<()> {
    let root = ensure_oracle(sh, target, ref_override, levels, allow_unpinned)?;
    let feats: &[&str] = if simd { &["simd"] } else { &[] };
    let rust_cli = build_rust_cli(sh, target, "release", feats)?;
    let misa_on = root.join("build-asm-on/misa");
    let misa_off = root.join("build-asm-off/misa");

    let tmp = tempfile::tempdir_in(target)?;
    let mut cpp_to_rust = 0usize;
    let mut rust_to_cpp_on = 0usize;
    let mut rust_to_cpp_off = 0usize;

    let is_rust_encode_level = |level: u8| matches!(level, 1..=6 | 11..=13);

    let verify_rust_encode = |level: u8,
                              label: &str,
                              plain_path: &Path,
                              expected: &[u8],
                              on_cnt: &mut usize,
                              off_cnt: &mut usize|
     -> Result<()> {
        let lv_str = level.to_string();
        let rs_cont = tmp.path().join(format!("rs_{label}.l{level}.misa77"));
        let on_out = tmp.path().join(format!("rs_{label}.l{level}.asm_on.out"));
        let off_out = tmp.path().join(format!("rs_{label}.l{level}.asm_off.out"));

        cmd!(
            sh,
            "{rust_cli} compress -l {lv_str} -f {plain_path} -o {rs_cont}"
        )
        .quiet()
        .run()
        .with_context(|| format!("Rust CLI failed compressing {label} L{level}"))?;

        cmd!(sh, "{misa_on} decompress -f {rs_cont} -o {on_out}")
            .quiet()
            .run()
            .with_context(|| format!("C++ ASM=ON failed decoding Rust {label} L{level}"))?;
        ensure!(
            fs::read(&on_out)? == expected,
            "byte mismatch: C++ ASM=ON decoded Rust {label} L{level}"
        );
        *on_cnt += 1;

        cmd!(sh, "{misa_off} decompress -f {rs_cont} -o {off_out}")
            .quiet()
            .run()
            .with_context(|| format!("C++ ASM=OFF failed decoding Rust {label} L{level}"))?;
        ensure!(
            fs::read(&off_out)? == expected,
            "byte mismatch: C++ ASM=OFF decoded Rust {label} L{level}"
        );
        *off_cnt += 1;
        Ok(())
    };

    for spec in fixtures::STANDARD_FIXTURES {
        let plain_path = root.join("plain").join(format!("{}.bin", spec.name));
        let expected = fs::read(&plain_path)?;
        for &level in levels {
            let cont_path = root
                .join("streams")
                .join(format!("{}.l{level}.misa77", spec.name));
            let out_path = tmp.path().join(format!("{}.l{level}.out", spec.name));
            cmd!(sh, "{rust_cli} decompress -f {cont_path} -o {out_path}")
                .quiet()
                .run()
                .with_context(|| format!("Rust failed decoding {} L{level}", spec.name))?;
            let actual = fs::read(&out_path)?;
            ensure!(
                actual == expected,
                "byte mismatch decoding {} L{level}",
                spec.name
            );
            cpp_to_rust += 1;

            if rust_encode && is_rust_encode_level(level) {
                verify_rust_encode(
                    level,
                    spec.name,
                    &plain_path,
                    &expected,
                    &mut rust_to_cpp_on,
                    &mut rust_to_cpp_off,
                )?;
            }
        }
    }

    for &sz in fixtures::EDGE_SIZES {
        let plain = fixtures::edge_payload(sz, 0x5151_7777);
        let plain_path = tmp.path().join(format!("edge_{sz}.bin"));
        fs::write(&plain_path, &plain)?;
        let label = format!("edge_{sz}");
        for &level in levels {
            let cont_path = tmp.path().join(format!("edge_{sz}.l{level}.misa77"));
            let out_path = tmp.path().join(format!("edge_{sz}.l{level}.out"));
            let lv_str = level.to_string();
            cmd!(
                sh,
                "{misa_on} compress -l {lv_str} -f {plain_path} -o {cont_path}"
            )
            .quiet()
            .run()?;
            cmd!(sh, "{rust_cli} decompress -f {cont_path} -o {out_path}")
                .quiet()
                .run()
                .with_context(|| format!("Rust failed decoding edge size {sz} L{level}"))?;
            let actual = fs::read(&out_path)?;
            ensure!(actual == plain, "byte mismatch on edge size {sz} L{level}");
            cpp_to_rust += 1;

            if rust_encode && is_rust_encode_level(level) {
                verify_rust_encode(
                    level,
                    &label,
                    &plain_path,
                    &plain,
                    &mut rust_to_cpp_on,
                    &mut rust_to_cpp_off,
                )?;
            }
        }
    }

    if rust_to_cpp_on > 0 || rust_to_cpp_off > 0 {
        println!(
            "Interop PASS: {cpp_to_rust} C++ -> Rust, {rust_to_cpp_on} Rust -> C++ (ASM=ON), {rust_to_cpp_off} Rust -> C++ (ASM=OFF) checks matched byte-for-byte."
        );
    } else {
        println!("Interop PASS: {cpp_to_rust} C++ -> Rust decode checks matched byte-for-byte.");
    }
    Ok(())
}

fn palindrome_order<T: Copy>(items: &[T]) -> Vec<T> {
    let mut order = Vec::with_capacity(items.len() * 2);
    order.extend_from_slice(items);
    order.extend(items.iter().rev().copied());
    order
}

fn median_u64(samples: &[u64]) -> u64 {
    debug_assert!(!samples.is_empty());
    let mut sorted = samples.to_vec();
    sorted.sort_unstable();
    let mid = sorted.len() / 2;
    if sorted.len().is_multiple_of(2) {
        sorted[mid - 1].midpoint(sorted[mid])
    } else {
        sorted[mid]
    }
}

fn combine_bench_outputs(fwd: BenchRawOutput, rev: BenchRawOutput) -> Result<BenchRawOutput> {
    ensure!(
        fwd.impl_name == rev.impl_name,
        "cannot combine mismatched impls: {} vs {}",
        fwd.impl_name,
        rev.impl_name
    );
    ensure!(
        fwd.plain_bytes == rev.plain_bytes && fwd.compressed_bytes == rev.compressed_bytes,
        "cannot combine mismatched stream sizes for {}",
        fwd.impl_name
    );
    ensure!(
        fwd.matches_reference == rev.matches_reference,
        "cannot combine mismatched reference-identity results for {}",
        fwd.impl_name
    );
    let mut pass_ns = Vec::with_capacity(fwd.pass_ns.len() + rev.pass_ns.len());
    pass_ns.extend_from_slice(&fwd.pass_ns);
    pass_ns.extend_from_slice(&rev.pass_ns);
    ensure!(!pass_ns.is_empty(), "empty pass timings for {}", fwd.impl_name);

    let median_ns = median_u64(&pass_ns).max(1);
    let min_ns = *pass_ns.iter().min().unwrap();
    let max_ns = *pass_ns.iter().max().unwrap();
    let median_mb_s = if fwd.plain_bytes == 0 {
        0.0
    } else {
        (fwd.plain_bytes as f64) / (median_ns as f64) * 1_000.0
    };

    Ok(BenchRawOutput {
        impl_name: fwd.impl_name,
        plain_bytes: fwd.plain_bytes,
        compressed_bytes: fwd.compressed_bytes,
        matches_reference: fwd.matches_reference,
        reps_per_pass: fwd.reps_per_pass.min(rev.reps_per_pass),
        pass_ns,
        median_ns,
        min_ns,
        max_ns,
        median_mb_s,
    })
}

fn run_palindrome(
    implementations: &[ImplKind],
    mut run_one: impl FnMut(ImplKind) -> Result<BenchRawOutput>,
) -> Result<BTreeMap<&'static str, BenchRawOutput>> {
    let mut legs = BTreeMap::new();
    for kind in palindrome_order(implementations) {
        let result = run_one(kind)?;
        ensure!(result.impl_name == kind.name(), "unexpected bench implementation {}", result.impl_name);
        legs.entry(kind.json_key()).or_insert_with(Vec::new).push(result);
    }
    legs.into_iter()
        .map(|(name, mut pair)| {
            ensure!(pair.len() == 2, "expected 2 palindrome legs for {name}");
            let reverse = pair.pop().unwrap();
            Ok((name, combine_bench_outputs(pair.pop().unwrap(), reverse)?))
        })
        .collect()
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn run_compare_cpp(
    sh: &Shell,
    target: &Path,
    fx_list: &[String],
    lv_list: &[u8],
    mode: CompareMode,
    passes: usize,
    min_pass_ms: u64,
    core: Option<usize>,
    include_simd: bool,
    ref_override: Option<&Path>,
    allow_unpinned: bool,
) -> Result<()> {
    let root = ensure_oracle(sh, target, ref_override, lv_list, allow_unpinned)?;
    let upstream_rev = read_cached_rev(&root).unwrap_or_else(|| PINNED_UPSTREAM_REV.to_string());
    let cpu_model = detect_cpu_model();
    let passes_per_leg = passes.max(1).div_ceil(2);

    let cpp_asm_on_bench = root.join("build-asm-on/bench_raw");
    let cpp_asm_off_bench = root.join("build-asm-off/bench_raw");
    let cpp_asm_on_cli = root.join("build-asm-on/misa");
    let cpp_asm_off_cli = root.join("build-asm-off/misa");

    let mut rust_scalar_cli = build_rust_cli(sh, target, "release", &[])?;
    let rust_binaries = tempfile::tempdir_in(target)?;
    let rust_simd_cli = if include_simd {
        // Cargo puts both feature variants at the same path.
        let scalar_copy = rust_binaries.path().join("misa77-scalar");
        fs::copy(&rust_scalar_cli, &scalar_copy)?;
        rust_scalar_cli = scalar_copy;
        Some(build_rust_cli(sh, target, "release", &["simd"])?)
    } else {
        None
    };

    let mut active_impls = vec![ImplKind::CppAsmOn, ImplKind::CppAsmOff, ImplKind::RustScalar];
    if rust_simd_cli.is_some() {
        active_impls.push(ImplKind::RustSimd);
    }
    let schedule_order = palindrome_order(&active_impls);
    let order_names: Vec<&str> = schedule_order.iter().map(|i| i.name()).collect();

    if mode == CompareMode::Cli {
        let tmp_base = if Path::new("/dev/shm").is_dir() {
            PathBuf::from("/dev/shm")
        } else {
            env::temp_dir()
        };
        let scratch = tempfile::tempdir_in(tmp_base)?;
        println!(
            "{:<14} {:>4} {:>12} {:>12} {:>12} {:>10}",
            "fixture", "lvl", "cpp-asm-on", "cpp-asm-off", "rust-scalar", "vs asm-on"
        );
        let mut all_results: Vec<Value> = Vec::new();
        for fx in fx_list {
            for &lv in lv_list {
                let cont = root.join("streams").join(format!("{fx}.l{lv}.misa77"));
                let plain = root.join("plain").join(format!("{fx}.bin"));
                let plain_bytes = fs::read(&plain)?;
                let cont_bytes = fs::read(&cont)?;
                let plain_sha = sha256_hex(&plain_bytes);
                let cont_sha = sha256_hex(&cont_bytes);
                let plain_len = plain_bytes.len() as f64;

                let mut samples: BTreeMap<&str, Vec<u64>> = BTreeMap::new();
                for &kind in &schedule_order {
                    let (bin, out_name) = match kind {
                        ImplKind::CppAsmOn => (cpp_asm_on_cli.as_path(), "on.out"),
                        ImplKind::CppAsmOff => (cpp_asm_off_cli.as_path(), "off.out"),
                        ImplKind::RustScalar => (rust_scalar_cli.as_path(), "rs.out"),
                        ImplKind::RustSimd => {
                            (rust_simd_cli.as_deref().unwrap(), "rs-simd.out")
                        }
                    };
                    let leg = time_cli_decompress_passes(
                        bin,
                        &cont,
                        &scratch.path().join(out_name),
                        passes_per_leg,
                        core,
                    )?;
                    samples.entry(kind.json_key()).or_default().extend(leg);
                }

                let t_on = median_u64(&samples["cpp_asm_on"]).max(1);
                let t_off = median_u64(&samples["cpp_asm_off"]).max(1);
                let t_rs = median_u64(&samples["rust_scalar"]).max(1);
                let mb_on = plain_len / (t_on as f64) * 1_000.0;
                let mb_off = plain_len / (t_off as f64) * 1_000.0;
                let mb_rs = plain_len / (t_rs as f64) * 1_000.0;
                println!(
                    "{:<14} L{:<3} {:>9.1} MB/s {:>9.1} MB/s {:>9.1} MB/s {:>8.1}%",
                    fx,
                    lv,
                    mb_on,
                    mb_off,
                    mb_rs,
                    100.0 * mb_rs / mb_on
                );
                let mut row = serde_json::json!({
                    "fixture": fx,
                    "level": lv,
                    "plain_bytes": plain_bytes.len(),
                    "plain_sha256": plain_sha,
                    "container_bytes": cont_bytes.len(),
                    "container_sha256": cont_sha,
                    "order": order_names,
                    "cpp_asm_on": { "pass_ns": samples["cpp_asm_on"], "median_ns": t_on, "median_mb_s": mb_on },
                    "cpp_asm_off": { "pass_ns": samples["cpp_asm_off"], "median_ns": t_off, "median_mb_s": mb_off },
                    "rust_scalar": { "pass_ns": samples["rust_scalar"], "median_ns": t_rs, "median_mb_s": mb_rs },
                });
                if let Some(simd_ns) = samples.get("rust_simd") {
                    let t_simd = median_u64(simd_ns).max(1);
                    let mb_simd = plain_len / (t_simd as f64) * 1_000.0;
                    println!(
                        "  -> rust-simd: {:.1} MB/s ({:.1}% of asm-on, {:.1}% of asm-off)",
                        mb_simd,
                        100.0 * mb_simd / mb_on,
                        100.0 * mb_simd / mb_off,
                    );
                    row["rust_simd"] = serde_json::json!({
                        "pass_ns": simd_ns,
                        "median_ns": t_simd,
                        "median_mb_s": mb_simd,
                    });
                }
                all_results.push(row);
            }
        }
        let report = serde_json::json!({
            "schema_version": 1,
            "mode": "cli",
            "upstream_rev": upstream_rev,
            "cpu_model": cpu_model,
            "cpu_core_pin": core,
            "schedule": "balanced_palindrome",
            "passes_requested": passes,
            "passes_per_leg": passes_per_leg,
            "results": all_results,
        });
        let out_dir = tempfile::Builder::new()
            .prefix("compare-")
            .tempdir_in(target)?
            .keep();
        let json_path = out_dir.join("compare.json");
        fs::write(&json_path, serde_json::to_string_pretty(&report)?)?;
        println!("\nSaved JSON: {}", json_path.display());
        return Ok(());
    }

    println!(
        "{:<12} {:>3} {:>7} {:>12} {:>12} {:>12} {:>10} {:>10}",
        "fixture", "lvl", "ratio", "cpp-asm-on", "cpp-asm-off", "rust-scalar", "%asm-on", "%asm-off"
    );
    let mut all_results: Vec<Value> = Vec::new();
    for fx in fx_list {
        for &lv in lv_list {
            let raw = root.join("streams").join(format!("{fx}.l{lv}.raw"));
            let plain = root.join("plain").join(format!("{fx}.bin"));
            let raw_bytes = fs::read(&raw)?;
            let plain_bytes = fs::read(&plain)?;
            let raw_sha = sha256_hex(&raw_bytes);
            let plain_sha = sha256_hex(&plain_bytes);

            let bench = RawBench {
                raw: &raw,
                plain: &plain,
                passes: passes_per_leg,
                min_pass_ms,
                core,
            };
            let combined = run_palindrome(&active_impls, |kind| {
                let bin = match kind {
                    ImplKind::CppAsmOn => &cpp_asm_on_bench,
                    ImplKind::CppAsmOff => &cpp_asm_off_bench,
                    ImplKind::RustScalar => &rust_scalar_cli,
                    ImplKind::RustSimd => rust_simd_cli.as_ref().unwrap(),
                };
                bench.run(kind, bin, None)
            })?;

            let r_on = &combined["cpp_asm_on"];
            let r_off = &combined["cpp_asm_off"];
            let r_rs = &combined["rust_scalar"];
            let pct = 100.0 * (r_on.compressed_bytes as f64) / (r_on.plain_bytes.max(1) as f64);
            println!(
                "{:<12} L{:<2} {:>6.1}% {:>9.1} MB/s {:>9.1} MB/s {:>9.1} MB/s {:>9.1}% {:>9.1}%",
                fx,
                lv,
                pct,
                r_on.median_mb_s,
                r_off.median_mb_s,
                r_rs.median_mb_s,
                100.0 * r_rs.median_mb_s / r_on.median_mb_s,
                100.0 * r_rs.median_mb_s / r_off.median_mb_s,
            );
            let mut row = serde_json::json!({
                "fixture": fx,
                "level": lv,
                "plain_bytes": plain_bytes.len(),
                "plain_sha256": plain_sha,
                "raw_bytes": raw_bytes.len(),
                "raw_sha256": raw_sha,
                "order": order_names,
                "cpp_asm_on": r_on,
                "cpp_asm_off": r_off,
                "rust_scalar": r_rs,
            });
            if let Some(r_simd) = combined.get("rust_simd") {
                println!(
                    "  -> rust-simd: {:.1} MB/s ({:.1}% of asm-on, {:.1}% of asm-off)",
                    r_simd.median_mb_s,
                    100.0 * r_simd.median_mb_s / r_on.median_mb_s,
                    100.0 * r_simd.median_mb_s / r_off.median_mb_s,
                );
                row["rust_simd"] = serde_json::to_value(r_simd)?;
            }
            all_results.push(row);
        }
    }

    let report = serde_json::json!({
        "schema_version": 1,
        "mode": "mem",
        "upstream_rev": upstream_rev,
        "cpu_model": cpu_model,
        "cpu_core_pin": core,
        "schedule": "balanced_palindrome",
        "passes_requested": passes,
        "passes_per_leg": passes_per_leg,
        "min_pass_ms": min_pass_ms,
        "results": all_results,
    });

    let out_dir = tempfile::Builder::new()
        .prefix("compare-")
        .tempdir_in(target)?
        .keep();
    let json_path = out_dir.join("compare.json");
    fs::write(&json_path, serde_json::to_string_pretty(&report)?)?;
    println!("\nSaved JSON: {}", json_path.display());
    Ok(())
}

fn spawn_with_optional_taskset(core: Option<usize>, bin: &Path) -> Command {
    if let Some(c) = core {
        let mut cmd = Command::new("taskset");
        cmd.args(["-c", &c.to_string()]).arg(bin);
        cmd
    } else {
        Command::new(bin)
    }
}

struct RawBench<'a> {
    raw: &'a Path,
    plain: &'a Path,
    passes: usize,
    min_pass_ms: u64,
    core: Option<usize>,
}

impl RawBench<'_> {
    fn run(&self, kind: ImplKind, bin: &Path, encode_level: Option<u8>) -> Result<BenchRawOutput> {
        let mut command = spawn_with_optional_taskset(self.core, bin);
        let passes = self.passes.to_string();
        let min_pass_ms = self.min_pass_ms.to_string();
        match kind {
            ImplKind::CppAsmOn | ImplKind::CppAsmOff => {
                command
                    .arg(kind.name())
                    .arg(self.raw)
                    .arg(self.plain)
                    .args([passes, min_pass_ms]);
                if let Some(level) = encode_level {
                    command.arg(level.to_string());
                }
            }
            ImplKind::RustScalar | ImplKind::RustSimd => {
                command
                    .arg("bench-raw")
                    .arg(self.raw)
                    .arg(self.plain)
                    .args(["--passes", &passes, "--min-pass-ms", &min_pass_ms]);
                if let Some(level) = encode_level {
                    command.arg("--encode-level").arg(level.to_string());
                }
            }
        }
        let out = command.output().with_context(|| format!("failed to execute {}", bin.display()))?;
        ensure!(
            out.status.success(),
            "{} bench failed: {}",
            kind.name(),
            String::from_utf8_lossy(&out.stderr)
        );
        serde_json::from_slice(&out.stdout).with_context(|| format!("invalid JSON from {}", bin.display()))
    }
}

fn time_cli_decompress_passes(
    bin: &Path,
    cont: &Path,
    out_file: &Path,
    passes: usize,
    core: Option<usize>,
) -> Result<Vec<u64>> {
    let mut times = Vec::with_capacity(passes);
    for i in 0..=passes {
        let t0 = std::time::Instant::now();
        let status = spawn_with_optional_taskset(core, bin)
            .args(["decompress", "-f"])
            .arg(cont)
            .arg("-o")
            .arg(out_file)
            .status()?;
        ensure!(status.success(), "CLI decompress failed for {}", bin.display());
        let ns = t0.elapsed().as_nanos() as u64;
        if i > 0 {
            times.push(ns.max(1));
        }
    }
    Ok(times)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn palindrome_order_is_symmetric() {
        assert_eq!(
            palindrome_order(&[
                ImplKind::CppAsmOn,
                ImplKind::CppAsmOff,
                ImplKind::RustScalar,
                ImplKind::RustSimd,
            ]),
            vec![
                ImplKind::CppAsmOn,
                ImplKind::CppAsmOff,
                ImplKind::RustScalar,
                ImplKind::RustSimd,
                ImplKind::RustSimd,
                ImplKind::RustScalar,
                ImplKind::CppAsmOff,
                ImplKind::CppAsmOn,
            ]
        );
    }

    #[test]
    fn combine_bench_outputs_merges_and_recomputes_stats() {
        let fwd = BenchRawOutput {
            impl_name: "rust-simd".into(),
            plain_bytes: 1_000_000,
            compressed_bytes: 250_000,
            matches_reference: Some(true),
            reps_per_pass: 100,
            pass_ns: vec![200_000, 210_000, 220_000],
            median_ns: 210_000,
            min_ns: 200_000,
            max_ns: 220_000,
            median_mb_s: 0.0,
        };
        let rev = BenchRawOutput {
            impl_name: "rust-simd".into(),
            plain_bytes: 1_000_000,
            compressed_bytes: 250_000,
            matches_reference: Some(true),
            reps_per_pass: 90,
            pass_ns: vec![230_000, 190_000, 240_000],
            median_ns: 230_000,
            min_ns: 190_000,
            max_ns: 240_000,
            median_mb_s: 0.0,
        };
        let merged = combine_bench_outputs(fwd, rev).unwrap();
        assert_eq!(merged.pass_ns.len(), 6);
        assert_eq!(merged.reps_per_pass, 90);
        assert_eq!(merged.matches_reference, Some(true));
        assert_eq!(merged.min_ns, 190_000);
        assert_eq!(merged.max_ns, 240_000);
        // Sorted: [190k, 200k, 210k, 220k, 230k, 240k] -> median = (210k + 220k) / 2 = 215k
        assert_eq!(merged.median_ns, 215_000);
        let expected_mb_s = (1_000_000.0 / 215_000.0) * 1_000.0;
        assert!((merged.median_mb_s - expected_mb_s).abs() < 1e-6);
    }

    #[test]
    fn combine_bench_outputs_handles_empty_plain() {
        let leg = BenchRawOutput {
            impl_name: "cpp-asm-on".into(),
            plain_bytes: 0,
            compressed_bytes: 8,
            matches_reference: None,
            reps_per_pass: 1000,
            pass_ns: vec![5],
            median_ns: 5,
            min_ns: 5,
            max_ns: 5,
            median_mb_s: 0.0,
        };
        let merged = combine_bench_outputs(leg.clone(), leg).unwrap();
        assert_eq!(merged.median_mb_s, 0.0);
        assert_eq!(merged.pass_ns, vec![5, 5]);
        assert_eq!(merged.matches_reference, None);
    }

    #[test]
    fn cpu_model_is_non_empty() {
        assert!(!detect_cpu_model().is_empty());
    }
}
