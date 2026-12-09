//! Verified Silesia scorecard using the same warm-memory harnesses as compare-cpp.

use std::{fmt::Write as _, num::NonZeroUsize, process::Stdio};

use clap::Args;

use super::*;
use crate::parse_levels;

const CORPUS_URL: &str =
    "https://raw.githubusercontent.com/DataCompression/corpus-collection/d59143a41cc7d65063a70e86063a3c39aeae6d9f/Silesia-Corpus/silesia.zip";
const CORPUS_SHA: &str = "1b39576418fa3ebb09cf0ceab59bf1cb9fa262c19d9dc6d3cda1e4fae7910a09";
const FILES: &[&str] = &[
    "dickens", "mozilla", "mr", "nci", "ooffice", "osdb", "reymont", "samba", "sao", "webster",
    "xml", "x-ray",
];
const ALL_IMPLEMENTATIONS: [ImplKind; 4] = [
    ImplKind::CppAsmOn,
    ImplKind::CppAsmOff,
    ImplKind::RustScalar,
    ImplKind::RustSimd,
];
const MIN_PASS_MS: u64 = 25;
const SCHEMA_VERSION: u32 = 2;

#[derive(Args)]
pub(crate) struct Options {
    /// Benchmark only dickens and sao.
    #[arg(long, conflicts_with = "files")]
    quick: bool,
    /// Comma-separated Silesia member names (default: all twelve).
    #[arg(long)]
    files: Option<String>,
    /// Comma-separated compression levels, or "all" (1-6, 11-13).
    #[arg(long, default_value = "all")]
    levels: String,
    /// Pin timed processes to this logical CPU using taskset.
    #[arg(long)]
    core: Option<usize>,
    /// Compare matching rows with a previous comparison-report run directory.
    #[arg(long)]
    before: Option<PathBuf>,
    /// A local copy of the pinned Silesia ZIP (default: download and cache it).
    #[arg(long)]
    corpus: Option<PathBuf>,
    /// Pinned upstream checkout (defaults to $MISA77_REF_DIR or ~/archive/...).
    #[arg(long)]
    ref_dir: Option<PathBuf>,
    /// Timed passes per palindrome leg (each implementation runs two legs).
    #[arg(long, default_value = "2")]
    passes_per_leg: NonZeroUsize,
    /// Skip the Rust SIMD build and measure only C++ ASM=ON, C++ ASM=OFF, and Rust scalar.
    #[arg(long)]
    no_simd: bool,
}

#[derive(Serialize, Deserialize)]
struct Run {
    schema_version: u32,
    corpus_url: String,
    corpus_sha256: String,
    upstream_rev: String,
    cpu_model: String,
    cpu_core_pin: Option<usize>,
    include_simd: bool,
    passes_per_leg: usize,
    min_pass_ms: u64,
    decode_order: Vec<String>,
    encode_order: Vec<String>,
    binaries_sha256: BTreeMap<String, String>,
    before: Option<PathBuf>,
    results: Vec<Case>,
}

#[derive(Serialize, Deserialize)]
struct Case {
    #[serde(flatten)]
    freeze: CustomManifestEntry,
    decode: BTreeMap<String, Measurement>,
    encode: BTreeMap<String, Measurement>,
}

#[derive(Serialize, Deserialize)]
struct Measurement {
    #[serde(flatten)]
    timing: BenchRawOutput,
    compressed_pct: f64,
    vs_cpp_asm_on_pct: Option<f64>,
    vs_cpp_asm_off_pct: Option<f64>,
    throughput_change_pct: Option<f64>,
    compressed_change_pp: Option<f64>,
}

fn active_implementations(include_simd: bool) -> &'static [ImplKind] {
    if include_simd {
        &ALL_IMPLEMENTATIONS
    } else {
        &ALL_IMPLEMENTATIONS[..3]
    }
}

fn selected_files(quick: bool, files: Option<&str>) -> Result<Vec<&'static str>> {
    match files {
        Some(files) => {
            let mut selected = Vec::new();
            for name in files.split(',').map(str::trim) {
                let member = FILES
                    .iter()
                    .copied()
                    .find(|&known| name == known)
                    .with_context(|| {
                        format!(
                            "unknown Silesia file {name:?}; choose from {}",
                            FILES.join(", ")
                        )
                    })?;
                if !selected.contains(&member) {
                    selected.push(member);
                }
            }
            Ok(selected)
        }
        None if quick => Ok(vec!["dickens", "sao"]),
        None => Ok(FILES.to_vec()),
    }
}

fn verify_zip(path: &Path) -> Result<()> {
    let data = fs::read(path).with_context(|| format!("reading {}", path.display()))?;
    ensure!(
        sha256_hex(&data) == CORPUS_SHA,
        "Silesia ZIP SHA-256 mismatch: {}",
        path.display()
    );
    Ok(())
}

fn verified_zip(sh: &Shell, cache: &Path, corpus: Option<&Path>) -> Result<PathBuf> {
    let zip = if let Some(path) = corpus {
        std::path::absolute(path)?
    } else {
        let cached = cache.join("silesia.zip");
        if !cached.exists() {
            let staged = tempfile::NamedTempFile::new_in(cache)?;
            let path = staged.path();
            eprintln!("Downloading the pinned Silesia ZIP");
            cmd!(
                sh,
                "curl --fail --location --silent --show-error --max-time 180 -o {path} {CORPUS_URL}"
            )
            .run()?;
            verify_zip(path)?;
            staged.persist(&cached)?;
            return Ok(cached);
        }
        cached
    };
    verify_zip(&zip)?;
    Ok(zip)
}

fn extract_members(zip: &Path, dir: &Path, names: &[&str]) -> Result<()> {
    for name in names {
        let output = fs::File::create(dir.join(name))?;
        let status = Command::new("unzip")
            .arg("-p")
            .arg(zip)
            .arg(name)
            .stdout(Stdio::from(output))
            .status()
            .context("running unzip")?;
        ensure!(
            status.success(),
            "extracting Silesia member {name} failed: {status}"
        );
    }
    Ok(())
}

fn load_baseline(
    before_dir: &Path,
    names: &[&str],
    levels: &[u8],
    cpu_model: &str,
    core: Option<usize>,
    passes: usize,
) -> Result<Run> {
    let path = before_dir.join("report.json");
    let run: Run = serde_json::from_slice(
        &fs::read(&path).with_context(|| format!("reading baseline {}", path.display()))?,
    )
    .with_context(|| format!("invalid baseline {}", path.display()))?;
    ensure!(
        run.schema_version == SCHEMA_VERSION
            && run.upstream_rev == PINNED_UPSTREAM_REV
            && run.corpus_sha256 == CORPUS_SHA,
        "incompatible comparison-report baseline: {}",
        path.display()
    );
    ensure!(
        run.cpu_model == cpu_model
            && run.cpu_core_pin == core
            && run.passes_per_leg == passes
            && run.min_pass_ms == MIN_PASS_MS,
        "baseline and current run must use the same CPU model, core pin and pass settings"
    );
    ensure!(
        run.results.iter().any(|case| {
            names.contains(&case.freeze.name.as_str()) && levels.contains(&case.freeze.level)
        }),
        "baseline has no matching files and levels"
    );
    Ok(run)
}

fn matching_case<'a>(
    before: Option<&'a Run>,
    entry: &CustomManifestEntry,
) -> Result<Option<&'a Case>> {
    let previous = before.and_then(|run| {
        run.results
            .iter()
            .find(|case| case.freeze.name == entry.name && case.freeze.level == entry.level)
    });
    if let Some(case) = previous {
        ensure!(
            case.freeze.plain_sha256 == entry.plain_sha256
                && case.freeze.raw_sha256 == entry.raw_sha256
                && case.freeze.container_sha256 == entry.container_sha256,
            "baseline input or frozen archive differs for {} L{}",
            entry.name,
            entry.level
        );
    }
    Ok(previous)
}

fn speed_ratio_pct(mb_s: f64, reference_mb_s: Option<f64>) -> Option<f64> {
    let denom = reference_mb_s?;
    if denom.is_finite() && denom > 0.0 && mb_s.is_finite() {
        Some(100.0 * mb_s / denom)
    } else {
        None
    }
}

fn build_measurements(
    timings: BTreeMap<&'static str, BenchRawOutput>,
    prior: Option<&BTreeMap<String, Measurement>>,
) -> Result<BTreeMap<String, Measurement>> {
    let asm_on_mb_s = timings
        .get(ImplKind::CppAsmOn.json_key())
        .map(|row| row.median_mb_s);
    let asm_off_mb_s = timings
        .get(ImplKind::CppAsmOff.json_key())
        .map(|row| row.median_mb_s);

    timings
        .into_iter()
        .map(|(name, timing)| {
            let compressed_pct = if timing.plain_bytes == 0 {
                0.0
            } else {
                100.0 * timing.compressed_bytes as f64 / timing.plain_bytes as f64
            };
            let vs_cpp_asm_on_pct = speed_ratio_pct(timing.median_mb_s, asm_on_mb_s);
            let vs_cpp_asm_off_pct = speed_ratio_pct(timing.median_mb_s, asm_off_mb_s);
            let baseline = prior.and_then(|rows| rows.get(name));
            if let Some(row) = baseline {
                ensure!(
                    row.timing.median_mb_s.is_finite() && row.timing.median_mb_s > 0.0,
                    "invalid baseline throughput for {name}"
                );
            }
            Ok((
                name.to_string(),
                Measurement {
                    throughput_change_pct: baseline
                        .map(|row| 100.0 * (timing.median_mb_s / row.timing.median_mb_s - 1.0)),
                    compressed_change_pp: baseline.map(|row| compressed_pct - row.compressed_pct),
                    timing,
                    compressed_pct,
                    vs_cpp_asm_on_pct,
                    vs_cpp_asm_off_pct,
                },
            ))
        })
        .collect()
}

pub(crate) fn run(sh: &Shell, target: &Path, options: Options) -> Result<()> {
    let names = selected_files(options.quick, options.files.as_deref())?;
    let levels = parse_levels(&options.levels)?;
    let passes = options.passes_per_leg.get();
    let include_simd = !options.no_simd;
    let implementations = active_implementations(include_simd);
    let cpu_model = detect_cpu_model();
    let before_path = options.before.as_deref().map(std::path::absolute).transpose()?;
    let before = before_path
        .as_deref()
        .map(|dir| load_baseline(dir, &names, &levels, &cpu_model, options.core, passes))
        .transpose()?;
    if let Some(core) = options.core {
        let status = spawn_with_optional_taskset(Some(core), Path::new("true"))
            .status()
            .context("checking CPU affinity with taskset")?;
        ensure!(status.success(), "cannot pin benchmark processes to CPU {core}");
    }

    let base = target.join("comparison-report");
    let cache = base.join("cache");
    let runs = base.join("runs");
    fs::create_dir_all(&cache)?;
    fs::create_dir_all(&runs)?;
    // One scorecard invocation owns both the shared freeze cache and its measurement window.
    let lock = fs::OpenOptions::new()
        .write(true)
        .create(true)
        .truncate(false)
        .open(cache.join("run.lock"))?;
    lock.lock()?;
    let zip = verified_zip(sh, &cache, options.corpus.as_deref())?;
    let inputs = tempfile::tempdir_in(&cache)?;
    extract_members(&zip, inputs.path(), &names)?;
    let (root, rev) = ensure_oracle_binaries(sh, &cache, options.ref_dir.as_deref(), false)?;
    let (corpus_dir, entries) =
        prepare_custom_corpus(sh, &root, "silesia", inputs.path(), &names, &levels)?;
    drop(inputs);
    let previous: Vec<_> = entries
        .iter()
        .map(|entry| matching_case(before.as_ref(), entry))
        .collect::<Result<_>>()?;

    let scratch = tempfile::tempdir_in(&base)?;
    // Cargo writes both scalar and SIMD feature variants of misa77-cli to the same target path,
    // so snapshot each variant into scratch before building the next.
    let rust_scalar = build_rust_cli(sh, target, "release", &[])?;
    let rust_scalar_copy = scratch
        .path()
        .join(format!("misa77-scalar{}", std::env::consts::EXE_SUFFIX));
    fs::copy(&rust_scalar, &rust_scalar_copy)?;

    let rust_simd_copy = if include_simd {
        let rust_simd = build_rust_cli(sh, target, "release", &["simd"])?;
        let copy = scratch
            .path()
            .join(format!("misa77-simd{}", std::env::consts::EXE_SUFFIX));
        fs::copy(&rust_simd, &copy)?;
        Some(copy)
    } else {
        None
    };

    let cpp_asm_on = root.join("build-asm-on/bench_raw");
    let cpp_asm_off = root.join("build-asm-off/bench_raw");
    let bin_for = |kind: ImplKind| -> &Path {
        match kind {
            ImplKind::CppAsmOn => &cpp_asm_on,
            ImplKind::CppAsmOff => &cpp_asm_off,
            ImplKind::RustScalar => &rust_scalar_copy,
            ImplKind::RustSimd => rust_simd_copy
                .as_deref()
                .expect("RustSimd binary missing when SIMD is enabled"),
        }
    };
    let binaries_sha256 = implementations
        .iter()
        .map(|&kind| Ok((kind.name().to_string(), sha256_hex(&fs::read(bin_for(kind))?))))
        .collect::<Result<_>>()?;

    let mut results = Vec::new();
    for (entry, previous) in entries.into_iter().zip(previous) {
        let plain = corpus_dir.join("plain").join(format!("{}.bin", entry.name));
        let raw = corpus_dir
            .join("streams")
            .join(format!("{}.l{}.raw", entry.name, entry.level));
        let bench = RawBench {
            raw: &raw,
            plain: &plain,
            passes,
            min_pass_ms: MIN_PASS_MS,
            core: options.core,
        };
        eprintln!("Measuring {} L{}", entry.name, entry.level);
        let measure = |encode_level, prior: Option<&BTreeMap<String, Measurement>>| {
            let timings = run_palindrome(implementations, |kind| {
                let result = bench.run(kind, bin_for(kind), encode_level)?;
                ensure!(
                    result.plain_bytes == entry.plain_bytes && result.pass_ns.len() == passes,
                    "unexpected input size or sample count from {}",
                    kind.name()
                );
                if encode_level.is_none() {
                    ensure!(
                        result.compressed_bytes == entry.raw_bytes,
                        "unexpected frozen stream size from {}",
                        kind.name()
                    );
                } else {
                    ensure!(
                        result.matches_reference.is_some(),
                        "missing reference byte-identity comparison from {}",
                        kind.name()
                    );
                }
                Ok(result)
            })?;
            build_measurements(timings, prior)
        };
        let decode = measure(None, previous.map(|case| &case.decode))
            .with_context(|| format!("decoding {} L{}", entry.name, entry.level))?;
        let encode = measure(Some(entry.level), previous.map(|case| &case.encode))
            .with_context(|| format!("encoding {} L{}", entry.name, entry.level))?;
        results.push(Case {
            freeze: entry,
            decode,
            encode,
        });
    }

    let order: Vec<String> = palindrome_order(implementations)
        .iter()
        .map(|kind| kind.name().to_string())
        .collect();
    let report = Run {
        schema_version: SCHEMA_VERSION,
        corpus_url: CORPUS_URL.to_string(),
        corpus_sha256: CORPUS_SHA.to_string(),
        upstream_rev: rev,
        cpu_model,
        cpu_core_pin: options.core,
        include_simd,
        passes_per_leg: passes,
        min_pass_ms: MIN_PASS_MS,
        decode_order: order.clone(),
        encode_order: order,
        binaries_sha256,
        before: before_path,
        results,
    };
    publish(&runs, &report)
}

fn publish(runs: &Path, report: &Run) -> Result<()> {
    let staged = tempfile::Builder::new().prefix(".staging-").tempdir_in(runs)?;
    let (tsv, markdown) = render_tables(report)?;
    fs::write(staged.path().join("report.tsv"), tsv)?;
    fs::write(staged.path().join("report.md"), markdown)?;
    fs::write(
        staged.path().join("report.json"),
        serde_json::to_vec_pretty(report)?,
    )?;
    let suffix = staged
        .path()
        .file_name()
        .unwrap()
        .to_str()
        .unwrap()
        .trim_start_matches(".staging-");
    let dest = runs.join(format!("run-{suffix}"));
    fs::rename(staged.path(), &dest)?;
    println!("Silesia comparison report: {}", dest.display());
    Ok(())
}

#[derive(Default)]
struct ImplAggregate {
    files: usize,
    plain_bytes: u128,
    compressed_bytes: u128,
    median_ns: u128,
}

impl ImplAggregate {
    fn add(&mut self, row: &Measurement) {
        self.files += 1;
        self.plain_bytes += row.timing.plain_bytes as u128;
        self.compressed_bytes += row.timing.compressed_bytes as u128;
        self.median_ns += u128::from(row.timing.median_ns);
    }

    fn mb_s(&self) -> Option<f64> {
        if self.files == 0 || self.median_ns == 0 {
            None
        } else {
            Some(self.plain_bytes as f64 * 1_000.0 / self.median_ns as f64)
        }
    }

    fn compressed_pct(&self) -> Option<f64> {
        if self.files == 0 || self.plain_bytes == 0 {
            None
        } else {
            Some(self.compressed_bytes as f64 * 100.0 / self.plain_bytes as f64)
        }
    }
}

#[derive(Default)]
struct LevelSummary {
    files: usize,
    by_impl: [ImplAggregate; 4],
    rust_byte_identical_files: usize,
    rust_checked_files: usize,
}

fn impl_index(kind: ImplKind) -> usize {
    match kind {
        ImplKind::CppAsmOn => 0,
        ImplKind::CppAsmOff => 1,
        ImplKind::RustScalar => 2,
        ImplKind::RustSimd => 3,
    }
}

fn format_opt_f64(value: Option<f64>, decimals: usize) -> String {
    value.map_or_else(|| "-".into(), |n| format!("{n:.decimals$}"))
}

fn format_opt_pct(value: Option<f64>) -> String {
    value.map_or_else(|| "-".into(), |n| format!("{n:.1}%"))
}

fn format_byte_identical(value: Option<bool>) -> &'static str {
    match value {
        Some(true) => "yes",
        Some(false) => "no",
        None => "-",
    }
}

fn render_tables(report: &Run) -> Result<(String, String)> {
    let columns = [
        "File",
        "Level",
        "Operation",
        "Implementation",
        "Plain bytes",
        "Raw bytes",
        "Median ns",
        "MB/s",
        "Compressed %",
        "vs ASM=ON %",
        "vs ASM=OFF %",
        "Byte-Identical",
        "Throughput Δ %",
        "Size Δ pp",
    ];
    let mut tsv = columns.join("\t");
    tsv.push('\n');

    let impl_list = active_implementations(report.include_simd)
        .iter()
        .map(|kind| kind.display_name())
        .collect::<Vec<_>>()
        .join(", ");
    let mut md = format!(
        "# Silesia comparison\n\nUpstream `{}`, CPU: {}, core pin: {}, implementations: {}.\n\n\
         Warm in-memory codec calls, {} passes per palindrome leg (minimum target {} ms per pass). \
         Each job verifies exact decoded plaintext bytes against the verified corpus before timing. \
         Decode uses one frozen C++ ASM=ON stream per file and level; size excludes the six-byte container header. \
         Encode covers all selected levels (L1–L6, L11–L13) across every active implementation and checks exact byte-identity against the frozen C++ ASM=ON stream. \
         MB/s uses plaintext bytes and decimal megabytes.\n\n",
        report.upstream_rev,
        report.cpu_model,
        report
            .cpu_core_pin
            .map_or_else(|| "none".into(), |core| core.to_string()),
        impl_list,
        report.passes_per_leg,
        report.min_pass_ms,
    );
    if let Some(before) = &report.before {
        writeln!(
            md,
            "Baseline: `{}`. Deltas are current versus baseline on matching rows; size changes are percentage points. A dash marks an unmatched row.\n",
            before.display()
        )?;
    }

    // Aggregate bytes and median times over selected files per (level, operation).
    let mut summaries: BTreeMap<(u8, &'static str), LevelSummary> = BTreeMap::new();
    for case in &report.results {
        for (operation, measurements) in [("decode", &case.decode), ("encode", &case.encode)] {
            let summary = summaries.entry((case.freeze.level, operation)).or_default();
            summary.files += 1;
            for kind in ALL_IMPLEMENTATIONS {
                if let Some(row) = measurements.get(kind.json_key()) {
                    summary.by_impl[impl_index(kind)].add(row);
                }
            }
            if operation == "encode" {
                let rust_rows: Vec<&Measurement> = [ImplKind::RustScalar, ImplKind::RustSimd]
                    .into_iter()
                    .filter_map(|kind| measurements.get(kind.json_key()))
                    .collect();
                if !rust_rows.is_empty()
                    && rust_rows.iter().all(|row| row.timing.matches_reference.is_some())
                {
                    summary.rust_checked_files += 1;
                    if rust_rows
                        .iter()
                        .all(|row| row.timing.matches_reference == Some(true))
                    {
                        summary.rust_byte_identical_files += 1;
                    }
                }
            }
        }
    }

    writeln!(
        md,
        "## Selected corpus by level\n\nThroughput uses total plaintext bytes divided by the sum of per-file median times. \
         Ratio % is the aggregate compressed ratio of the C++ ASM=ON stream; Byte-Identical counts files where all active Rust encoders matched C++ ASM=ON byte-for-byte.\n"
    )?;
    writeln!(
        md,
        "| Level | Operation | Files | Ratio % | C++ ASM=ON (MB/s) | C++ ASM=OFF (MB/s) | Rust Scalar (MB/s) | Rust SIMD (MB/s) | Scalar / ASM=ON | SIMD / ASM=ON | SIMD / ASM=OFF | Byte-Identical |"
    )?;
    writeln!(
        md,
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |"
    )?;
    for ((level, operation), summary) in summaries {
        let on = summary.by_impl[impl_index(ImplKind::CppAsmOn)].mb_s();
        let off = summary.by_impl[impl_index(ImplKind::CppAsmOff)].mb_s();
        let scalar = summary.by_impl[impl_index(ImplKind::RustScalar)].mb_s();
        let simd = summary.by_impl[impl_index(ImplKind::RustSimd)].mb_s();
        let ratio = summary.by_impl[impl_index(ImplKind::CppAsmOn)].compressed_pct();
        let scalar_vs_on = scalar.and_then(|s| speed_ratio_pct(s, on));
        let simd_vs_on = simd.and_then(|s| speed_ratio_pct(s, on));
        let simd_vs_off = simd.and_then(|s| speed_ratio_pct(s, off));
        let identical = if operation == "encode" && summary.rust_checked_files > 0 {
            let tag = if summary.rust_byte_identical_files == summary.rust_checked_files {
                "yes"
            } else {
                "no"
            };
            format!(
                "{tag} ({}/{})",
                summary.rust_byte_identical_files, summary.rust_checked_files
            )
        } else {
            "-".to_string()
        };
        writeln!(
            md,
            "| L{level} | {operation} | {} | {} | {} | {} | {} | {} | {} | {} | {} | {identical} |",
            summary.files,
            format_opt_f64(ratio, 3),
            format_opt_f64(on, 1),
            format_opt_f64(off, 1),
            format_opt_f64(scalar, 1),
            format_opt_f64(simd, 1),
            format_opt_pct(scalar_vs_on),
            format_opt_pct(simd_vs_on),
            format_opt_pct(simd_vs_off),
        )?;
    }

    writeln!(md, "\n## Per-file results\n")?;
    writeln!(md, "| {} |", columns.join(" | "))?;
    writeln!(md, "| {} |", ["---"; 14].join(" | "))?;
    for case in &report.results {
        for (operation, measurements) in [("decode", &case.decode), ("encode", &case.encode)] {
            for kind in ALL_IMPLEMENTATIONS {
                let Some(row) = measurements.get(kind.json_key()) else {
                    continue;
                };
                let delta =
                    |value: Option<f64>| value.map_or_else(|| "-".into(), |n| format!("{n:+.3}"));
                let cells = [
                    case.freeze.name.clone(),
                    format!("L{}", case.freeze.level),
                    operation.to_string(),
                    kind.display_name().to_string(),
                    row.timing.plain_bytes.to_string(),
                    row.timing.compressed_bytes.to_string(),
                    row.timing.median_ns.to_string(),
                    format!("{:.3}", row.timing.median_mb_s),
                    format!("{:.3}", row.compressed_pct),
                    format_opt_f64(row.vs_cpp_asm_on_pct, 1),
                    format_opt_f64(row.vs_cpp_asm_off_pct, 1),
                    format_byte_identical(row.timing.matches_reference).to_string(),
                    delta(row.throughput_change_pct),
                    delta(row.compressed_change_pp),
                ];
                writeln!(tsv, "{}", cells.join("\t"))?;
                writeln!(md, "| {} |", cells.join(" | "))?;
            }
        }
    }
    Ok((tsv, md))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_timing(
        kind: ImplKind,
        plain_bytes: usize,
        compressed_bytes: usize,
        median_ns: u64,
        matches_reference: Option<bool>,
    ) -> BenchRawOutput {
        BenchRawOutput {
            impl_name: kind.name().to_string(),
            plain_bytes,
            compressed_bytes,
            matches_reference,
            reps_per_pass: 4,
            pass_ns: vec![median_ns, median_ns],
            median_ns,
            min_ns: median_ns,
            max_ns: median_ns,
            median_mb_s: (plain_bytes as f64) / (median_ns as f64) * 1_000.0,
        }
    }

    fn sample_case(
        name: &str,
        level: u8,
        include_simd: bool,
        rust_matches_ref: bool,
        prior: Option<&Case>,
    ) -> Case {
        let plain = 1_000_000;
        let raw = 400_000;
        let rust_raw = if rust_matches_ref { raw } else { raw + 1_000 };

        let mut decode_timings = BTreeMap::new();
        decode_timings.insert(
            ImplKind::CppAsmOn.json_key(),
            sample_timing(ImplKind::CppAsmOn, plain, raw, 200_000, None),
        );
        decode_timings.insert(
            ImplKind::CppAsmOff.json_key(),
            sample_timing(ImplKind::CppAsmOff, plain, raw, 250_000, None),
        );
        decode_timings.insert(
            ImplKind::RustScalar.json_key(),
            sample_timing(ImplKind::RustScalar, plain, raw, 400_000, None),
        );
        if include_simd {
            decode_timings.insert(
                ImplKind::RustSimd.json_key(),
                sample_timing(ImplKind::RustSimd, plain, raw, 210_000, None),
            );
        }

        let mut encode_timings = BTreeMap::new();
        encode_timings.insert(
            ImplKind::CppAsmOn.json_key(),
            sample_timing(ImplKind::CppAsmOn, plain, raw, 5_000_000, Some(true)),
        );
        encode_timings.insert(
            ImplKind::CppAsmOff.json_key(),
            sample_timing(ImplKind::CppAsmOff, plain, raw, 5_000_000, Some(true)),
        );
        encode_timings.insert(
            ImplKind::RustScalar.json_key(),
            sample_timing(
                ImplKind::RustScalar,
                plain,
                rust_raw,
                6_250_000,
                Some(rust_matches_ref),
            ),
        );
        if include_simd {
            encode_timings.insert(
                ImplKind::RustSimd.json_key(),
                sample_timing(
                    ImplKind::RustSimd,
                    plain,
                    rust_raw,
                    4_000_000,
                    Some(rust_matches_ref),
                ),
            );
        }

        let decode = build_measurements(decode_timings, prior.map(|c| &c.decode)).unwrap();
        let encode = build_measurements(encode_timings, prior.map(|c| &c.encode)).unwrap();
        Case {
            freeze: CustomManifestEntry {
                name: name.to_string(),
                level,
                plain_bytes: plain,
                plain_sha256: "aa".repeat(32),
                raw_bytes: raw,
                raw_sha256: "bb".repeat(32),
                container_sha256: "cc".repeat(32),
            },
            decode,
            encode,
        }
    }

    fn sample_run(include_simd: bool, results: Vec<Case>, before: Option<PathBuf>) -> Run {
        let impls = active_implementations(include_simd);
        let order: Vec<String> = palindrome_order(impls)
            .iter()
            .map(|k| k.name().to_string())
            .collect();
        Run {
            schema_version: SCHEMA_VERSION,
            corpus_url: CORPUS_URL.to_string(),
            corpus_sha256: CORPUS_SHA.to_string(),
            upstream_rev: PINNED_UPSTREAM_REV.to_string(),
            cpu_model: "Test CPU".to_string(),
            cpu_core_pin: Some(2),
            include_simd,
            passes_per_leg: 2,
            min_pass_ms: MIN_PASS_MS,
            decode_order: order.clone(),
            encode_order: order,
            binaries_sha256: impls
                .iter()
                .map(|k| (k.name().to_string(), "00".repeat(32)))
                .collect(),
            before,
            results,
        }
    }

    #[test]
    fn active_implementations_defaults_to_four_and_supports_no_simd() {
        assert_eq!(
            active_implementations(true),
            &[
                ImplKind::CppAsmOn,
                ImplKind::CppAsmOff,
                ImplKind::RustScalar,
                ImplKind::RustSimd,
            ]
        );
        assert_eq!(
            active_implementations(false),
            &[
                ImplKind::CppAsmOn,
                ImplKind::CppAsmOff,
                ImplKind::RustScalar,
            ]
        );
        assert_eq!(
            parse_levels("all").unwrap(),
            vec![1, 2, 3, 4, 5, 6, 11, 12, 13]
        );
    }

    #[test]
    fn render_tables_includes_four_impls_all_levels_ratios_and_byte_identity() {
        let baseline_case = sample_case("dickens", 11, true, true, None);
        let current_cases = vec![
            sample_case("dickens", 3, true, true, None),
            sample_case("dickens", 11, true, true, Some(&baseline_case)),
            sample_case("sao", 13, true, false, None),
        ];
        let run = sample_run(true, current_cases, Some(PathBuf::from("/tmp/prev-run")));
        let (tsv, md) = render_tables(&run).unwrap();

        for label in ["C++ ASM=ON", "C++ ASM=OFF", "Rust Scalar", "Rust SIMD"] {
            assert!(md.contains(label), "missing {label} in report.md");
            assert!(tsv.contains(label), "missing {label} in report.tsv");
        }
        assert!(md.contains("SIMD / ASM=ON"));
        assert!(md.contains("SIMD / ASM=OFF"));
        assert!(md.contains("| L11 | encode | 1 | 40.000 | 200.0 | 200.0 | 160.0 | 250.0 | 80.0% | 125.0% | 125.0% | yes (1/1) |"));
        assert!(md.contains("| L13 | encode | 1 | 40.000 | 200.0 | 200.0 | 160.0 | 250.0 | 80.0% | 125.0% | 125.0% | no (0/1) |"));
        assert!(md.contains("| L3 | decode | 1 | 40.000 | 5000.0 | 4000.0 | 2500.0 | 4761.9 | 50.0% | 95.2% | 119.0% | - |"));

        // Verify TSV has 14 columns on header and every row (3 cases * 2 ops * 4 impls = 24 data rows).
        let tsv_lines: Vec<&str> = tsv.lines().collect();
        assert_eq!(tsv_lines.len(), 1 + 24);
        for line in &tsv_lines {
            assert_eq!(line.split('\t').count(), 14, "bad TSV row: {line}");
        }
        // Baseline delta populated on matched L11 row (+0.000), dash on unmatched L3 row.
        assert!(tsv.contains("dickens\tL11\tencode\tRust SIMD\t1000000\t400000\t4000000\t250.000\t40.000\t125.0\t125.0\tyes\t+0.000\t+0.000"));
        assert!(tsv.contains("dickens\tL3\tdecode\tRust SIMD\t1000000\t400000\t210000\t4761.905\t40.000\t95.2\t119.0\t-\t-\t-"));
    }

    #[test]
    fn render_tables_handles_no_simd_cleanly() {
        let run = sample_run(false, vec![sample_case("dickens", 12, false, true, None)], None);
        let (tsv, md) = render_tables(&run).unwrap();
        assert!(md.contains("C++ ASM=ON"));
        assert!(md.contains("C++ ASM=OFF"));
        assert!(md.contains("Rust Scalar"));
        assert!(md.contains("| L12 | encode | 1 | 40.000 | 200.0 | 200.0 | 160.0 | - | 80.0% | - | - | yes (1/1) |"));
        // 1 case * 2 ops * 3 impls = 6 data rows + 1 header.
        assert_eq!(tsv.lines().count(), 7);
    }

    #[test]
    fn load_baseline_validates_schema_version_and_matches() {
        let dir = tempfile::tempdir().unwrap();
        let baseline = sample_run(true, vec![sample_case("dickens", 11, true, true, None)], None);
        fs::write(
            dir.path().join("report.json"),
            serde_json::to_vec_pretty(&baseline).unwrap(),
        )
        .unwrap();

        let loaded = load_baseline(dir.path(), &["dickens"], &[11], "Test CPU", Some(2), 2).unwrap();
        assert_eq!(loaded.schema_version, SCHEMA_VERSION);
        assert_eq!(loaded.results.len(), 1);

        // Older schema_version must be rejected cleanly.
        let mut stale = serde_json::to_value(&baseline).unwrap();
        stale["schema_version"] = serde_json::json!(1);
        fs::write(
            dir.path().join("report.json"),
            serde_json::to_vec_pretty(&stale).unwrap(),
        )
        .unwrap();
        let err = load_baseline(dir.path(), &["dickens"], &[11], "Test CPU", Some(2), 2)
            .err()
            .expect("schema v1 baseline should fail");
        assert!(err.to_string().contains("incompatible comparison-report baseline"));
    }
}
