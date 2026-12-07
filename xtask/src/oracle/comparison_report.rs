//! Verified Silesia scorecard using the same warm-memory harnesses as compare-cpp.

use std::{fmt::Write as _, num::NonZeroUsize, process::Stdio};

use clap::Args;

use super::*;
use crate::parse_levels;

const CORPUS_URL: &str =
    "https://raw.githubusercontent.com/DataCompression/corpus-collection/d59143a41cc7d65063a70e86063a3c39aeae6d9f/Silesia-Corpus/silesia.zip";
const CORPUS_SHA: &str = "1b39576418fa3ebb09cf0ceab59bf1cb9fa262c19d9dc6d3cda1e4fae7910a09";
const FILES: &[&str] = &[
    "dickens", "mozilla", "mr", "nci", "ooffice", "osdb", "reymont", "samba", "sao", "webster", "xml", "x-ray",
];
const IMPLEMENTATIONS: [ImplKind; 3] = [ImplKind::CppAsmOn, ImplKind::CppAsmOff, ImplKind::RustScalar];
const MIN_PASS_MS: u64 = 25;
const SCHEMA_VERSION: u32 = 1;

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
}

#[derive(Serialize, Deserialize)]
struct Run {
    schema_version: u32,
    corpus_url: String,
    corpus_sha256: String,
    upstream_rev: String,
    cpu_model: String,
    cpu_core_pin: Option<usize>,
    passes_per_leg: usize,
    min_pass_ms: u64,
    decode_order: Vec<String>,
    encode_order_l1_l6: Vec<String>,
    encode_order_l11_l13: Vec<String>,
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
    throughput_change_pct: Option<f64>,
    compressed_change_pp: Option<f64>,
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
                    .with_context(|| format!("unknown Silesia file {name:?}; choose from {}", FILES.join(", ")))?;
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
    ensure!(sha256_hex(&data) == CORPUS_SHA, "Silesia ZIP SHA-256 mismatch: {}", path.display());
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
            cmd!(sh, "curl --fail --location --silent --show-error --max-time 180 -o {path} {CORPUS_URL}").run()?;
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
        ensure!(status.success(), "extracting Silesia member {name} failed: {status}");
    }
    Ok(())
}

fn matching_case<'a>(before: Option<&'a Run>, entry: &CustomManifestEntry) -> Result<Option<&'a Case>> {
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

pub(crate) fn run(sh: &Shell, target: &Path, options: Options) -> Result<()> {
    let names = selected_files(options.quick, options.files.as_deref())?;
    let levels = parse_levels(&options.levels)?;
    let passes = options.passes_per_leg.get();
    let cpu_model = detect_cpu_model();
    let before_path = options.before.as_deref().map(std::path::absolute).transpose()?;
    let before = if let Some(dir) = &before_path {
        let path = dir.join("report.json");
        let run: Run = serde_json::from_slice(&fs::read(&path).with_context(|| format!("reading baseline {}", path.display()))?)
            .with_context(|| format!("invalid baseline {}", path.display()))?;
        ensure!(
            run.schema_version == SCHEMA_VERSION && run.upstream_rev == PINNED_UPSTREAM_REV && run.corpus_sha256 == CORPUS_SHA,
            "incompatible comparison-report baseline: {}",
            path.display()
        );
        ensure!(
            run.cpu_model == cpu_model && run.cpu_core_pin == options.core && run.passes_per_leg == passes && run.min_pass_ms == MIN_PASS_MS,
            "baseline and current run must use the same CPU model, core pin and pass settings"
        );
        ensure!(
            run.results
                .iter()
                .any(|case| names.contains(&case.freeze.name.as_str()) && levels.contains(&case.freeze.level)),
            "baseline has no matching files and levels"
        );
        Some(run)
    } else {
        None
    };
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
    let lock = fs::OpenOptions::new().write(true).create(true).truncate(false).open(cache.join("run.lock"))?;
    lock.lock()?;
    let zip = verified_zip(sh, &cache, options.corpus.as_deref())?;
    let inputs = tempfile::tempdir_in(&cache)?;
    extract_members(&zip, inputs.path(), &names)?;
    let (root, rev) = ensure_oracle_binaries(sh, &cache, options.ref_dir.as_deref(), false)?;
    let (corpus_dir, entries) = prepare_custom_corpus(sh, &root, "silesia", inputs.path(), &names, &levels)?;
    drop(inputs);
    let previous: Vec<_> = entries.iter().map(|entry| matching_case(before.as_ref(), entry)).collect::<Result<_>>()?;

    let rust = build_rust_cli(sh, target, "release", &[])?;
    let scratch = tempfile::tempdir_in(&base)?;
    let rust_copy = scratch.path().join(rust.file_name().context("missing Rust binary name")?);
    fs::copy(&rust, &rust_copy)?;
    let bins = [root.join("build-asm-on/bench_raw"), root.join("build-asm-off/bench_raw"), rust_copy];
    let binaries_sha256 = IMPLEMENTATIONS
        .iter()
        .zip(&bins)
        .map(|(kind, bin)| Ok((kind.name().to_string(), sha256_hex(&fs::read(bin)?))))
        .collect::<Result<_>>()?;

    let mut results = Vec::new();
    for (entry, previous) in entries.into_iter().zip(previous) {
        let plain = corpus_dir.join("plain").join(format!("{}.bin", entry.name));
        let raw = corpus_dir.join("streams").join(format!("{}.l{}.raw", entry.name, entry.level));
        let bench = RawBench {
            raw: &raw,
            plain: &plain,
            passes,
            min_pass_ms: MIN_PASS_MS,
            core: options.core,
        };
        eprintln!("Measuring {} L{}", entry.name, entry.level);
        let measure = |encode_level, implementations: &[ImplKind], prior: Option<&BTreeMap<String, Measurement>>| {
            let timings = run_palindrome(implementations, |kind| {
                let bin = match kind {
                    ImplKind::CppAsmOn => &bins[0],
                    ImplKind::CppAsmOff => &bins[1],
                    ImplKind::RustScalar => &bins[2],
                    ImplKind::RustSimd => unreachable!("scorecard uses the scalar Rust build"),
                };
                let result = bench.run(kind, bin, encode_level)?;
                ensure!(
                    result.plain_bytes == entry.plain_bytes && result.pass_ns.len() == passes,
                    "unexpected input size or sample count from {}",
                    kind.name()
                );
                if encode_level.is_none() {
                    ensure!(result.compressed_bytes == entry.raw_bytes, "unexpected frozen stream size from {}", kind.name());
                }
                Ok(result)
            })?;
            timings
                .into_iter()
                .map(|(name, timing)| {
                    let compressed_pct = 100.0 * timing.compressed_bytes as f64 / timing.plain_bytes as f64;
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
                            throughput_change_pct: baseline.map(|row| 100.0 * (timing.median_mb_s / row.timing.median_mb_s - 1.0)),
                            compressed_change_pp: baseline.map(|row| compressed_pct - row.compressed_pct),
                            timing,
                            compressed_pct,
                        },
                    ))
                })
                .collect::<Result<_>>()
        };
        let decode = measure(None, &IMPLEMENTATIONS, previous.map(|case| &case.decode)).with_context(|| format!("decoding {} L{}", entry.name, entry.level))?;
        let encode = measure(Some(entry.level), encode_impls(entry.level), previous.map(|case| &case.encode))
            .with_context(|| format!("encoding {} L{}", entry.name, entry.level))?;
        results.push(Case { freeze: entry, decode, encode });
    }

    let order = |implementations: &[ImplKind]| palindrome_order(implementations).iter().map(|kind| kind.name().to_string()).collect();
    let report = Run {
        schema_version: SCHEMA_VERSION,
        corpus_url: CORPUS_URL.to_string(),
        corpus_sha256: CORPUS_SHA.to_string(),
        upstream_rev: rev,
        cpu_model,
        cpu_core_pin: options.core,
        passes_per_leg: passes,
        min_pass_ms: MIN_PASS_MS,
        decode_order: order(&IMPLEMENTATIONS),
        encode_order_l1_l6: order(encode_impls(1)),
        encode_order_l11_l13: order(encode_impls(11)),
        binaries_sha256,
        before: before_path,
        results,
    };
    publish(&runs, &report)
}

fn encode_impls(level: u8) -> &'static [ImplKind] {
    if level <= 6 { &IMPLEMENTATIONS } else { &IMPLEMENTATIONS[..2] }
}

fn publish(runs: &Path, report: &Run) -> Result<()> {
    let staged = tempfile::Builder::new().prefix(".staging-").tempdir_in(runs)?;
    let (tsv, markdown) = render_tables(report)?;
    fs::write(staged.path().join("report.tsv"), tsv)?;
    fs::write(staged.path().join("report.md"), markdown)?;
    fs::write(staged.path().join("report.json"), serde_json::to_vec_pretty(report)?)?;
    let suffix = staged.path().file_name().unwrap().to_str().unwrap().trim_start_matches(".staging-");
    let dest = runs.join(format!("run-{suffix}"));
    fs::rename(staged.path(), &dest)?;
    println!("Silesia comparison report: {}", dest.display());
    Ok(())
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
        "Throughput Δ %",
        "Size Δ pp",
    ];
    let mut tsv = columns.join("\t");
    tsv.push('\n');
    let mut md = format!(
        "# Silesia comparison\n\nUpstream `{}`, CPU: {}, core pin: {}.\n\n\
         Warm in-memory codec calls, {} passes per palindrome leg (minimum target {} ms per pass). \
         Each job checks the decoded bytes against the verified corpus before timing. \
         Decode uses one frozen ASM=ON stream per file and level; size excludes the six-byte container header. \
         Rust encode is available at L1–L6. MB/s uses plaintext bytes and decimal megabytes.\n\n",
        report.upstream_rev,
        report.cpu_model,
        report.cpu_core_pin.map_or_else(|| "none".into(), |core| core.to_string()),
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
    // Sum bytes and median times over the selected files before taking ratios.
    let mut totals = BTreeMap::new();
    for case in &report.results {
        for (operation, measurements) in [("decode", &case.decode), ("encode", &case.encode)] {
            for row in measurements.values() {
                let (files, plain, compressed, ns) = totals.entry((case.freeze.level, operation, &row.timing.impl_name)).or_insert((0, 0, 0, 0u128));
                *files += 1;
                *plain += row.timing.plain_bytes;
                *compressed += row.timing.compressed_bytes;
                *ns += u128::from(row.timing.median_ns);
            }
        }
    }
    writeln!(
        md,
        "## Selected corpus by level\n\nThroughput uses total plaintext bytes divided by the sum of per-file median times.\n"
    )?;
    writeln!(md, "| Level | Operation | Implementation | Files | MB/s | Compressed % |")?;
    writeln!(md, "| --- | --- | --- | --- | --- | --- |")?;
    for ((level, operation, name), (files, plain, compressed, ns)) in totals {
        let mb_s = plain as f64 * 1_000.0 / ns as f64;
        let pct = compressed as f64 * 100.0 / plain as f64;
        writeln!(md, "| L{level} | {operation} | {name} | {files} | {mb_s:.3} | {pct:.3} |")?;
    }
    writeln!(md, "\n## Per-file results\n")?;
    writeln!(md, "| {} |", columns.join(" | "))?;
    writeln!(md, "| {} |", ["---"; 11].join(" | "))?;
    for case in &report.results {
        for (operation, measurements) in [("decode", &case.decode), ("encode", &case.encode)] {
            for kind in IMPLEMENTATIONS {
                let Some(row) = measurements.get(kind.json_key()) else { continue };
                let delta = |value: Option<f64>| value.map_or_else(|| "-".into(), |n| format!("{n:+.3}"));
                let cells = [
                    case.freeze.name.clone(),
                    format!("L{}", case.freeze.level),
                    operation.to_string(),
                    kind.name().to_string(),
                    row.timing.plain_bytes.to_string(),
                    row.timing.compressed_bytes.to_string(),
                    row.timing.median_ns.to_string(),
                    format!("{:.3}", row.timing.median_mb_s),
                    format!("{:.3}", row.compressed_pct),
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
