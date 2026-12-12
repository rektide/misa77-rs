//! Criterion benchmark runner, Linux `perf` capture, and Tracy 0.15.0 capture + summary.

use std::{
    ffi::OsString,
    fs,
    num::NonZeroU32,
    path::{Path, PathBuf},
    process::{Child, Command, ExitStatus},
    thread,
    time::{Duration, Instant},
};

use anyhow::{Context, Result, bail, ensure};
use misa77::fixtures;
use serde_json::Value;
use wait_timeout::ChildExt;
use xshell::{Shell, cmd};

use crate::{PerfTarget, build_rust_cli, oracle};

struct Process(Child);
impl Drop for Process {
    fn drop(&mut self) {
        let _ = self.0.kill();
        let _ = self.0.wait();
    }
}
impl Process {
    fn finish_within(&mut self, name: &str, timeout: Duration) -> Result<()> {
        let status = self
            .0
            .wait_timeout(timeout)?
            .with_context(|| format!("{name} timed out after {}s", timeout.as_secs()))?;
        ensure!(status.success(), "{name} exited with {status}");
        Ok(())
    }

    fn try_wait(&mut self) -> std::io::Result<Option<ExitStatus>> {
        self.0.try_wait()
    }
}

pub(crate) fn build_bench_exe(sh: &Shell, profile: Option<&str>, simd: bool) -> Result<PathBuf> {
    let mut c = cmd!(
        sh,
        "cargo bench -p misa77-rs --bench codec --no-run --message-format=json-render-diagnostics"
    );
    if let Some(p) = profile {
        c = c.args(["--profile", p]);
    }
    if simd {
        c = c.args(["--features", "simd"]);
    }
    let out = c.read()?;
    for line in out.lines() {
        let msg: Value = serde_json::from_str(line)?;
        if msg["reason"] == "compiler-artifact"
            && msg["target"]["kind"][0] == "bench"
            && msg["target"]["name"] == "codec"
            && let Some(exe) = msg["executable"].as_str()
        {
            return Ok(PathBuf::from(exe));
        }
    }
    bail!("Cargo did not report codec benchmark executable")
}

pub(crate) fn run_bench(
    sh: &Shell,
    target: &Path,
    simd: bool,
    ref_override: Option<&Path>,
    args: &[OsString],
) -> Result<()> {
    let root = oracle::oracle_root(target);
    if root.join("streams").exists() {
        sh.set_var("MISA77_ORACLE_DIR", &root);
    } else if ref_override.is_some() {
        let built = oracle::ensure_oracle(sh, target, ref_override, &[1, 2, 3, 4, 5], false)?;
        sh.set_var("MISA77_ORACLE_DIR", built);
    } else {
        eprintln!(
            "Note: {} not found; running built-in worked fixture only. Run `cargo xtask oracle` to add upstream streams.",
            root.display()
        );
    }
    let bench = build_bench_exe(sh, None, simd)?;
    cmd!(sh, "{bench} --bench {args...}").run()?;
    Ok(())
}

pub(crate) fn run_perf(sh: &Shell, target: &Path, pt: PerfTarget) -> Result<()> {
    let root = oracle::oracle_root(target);
    if root.join("streams").exists() {
        sh.set_var("MISA77_ORACLE_DIR", &root);
    }

    let perf_data = match pt {
        PerfTarget::Bench {
            case,
            seconds,
            dwarf,
            simd,
        } => {
            let bench = build_bench_exe(sh, Some("profiling"), simd)?;
            let list = cmd!(sh, "{bench} --bench --exact {case} --list").read()?;
            ensure!(
                list.lines()
                    .any(|l| l.strip_suffix(": benchmark") == Some(case.as_str())),
                "no such Criterion benchmark case: `{case}`\nAvailable:\n{}",
                cmd!(sh, "{bench} --bench --list").read()?
            );
            let out_dir = tempfile::Builder::new()
                .prefix("perf-")
                .tempdir_in(target)?
                .keep();
            let perf_data = out_dir.join("perf.data");
            let stacks: &[&str] = if dwarf {
                &["--call-graph", "dwarf", "--user-callchains"]
            } else {
                &[]
            };
            let secs = seconds.to_string();
            cmd!(
                sh,
                "perf record -k mono -F 997 -e cycles:u {stacks...} -o {perf_data} -- {bench} --bench --exact {case} --profile-time {secs}"
            )
            .run()?;
            perf_data
        }
        PerfTarget::Cli { dwarf, simd, args } => {
            let feats: &[&str] = if simd { &["simd"] } else { &[] };
            let cli = build_rust_cli(sh, target, "profiling", feats)?;
            let out_dir = tempfile::Builder::new()
                .prefix("perf-")
                .tempdir_in(target)?
                .keep();
            let perf_data = out_dir.join("perf.data");
            let stacks: &[&str] = if dwarf {
                &["--call-graph", "dwarf", "--user-callchains"]
            } else {
                &[]
            };
            cmd!(
                sh,
                "perf record -k mono -F 997 -e cycles:u {stacks...} -o {perf_data} -- {cli} {args...}"
            )
            .run()?;
            perf_data
        }
    };

    println!("\nCapture: {}", perf_data.display());
    println!(
        "Summary: perf report --stdio --no-children --percent-limit 1 -i {}",
        perf_data.display()
    );
    println!(
        "Lines:   perf report --stdio --no-children -g none -s srcline,symbol --percent-limit 1 -i {}",
        perf_data.display()
    );
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn run_tracy(
    sh: &Shell,
    target: &Path,
    fixture: &str,
    level: u8,
    repeats: NonZeroU32,
    port: u16,
    simd: bool,
    capture: &Path,
    csvexport: &Path,
) -> Result<()> {
    let feats: Vec<&str> = if simd {
        vec!["tracy", "simd"]
    } else {
        vec!["tracy"]
    };
    let cli = build_rust_cli(sh, target, "profiling", &feats)?;

    let dir = tempfile::Builder::new()
        .prefix(&format!("tracy-{fixture}-l{level}-"))
        .tempdir_in(target)?
        .keep();
    let trace = dir.join("trace.tracy");

    let oracle_stream = oracle::oracle_root(target)
        .join("streams")
        .join(format!("{fixture}.l{level}.misa77"));
    let (input_path, is_raw) = if oracle_stream.exists() {
        (oracle_stream, false)
    } else {
        let fallback = dir.join("worked_ramp256.l3.raw");
        fs::write(&fallback, fixtures::worked_ramp256_l3_raw())?;
        eprintln!(
            "Note: oracle stream {} not found; using built-in worked ramp256 L3 raw stream.",
            oracle_stream.display()
        );
        (fallback, true)
    };

    let port_str = port.to_string();
    let rep_str = repeats.get().to_string();

    let mut client_cmd = Command::new(&cli);
    client_cmd
        .env("TRACY_PORT", &port_str)
        .args(["--wait-for-tracy", "test", "--repeat", &rep_str]);
    if is_raw {
        client_cmd.arg("--raw");
    }
    client_cmd.arg(&input_path);
    let mut client = Process(client_cmd.spawn().context("failed to spawn misa77 CLI")?);

    // Give the profiled CLI a brief head start to initialize its Tracy listener
    // and catch instant startup errors before launching tracy-capture.
    thread::sleep(Duration::from_millis(50));
    if let Some(status) = client.try_wait()? {
        bail!("misa77 test exited before tracy-capture could attach ({status})");
    }

    let mut server = Process(
        Command::new(capture)
            .args(["-a", "127.0.0.1", "-p", &port_str, "-f", "-o"])
            .arg(&trace)
            .spawn()
            .with_context(|| format!("failed to start {}", capture.display()))?,
    );

    wait_for_tracy_pair(&mut server, &mut client)?;
    ensure!(
        fs::metadata(&trace)?.len() > 0,
        "Tracy capture produced an empty trace"
    );

    let incl_csv = cmd!(sh, "{csvexport} -t 50 {trace}").read()?;
    let self_csv = cmd!(sh, "{csvexport} -e -t 50 {trace}").read()?;
    fs::write(dir.join("zones.csv"), &incl_csv)?;
    fs::write(dir.join("zones-self.csv"), &self_csv)?;

    println!("\nTracy capture: {}", trace.display());
    println!("=== Inclusive zones (tracy-csvexport -t 50) ===");
    print_csv_table(&incl_csv, "Total");
    println!("\n=== Self-time zones (tracy-csvexport -e -t 50) ===");
    print_csv_table(&self_csv, "Self");
    Ok(())
}

fn wait_for_tracy_pair(server: &mut Process, client: &mut Process) -> Result<()> {
    let mut deadline = Instant::now() + Duration::from_secs(90);
    let mut client_done = false;

    loop {
        if let Some(status) = server.try_wait()? {
            ensure!(status.success(), "tracy-capture exited with {status}");
            if !client_done {
                client.finish_within("misa77 test", Duration::from_secs(15))?;
            }
            return Ok(());
        }

        if !client_done && let Some(status) = client.try_wait()? {
            ensure!(status.success(), "misa77 test exited with {status}");
            client_done = true;
            // Client finished cleanly; give tracy-capture a bounded grace window to flush & save.
            let flush_deadline = Instant::now() + Duration::from_secs(15);
            if flush_deadline < deadline {
                deadline = flush_deadline;
            }
        }

        if Instant::now() >= deadline {
            if client_done {
                bail!("tracy-capture timed out flushing trace after misa77 test exited");
            }
            bail!("Tracy capture timed out after 90s");
        }
        thread::sleep(Duration::from_millis(25));
    }
}

struct ZoneRow {
    name: String,
    calls: u64,
    total_ns: f64,
    mean_ns: f64,
    median_ns: Option<f64>,
    min_ns: Option<f64>,
    max_ns: Option<f64>,
    location: String,
}

fn print_csv_table(csv: &str, total_header: &str) {
    let mut lines = csv.lines().filter(|l| !l.trim().is_empty());
    let Some(header_line) = lines.next() else {
        println!("  (no zones recorded)");
        return;
    };

    let headers = parse_csv_line(header_line);
    let col = |key: &str| headers.iter().position(|h| h == key);
    let (Some(i_name), Some(i_total), Some(i_counts), Some(i_mean)) = (
        col("name"),
        col("total_ns"),
        col("counts"),
        col("mean_ns"),
    ) else {
        // Fallback for unexpected CSV schema.
        println!("  {header_line}");
        println!("  {}", "-".repeat(header_line.chars().count().min(100)));
        for line in lines {
            println!("  {line}");
        }
        return;
    };
    let i_file = col("src_file");
    let i_line = col("src_line");
    let i_median = col("percentile_ns");
    let i_min = col("min_ns");
    let i_max = col("max_ns");

    let mut rows = Vec::new();
    for line in lines {
        let fields = parse_csv_line(line);
        let get = |idx: usize| fields.get(idx).map(String::as_str).unwrap_or("");
        let total_ns = get(i_total).parse::<f64>().unwrap_or(0.0);
        let calls = get(i_counts).parse::<u64>().unwrap_or(0);
        let mean_ns = get(i_mean).parse::<f64>().unwrap_or(0.0);
        let median_ns = i_median.and_then(|i| get(i).parse::<f64>().ok());
        let min_ns = i_min.and_then(|i| get(i).parse::<f64>().ok());
        let max_ns = i_max.and_then(|i| get(i).parse::<f64>().ok());
        let location = match (i_file.map(get), i_line.map(get)) {
            (Some(f), Some(l)) if !f.is_empty() && !l.is_empty() => format!("{f}:{l}"),
            (Some(f), _) => f.to_string(),
            _ => String::new(),
        };
        rows.push(ZoneRow {
            name: get(i_name).to_string(),
            calls,
            total_ns,
            mean_ns,
            median_ns,
            min_ns,
            max_ns,
            location,
        });
    }

    if rows.is_empty() {
        println!("  (no zones recorded)");
        return;
    }

    rows.sort_by(|a, b| {
        b.total_ns
            .total_cmp(&a.total_ns)
            .then_with(|| a.name.cmp(&b.name))
    });

    let formatted: Vec<[String; 8]> = rows
        .iter()
        .map(|r| {
            [
                r.name.clone(),
                format_u64(r.calls),
                format_ns(r.total_ns),
                format_ns(r.mean_ns),
                r.median_ns.map_or_else(|| "-".to_string(), format_ns),
                r.min_ns.map_or_else(|| "-".to_string(), format_ns),
                r.max_ns.map_or_else(|| "-".to_string(), format_ns),
                r.location.clone(),
            ]
        })
        .collect();

    let labels = [
        "Zone",
        "Calls",
        total_header,
        "Mean",
        "Median",
        "Min",
        "Max",
        "Location",
    ];
    let mut widths = [0usize; 8];
    for (i, label) in labels.iter().enumerate() {
        widths[i] = label.chars().count();
    }
    for row in &formatted {
        for (i, cell) in row.iter().enumerate() {
            widths[i] = widths[i].max(cell.chars().count());
        }
    }

    println!(
        "  {:<w0$}  {:>w1$}  {:>w2$}  {:>w3$}  {:>w4$}  {:>w5$}  {:>w6$}  {}",
        labels[0],
        labels[1],
        labels[2],
        labels[3],
        labels[4],
        labels[5],
        labels[6],
        labels[7],
        w0 = widths[0],
        w1 = widths[1],
        w2 = widths[2],
        w3 = widths[3],
        w4 = widths[4],
        w5 = widths[5],
        w6 = widths[6],
    );
    let rule_len = widths.iter().sum::<usize>() + (widths.len() - 1) * 2;
    println!("  {}", "-".repeat(rule_len));
    for row in &formatted {
        println!(
            "  {:<w0$}  {:>w1$}  {:>w2$}  {:>w3$}  {:>w4$}  {:>w5$}  {:>w6$}  {}",
            row[0],
            row[1],
            row[2],
            row[3],
            row[4],
            row[5],
            row[6],
            row[7],
            w0 = widths[0],
            w1 = widths[1],
            w2 = widths[2],
            w3 = widths[3],
            w4 = widths[4],
            w5 = widths[5],
            w6 = widths[6],
        );
    }
}

fn parse_csv_line(line: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut cur = String::new();
    let mut in_quotes = false;
    let mut chars = line.chars().peekable();
    while let Some(ch) = chars.next() {
        match ch {
            '"' if in_quotes => {
                if chars.peek() == Some(&'"') {
                    chars.next();
                    cur.push('"');
                } else {
                    in_quotes = false;
                }
            }
            '"' if cur.is_empty() => in_quotes = true,
            ',' if !in_quotes => {
                out.push(std::mem::take(&mut cur));
            }
            _ => cur.push(ch),
        }
    }
    out.push(cur);
    out
}

fn format_u64(n: u64) -> String {
    let s = n.to_string();
    let mut out = String::with_capacity(s.len() + s.len() / 3);
    for (idx, ch) in s.chars().enumerate() {
        if idx > 0 && (s.len() - idx).is_multiple_of(3) {
            out.push(',');
        }
        out.push(ch);
    }
    out
}

fn format_ns(ns: f64) -> String {
    if !ns.is_finite() || ns < 0.0 {
        return "-".to_string();
    }
    if ns >= 1_000_000_000.0 {
        format!("{:.3} s", ns / 1_000_000_000.0)
    } else if ns >= 1_000_000.0 {
        format!("{:.2} ms", ns / 1_000_000.0)
    } else if ns >= 1_000.0 {
        format!("{:.1} µs", ns / 1_000.0)
    } else {
        format!("{ns:.0} ns")
    }
}
