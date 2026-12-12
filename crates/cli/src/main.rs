//! `misa77` command-line codec, inspector, and warm-memory profiling driver.

use std::{
    fs,
    hint::black_box,
    io::{self, Read, Seek, Write},
    num::NonZeroU32,
    path::{Path, PathBuf},
    process::ExitCode,
    time::Instant,
};

use clap::{Parser, Subcommand};
use misa77::{
    CONTAINER_HEADER_SIZE, DecodeConfig, Decoder, EncodeConfig, Format, HEADER_SIZE, Header, Level,
    compress_bound, encode_container_vec, encode_into, encode_vec, entropy, heavy, io as codec_io,
    light, unwrap_container_checked,
};
use serde::Serialize;
use tempfile::NamedTempFile;

#[derive(Parser)]
#[command(
    name = "misa77",
    version,
    about = "Pure safe Rust codec and profiling tool for misa77 0.9.0 streams."
)]
struct Cli {
    #[command(subcommand)]
    command: Command,

    /// Wait up to 30 seconds for a Tracy capture to attach before running.
    #[cfg(feature = "tracy")]
    #[arg(long, global = true)]
    wait_for_tracy: bool,
}

#[derive(Subcommand)]
enum Command {
    /// Compress a file (or stdin) into a .misa77 container (or --raw library stream).
    Compress {
        /// Input path (- for stdin).
        input: PathBuf,
        /// Output path (- for stdout).
        #[arg(short, long)]
        output: PathBuf,
        /// Compression level (1-6, 11-13).
        #[arg(short, long, default_value = "3")]
        level: i32,
        /// Overwrite existing output file instead of refusing to clobber.
        #[arg(short, long)]
        force: bool,
        /// Emit a raw library stream without the 6-byte MSA7 container header.
        #[arg(long)]
        raw: bool,
    },
    /// Decompress a .misa77 container (or --raw library stream) to a file or stdout.
    ///
    /// Heavy streams from files or pipes; Entropy streams from regular files.
    /// Piped Entropy uses a temporary copy to read the trailer first. Light buffers in RAM.
    /// File output is atomic. Stdout may contain partial output on error.
    Decompress {
        /// Input path (- for stdin).
        input: PathBuf,
        /// Output path (- for stdout).
        #[arg(short, long)]
        output: PathBuf,
        /// Overwrite existing output file instead of refusing to clobber.
        #[arg(short, long)]
        force: bool,
        /// Input is a raw library stream without the 6-byte MSA7 container header.
        #[arg(long)]
        raw: bool,
        /// Maximum allowed decompressed size in bytes.
        #[arg(long)]
        max_output: Option<usize>,
    },
    /// Verify a .misa77 container (or --raw stream) by decoding to a sink.
    ///
    /// Heavy streams from files or pipes; Entropy streams from regular files.
    /// Piped Entropy uses a temporary copy to read the trailer first. Light buffers in RAM.
    Test {
        /// Input path (- for stdin).
        input: PathBuf,
        /// Input is a raw library stream without the 6-byte MSA7 container header.
        #[arg(long)]
        raw: bool,
        /// Decode N times, rewinding files or replaying a temporary copy of piped input.
        #[arg(long, default_value = "1")]
        repeat: NonZeroU32,
        /// Maximum allowed decompressed size in bytes.
        #[arg(long)]
        max_output: Option<usize>,
    },
    /// Inspect header metadata and stream shape statistics (tokens/KiB, distances, lengths).
    Inspect {
        /// Input path (- for stdin).
        input: PathBuf,
        /// Input is a raw library stream without the 6-byte MSA7 container header.
        #[arg(long)]
        raw: bool,
    },
    /// Warm in-memory codec timing harness matching xtask's C++ bench_raw JSON schema.
    BenchRaw {
        /// Raw misa77 library stream for decode (.raw, without MSA7 container).
        raw: PathBuf,
        /// Expected plaintext file for pre-timing byte-for-byte verification.
        plain: PathBuf,
        /// Number of timed passes.
        #[arg(long, default_value = "5")]
        passes: usize,
        /// Minimum wall duration per pass in milliseconds.
        #[arg(long, default_value = "25")]
        min_pass_ms: u64,
        /// Time encoding at this level instead of decoding the supplied raw stream.
        #[arg(long)]
        encode_level: Option<i32>,
    },
}

#[derive(Serialize)]
struct BenchRawResult {
    impl_name: &'static str,
    plain_bytes: usize,
    compressed_bytes: usize,
    #[serde(skip_serializing_if = "Option::is_none")]
    matches_reference: Option<bool>,
    reps_per_pass: usize,
    pass_ns: Vec<u64>,
    median_ns: u64,
    min_ns: u64,
    max_ns: u64,
    median_mb_s: f64,
}

fn main() -> ExitCode {
    let cli = Cli::parse();
    match run(cli) {
        Ok(()) => ExitCode::SUCCESS,
        Err(err) => {
            eprintln!("misa77: {err}");
            ExitCode::FAILURE
        }
    }
}

fn run(cli: Cli) -> io::Result<()> {
    #[cfg(feature = "tracy")]
    let tracy = {
        use std::time::Duration;
        let client = tracy_client::Client::start();
        if cli.wait_for_tracy {
            let deadline = Instant::now() + Duration::from_secs(30);
            while !tracy_client::Client::is_connected() {
                if Instant::now() >= deadline {
                    return Err(io::Error::new(
                        io::ErrorKind::TimedOut,
                        "no Tracy capture connected within 30s",
                    ));
                }
                std::thread::sleep(Duration::from_millis(5));
            }
        }
        client
    };

    let result = match cli.command {
        Command::Compress {
            input,
            output,
            level,
            force,
            raw,
        } => cmd_compress(&input, &output, level, force, raw),
        Command::Decompress {
            input,
            output,
            force,
            raw,
            max_output,
        } => cmd_decompress(&input, &output, force, raw, max_output),
        Command::Test {
            input,
            raw,
            repeat,
            max_output,
        } => cmd_test(&input, raw, repeat.get(), max_output),
        Command::Inspect { input, raw } => cmd_inspect(&input, raw),
        Command::BenchRaw {
            raw,
            plain,
            passes,
            min_pass_ms,
            encode_level,
        } => cmd_bench_raw(&raw, &plain, passes.max(1), min_pass_ms.max(1), encode_level),
    };

    #[cfg(feature = "tracy")]
    tracy.frame_mark();

    result
}

fn read_input(path: &Path) -> io::Result<Vec<u8>> {
    misa77::zone!("cli.read_input");
    if path == Path::new("-") {
        let mut buf = Vec::new();
        io::stdin().read_to_end(&mut buf)?;
        Ok(buf)
    } else {
        fs::read(path)
    }
}

fn with_output(
    path: &Path,
    force: bool,
    write: impl FnOnce(&mut dyn Write) -> io::Result<()>,
) -> io::Result<()> {
    misa77::zone!("cli.write_output");
    if path == Path::new("-") {
        let mut stdout = io::stdout().lock();
        write(&mut stdout)?;
        return stdout.flush();
    }
    // Avoid decoding a large input needlessly. persist_noclobber still
    // enforces this atomically if the destination appears during the write.
    if !force && path.try_exists()? {
        return Err(io::Error::new(
            io::ErrorKind::AlreadyExists,
            format!("{} already exists (use --force to overwrite)", path.display()),
        ));
    }
    let parent = path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    let mut tmp = NamedTempFile::new_in(parent)?;
    write(tmp.as_file_mut())?;
    tmp.flush()?;
    if force {
        tmp.persist(path).map_err(|e| e.error)?;
    } else {
        tmp.persist_noclobber(path).map_err(|e| e.error)?;
    }
    Ok(())
}

fn cmd_compress(
    input: &Path,
    output: &Path,
    level: i32,
    force: bool,
    raw: bool,
) -> io::Result<()> {
    misa77::zone!("cli.compress");
    let lvl = Level::from_i32(level)?;
    let cfg = EncodeConfig { level: lvl };
    let src = read_input(input)?;
    let encoded = if raw {
        encode_vec(&src, cfg)?
    } else {
        encode_container_vec(&src, cfg)?
    };
    with_output(output, force, |w| w.write_all(&encoded))
}

fn cmd_decompress(
    input: &Path,
    output: &Path,
    force: bool,
    raw: bool,
    max_output: Option<usize>,
) -> io::Result<()> {
    misa77::zone!("cli.decompress");
    with_output(output, force, |w| decode_input(input, w, raw, 1, max_output))
}

fn cmd_test(input: &Path, raw: bool, repeat: u32, max_output: Option<usize>) -> io::Result<()> {
    misa77::zone!("cli.test");
    decode_input(input, &mut io::sink(), raw, repeat, max_output)
}

fn decode_input(
    input: &Path,
    w: &mut dyn Write,
    raw: bool,
    repeat: u32,
    max_output: Option<usize>,
) -> io::Result<()> {
    let cfg = DecodeConfig {
        max_output_size: max_output,
    };
    if input == Path::new("-") {
        return decode_pipe(io::stdin().lock(), w, raw, repeat, cfg);
    }
    let file = fs::File::open(input)?;
    if file.metadata()?.is_file() {
        decode_file(file, w, raw, repeat, cfg)
    } else {
        // A named pipe or /dev/fd path need not be seekable.
        decode_pipe(file, w, raw, repeat, cfg)
    }
}

fn decode_pipe(
    mut r: impl Read,
    w: &mut dyn Write,
    raw: bool,
    repeat: u32,
    cfg: DecodeConfig,
) -> io::Result<()> {
    // Inspect only the fixed header before deciding whether playback needs
    // random access. Reject an over-limit stream without spooling the body.
    let mut prefix = [0; CONTAINER_HEADER_SIZE + HEADER_SIZE];
    let prefix = if raw {
        &mut prefix[..HEADER_SIZE]
    } else {
        &mut prefix[..]
    };
    r.read_exact(prefix)?;
    let hdr = if raw {
        Header::parse(prefix)?
    } else {
        unwrap_container_checked(prefix)?.1
    };
    cfg.check_output_limit(hdr)?;
    let mut input = (&prefix[..]).chain(r);
    if repeat > 1 || (hdr.format == Format::Entropy && !hdr.is_small()) {
        let mut replay = tempfile::spooled_tempfile(512 * 1024);
        io::copy(&mut input, &mut replay)?;
        replay.rewind()?;
        return decode_file(replay, w, raw, repeat, cfg);
    }
    if raw {
        codec_io::decode_reader(input, w, cfg)?;
    } else {
        codec_io::decode_container_reader(input, w, cfg)?;
    }
    Ok(())
}

fn decode_file(
    mut file: impl Read + Seek,
    w: &mut dyn Write,
    raw: bool,
    repeat: u32,
    cfg: DecodeConfig,
) -> io::Result<()> {
    for pass in 0..repeat {
        if pass != 0 {
            file.rewind()?;
        }
        let n = if raw {
            codec_io::decode_seekable(&mut file, &mut *w, cfg)?
        } else {
            codec_io::decode_container_seekable(&mut file, &mut *w, cfg)?
        };
        black_box(n);
    }
    Ok(())
}

fn cmd_inspect(input: &Path, raw: bool) -> io::Result<()> {
    let src = read_input(input)?;
    let (container_desc, hdr, stream) = if raw {
        (String::from("none (raw)"), Header::parse(&src)?, &src[..])
    } else {
        let (ch, hdr, stream) = unwrap_container_checked(&src)?;
        (
            format!("MSA7 v{} flags=0x{:02x}", ch.version as u8, ch.flags),
            hdr,
            stream,
        )
    };
    let ratio = if hdr.uncompressed_len == 0 {
        0.0
    } else {
        100.0 * (stream.len() as f64) / (hdr.uncompressed_len as f64)
    };
    println!("container:       {container_desc}");
    println!("format:          {:?} (flags=0x{:02x})", hdr.format, hdr.format.flags());
    println!("uncompressed:    {} B", hdr.uncompressed_len);
    println!("stream:          {} B ({ratio:.2}%)", stream.len());
    println!("small_mode:      {}", hdr.is_small());

    match hdr.format {
        Format::Light => {
            let stats = light::inspect_stream(stream)?;
            let kib = (stats.uncompressed_len as f64) / 1024.0;
            let seq_per_kib = if kib > 0.0 {
                (stats.sequences as f64) / kib
            } else {
                0.0
            };
            let mean_lit = if stats.sequences > 0 {
                (stats.total_seq_literals as f64) / (stats.sequences as f64)
            } else {
                0.0
            };
            let mean_match = if stats.sequences > 0 {
                (stats.total_match_bytes as f64) / (stats.sequences as f64)
            } else {
                0.0
            };
            println!("suffix_len:      {} B", stats.suffix_len);
            println!("control_bytes:   {} B", stats.control_bytes);
            println!("literal_bytes:   {} B", stats.literal_bytes);
            println!("sequences:       {} ({seq_per_kib:.2} / KiB)", stats.sequences);
            println!("ext_lit_seqs:    {}", stats.extended_literal_sequences);
            println!("mean_lit_len:    {mean_lit:.2} B");
            println!("mean_match_len:  {mean_match:.2} B");
            println!(
                "distance_range:  {}..={}",
                stats.min_distance, stats.max_distance
            );
        }
        Format::Heavy(_) => {
            let stats = heavy::inspect_stream(stream)?;
            let kib = (stats.uncompressed_len as f64) / 1024.0;
            let tok_per_kib = if kib > 0.0 {
                (stats.tokens as f64) / kib
            } else {
                0.0
            };
            let mean_lit = if stats.tokens > 0 {
                (stats.total_cmd_literals as f64) / (stats.tokens as f64)
            } else {
                0.0
            };
            let mean_match = if stats.tokens > 0 {
                (stats.total_match_bytes as f64) / (stats.tokens as f64)
            } else {
                0.0
            };
            println!("blocks:          {}", stats.blocks);
            println!("cmd_bytes:       {} B", stats.cmd_bytes);
            println!("off_bytes:       {} B", stats.off_bytes);
            println!("lit_bytes:       {} B", stats.lit_bytes);
            println!(
                "tokens:          {} ({tok_per_kib:.2} / KiB, small={}, big={})",
                stats.tokens, stats.small_tokens, stats.big_tokens
            );
            println!(
                "kinds:           L={} R={} S={} N={} F={}",
                stats.kind_l, stats.kind_r, stats.kind_s, stats.kind_n, stats.kind_f
            );
            println!("mean_lit_len:    {mean_lit:.2} B");
            println!("mean_match_len:  {mean_match:.2} B");
            println!("trailing_lits:   {} B", stats.total_trailing_literals);
            println!(
                "distance_range:  {}..={}",
                stats.min_distance, stats.max_distance
            );
        }
        Format::Entropy => {
            let stats = entropy::inspect_stream(stream)?;
            let kib = (stats.uncompressed_len as f64) / 1024.0;
            let cmd_per_kib = if kib > 0.0 {
                (stats.total_cmds as f64) / kib
            } else {
                0.0
            };
            println!(
                "blocks:          {} (coded={}, stored={})",
                stats.blocks.len(),
                stats.coded_blocks,
                stats.stored_blocks
            );
            println!(
                "commands:        {} ({cmd_per_kib:.2} / KiB)",
                stats.total_cmds
            );
            println!("literals:        {} B", stats.total_lits);
            println!(
                "offsets:         o1={} o2={} o3={}",
                stats.total_o1, stats.total_o2, stats.total_o3
            );
            for b in &stats.blocks {
                let mode_name = match b.mode {
                    entropy::MODE_VANILLA => "vanilla",
                    entropy::MODE_SUB => "sub",
                    entropy::MODE_DELTA => "delta",
                    entropy::MODE_SUB_DELTA => "sub+delta",
                    entropy::MODE_STORED => "stored",
                    _ => "unknown",
                };
                if b.mode == entropy::MODE_STORED {
                    println!(
                        "  block #{:<3} len={} B mode={}({})",
                        b.index, b.output_len, b.mode, mode_name
                    );
                } else if b.delta_strides.is_empty() {
                    println!(
                        "  block #{:<3} len={} B mode={}({}) huff=0x{:03x} cmd={} lit={} off=({},{},{})",
                        b.index,
                        b.output_len,
                        b.mode,
                        mode_name,
                        b.coded_mask,
                        b.cmd_cnt,
                        b.lit_cnt,
                        b.o1_cnt,
                        b.o2_cnt,
                        b.o3_cnt
                    );
                } else {
                    let nz: Vec<u8> = b
                        .delta_strides
                        .iter()
                        .copied()
                        .filter(|&s| s > 0)
                        .collect();
                    let strides_desc = if nz.is_empty() {
                        format!("0/{} nonzero", b.delta_strides.len())
                    } else if nz.iter().all(|&s| s == nz[0]) {
                        format!(
                            "{}/{} nonzero (all stride {})",
                            nz.len(),
                            b.delta_strides.len(),
                            nz[0]
                        )
                    } else {
                        format!(
                            "{}/{} nonzero {:?}",
                            nz.len(),
                            b.delta_strides.len(),
                            b.delta_strides
                        )
                    };
                    println!(
                        "  block #{:<3} len={} B mode={}({}) huff=0x{:03x} cmd={} lit={} off=({},{},{}) delta=[{}]",
                        b.index,
                        b.output_len,
                        b.mode,
                        mode_name,
                        b.coded_mask,
                        b.cmd_cnt,
                        b.lit_cnt,
                        b.o1_cnt,
                        b.o2_cnt,
                        b.o3_cnt,
                        strides_desc
                    );
                }
            }
        }
    }
    Ok(())
}

fn cmd_bench_raw(
    raw_path: &Path,
    plain_path: &Path,
    passes: usize,
    min_pass_ms: u64,
    encode_level: Option<i32>,
) -> io::Result<()> {
    let plain = fs::read(plain_path)?;
    if let Some(level) = encode_level {
        let level = Level::from_i32(level)?;
        let cfg = EncodeConfig { level };
        let capacity = usize::try_from(compress_bound(plain.len() as u64, level)?)
            .map_err(io::Error::other)?;
        let mut compressed = vec![0xA5; capacity];
        let written = encode_into(&plain, &mut compressed, cfg)?;
        verify_bench_plain(
            &compressed[..written],
            &plain,
            &mut vec![0; plain.len()],
            &mut Decoder::new(),
        )?;
        let matches_reference = fs::read(raw_path)
            .ok()
            .map(|ref_raw| written == ref_raw.len() && compressed[..written] == ref_raw[..]);
        return time_bench_raw(
            plain.len(),
            written,
            matches_reference,
            passes,
            min_pass_ms,
            || encode_into(black_box(&plain), black_box(&mut compressed), cfg).map_err(Into::into),
        );
    }

    let raw = fs::read(raw_path)?;
    let mut dst = vec![0xA5; plain.len()];
    let mut decoder = Decoder::new();
    verify_bench_plain(&raw, &plain, &mut dst, &mut decoder)?;
    time_bench_raw(plain.len(), raw.len(), None, passes, min_pass_ms, || {
        decoder.decode_into(black_box(&raw), black_box(&mut dst)).map_err(Into::into)
    })
}

fn verify_bench_plain(raw: &[u8], plain: &[u8], dst: &mut [u8], decoder: &mut Decoder) -> io::Result<()> {
    let hdr = Header::parse(raw)?;
    let n = hdr.uncompressed_len_usize()?;
    if n != plain.len() {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!("header len {n} != plain file len {}", plain.len()),
        ));
    }

    let written = decoder.decode_into(raw, dst)?;
    if written != n || dst != plain {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "pre-timing verification mismatch",
        ));
    }
    Ok(())
}

fn time_bench_raw(
    plain_bytes: usize,
    compressed_bytes: usize,
    matches_reference: Option<bool>,
    passes: usize,
    min_pass_ms: u64,
    mut run_once: impl FnMut() -> io::Result<usize>,
) -> io::Result<()> {
    // Calibrate repetitions so each pass lasts at least `min_pass_ms`.
    let target_ns = min_pass_ms.saturating_mul(1_000_000);
    let mut reps = 1usize;
    loop {
        let t0 = Instant::now();
        for _ in 0..reps {
            black_box(run_once()?);
        }
        let elapsed = t0.elapsed().as_nanos() as u64;
        if elapsed >= target_ns || reps >= 1_000_000 {
            break;
        }
        reps = if elapsed == 0 {
            reps.saturating_mul(8)
        } else {
            let scaled = ((reps as u128 * target_ns as u128) / elapsed as u128).min(1_000_000) as usize;
            scaled.max(reps + 1).min(reps.saturating_mul(8))
        }
        .min(1_000_000);
    }

    let mut pass_ns = Vec::with_capacity(passes);
    for _ in 0..passes {
        let t0 = Instant::now();
        for _ in 0..reps {
            black_box(run_once()?);
        }
        let per_call = (t0.elapsed().as_nanos() / reps as u128) as u64;
        pass_ns.push(per_call.max(1));
    }

    let mut sorted = pass_ns.clone();
    sorted.sort_unstable();
    let median_ns = sorted[sorted.len() / 2];
    let min_ns = sorted[0];
    let max_ns = *sorted.last().unwrap();
    let median_mb_s = (plain_bytes as f64) / (median_ns as f64) * 1_000.0; // decimal MB/s

    let impl_name = if cfg!(feature = "simd") {
        "rust-simd"
    } else {
        "rust-scalar"
    };
    let result = BenchRawResult {
        impl_name,
        plain_bytes,
        compressed_bytes,
        matches_reference,
        reps_per_pass: reps,
        pass_ns,
        median_ns,
        min_ns,
        max_ns,
        median_mb_s,
    };
    println!(
        "{}",
        serde_json::to_string(&result).map_err(io::Error::other)?
    );
    Ok(())
}
