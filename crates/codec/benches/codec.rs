//! Criterion throughput benchmarks for `misa77`.
//!
//! Always includes the hermetic `ramp256` L3 fixture. When `MISA77_ORACLE_DIR`
//! is set (automatically provided by `cargo xtask bench` and `cargo xtask perf`),
//! benchmarks every available frozen upstream `.raw` stream for both reused-buffer
//! (`upstream/<fixture>/l<L>/decode`) and one-shot (`oneshot/upstream/...`) paths.
//!
//! External corpora (e.g., Silesia) plug in via `MISA77_BENCH_CUSTOM_RAW` (either
//! a single `.raw` stream file paired with `MISA77_BENCH_INPUT`, or a corpus cache
//! directory produced by `xtask`'s `prepare_custom_corpus`).

extern crate alloc;

use std::{
    env, fs,
    hint::black_box,
    path::{Path, PathBuf},
};

use criterion::{Criterion, Throughput, criterion_group, criterion_main};
use misa77::{
    DecodeConfig, Decoder, EncodeConfig, Encoder, Header, Level, compress_bound, decode_into,
    decode_vec, encode_vec,
};

#[allow(dead_code)]
#[path = "../src/fixtures.rs"]
mod fixtures;

fn bench_decode_pair(c: &mut Criterion, id: &str, raw: &[u8], expected: &[u8]) {
    let hdr = Header::parse(raw).expect("valid benchmark stream header");
    assert_eq!(hdr.uncompressed_len as usize, expected.len());

    // Verify exact output before entering timed loops.
    let mut dst = vec![0xA5u8; expected.len()];
    let written = decode_into(raw, &mut dst).expect("benchmark stream must decode");
    assert_eq!(written, expected.len());
    assert_eq!(dst, expected, "decoded bytes mismatch for {id}");

    let pct = if expected.is_empty() {
        0.0
    } else {
        100.0 * (raw.len() as f64) / (expected.len() as f64)
    };
    eprintln!(
        "{id}: {} B -> {} B ({pct:.2}%)",
        expected.len(),
        raw.len()
    );

    let mut group = c.benchmark_group("decode");
    if !expected.is_empty() {
        group.throughput(Throughput::Bytes(expected.len() as u64));
    }

    let mut decoder = Decoder::new();
    group.bench_function(id, |b| {
        b.iter(|| {
            let n = decoder
                .decode_into(black_box(raw), black_box(&mut dst))
                .expect("decode failed");
            black_box(n);
        });
    });

    let oneshot_id = format!("oneshot/{id}");
    group.bench_function(&oneshot_id, |b| {
        b.iter(|| {
            let out = decode_vec(black_box(raw), DecodeConfig::default()).expect("decode failed");
            black_box(out);
        });
    });

    group.finish();
}

fn bench_encode_level(c: &mut Criterion, name: &str, plain: &[u8], level: Level) {
    let cfg = EncodeConfig { level };
    let bound = compress_bound(plain.len() as u64, level).expect("valid bound") as usize;
    let mut dst = vec![0u8; bound];
    let mut encoder = Encoder::new(cfg);

    // Verify exact roundtrip before entering timed loops.
    let written = encoder
        .encode_into(plain, &mut dst)
        .expect("benchmark encode must succeed");
    assert!(written <= bound);
    let mut decoded = vec![0xA5u8; plain.len()];
    let dec_n = decode_into(&dst[..written], &mut decoded).expect("encoded stream must decode");
    assert_eq!(dec_n, plain.len());
    assert_eq!(decoded, plain, "roundtrip mismatch for {name}");

    let lv = level.as_u8();
    let id = format!("rust/{name}/l{lv}/encode");
    let pct = if plain.is_empty() {
        0.0
    } else {
        100.0 * (written as f64) / (plain.len() as f64)
    };
    eprintln!("{id}: {} B -> {written} B ({pct:.2}%)", plain.len());

    let mut group = c.benchmark_group("encode");
    if !plain.is_empty() {
        group.throughput(Throughput::Bytes(plain.len() as u64));
    }

    group.bench_function(&id, |b| {
        b.iter(|| {
            let n = encoder
                .encode_into(black_box(plain), black_box(&mut dst))
                .expect("encode failed");
            black_box(n);
        });
    });

    let oneshot_id = format!("oneshot/{id}");
    group.bench_function(&oneshot_id, |b| {
        b.iter(|| {
            let out = encode_vec(black_box(plain), cfg).expect("encode failed");
            black_box(out);
        });
    });

    group.finish();
}

fn parse_levels_filter() -> Vec<u8> {
    env::var("MISA77_BENCH_LEVELS")
        .ok()
        .map(|s| {
            s.split(',')
                .filter_map(|p| p.trim().parse::<u8>().ok())
                .collect::<Vec<_>>()
        })
        .filter(|v| !v.is_empty())
        .unwrap_or_else(|| vec![1, 2, 3, 4, 5, 6, 11, 12, 13])
}

fn bench_custom_corpus(c: &mut Criterion, levels_filter: &[u8]) {
    let Some(custom_raw) = env::var_os("MISA77_BENCH_CUSTOM_RAW").map(PathBuf::from) else {
        return;
    };
    let custom_input = env::var_os("MISA77_BENCH_INPUT").map(PathBuf::from);

    if custom_raw.is_file() {
        let Some(custom_plain) = custom_input else {
            eprintln!(
                "Warning: MISA77_BENCH_CUSTOM_RAW={} is a file, but MISA77_BENCH_INPUT is not set; skipping.",
                custom_raw.display()
            );
            return;
        };
        let (Ok(raw), Ok(plain)) = (fs::read(&custom_raw), fs::read(&custom_plain)) else {
            eprintln!(
                "Warning: failed reading custom bench pair raw={} plain={}; skipping.",
                custom_raw.display(),
                custom_plain.display()
            );
            return;
        };
        let label = custom_plain
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("custom");
        let id = format!("upstream/custom/{label}/decode");
        bench_decode_pair(c, &id, &raw, &plain);
        return;
    }

    if !custom_raw.is_dir() {
        eprintln!(
            "Warning: MISA77_BENCH_CUSTOM_RAW={} does not exist; skipping.",
            custom_raw.display()
        );
        return;
    }

    let corpus_name = custom_raw
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("custom");
    let streams_dir = if custom_raw.join("streams").is_dir() {
        custom_raw.join("streams")
    } else {
        custom_raw.clone()
    };
    let plain_dir = custom_raw.join("plain");

    let Ok(rd) = fs::read_dir(&streams_dir) else {
        eprintln!(
            "Warning: failed to read custom streams dir {}; skipping.",
            streams_dir.display()
        );
        return;
    };
    let mut raw_paths: Vec<PathBuf> = rd
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| p.extension().and_then(|e| e.to_str()) == Some("raw"))
        .collect();
    raw_paths.sort();

    for raw_path in raw_paths {
        let Some(stem) = raw_path.file_stem().and_then(|s| s.to_str()) else {
            continue;
        };
        let Some((name, lvl_str)) = stem.rsplit_once(".l") else {
            continue;
        };
        let Ok(level) = lvl_str.parse::<u8>() else {
            continue;
        };
        if !levels_filter.contains(&level) {
            continue;
        }
        let plain_path = find_custom_plain(name, &plain_dir, custom_input.as_deref());
        let Some(plain_path) = plain_path else {
            eprintln!(
                "Warning: no plaintext found for custom stream {} (checked {} and MISA77_BENCH_INPUT); skipping.",
                raw_path.display(),
                plain_dir.display()
            );
            continue;
        };
        let (Ok(raw), Ok(plain)) = (fs::read(&raw_path), fs::read(&plain_path)) else {
            eprintln!(
                "Warning: failed reading custom stream {} or plain {}; skipping.",
                raw_path.display(),
                plain_path.display()
            );
            continue;
        };
        let id = format!("upstream/custom/{corpus_name}/{name}/l{level}/decode");
        bench_decode_pair(c, &id, &raw, &plain);
    }
}

fn find_custom_plain(name: &str, plain_dir: &Path, custom_input: Option<&Path>) -> Option<PathBuf> {
    let cached_bin = plain_dir.join(format!("{name}.bin"));
    if cached_bin.is_file() {
        return Some(cached_bin);
    }
    let cached_exact = plain_dir.join(name);
    if cached_exact.is_file() {
        return Some(cached_exact);
    }
    if let Some(input) = custom_input {
        if input.is_file() {
            return Some(input.to_path_buf());
        }
        let direct = input.join(name);
        if direct.is_file() {
            return Some(direct);
        }
    }
    None
}

fn bench_codec(c: &mut Criterion) {
    // Always include the worked 256-byte ramp fixture so `cargo bench` works standalone.
    let ramp_plain = fixtures::ramp256();
    let ramp_raw = fixtures::worked_ramp256_l3_raw();
    bench_decode_pair(c, "worked/ramp256/l3/decode", &ramp_raw, &ramp_plain);

    let levels_filter = parse_levels_filter();

    // Load frozen upstream streams when MISA77_ORACLE_DIR is present.
    if let Some(oracle_dir) = env::var_os("MISA77_ORACLE_DIR").map(PathBuf::from) {
        let streams_dir = oracle_dir.join("streams");
        let plain_dir = oracle_dir.join("plain");

        for spec in fixtures::STANDARD_FIXTURES {
            let plain_path = plain_dir.join(format!("{}.bin", spec.name));
            let Ok(plain) = fs::read(&plain_path) else {
                continue;
            };
            for &level in &levels_filter {
                let raw_path = streams_dir.join(format!("{}.l{level}.raw", spec.name));
                let Ok(raw) = fs::read(&raw_path) else {
                    continue;
                };
                let id = format!("upstream/{}/l{level}/decode", spec.name);
                bench_decode_pair(c, &id, &raw, &plain);
            }
        }
    }

    // Rust encode benchmarks for all implemented Light + Heavy + Entropy levels (standalone, no oracle required).
    for level in [
        Level::L1,
        Level::L2,
        Level::L3,
        Level::L4,
        Level::L5,
        Level::L6,
        Level::L11,
        Level::L12,
        Level::L13,
    ] {
        if levels_filter.contains(&level.as_u8()) {
            for spec in fixtures::STANDARD_FIXTURES {
                let plain = fixtures::generate_named(spec.name).unwrap();
                bench_encode_level(c, spec.name, &plain, level);
            }
        }
    }

    // Optional external corpus (single file or directory cached via `prepare_custom_corpus`).
    bench_custom_corpus(c, &levels_filter);
}

criterion_group!(benches, bench_codec);
criterion_main!(benches);
