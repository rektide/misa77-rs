use std::{
    collections::{BTreeMap, BTreeSet},
    fs,
    num::NonZeroU32,
    path::Path,
};

use anyhow::{Context, Result, bail, ensure};
use misa77::{DecodeConfig, Error, Header, decode_container_vec, entropy, heavy, light};
use sha2::{Digest, Sha256};
use xshell::{Shell, cmd};

#[path = "../../fuzz/src/limits.rs"]
mod limits;
use limits::{MAX_OUTPUT, MAX_PLAIN, MAX_WIRE};

const TARGETS: [&str; 5] = ["decode_light", "decode_heavy", "decode_entropy", "decode_container", "roundtrip"];
const LEVELS: [u8; 9] = [1, 2, 3, 4, 5, 6, 11, 12, 13];

fn max_len(name: &str) -> usize {
    if name == "roundtrip" { MAX_PLAIN + 1 } else { MAX_WIRE }
}

fn decode_seed(name: &str, data: &[u8]) -> Result<Vec<u8>, Error> {
    let cfg = DecodeConfig {
        max_output_size: Some(MAX_OUTPUT),
    };
    if name == "decode_container" {
        return decode_container_vec(data, cfg);
    }
    let n = cfg.checked_len(Header::parse(data)?)?;
    let mut out = vec![0; n];
    let written = match name {
        "decode_light" => light::decode_scalar(data, &mut out),
        "decode_heavy" => heavy::decode_scalar(data, &mut out),
        "decode_entropy" => entropy::decode_scalar(data, &mut out),
        _ => unreachable!(),
    }?;
    out.truncate(written);
    Ok(out)
}

type Corpus = BTreeMap<String, Vec<u8>>;

// Verify the bytes that will actually be copied into the private corpora.
// Run the known-answer checks even for very short smoke campaigns.
fn verified_seeds(root: &Path) -> Result<BTreeMap<&'static str, Corpus>> {
    let manifest = fs::read_to_string(root.join("seeds.tsv"))?;
    let mut entries = BTreeMap::new();
    for line in manifest.lines() {
        let fields: Vec<_> = line.split('\t').collect();
        let [path, hash, expected, source] = fields.as_slice() else {
            bail!("invalid seed manifest row: {line}");
        };
        ensure!(!source.is_empty(), "missing provenance for {path}");
        ensure!(entries.insert(*path, (*hash, *expected)).is_none(), "duplicate {path}");
    }
    let mut seeds = BTreeMap::new();
    let mut levels = BTreeSet::new();
    for name in TARGETS {
        let dir = root.join("seeds").join(name);
        let mut cases = Corpus::new();
        let mut has_positive = false;
        for file in fs::read_dir(&dir).with_context(|| dir.display().to_string())? {
            let file = file?;
            let filename = file.file_name().into_string().map_err(|_| anyhow::anyhow!("non-UTF8 seed name"))?;
            let key = format!("{name}/{filename}");
            let (hash, expected) = entries.remove(key.as_str()).with_context(|| format!("unlisted seed {key}"))?;
            ensure!(
                file.file_type()?.is_file() && file.metadata()?.len() <= max_len(name) as u64,
                "invalid seed file {key}"
            );
            let bytes = fs::read(file.path())?;
            ensure!(hex::encode(Sha256::digest(&bytes)) == hash, "{key}: input SHA-256 mismatch");
            let actual = if name == "roundtrip" {
                let (&selector, plain) = bytes.split_first().context("roundtrip seed requires selector")?;
                let level = LEVELS[usize::from(selector) % LEVELS.len()];
                if plain.len() > 128 {
                    levels.insert(level);
                }
                has_positive = true;
                format!("level:{level}")
            } else {
                match decode_seed(name, &bytes) {
                    Ok(plain) => {
                        has_positive = true;
                        format!("ok:{}:{}", plain.len(), hex::encode(Sha256::digest(&plain)))
                    }
                    Err(e) => format!("err:{e:?}"),
                }
            };
            ensure!(actual == expected, "{key}: expected {expected}, got {actual}");
            cases.insert(filename, bytes);
        }
        ensure!(has_positive, "{name}: no known-positive seeds");
        seeds.insert(name, cases);
    }
    ensure!(entries.is_empty(), "missing seeds: {:?}", entries.keys());
    ensure!(levels.len() == LEVELS.len(), "missing normal-mode level seeds: saw {levels:?}");
    Ok(seeds)
}

pub fn smoke(sh: &Shell, workspace: &Path, target: &Path, runs: NonZeroU32) -> Result<()> {
    cmd!(sh, "cargo +nightly fuzz --version")
        .run()
        .context("requires nightly and cargo-fuzz (cargo install --locked cargo-fuzz)")?;
    cmd!(sh, "rustc +nightly -vV").run()?;
    let seeds = verified_seeds(&workspace.join("fuzz"))?;
    fs::create_dir_all(target)?;
    for name in TARGETS {
        let dir = tempfile::Builder::new().prefix("fuzz-smoke-").tempdir_in(target)?;
        for (filename, bytes) in &seeds[name] {
            fs::write(dir.path().join(filename), bytes)?;
        }
        let corpus = dir.path();
        let count = format!("-runs={runs}");
        let limit = format!("-max_len={}", max_len(name));
        eprintln!("{name}: {} verified seeds", seeds[name].len());
        cmd!(
            sh,
            "cargo +nightly fuzz run {name} {corpus} -- {count} -seed=42 {limit} -timeout=30 -rss_limit_mb=2048 -print_final_stats=1"
        )
        .run()
        .with_context(|| format!("replay saved input: cargo +nightly fuzz run {name} fuzz/artifacts/{name}/<file>"))?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn preflight_rejects_missing_and_modified_seeds_before_fuzzing() -> Result<()> {
        let root = tempfile::tempdir()?;
        let original = Path::new(env!("CARGO_MANIFEST_DIR")).join("../fuzz");
        fs::copy(original.join("seeds.tsv"), root.path().join("seeds.tsv"))?;
        for name in TARGETS {
            let destination = root.path().join("seeds").join(name);
            fs::create_dir_all(&destination)?;
            for file in fs::read_dir(original.join("seeds").join(name))? {
                let file = file?;
                fs::copy(file.path(), destination.join(file.file_name()))?;
            }
        }
        let seed = root.path().join("seeds/decode_light/ramp256.l3.raw");
        fs::remove_file(&seed)?;
        assert!(verified_seeds(root.path()).unwrap_err().to_string().contains("missing seeds"));
        fs::write(&seed, b"wrong")?;
        assert!(verified_seeds(root.path()).unwrap_err().to_string().contains("SHA-256 mismatch"));
        Ok(())
    }
}
