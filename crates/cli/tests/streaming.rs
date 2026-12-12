//! Exercise the actual CLI, including pipe selection and publication on success only.

use std::{
    fs,
    io::Write,
    path::Path,
    process::{Command, Output, Stdio},
};

use misa77::{EncodeConfig, Format, Header, Level, encode_container_vec, encode_vec, entropy};

fn cli(dir: &Path) -> Command {
    let mut cmd = Command::new(env!("CARGO_BIN_EXE_misa77"));
    cmd.current_dir(dir).env("TMPDIR", dir);
    cmd
}

fn pipe(dir: &Path, args: &[&str], wire: &[u8]) -> Output {
    let mut child = cli(dir)
        .args(args)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    let mut stdin = child.stdin.take().unwrap();
    std::thread::scope(|scope| {
        scope.spawn(move || stdin.write_all(wire).unwrap());
        child.wait_with_output().unwrap()
    })
}

#[test]
fn file_pipe_and_repeat_decode_raw_and_containers() {
    let dir = tempfile::tempdir_in(env!("CARGO_TARGET_TMPDIR")).unwrap();
    let dir = dir.path();
    for level in [Level::L3, Level::L6, Level::L11] {
        let plain =
            b"file, pipe, and repeat\n".repeat(if level == Level::L11 { 14_000 } else { 100 });
        let cfg = EncodeConfig { level };
        let container = encode_container_vec(&plain, cfg).unwrap();
        fs::write(dir.join("input.misa77"), &container).unwrap();
        let out = cli(dir)
            .args(["decompress", "input.misa77", "-o", "-"])
            .output()
            .unwrap();
        assert!(out.status.success(), "{:?}", out.stderr);
        assert_eq!(out.stdout, plain);
        let out = cli(dir)
            .args(["test", "--repeat", "2", "input.misa77"])
            .output()
            .unwrap();
        assert!(out.status.success());
        assert!(out.stdout.is_empty());
        let raw = encode_vec(&plain, cfg).unwrap();
        let out = pipe(dir, &["decompress", "--raw", "-", "-o", "-"], &raw);
        assert!(out.status.success());
        assert_eq!(out.stdout, plain);
        let out = pipe(dir, &["test", "--raw", "--repeat", "2", "-"], &raw);
        assert!(out.status.success());
        assert!(out.stdout.is_empty());
    }
}

#[test]
fn entropy_pipe_replays_beyond_memory_threshold_and_checks_limit_first() {
    let dir = tempfile::tempdir_in(env!("CARGO_TARGET_TMPDIR")).unwrap();
    let dir = dir.path();
    let n = 3 * entropy::BLOCK_SIZE + entropy::SUFFIX_SIZE;
    let mut wire = Header {
        format: Format::Entropy,
        uncompressed_len: n as u64,
    }
    .to_bytes()
    .to_vec();
    let err = pipe(
        dir,
        &["test", "--raw", "--repeat", "2", "--max-output", "1", "-"],
        &wire,
    );
    assert!(!err.status.success());
    assert!(String::from_utf8_lossy(&err.stderr).contains("exceeds configured limit"));

    let plain: Vec<_> = (0..n).map(|i| (i ^ (i >> 13)) as u8).collect();
    for (i, block) in plain[..n - entropy::SUFFIX_SIZE]
        .chunks(entropy::BLOCK_SIZE)
        .enumerate()
    {
        wire.push(entropy::MODE_STORED);
        wire.extend_from_slice(if i == 0 {
            &block[entropy::PREFIX_SIZE..]
        } else {
            block
        });
    }
    wire.extend_from_slice(&plain[..entropy::PREFIX_SIZE]);
    wire.extend_from_slice(&plain[n - entropy::SUFFIX_SIZE..]);
    let out = pipe(dir, &["decompress", "--raw", "-", "-o", "-"], &wire);
    assert!(out.status.success());
    assert_eq!(out.stdout, plain);
    assert_eq!(fs::read_dir(dir).unwrap().count(), 0);
}

#[test]
fn late_decode_errors_never_publish_partial_files() {
    let dir = tempfile::tempdir_in(env!("CARGO_TARGET_TMPDIR")).unwrap();
    let dir = dir.path();
    let plain = b"preserve the previous file\n".repeat(100);
    let mut wire = encode_container_vec(&plain, EncodeConfig { level: Level::L11 }).unwrap();
    let src = dir.join("input");
    let dst = dir.join("output");
    let run = |args: &[&str]| {
        cli(dir)
            .args(["decompress", "input", "-o", "output"])
            .args(args)
            .output()
            .unwrap()
    };
    // The decoder emits plaintext before it can detect this extra body byte.
    wire.push(0xff);
    fs::write(&src, &wire).unwrap();
    assert!(!run(&[]).status.success());
    assert!(!dst.exists());
    fs::write(&dst, b"previous").unwrap();
    assert!(!run(&["--force"]).status.success());
    assert_eq!(fs::read(&dst).unwrap(), b"previous");
    wire.pop();
    fs::write(&src, wire).unwrap();
    assert!(!run(&[]).status.success());
    assert!(!run(&["--force", "--max-output", "100"]).status.success());
    assert_eq!(fs::read(&dst).unwrap(), b"previous");
    assert!(run(&["--force"]).status.success());
    assert_eq!(fs::read(&dst).unwrap(), plain);
    assert_eq!(fs::read_dir(dir).unwrap().count(), 2);
}
