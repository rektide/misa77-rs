//! Local release orchestration backed by `rolling-plz` for lockstep `misa77-rs` releases
//! (Cargo crates `misa77-rs` + `misa77-cli`, plus version sync for `packages/misa77/package.json`
//! and `crates/component/wit/world.wit`).

use std::{env, fs, path::Path};

use anyhow::{Context, Result, bail, ensure};
use clap::Subcommand;
use serde_json::Value;
use xshell::{Shell, cmd};

use crate::wasm;

const PUBLISHABLE_CRATES: &[&str] = &["misa77-rs", "misa77-cli"];
const NON_HOST_CRATES: &[&str] = &["misa77-wasm", "misa77-component"];

#[derive(Subcommand)]
pub(crate) enum ReleaseCmd {
    /// Run local pre-release checks: rolling-plz, version parity, clippy, strict rustdoc, no_std checks, tests, and publish dry-run.
    Check {
        /// Allow uncommitted changes during the packaging dry-run.
        #[arg(long)]
        allow_dirty: bool,
        /// Skip the networked `cargo publish --registry crates-io --dry-run` step.
        #[arg(long)]
        offline: bool,
        /// Also enforce `cargo fmt --all --check`.
        #[arg(long)]
        check_fmt: bool,
        /// Also build and verify the npm WASM bundle and WIT component (`cargo xtask wasm test`).
        #[arg(long)]
        with_wasm: bool,
    },
    /// Prepare a release with `rolling-plz` (`update` or explicit `--version`), sync WASM/WIT versions, and summarize edits for review.
    Prepare {
        /// Allow running with uncommitted changes in the working tree.
        #[arg(long)]
        allow_dirty: bool,
        /// Skip creating or updating CHANGELOG.md files (forwarded to `rolling-plz update`).
        #[arg(long)]
        no_changelog: bool,
        /// Explicit release date (YYYY-MM-DD); defaults to current UTC date (forwarded to `rolling-plz update`).
        #[arg(long, value_name = "YYYY-MM-DD")]
        release_date: Option<String>,
        /// Also update non-workspace dependencies in Cargo.lock (forwarded to `rolling-plz update`).
        #[arg(long)]
        update_deps: bool,
        /// Set an explicit lockstep version (e.g. `0.2.0`) via `rolling-plz set-version` instead of inferring from crate diffs.
        #[arg(long, value_name = "SEMVER")]
        version: Option<String>,
        /// Skip syncing `packages/misa77/package.json` and `crates/component/wit/world.wit` to the Cargo workspace version.
        #[arg(long)]
        skip_wasm_sync: bool,
    },
    /// Run `rolling-plz release` locally to publish crates, push tags, and create GitHub Releases.
    Publish {
        /// Run `rolling-plz release --dry-run` without uploading crates, tags, or GitHub Releases.
        #[arg(long)]
        dry_run: bool,
        /// Forward `--no-verify` to `rolling-plz release`.
        #[arg(long)]
        no_verify: bool,
        /// Forward `--allow-dirty` to `rolling-plz release`.
        #[arg(long)]
        allow_dirty: bool,
        /// Skip the pre-publish `cargo xtask release check` preflight.
        #[arg(long)]
        skip_checks: bool,
    },
}

pub(crate) fn run(
    sh: &Shell,
    workspace: &Path,
    target: &Path,
    meta: &Value,
    action: ReleaseCmd,
) -> Result<()> {
    match action {
        ReleaseCmd::Check {
            allow_dirty,
            offline,
            check_fmt,
            with_wasm,
        } => check(
            sh,
            workspace,
            target,
            meta,
            allow_dirty,
            offline,
            check_fmt,
            with_wasm,
        ),
        ReleaseCmd::Prepare {
            allow_dirty,
            no_changelog,
            release_date,
            update_deps,
            version,
            skip_wasm_sync,
        } => prepare(
            sh,
            workspace,
            allow_dirty,
            no_changelog,
            release_date.as_deref(),
            update_deps,
            version.as_deref(),
            skip_wasm_sync,
        ),
        ReleaseCmd::Publish {
            dry_run,
            no_verify,
            allow_dirty,
            skip_checks,
        } => publish(
            sh,
            workspace,
            target,
            meta,
            dry_run,
            no_verify,
            allow_dirty,
            skip_checks,
        ),
    }
}

fn ensure_rolling_plz(sh: &Shell) -> Result<()> {
    let version = cmd!(sh, "rolling-plz --version").quiet().read().context(
        "rolling-plz not found on PATH; install it from crates.io with `cargo install --locked rolling-plz`",
    )?;
    println!("Using {}", version.trim());
    Ok(())
}

fn has_nextest(sh: &Shell) -> bool {
    cmd!(sh, "cargo nextest --version")
        .quiet()
        .ignore_stdout()
        .ignore_stderr()
        .run()
        .is_ok()
}

fn validate_semver(version: &str) -> Result<()> {
    ensure!(
        !version.is_empty() && !version.starts_with('v'),
        "version must be bare semver without a leading `v` (got `{version}`)"
    );
    let (core, pre) = match version.split_once('-') {
        Some((c, p)) => (c, Some(p)),
        None => (version, None),
    };
    let parts: Vec<&str> = core.split('.').collect();
    ensure!(
        parts.len() == 3
            && parts
                .iter()
                .all(|p| !p.is_empty() && p.chars().all(|c| c.is_ascii_digit())),
        "invalid semver `{version}` (expected MAJOR.MINOR.PATCH[-PRERELEASE])"
    );
    if let Some(pre) = pre {
        ensure!(
            !pre.is_empty()
                && pre
                    .chars()
                    .all(|c| c.is_ascii_alphanumeric() || c == '.' || c == '-'),
            "invalid semver prerelease in `{version}`"
        );
    }
    Ok(())
}

fn read_workspace_version_toml(cargo_toml: &str) -> Result<String> {
    let mut in_workspace_package = false;
    for line in cargo_toml.lines() {
        let trimmed = line.trim();
        if trimmed.starts_with('[') && trimmed.ends_with(']') {
            in_workspace_package = trimmed == "[workspace.package]";
            continue;
        }
        if in_workspace_package && let Some(rest) = trimmed.strip_prefix("version") {
            let rest = rest.trim_start();
            if let Some(after_eq) = rest.strip_prefix('=') {
                let value = after_eq
                    .split('#')
                    .next()
                    .unwrap_or("")
                    .trim()
                    .trim_matches('"');
                if !value.is_empty() {
                    return Ok(value.to_owned());
                }
            }
        }
    }
    bail!("could not find `[workspace.package] version` in root Cargo.toml")
}

fn read_workspace_misa77_dep_version(cargo_toml: &str) -> Result<String> {
    let mut in_workspace_deps = false;
    for line in cargo_toml.lines() {
        let trimmed = line.trim();
        if trimmed.starts_with('[') && trimmed.ends_with(']') {
            in_workspace_deps = trimmed == "[workspace.dependencies]";
            continue;
        }
        if in_workspace_deps && trimmed.starts_with("misa77") {
            let Some(ver_idx) = trimmed.find("version = \"") else {
                continue;
            };
            let rest = &trimmed[ver_idx + "version = \"".len()..];
            let Some(end_idx) = rest.find('"') else {
                bail!("unterminated `version` string in `[workspace.dependencies]` misa77 entry");
            };
            return Ok(rest[..end_idx].to_owned());
        }
    }
    bail!("could not find `misa77` version entry in `[workspace.dependencies]`")
}

fn update_workspace_misa77_dep_version(cargo_toml: &str, version: &str) -> Result<String> {
    let mut in_workspace_deps = false;
    let mut replaced = false;
    let mut out = String::with_capacity(cargo_toml.len() + 16);

    for chunk in cargo_toml.split_inclusive('\n') {
        let (line, ending) = match chunk.strip_suffix("\r\n") {
            Some(l) => (l, "\r\n"),
            None => match chunk.strip_suffix('\n') {
                Some(l) => (l, "\n"),
                None => (chunk, ""),
            },
        };
        let trimmed = line.trim();
        if trimmed.starts_with('[') && trimmed.ends_with(']') {
            in_workspace_deps = trimmed == "[workspace.dependencies]";
        }
        if in_workspace_deps
            && !replaced
            && trimmed.starts_with("misa77")
            && let Some(ver_idx) = line.find("version = \"")
        {
            let start = ver_idx + "version = \"".len();
            let rest = &line[start..];
            let Some(end_rel) = rest.find('"') else {
                bail!("unterminated `version` string in `[workspace.dependencies]` misa77 entry");
            };
            out.push_str(&line[..start]);
            out.push('=');
            out.push_str(version);
            out.push_str(&rest[end_rel..]);
            out.push_str(ending);
            replaced = true;
            continue;
        }
        out.push_str(chunk);
    }

    ensure!(
        replaced,
        "could not update `misa77` version pin in `[workspace.dependencies]`"
    );
    Ok(out)
}

fn check_lockstep_versions(workspace: &Path) -> Result<String> {
    let root_manifest_path = workspace.join("Cargo.toml");
    let root_manifest = fs::read_to_string(&root_manifest_path)
        .with_context(|| format!("failed reading {}", root_manifest_path.display()))?;
    let version = read_workspace_version_toml(&root_manifest)?;
    let dep_pin = read_workspace_misa77_dep_version(&root_manifest)?;
    let expected_pin = format!("={version}");
    ensure!(
        dep_pin == expected_pin,
        "version mismatch in root Cargo.toml: [workspace.package] is `{version}` but [workspace.dependencies] misa77 has version = `{dep_pin}` (expected `{expected_pin}`)"
    );
    wasm::check_or_sync_versions(workspace, &version, false)?;
    println!("Lockstep version verified across Cargo, npm package.json, and WIT: {version}");
    Ok(version)
}

#[allow(clippy::too_many_arguments)]
fn check(
    sh: &Shell,
    workspace: &Path,
    target: &Path,
    meta: &Value,
    allow_dirty: bool,
    offline: bool,
    check_fmt: bool,
    with_wasm: bool,
) -> Result<()> {
    ensure_rolling_plz(sh)?;
    check_lockstep_versions(workspace)?;

    if check_fmt {
        cmd!(sh, "cargo fmt --all --check").run()?;
    }

    cmd!(
        sh,
        "cargo clippy --locked --workspace --all-targets --all-features -- -D warnings"
    )
    .run()?;

    let exclude_args_vec: Vec<&str> = NON_HOST_CRATES
        .iter()
        .flat_map(|p| ["--exclude", *p])
        .collect();
    let exclude_args: &[&str] = &exclude_args_vec;
    cmd!(
        sh,
        "cargo doc --no-deps --locked --workspace {exclude_args...}"
    )
    .env("RUSTDOCFLAGS", "-D rustdoc::all")
    .run()?;
    cmd!(
        sh,
        "cargo doc --no-deps --locked --workspace {exclude_args...} --all-features"
    )
    .env("RUSTDOCFLAGS", "-D rustdoc::all")
    .run()?;

    // Verify #![no_std] feature tiers documented in README.md.
    cmd!(
        sh,
        "cargo check --locked -p misa77-rs --no-default-features"
    )
    .run()?;
    cmd!(
        sh,
        "cargo check --locked -p misa77-rs --no-default-features --features alloc"
    )
    .run()?;
    cmd!(
        sh,
        "cargo check --locked -p misa77-rs --no-default-features --features simd"
    )
    .run()?;
    cmd!(
        sh,
        "cargo check --locked -p misa77-rs --no-default-features --features alloc,simd"
    )
    .run()?;

    if has_nextest(sh) {
        cmd!(
            sh,
            "cargo nextest run --locked --release --workspace {exclude_args...}"
        )
        .run()?;
        cmd!(
            sh,
            "cargo nextest run --locked --release -p misa77-rs --no-default-features --features alloc"
        )
        .run()?;
        cmd!(
            sh,
            "cargo nextest run --locked --release -p misa77-cli --no-default-features"
        )
        .run()?;
        cmd!(
            sh,
            "cargo nextest run --locked --release --workspace {exclude_args...} --features misa77-rs/simd"
        )
        .run()?;
    } else {
        cmd!(
            sh,
            "cargo test --locked --release --workspace {exclude_args...}"
        )
        .run()?;
        cmd!(
            sh,
            "cargo test --locked --release -p misa77-rs --no-default-features --features alloc"
        )
        .run()?;
        cmd!(
            sh,
            "cargo test --locked --release -p misa77-cli --no-default-features"
        )
        .run()?;
        cmd!(
            sh,
            "cargo test --locked --release --workspace {exclude_args...} --features misa77-rs/simd"
        )
        .run()?;
    }

    cmd!(sh, "cargo test --doc --locked -p misa77-rs").run()?;
    cmd!(sh, "cargo test --doc --locked -p misa77-rs --all-features").run()?;

    if with_wasm {
        wasm::run(
            sh,
            workspace,
            target,
            meta,
            wasm::WasmAction::Test {
                skip_build: false,
                skip_opt: false,
            },
        )?;
    }

    if offline {
        println!("Skipping `cargo publish --registry crates-io --dry-run` (--offline)");
    } else {
        let pkg_args: Vec<&str> = PUBLISHABLE_CRATES.iter().flat_map(|p| ["-p", *p]).collect();
        let mut publish_dry = cmd!(
            sh,
            "cargo publish --registry crates-io --dry-run --locked {pkg_args...}"
        );
        if allow_dirty {
            publish_dry = publish_dry.arg("--allow-dirty");
        }
        publish_dry.run()?;
    }

    println!("Pre-release checks passed.");
    Ok(())
}

#[derive(Debug, Default, PartialEq, Eq)]
struct PreparedFiles {
    changelogs: Vec<String>,
    manifests: Vec<String>,
    wasm_versions: Vec<String>,
    other: Vec<String>,
}

fn classify_porcelain_status(status: &str) -> PreparedFiles {
    let mut files = PreparedFiles::default();
    for line in status.lines().filter(|l| !l.trim().is_empty()) {
        let path = if line.len() >= 3 && line.as_bytes()[2] == b' ' {
            line[3..].trim()
        } else if line.len() >= 2 && line.as_bytes()[1] == b' ' {
            line[2..].trim()
        } else {
            line.trim()
        };
        if path.ends_with("CHANGELOG.md") {
            files.changelogs.push(path.to_owned());
        } else if path.ends_with("Cargo.toml") || path.ends_with("Cargo.lock") {
            files.manifests.push(path.to_owned());
        } else if path == "packages/misa77/package.json" || path == "crates/component/wit/world.wit"
        {
            files.wasm_versions.push(path.to_owned());
        } else {
            files.other.push(path.to_owned());
        }
    }
    files
}

#[allow(clippy::too_many_arguments)]
fn prepare(
    sh: &Shell,
    workspace: &Path,
    allow_dirty: bool,
    no_changelog: bool,
    release_date: Option<&str>,
    update_deps: bool,
    explicit_version: Option<&str>,
    skip_wasm_sync: bool,
) -> Result<()> {
    ensure_rolling_plz(sh)?;

    if let Some(target_version) = explicit_version {
        validate_semver(target_version)?;
        if !allow_dirty {
            ensure_clean_tree(sh)?;
        }
        if no_changelog || release_date.is_some() || update_deps {
            println!(
                "Note: --no-changelog / --release-date / --update-deps only apply to `rolling-plz update` and are ignored with `--version`."
            );
        }

        cmd!(sh, "rolling-plz set-version {target_version}").run()?;

        let root_manifest_path = workspace.join("Cargo.toml");
        let root_manifest = fs::read_to_string(&root_manifest_path)
            .with_context(|| format!("failed reading {}", root_manifest_path.display()))?;
        let updated_manifest = update_workspace_misa77_dep_version(&root_manifest, target_version)?;
        if updated_manifest != root_manifest {
            fs::write(&root_manifest_path, updated_manifest)?;
            println!(
                "Updated [workspace.dependencies] misa77 pin -> ={target_version} in Cargo.toml"
            );
        }

        cmd!(sh, "cargo update --workspace").run()?;
    } else {
        let mut update = cmd!(sh, "rolling-plz update");
        if allow_dirty {
            update = update.arg("--allow-dirty");
        }
        if no_changelog {
            update = update.arg("--no-changelog");
        }
        if let Some(date) = release_date {
            update = update.arg("--release-date").arg(date);
        }
        if update_deps {
            update = update.arg("--update-deps");
        }
        update.run()?;
    }

    let root_manifest = fs::read_to_string(workspace.join("Cargo.toml"))?;
    let current_version = read_workspace_version_toml(&root_manifest)?;
    if !skip_wasm_sync {
        wasm::check_or_sync_versions(workspace, &current_version, true)?;
    }

    let status = cmd!(sh, "git status --porcelain").quiet().read()?;
    let files = classify_porcelain_status(&status);

    println!();
    if files.changelogs.is_empty()
        && files.manifests.is_empty()
        && files.wasm_versions.is_empty()
        && files.other.is_empty()
    {
        println!(
            "Working tree is clean; versions ({current_version}) and changelogs are already prepared."
        );
        return Ok(());
    }

    println!("Prepared release changes for {current_version} (review before committing):");
    if !files.changelogs.is_empty() {
        println!("  Changelogs (review/edit and commit separately):");
        for p in &files.changelogs {
            println!("    - {p}");
        }
    }
    if !files.manifests.is_empty() {
        println!("  Cargo version bumps / lockfile:");
        for p in &files.manifests {
            println!("    - {p}");
        }
    }
    if !files.wasm_versions.is_empty() {
        println!("  Synced npm / WIT versions:");
        for p in &files.wasm_versions {
            println!("    - {p}");
        }
    }
    if !files.other.is_empty() {
        println!("  Other modified files:");
        for p in &files.other {
            println!("    - {p}");
        }
    }
    println!();
    println!("Suggested next steps:");
    println!("  1. Review and hand-edit crates/*/CHANGELOG.md as needed.");
    println!("  2. Commit changelogs separately from version bumps:");
    println!(
        "       jj commit crates/*/CHANGELOG.md -m \"Update changelogs for {current_version}\""
    );
    println!("       jj commit -m \"Prepare {current_version} release\"");
    println!("  3. Verify Rust + WASM artifacts:");
    println!("       cargo xtask release check --with-wasm");
    println!("  4. Push main and publish crates + GitHub Releases:");
    println!("       jj bookmark set main -r @- && jj git push --bookmark main");
    println!("       cargo xtask release publish");
    println!("  5. Publish the npm package and WIT component (see PUBLISHING.md):");
    println!("       (cd packages/misa77 && npm publish --access public)");
    println!(
        "       wkg oci push ghcr.io/rektide/misa77:{current_version} target/wasm-dist/misa77-component.wasm"
    );
    Ok(())
}

fn resolve_git_token(sh: &Shell) -> Result<String> {
    for var in ["GIT_TOKEN", "GITHUB_TOKEN"] {
        if let Ok(token) = env::var(var) {
            let trimmed = token.trim();
            if !trimmed.is_empty() {
                return Ok(trimmed.to_owned());
            }
        }
    }
    let token = cmd!(sh, "gh auth token")
        .quiet()
        .read()
        .context("set GIT_TOKEN / GITHUB_TOKEN or authenticate with `gh auth login`")?;
    let trimmed = token.trim();
    ensure!(
        !trimmed.is_empty(),
        "`gh auth token` returned an empty token"
    );
    Ok(trimmed.to_owned())
}

fn ensure_clean_tree(sh: &Shell) -> Result<()> {
    let status = cmd!(sh, "git status --porcelain").quiet().read()?;
    if !status.trim().is_empty() {
        bail!(
            "working tree has uncommitted changes; commit them first or pass --allow-dirty:\n{}",
            status.trim_end()
        );
    }
    Ok(())
}

fn ensure_head_pushed_to_origin_main(sh: &Shell) -> Result<()> {
    let head = cmd!(sh, "git rev-parse HEAD").quiet().read()?;
    let head = head.trim();
    let remote = cmd!(sh, "git ls-remote origin refs/heads/main")
        .quiet()
        .read()
        .context("failed to query origin/main")?;
    let remote_head = remote
        .split_whitespace()
        .next()
        .context("origin has no refs/heads/main")?;
    if remote_head != head {
        bail!(
            "HEAD ({head}) does not match origin/main ({remote_head}).\n\
             Push main first before publishing tags/releases:\n  \
             jj bookmark set main -r @- && jj git push --bookmark main"
        );
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn publish(
    sh: &Shell,
    workspace: &Path,
    target: &Path,
    meta: &Value,
    dry_run: bool,
    no_verify: bool,
    allow_dirty: bool,
    skip_checks: bool,
) -> Result<()> {
    ensure_rolling_plz(sh)?;

    if !allow_dirty {
        ensure_clean_tree(sh)?;
    }

    if !skip_checks {
        check(
            sh,
            workspace,
            target,
            meta,
            allow_dirty,
            false,
            false,
            false,
        )?;
    }

    if !dry_run {
        ensure_head_pushed_to_origin_main(sh)?;
    }

    let token = resolve_git_token(sh)?;
    let mut release = cmd!(sh, "rolling-plz release --forge github").env("GIT_TOKEN", token);
    if dry_run {
        release = release.arg("--dry-run");
    }
    if no_verify {
        release = release.arg("--no-verify");
    }
    if allow_dirty {
        release = release.arg("--allow-dirty");
    }
    release.run()?;

    if !dry_run {
        let root_manifest = fs::read_to_string(workspace.join("Cargo.toml"))?;
        let version = read_workspace_version_toml(&root_manifest)?;
        println!();
        println!("Cargo crates, git tags, and GitHub Releases published for {version}.");
        println!("Remaining non-Cargo artifacts (see PUBLISHING.md):");
        println!("  cargo xtask wasm test");
        println!("  (cd packages/misa77 && npm pack --dry-run && npm publish --access public)");
        println!(
            "  wkg oci push ghcr.io/rektide/misa77:{version} target/wasm-dist/misa77-component.wasm"
        );
        println!(
            "  wkg publish target/wasm-dist/misa77-component.wasm --package rektide:misa77@{version}"
        );
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    const SAMPLE_CARGO_TOML: &str = r#"[workspace]
members = ["crates/codec", "crates/cli", "crates/wasm", "crates/component", "xtask"]

[workspace.package]
version = "0.1.0"
edition = "2024"

[workspace.dependencies]
misa77 = { package = "misa77-rs", path = "crates/codec", version = "=0.1.0", default-features = false }
fearless_simd = { version = "=1.2.0", default-features = false }
"#;

    #[test]
    fn reads_workspace_version_and_misa77_pin() {
        assert_eq!(
            read_workspace_version_toml(SAMPLE_CARGO_TOML).unwrap(),
            "0.1.0"
        );
        assert_eq!(
            read_workspace_misa77_dep_version(SAMPLE_CARGO_TOML).unwrap(),
            "=0.1.0"
        );
    }

    #[test]
    fn updates_only_workspace_misa77_dep_pin() {
        let updated = update_workspace_misa77_dep_version(SAMPLE_CARGO_TOML, "0.2.0").unwrap();
        assert!(updated.contains(
            r#"misa77 = { package = "misa77-rs", path = "crates/codec", version = "=0.2.0", default-features = false }"#
        ));
        assert!(updated.contains(r#"version = "0.1.0""#));
        assert!(
            updated.contains(r#"fearless_simd = { version = "=1.2.0", default-features = false }"#)
        );
    }

    #[test]
    fn validates_semver_inputs() {
        assert!(validate_semver("0.2.0").is_ok());
        assert!(validate_semver("1.0.0-rc.1").is_ok());
        assert!(validate_semver("v0.2.0").is_err());
        assert!(validate_semver("0.2").is_err());
        assert!(validate_semver("").is_err());
        assert!(validate_semver("0.2.0-").is_err());
    }

    #[test]
    fn classifies_porcelain_paths_by_release_group() {
        let status = concat!(
            " M Cargo.toml\n",
            "M Cargo.lock\n",
            "?? crates/codec/CHANGELOG.md\n",
            " M crates/cli/CHANGELOG.md\n",
            " M packages/misa77/package.json\n",
            " M crates/component/wit/world.wit\n",
            " M PUBLISHING.md\n",
        );
        let files = classify_porcelain_status(status);
        assert_eq!(
            files,
            PreparedFiles {
                changelogs: vec![
                    "crates/codec/CHANGELOG.md".to_owned(),
                    "crates/cli/CHANGELOG.md".to_owned(),
                ],
                manifests: vec!["Cargo.toml".to_owned(), "Cargo.lock".to_owned()],
                wasm_versions: vec![
                    "packages/misa77/package.json".to_owned(),
                    "crates/component/wit/world.wit".to_owned(),
                ],
                other: vec!["PUBLISHING.md".to_owned()],
            }
        );
    }
}
