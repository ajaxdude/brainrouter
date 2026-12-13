//! Context gatherer — collects PRD, git diff, and AGENTS file for review prompts.

use std::path::{Path, PathBuf};
use std::process::Command;

const MAX_FILE_SIZE: usize = 200 * 1024; // 200 KB
pub(crate) const MAX_SECTION_SIZE: usize = 150 * 1024; // 150 KB per section
const MAX_UNTRACKED_FILES: usize = 100;
const MAX_UNTRACKED_DIFF: usize = 70 * 1024;
/// How large a documentation file (PRD, README) may be before the gatherer
/// cuts it; `prompt.rs` flags the section that holds the cut tail.
pub(crate) const MAX_DOC_FILE_SIZE: usize = MAX_FILE_SIZE;

/// Hard ceiling only. The prompt builder truncates at `MAX_SECTION_SIZE` and
/// sets `truncated_required`, which forbids a confident `approved`; a smaller
/// cap here cut diffs mid-hunk *before* that flag could be set, so a review of a
/// 60 KB change silently saw half of it and approved.
const MAX_DIRTY_DIFF: usize = 400 * 1024;
/// Committed history is context, not the change. Above this size it is replaced
/// by a file summary: a half-cut history made reviewers escalate over files the
/// review never needed, and a name they can look up beats a truncated hunk.
const MAX_COMMITTED_DIFF: usize = 60 * 1024;
const MAX_UNTRACKED_FILE_CONTENT: usize = 32 * 1024;
/// How much of an oversize untracked file is read to decide whether it is text
/// worth shipping or a binary no reviewer could have read.
const TEXT_SNIFF_BYTES: u64 = 4096;

/// Gathered context for a single review pass.
pub struct ReviewContext {
    pub prd: Option<String>,
    /// The gatherer cut the PRD (or the README it fell back to) at its cap.
    pub prd_cut: bool,
    /// The repository's own documentation. Same size as the PRD in large repos
    /// and split the same way, so a reviewer is not handed 250 KB of prose.
    pub readme: Option<String>,
    /// The gatherer cut the README at its cap.
    pub readme_cut: bool,
    pub git_diff: String,
    /// The diff the reviewer receives is not the whole change: a section was
    /// cut or summarized here. An explicit flag, because a string that merely
    /// mentions the marker (a test, or this very file) must not gate a review.
    pub git_diff_incomplete: bool,
    pub agents_content: Option<String>,
}

/// Detect and read the PRD file from common paths relative to the repository root.
/// The PRD, and whether the gatherer had to cut it. The flag is taken from the
/// ORIGINAL length: after `truncate` the text fits the cap by construction.
/// Returns the candidate that matched, because the README fallback IS the
/// README and must not be shipped a second time as repository documentation.
fn load_prd(project_root: &Path) -> (Option<String>, bool, Option<&'static str>) {
    let candidates = ["docs/PRD.md", "PRD.md", "README.md"];
    for candidate in candidates {
        let path = project_root.join(candidate);
        if let Ok(content) = std::fs::read_to_string(path) {
            let cut = content.len() > MAX_FILE_SIZE;
            return (Some(truncate(content, MAX_FILE_SIZE)), cut, Some(candidate));
        }
    }
    (None, false, None)
}

/// Collect the most relevant git diff for review.
///
fn load_git_diff(project_root: &Path) -> String {
    load_git_diff_with(project_root).0
}

/// The diff and whether it lost anything on the way here.
fn load_git_diff_with(project_root: &Path) -> (String, bool) {
    let mut sections = Vec::new();
    // A git command that fails yields "" — an empty diff that reads like a
    // clean tree. Not a repository, no commits, a corrupt index: all are
    // evidence that could not be gathered.
    let mut incomplete = git_usable(project_root) == false;
    let (untracked, untracked_cut) = load_untracked_files(project_root);
    incomplete |= untracked_cut;
    if !untracked.is_empty() {
        let cut = untracked_cut || untracked.len() > MAX_UNTRACKED_DIFF;
        incomplete |= cut;
        let body = truncate(untracked, MAX_UNTRACKED_DIFF);
        sections.push(format!(
            "[Untracked files]\n\n{}{body}",
            if cut { TRUNCATED_EVIDENCE_MARKER } else { "" }
        ));
    }
    let has_head = try_git(project_root, &["rev-parse", "--verify", "-q", "HEAD"]).is_some();
    let uncommitted = if has_head {
        try_git(project_root, &["diff", "--find-renames", "HEAD"])
    } else {
        // Before the first commit there is no HEAD: the index against the
        // empty tree (what is staged) and the working tree against the index.
        try_git(project_root, &["hash-object", "-t", "tree", "/dev/null"]).and_then(|empty| {
            let staged = try_git(project_root, &["diff", "--cached", "--find-renames", &empty])?;
            let unstaged = try_git(project_root, &["diff", "--find-renames"])?;
            Some([staged, unstaged].into_iter().filter(|d| !d.is_empty()).collect::<Vec<_>>().join("\n"))
        })
    };
    // A failed diff is not a clean tree.
    incomplete |= uncommitted.is_none();
    let uncommitted = uncommitted.unwrap_or_default();
    if !uncommitted.is_empty() {
        let cut = uncommitted.len() > MAX_DIRTY_DIFF;
        incomplete |= cut;
        let body = truncate(uncommitted.clone(), MAX_DIRTY_DIFF);
        sections.push(format!(
            "[Staged and unstaged tracked changes]\n\n{}{body}",
            if cut { TRUNCATED_EVIDENCE_MARKER } else { "" }
        ));
    }
    let (base, base_lost) = review_base(project_root);
    // An explicit base that does not resolve: the range asked for is unseen.
    incomplete |= base_lost;
    // A base diffed successfully names the change under review, even empty.
    let mut base_diffed = false;
    if let Some(base) = base {
        let committed = try_git(
            project_root,
            &["diff", "--find-renames", &format!("{base}..HEAD")],
        );
        incomplete |= committed.is_none();
        base_diffed = committed.is_some();
        let committed = committed.unwrap_or_default();
        if !committed.is_empty() {
            // `base..HEAD` is the change under review when a base is named,
            // whatever the working tree holds: a 60 KB branch summarized to a
            // file list must not be approved off a small uncommitted tail.
            let summarized = committed.len() > MAX_COMMITTED_DIFF;
            if summarized {
                incomplete = true;
            }
            let body = if summarized {
                summarize_diff(&committed)
            } else {
                committed.clone()
            };
            sections.push(format!(
                "[Committed changes from merge base {base} to HEAD]\n\n{}",
                body
            ));
        }
    }
    if sections.is_empty() && !base_diffed && has_head {
        // The latest commit's own change: against its parent, or the empty
        // tree for a root commit. The commit object names its parents even
        // when a shallow boundary hides them.
        let parent = try_git(project_root, &["rev-parse", "--verify", "-q", "HEAD~1"]);
        let is_root = try_git(project_root, &["cat-file", "-p", "HEAD"]).map(|commit| {
            !commit
                .lines()
                .take_while(|line| !line.is_empty())
                .any(|line| line.starts_with("parent "))
        });
        let from = match (parent, is_root) {
            (Some(_), _) => Some("HEAD~1".to_string()),
            (None, Some(true)) => try_git(project_root, &["hash-object", "-t", "tree", "/dev/null"]),
            _ => None,
        };
        let last_commit = from.and_then(|from| {
            try_git(project_root, &["diff", "--find-renames", &from, "HEAD"])
        });
        incomplete |= last_commit.is_none();
        let last_commit = last_commit.unwrap_or_default();
        if !last_commit.is_empty() {
            sections.push(format!(
                "[No task base or working-tree changes found; showing the most recent commit]\n\n{last_commit}"
            ));
        }
    }
    if sections.is_empty() {
        tracing::debug!(project_root = %project_root.display(), "No git review diff found");
    }
    (sections.join("\n\n"), incomplete)
}

/// The base the change under review starts from, and whether an explicitly
/// named base (`BRAINROUTER_REVIEW_BASE`) failed to resolve.
fn review_base(project_root: &Path) -> (Option<String>, bool) {
    let mut lost = false;
    if let Ok(base) = std::env::var("BRAINROUTER_REVIEW_BASE") {
        let base = base.trim();
        if !base.is_empty() {
            if !run_git(project_root, &["rev-parse", "--verify", base]).is_empty() {
                return (Some(base.to_string()), false);
            }
            lost = true;
        }
    }
    // An unborn branch has no history to share with any upstream.
    if try_git(project_root, &["rev-parse", "--verify", "-q", "HEAD"]).is_none() {
        return (None, lost);
    }
    for reference in ["@{upstream}", "origin/HEAD", "origin/main", "origin/master"] {
        if try_git(project_root, &["rev-parse", "--verify", "-q", reference]).is_none() {
            continue;
        }
        // The reference exists, so a merge base that cannot be computed (a
        // shallow history hiding it, or git failing) is a range that cannot
        // be seen. Exit 1 in a complete history is just unrelated histories.
        let output = Command::new("git")
            .args(["merge-base", "HEAD", reference])
            .current_dir(project_root)
            .output();
        let base = match output {
            Ok(out) if out.status.success() => String::from_utf8_lossy(&out.stdout).trim().to_string(),
            Ok(out)
                if out.status.code() == Some(1)
                    && try_git(project_root, &["rev-parse", "--is-shallow-repository"]).as_deref()
                        == Some("false") =>
            {
                continue;
            }
            _ => {
                lost = true;
                continue;
            }
        };
        if !base.is_empty() && base != run_git(project_root, &["rev-parse", "HEAD"]) {
            return (Some(base), lost);
        }
    }
    (None, lost)
}

fn load_untracked_files(project_root: &Path) -> (String, bool) {
    let listed = try_git_raw(
        project_root,
        &["ls-files", "--others", "--exclude-standard", "-z"],
    );
    // Untracked files that could not be listed are evidence never gathered.
    let listing_failed = listed.is_none();
    let output = listed.unwrap_or_default();
    // Count the files that are actually shown, not the raw entries: a path
    // that is not UTF-8 is dropped below and must flag itself, while >100
    // entries with <=100 readable ones is not a loss.
    let all_paths: Vec<&[u8]> = output
        .split(|byte| *byte == 0)
        .filter(|path| !path.is_empty())
        .collect();
    let shown = all_paths.len().min(MAX_UNTRACKED_FILES);
    let mut incomplete = listing_failed || all_paths.len() > shown;
    let mut unreadable = 0usize;
    let mut paths: Vec<String> = Vec::new();
    for path in all_paths.iter().take(shown) {
        match std::str::from_utf8(path) {
            Ok(text) => paths.push(text.to_string()),
            Err(_) => unreadable += 1,
        }
    }
    // A path git reports that cannot even be named is content the reviewer
    // never sees.
    incomplete |= unreadable > 0;
    if paths.is_empty() {
        return (String::new(), incomplete);
    }
    let mut sections = vec![format!(
        "Files:\n{}",
        paths
            .iter()
            .map(|path| format!("- {path}"))
            .collect::<Vec<_>>()
            .join("\n")
    )];
    for relative in paths {
        let path = project_root.join(&relative);
        let Ok(metadata) = std::fs::symlink_metadata(&path) else {
            continue;
        };
        if metadata.file_type().is_symlink() || !metadata.is_file() {
            continue;
        }
        if metadata.len() as usize > MAX_FILE_SIZE {
            // Too big to ship whole, so whether that costs evidence depends on
            // what the file is: text a reviewer could have read is a loss, a
            // binary is not reviewable in any form. Flagging every oversize
            // file cost five consecutive reviews of a repository whose only
            // untracked file was a 231 KB PNG.
            if looks_like_text(&read_head(&path, TEXT_SNIFF_BYTES)) {
                incomplete = true;
            }
            sections.push(format!(
                "--- /dev/null\n+++ b/{relative}\n[untracked file exceeds review limit]"
            ));
            continue;
        }
        // Bounded: the size check above can race a file that is still growing.
        let read = std::fs::File::open(&path).and_then(|file| {
            use std::io::Read;
            let mut bytes = Vec::new();
            file.take(MAX_FILE_SIZE as u64 + 1).read_to_end(&mut bytes)?;
            Ok(bytes)
        });
        let bytes = match read {
            Ok(bytes) if bytes.len() > MAX_FILE_SIZE => {
                incomplete |= looks_like_text(&bytes[..TEXT_SNIFF_BYTES as usize]);
                sections.push(format!(
                    "--- /dev/null\n+++ b/{relative}\n[untracked file exceeds review limit]"
                ));
                continue;
            }
            Ok(bytes) => bytes,
            Err(_) => {
                // git lists the file and it cannot be opened at all: evidence
                // that could not be gathered, whatever the reason.
                incomplete = true;
                sections.push(format!(
                    "--- /dev/null\n+++ b/{relative}\n[unreadable untracked file]"
                ));
                continue;
            }
        };
        if let Some((content, exact)) = decode_utf16(&bytes) {
            // A repaired decode is not the bytes on disk: it still gates.
            incomplete |= !exact || content.len() > MAX_UNTRACKED_FILE_CONTENT;
            sections.push(format!(
                "--- /dev/null\n+++ b/{relative}\n[UTF-16 file, shown decoded{}]\n{}",
                if exact { "" } else { " with damaged code units replaced" },
                truncate(content, MAX_UNTRACKED_FILE_CONTENT)
            ));
            continue;
        }
        if !looks_like_text(&bytes) {
            // Named where its content would be, which is all a reviewer could
            // ever have done with it: nothing was lost, so it gates nothing.
            sections.push(format!(
                "--- /dev/null\n+++ b/{relative}\n[binary untracked file, {} bytes, not reviewable as text]",
                bytes.len()
            ));
            continue;
        }
        match String::from_utf8(bytes) {
            Ok(content) => {
                incomplete |= content.len() > MAX_UNTRACKED_FILE_CONTENT;
                sections.push(format!(
                    "--- /dev/null\n+++ b/{relative}\n{}",
                    truncate(content, MAX_UNTRACKED_FILE_CONTENT)
                ));
            }
            Err(repair) => {
                // Text the reviewer could have read, just not as UTF-8: Latin-1
                // comments, UTF-16, one corrupted byte. A repaired copy is worth
                // shipping, and the flag stays up, because the bytes shown are
                // not the bytes on disk.
                incomplete = true;
                let raw = repair.into_bytes();
                let shown = String::from_utf8_lossy(&raw).into_owned();
                sections.push(format!(
                    "--- /dev/null\n+++ b/{relative}\n[not valid UTF-8, shown with undecodable bytes replaced]\n{}",
                    truncate(shown, MAX_UNTRACKED_FILE_CONTENT)
                ));
            }
        }
    }
    (sections.join("\n\n"), incomplete)
}

/// The first `limit` bytes of a file, empty when it cannot be opened. An empty
/// head reads as text, so a file that is both oversize and unopenable still
/// reports itself as lost evidence.
fn read_head(path: &Path, limit: u64) -> Vec<u8> {
    use std::io::Read;
    let Ok(mut file) = std::fs::File::open(path) else {
        return Vec::new();
    };
    let mut buf = Vec::new();
    let _ = file.by_ref().take(limit).read_to_end(&mut buf);
    buf
}

/// Whether a window into a file is text. The test is git's: a NUL byte means
/// binary. UTF-8 validity is not the test, because Latin-1 comments, UTF-16 and
/// a file with one corrupted byte are all text a reviewer could have read.
fn looks_like_text(head: &[u8]) -> bool {
    if utf16_order(head).is_some() {
        return true;
    }
    let nuls = head.iter().filter(|b| **b == 0).count();
    if nuls == 0 {
        return true;
    }
    // Valid UTF-8 with a stray NUL (a string literal, a fixture) is source;
    // NUL padding (archive headers, images) is not. A head cut mid code point
    // is still valid UTF-8 up to the cut.
    let utf8 = match std::str::from_utf8(head) {
        Ok(_) => true,
        Err(error) => error.error_len().is_none(),
    };
    utf8 && (nuls <= 4 || nuls * 100 < head.len())
}

/// Byte order of a UTF-16 file, recognised by its BOM: text full of NUL bytes
/// that must not be mistaken for a binary.
fn utf16_order(bytes: &[u8]) -> Option<bool> {
    match bytes {
        [0xFF, 0xFE, ..] => Some(true),
        [0xFE, 0xFF, ..] => Some(false),
        _ => None,
    }
}

/// The decoded text, and whether it is exact (no odd trailing byte, no
/// unpaired surrogate replaced).
fn decode_utf16(bytes: &[u8]) -> Option<(String, bool)> {
    let little = utf16_order(bytes)?;
    let body = &bytes[2..];
    let units: Vec<u16> = body
        .chunks_exact(2)
        .map(|pair| if little { u16::from_le_bytes([pair[0], pair[1]]) } else { u16::from_be_bytes([pair[0], pair[1]]) })
        .collect();
    Some(match String::from_utf16(&units) {
        Ok(text) => (text, body.len() % 2 == 0),
        Err(_) => (String::from_utf16_lossy(&units), false),
    })
}

/// Whether git can read this directory at all. A failure here means every diff
/// below is empty for the wrong reason.
fn git_usable(project_root: &Path) -> bool {
    std::process::Command::new("git")
        .args(["rev-parse", "--git-dir"])
        .current_dir(project_root)
        .output()
        .map(|out| out.status.success())
        .unwrap_or(false)
}

/// Run a git command and return its stdout, or empty string on failure.
fn run_git(project_dir: &Path, args: &[&str]) -> String {
    String::from_utf8_lossy(&run_git_raw(project_dir, args))
        .trim()
        .to_string()
}

fn run_git_raw(project_dir: &Path, args: &[&str]) -> Vec<u8> {
    try_git_raw(project_dir, args).unwrap_or_default()
}

/// stdout of a git command, or None when it could not run or failed: for
/// evidence, where a failure must not read as an empty (clean) result.
fn try_git_raw(project_dir: &Path, args: &[&str]) -> Option<Vec<u8>> {
    let mut cmd = Command::new("git");
    cmd.args(args).current_dir(project_dir);
    match cmd.output() {
        Ok(output) if output.status.success() => Some(output.stdout),
        _ => None,
    }
}

/// Like `try_git_raw`, trimmed text.
fn try_git(project_dir: &Path, args: &[&str]) -> Option<String> {
    try_git_raw(project_dir, args).map(|out| String::from_utf8_lossy(&out).trim().to_string())
}

fn resolve_project_root(project_dir: &str) -> PathBuf {
    let start = if project_dir.is_empty() {
        std::env::current_dir().unwrap_or_else(|_| PathBuf::from("."))
    } else {
        PathBuf::from(project_dir)
    };
    let root = run_git(&start, &["rev-parse", "--show-toplevel"]);
    if root.is_empty() {
        start
    } else {
        PathBuf::from(root)
    }
}

/// Load the agent contract from `~/.omp/agent/LLAMACPP.md`.
///
/// Note: This does not take project_dir because the agent contract is
/// user-wide configuration, not project-specific.
fn load_agents() -> Option<String> {
    let home = std::env::var("HOME").ok()?;
    let path = format!("{}/.omp/agent/LLAMACPP.md", home);
    std::fs::read_to_string(&path).ok()
}

/// The README, capped like the PRD: it documents the same product.
fn load_readme(project_root: &Path) -> (Option<String>, bool) {
    let path = project_root.join("README.md");
    std::fs::read_to_string(path)
        .map(|content| {
            let cut = content.len() > MAX_FILE_SIZE;
            (Some(truncate(content, MAX_FILE_SIZE)), cut)
        })
        .unwrap_or((None, false))
}

/// Gather all context in one call.
pub fn gather(project_dir: &str) -> ReviewContext {
    let project_root = resolve_project_root(project_dir);
    let (git_diff, git_diff_incomplete) = load_git_diff_with(&project_root);
    let (prd, prd_cut, prd_source) = load_prd(&project_root);
    let (readme, readme_cut) = match prd_source {
        // Already shipped as the PRD; a second copy would double every section.
        Some("README.md") => (None, false),
        _ => load_readme(&project_root),
    };
    ReviewContext {
        prd,
        prd_cut,
        readme,
        readme_cut,
        git_diff,
        git_diff_incomplete,
        agents_content: load_agents(),
    }
}

/// Printed at the top of a section whose text was cut, so the model knows why
/// the diff ends mid-file. It is a label, not a gate: `ReviewContext::
/// git_diff_incomplete` is what forbids a confident `approved`, and a diff that
/// merely mentions this string must never set it.
pub(crate) const TRUNCATED_EVIDENCE_MARKER: &str = "[TRUNCATED EVIDENCE]";

/// A large committed diff reduced to what it touched: file counts and the
/// `++/--` line counts per file. Enough to know the history exists and where,
/// without shipping half a hunk the reader cannot trust.
/// A path as git wrote it, without the surrounding quotes: `"a/caf\303\251.ts"`
/// becomes `a/caf\303\251.ts`. Git escapes the bytes itself, so the quotes are
/// the only thing standing between the header and a usable path.
fn unquote_path(raw: &str) -> String {
    raw.trim().trim_matches('"').to_string()
}

/// Every path a `diff --git` header names: the pre-image and, for a rename,
/// the post-image. Used where both sides matter (relevance, row naming).
pub(crate) fn header_paths(header: &str) -> Vec<String> {
    let pre = git_header_pre_image(header);
    let rest = header.trim_start_matches("diff --git ").trim();
    let quoted = rest.starts_with('"');
    let post = if quoted {
        rest.split_once("\" \"")
            .map(|(_, post)| format!("b/{}", post.trim_matches('"')))
    } else {
        rest.rsplit_once(" b/").map(|(_, post)| format!("b/{post}"))
    };
    let mut out = vec![pre];
    if let Some(post) = post {
        let stripped = strip_prefix_path(&post);
        if stripped != out[0] && !stripped.is_empty() {
            out.push(stripped);
        }
    }
    out
}

/// The pre-image path of a `diff --git` header, without `a/`.
///
/// A path may contain spaces (`a/docs/a b/c.md`), and a rename's halves name
/// different files, so the halves cannot be found by searching for delimiters.
/// Git writes the pair tapering from the left: the pre-image's TAIL is the
/// longest common suffix of the two halves, so the post-image begins exactly
/// where the pre-image's name stops differing. Match it by trying both sides of
/// the remaining text.
fn git_header_pre_image(header: &str) -> String {
    let rest = header.trim_start_matches("diff --git ").trim();
    if let Some(quoted) = rest.strip_prefix('"') {
        // Quoted pairs: `"a/x y.ts" "b/x y.ts"`, and each half is quoted whole.
        let pre = quoted.split_once("\" \"").map_or(quoted, |(pre, _)| pre);
        return strip_prefix_path(pre);
    }
    // Plain pair, by git's own rule: a modification or deletion writes the SAME
    // name twice (`a/<name> b/<name>`), so the name is what repeats around the
    // separator; a rename writes two different names and names the new path in
    // its `rename to` line, handled before this is reached.
    if let Some((pre, post)) = split_plain_pair(rest) {
        return strip_prefix_path(pre);
    }
    strip_prefix_path(rest)
}

fn strip_prefix_path(path: &str) -> String {
    path.strip_prefix("a/").unwrap_or(path).to_string()
}

/// Split `a/<pre> b/<post>` on the single space git writes between the halves.
///
/// Verified against git itself rather than remembered: `git diff -M` writes
/// `diff --git a/<name> b/<name>` for a modification or deletion, and
/// `a/<old> b/<new>` for a rename. For the first form the separator is the
/// first space that leaves the SAME path on both sides, which is why a path
/// containing " b/" (`a/docs/a b/c.md b/docs/a b/c.md`) cannot be split early.
/// A rename never reaches this path: `rename to` names it first.
fn split_plain_pair(rest: &str) -> Option<(&str, &str)> {
    if !rest.starts_with("a/") {
        return None;
    }
    // The halves are identical for a modification or deletion, so the cut is
    // the FIRST space that leaves the same path on both sides.
    for (at, _) in rest.match_indices(" b/") {
        let pre = &rest[..at];
        let post = &rest[at + 1..];
        if let (Some(pre_name), Some(post_name)) = (pre.strip_prefix("a/"), post.strip_prefix("b/"))
        {
            if pre_name == post_name {
                return Some((pre, post));
            }
        }
    }
    None
}

pub(crate) fn summarize_diff(diff: &str) -> String {
    /// Files named before the row list is cut: a 4 000-file merge base is a
    /// summary the reviewer cannot use and a section it can overflow.
    const MAX_ROWS: usize = 120;
    let mut rows: Vec<String> = Vec::new();
    let mut added = 0usize;
    let mut removed = 0usize;
    let mut file: Option<String> = None;
    let (mut file_added, mut file_removed) = (0usize, 0usize);
    // The `+++`/`---` header pair precedes the file's first `@@`; after that,
    // every line beginning `+` or `-` is content, including `---` (a removed
    // rule or marker) and `+++ ` (an added one).
    let mut in_hunk = false;
    // A rename is `diff --git a/old b/new`. The row must name the path that
    // exists now, so the `+++ b/...` post-image wins when it arrives.
    let mut post_name: Option<String> = None;
    for line in diff.lines() {
        if line.starts_with("diff --git ") {
            if let Some(name) = &file {
                let name = post_name.as_deref().unwrap_or(name);
                rows.push(format!("{name} (+{file_added}/-{file_removed})"));
            }
            // `core.quotePath` quotes a path with non-ASCII bytes, so a header
            // may read `diff --git "a/caf\303\251.ts" "b/caf\303\251.ts"`.
            // Split on the unquoted `a/…` / `b/…` pair git itself writes, and
            // keep only the path: a row must be a path a reader can open.
            file = Some(git_header_pre_image(line));
            file_added = 0;
            file_removed = 0;
            in_hunk = false;
            post_name = None;
        } else if !in_hunk && line.starts_with("rename to ") {
            // A pure rename has no +++/--- pair: the rename header is the only
            // place the new path appears.
            post_name = Some(unquote_path(line.trim_start_matches("rename to ")));
            continue;
        } else if !in_hunk && line.starts_with("+++ ") {
            let name = unquote_path(
                line.trim_start_matches("+++ ")
                    .split('\t')
                    .next()
                    .unwrap_or(""),
            );
            // A deletion's post-image is /dev/null; the pre-image from the
            // `diff --git` line is the only path a reader can look up.
            if let Some(real) = name.strip_prefix("b/") {
                post_name = Some(real.to_string());
            }
            continue;
        } else if !in_hunk && line.starts_with("--- ") {
            continue;
        } else if line.starts_with("@@") {
            in_hunk = true;
        } else if line.starts_with('+') {
            file_added += 1;
            added += 1;
        } else if line.starts_with('-') {
            file_removed += 1;
            removed += 1;
        }
    }
    if let Some(name) = &file {
        let name = post_name.as_deref().unwrap_or(name);
        rows.push(format!("{name} (+{file_added}/-{file_removed})"));
    }
    let total_rows = rows.len();
    let list = if total_rows > MAX_ROWS {
        let cut: Vec<String> = rows.into_iter().take(MAX_ROWS).collect();
        format!(
            "{}\n... and {} more file(s)",
            cut.join("\n"),
            total_rows - MAX_ROWS
        )
    } else {
        rows.join("\n")
    };
    format!(
        "[COMMITTED HISTORY SUMMARIZED: {} bytes, {total_rows} file(s), +{added}/-{removed}.\n\
         This summary is context, not evidence: approval is withheld whenever a committed \
         change is summarized. Report needs_revision for what you did see, and name the \
         files whose contents you would need.]\n{list}",
        diff.len()
    )
}

/// Truncate `text` to `max` bytes, appending a warning note if truncated.
pub(crate) fn truncate(text: String, max: usize) -> String {
    if text.len() <= max {
        return text;
    }
    let original_kb = text.len() / 1024;
    let warning = format!(
        "\n\n[WARNING: truncated to {}KB; original was {}KB]",
        max / 1024,
        original_kb
    );
    let mut new_len = max.saturating_sub(warning.len());
    while !text.is_char_boundary(new_len) && new_len > 0 {
        new_len -= 1;
    }
    let mut out = text;
    out.truncate(new_len);
    out.push_str(&warning);
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn git(dir: &Path, args: &[&str]) {
        let status = Command::new("git")
            .args(args)
            .current_dir(dir)
            .status()
            .expect("git should run");
        assert!(status.success(), "git {:?} failed", args);
    }

    #[test]
    fn nested_project_dir_uses_repository_wide_diff_and_root_prd() {
        let root = std::env::temp_dir().join(format!(
            "brainrouter-review-context-{}",
            uuid::Uuid::new_v4()
        ));
        let nested = root.join("src/nested");
        std::fs::create_dir_all(&nested).unwrap();
        std::fs::write(root.join("README.md"), "initial readme\n").unwrap();
        std::fs::write(root.join("Cargo.toml"), "initial manifest\n").unwrap();
        std::fs::write(nested.join("inside.rs"), "initial source\n").unwrap();

        git(&root, &["init", "-q"]);
        git(
            &root,
            &["config", "user.email", "brainrouter@example.invalid"],
        );
        git(&root, &["config", "user.name", "Brainrouter Test"]);
        git(&root, &["add", "."]);
        git(&root, &["commit", "-q", "-m", "initial"]);

        std::fs::write(root.join("README.md"), "updated readme\n").unwrap();
        std::fs::write(root.join("Cargo.toml"), "updated manifest\n").unwrap();

        let ctx = gather(nested.to_str().unwrap());
        assert_eq!(ctx.prd.as_deref(), Some("updated readme\n"));
        assert!(ctx.git_diff.contains("README.md"));
        assert!(ctx.git_diff.contains("Cargo.toml"));

        let _ = std::fs::remove_dir_all(root);
    }

    #[test]
    fn includes_commits_since_merge_base_and_untracked_files() {
        let root = std::env::temp_dir().join(format!(
            "brainrouter-review-history-{}",
            uuid::Uuid::new_v4()
        ));
        std::fs::create_dir_all(&root).unwrap();
        std::fs::write(root.join("README.md"), "base\n").unwrap();

        git(&root, &["init", "-q"]);
        git(
            &root,
            &["config", "user.email", "brainrouter@example.invalid"],
        );
        git(&root, &["config", "user.name", "Brainrouter Test"]);
        git(&root, &["add", "."]);
        git(&root, &["commit", "-q", "-m", "base"]);
        git(&root, &["update-ref", "refs/remotes/origin/main", "HEAD"]);

        std::fs::write(root.join("committed.txt"), "committed change\n").unwrap();
        git(&root, &["add", "committed.txt"]);
        git(&root, &["commit", "-q", "-m", "feature"]);
        std::fs::write(root.join("untracked.txt"), "untracked change\n").unwrap();

        let ctx = gather(root.to_str().unwrap());
        assert!(ctx.git_diff.contains("committed.txt"));
        assert!(ctx.git_diff.contains("committed change"));
        assert!(ctx.git_diff.contains("untracked.txt"));
        assert!(ctx.git_diff.contains("untracked change"));

        let _ = std::fs::remove_dir_all(root);
    }

    /// A 231 KB PNG left untracked vetoed five consecutive reviews of a
    /// repository: the gatherer could not decode it, called that lost evidence,
    /// and the loop refuses to approve over lost evidence. A binary is not
    /// reviewable as text, so naming it must not gate the verdict.
    #[test]
    fn an_untracked_binary_is_named_and_gates_nothing() {
        let root = std::env::temp_dir().join(format!(
            "brainrouter-review-binary-{}",
            uuid::Uuid::new_v4()
        ));
        std::fs::create_dir_all(&root).unwrap();
        std::fs::write(root.join("tracked.txt"), "base\n").unwrap();
        git(&root, &["init", "-q"]);
        git(
            &root,
            &["config", "user.email", "brainrouter@example.invalid"],
        );
        git(&root, &["config", "user.name", "Brainrouter Test"]);
        git(&root, &["add", "."]);
        git(&root, &["commit", "-q", "-m", "base"]);

        std::fs::write(root.join("tracked.txt"), "a tracked change\n").unwrap();
        // A PNG chunk header: the NUL bytes are what git calls binary on.
        std::fs::write(
            root.join("logo.png"),
            b"\x89PNG\r\n\x1a\n\0\0\0\rIHDR",
        )
        .unwrap();

        let ctx = gather(root.to_str().unwrap());
        assert!(ctx.git_diff.contains("logo.png"));
        assert!(ctx.git_diff.contains("not reviewable as text"));
        assert!(
            !ctx.git_diff_incomplete,
            "an untracked binary lost no evidence: {}",
            ctx.git_diff
        );

        let _ = std::fs::remove_dir_all(root);
    }

    /// UTF-16 text is full of NUL bytes but is text: shown decoded, not named
    /// as a binary the reviewer never sees.
    #[test]
    fn an_untracked_utf16_text_file_is_shown_decoded() {
        let root = std::env::temp_dir().join(format!(
            "brainrouter-review-utf16-{}",
            uuid::Uuid::new_v4()
        ));
        std::fs::create_dir_all(&root).unwrap();
        std::fs::write(root.join("tracked.txt"), "base\n").unwrap();
        git(&root, &["init", "-q"]);
        git(&root, &["config", "user.email", "brainrouter@example.invalid"]);
        git(&root, &["config", "user.name", "Brainrouter Test"]);
        git(&root, &["add", "."]);
        git(&root, &["commit", "-q", "-m", "base"]);

        let mut bytes = vec![0xFF, 0xFE];
        for unit in "Remove-Item -Recurse build".encode_utf16() {
            bytes.extend_from_slice(&unit.to_le_bytes());
        }
        std::fs::write(root.join("clean.ps1"), bytes).unwrap();

        let ctx = gather(root.to_str().unwrap());
        assert!(ctx.git_diff.contains("Remove-Item -Recurse build"), "{}", ctx.git_diff);
        assert!(!ctx.git_diff.contains("not reviewable as text"));
        assert!(!ctx.git_diff_incomplete, "{}", ctx.git_diff);

        let _ = std::fs::remove_dir_all(root);
    }

    /// Valid UTF-8 source with a NUL in it is shown; damaged UTF-16 is shown
    /// repaired and still gates.
    #[test]
    fn nul_in_utf8_is_text_and_damaged_utf16_gates() {
        let root = std::env::temp_dir().join(format!(
            "brainrouter-review-nul-{}",
            uuid::Uuid::new_v4()
        ));
        std::fs::create_dir_all(&root).unwrap();
        git(&root, &["init", "-q"]);
        std::fs::write(root.join("sep.js"), "export const SEP = \"a\0b\";\n").unwrap();
        let ctx = gather(root.to_str().unwrap());
        assert!(ctx.git_diff.contains("export const SEP"), "{}", ctx.git_diff);
        assert!(!ctx.git_diff_incomplete, "{}", ctx.git_diff);

        // A tar header: ASCII name, then NUL padding. Valid UTF-8, still binary.
        let mut tar = b"notes.txt".to_vec();
        tar.resize(512, 0);
        std::fs::write(root.join("bundle.tar"), tar).unwrap();
        let ctx = gather(root.to_str().unwrap());
        assert!(ctx.git_diff.contains("not reviewable as text"), "{}", ctx.git_diff);
        assert!(!ctx.git_diff_incomplete, "{}", ctx.git_diff);

        let mut bytes = vec![0xFF, 0xFE];
        for unit in "echo hi".encode_utf16() {
            bytes.extend_from_slice(&unit.to_le_bytes());
        }
        bytes.push(0x41); // odd trailing byte
        std::fs::write(root.join("broken.ps1"), bytes).unwrap();
        let ctx = gather(root.to_str().unwrap());
        assert!(ctx.git_diff.contains("echo hi"), "{}", ctx.git_diff);
        assert!(ctx.git_diff_incomplete, "a repaired decode is not the bytes on disk");

        let _ = std::fs::remove_dir_all(root);
    }

    /// The other half of the rule: an oversize untracked text file holds content
    /// a reviewer could have read, and still says so.
    #[test]
    fn an_oversize_untracked_text_file_still_gates_the_review() {
        let root = std::env::temp_dir().join(format!(
            "brainrouter-review-oversize-{}",
            uuid::Uuid::new_v4()
        ));
        std::fs::create_dir_all(&root).unwrap();
        std::fs::write(root.join("tracked.txt"), "base\n").unwrap();
        git(&root, &["init", "-q"]);
        git(
            &root,
            &["config", "user.email", "brainrouter@example.invalid"],
        );
        git(&root, &["config", "user.name", "Brainrouter Test"]);
        git(&root, &["add", "."]);
        git(&root, &["commit", "-q", "-m", "base"]);

        std::fs::write(root.join("tracked.txt"), "a tracked change\n").unwrap();
        std::fs::write(
            root.join("generated.rs"),
            "// generated by something enormous\n".repeat(20_000),
        )
        .unwrap();

        let ctx = gather(root.to_str().unwrap());
        assert!(ctx.git_diff.contains("generated.rs"));
        assert!(ctx.git_diff.contains("exceeds review limit"));
        assert!(
            ctx.git_diff_incomplete,
            "oversize untracked text is evidence a reviewer could have read"
        );

        let _ = std::fs::remove_dir_all(root);
    }

    /// The measured trigger: a 231 KB PNG is over the size cap as well as
    /// undecodable, so it lands in the oversize branch, not the small-file one.
    /// A regression that flips the sniff there must fail here.
    #[test]
    fn an_oversize_untracked_binary_gates_nothing() {
        let root = std::env::temp_dir().join(format!(
            "brainrouter-review-bigbinary-{}",
            uuid::Uuid::new_v4()
        ));
        std::fs::create_dir_all(&root).unwrap();
        std::fs::write(root.join("tracked.txt"), "base\n").unwrap();
        git(&root, &["init", "-q"]);
        git(
            &root,
            &["config", "user.email", "brainrouter@example.invalid"],
        );
        git(&root, &["config", "user.name", "Brainrouter Test"]);
        git(&root, &["add", "."]);
        git(&root, &["commit", "-q", "-m", "base"]);

        std::fs::write(root.join("tracked.txt"), "a tracked change\n").unwrap();
        let mut png = b"\x89PNG\r\n\x1a\n".to_vec();
        png.resize(231 * 1024, 0x00);
        std::fs::write(root.join("screenshot.png"), png).unwrap();

        let ctx = gather(root.to_str().unwrap());
        assert!(ctx.git_diff.contains("screenshot.png"));
        assert!(ctx.git_diff.contains("exceeds review limit"));
        assert!(
            !ctx.git_diff_incomplete,
            "an oversize binary lost no evidence: {}",
            ctx.git_diff
        );

        let _ = std::fs::remove_dir_all(root);
    }

    /// The other side of git's rule: text that is not valid UTF-8 is still text,
    /// so it reaches the reviewer repaired and still gates the verdict.
    #[test]
    fn untracked_text_that_is_not_utf8_is_repaired_and_still_gates() {
        let root = std::env::temp_dir().join(format!(
            "brainrouter-review-latin1-{}",
            uuid::Uuid::new_v4()
        ));
        std::fs::create_dir_all(&root).unwrap();
        std::fs::write(root.join("tracked.txt"), "base\n").unwrap();
        git(&root, &["init", "-q"]);
        git(
            &root,
            &["config", "user.email", "brainrouter@example.invalid"],
        );
        git(&root, &["config", "user.name", "Brainrouter Test"]);
        git(&root, &["add", "."]);
        git(&root, &["commit", "-q", "-m", "base"]);

        std::fs::write(root.join("tracked.txt"), "a tracked change\n").unwrap();
        std::fs::write(
            root.join("latin1.rs"),
            b"// caf\xe9: a comment written in Latin-1\n".repeat(4),
        )
        .unwrap();

        let ctx = gather(root.to_str().unwrap());
        assert!(ctx.git_diff.contains("latin1.rs"));
        assert!(ctx.git_diff.contains("not valid UTF-8"));
        assert!(ctx.git_diff.contains("a comment written in Latin-1"));
        assert!(
            ctx.git_diff_incomplete,
            "non-UTF-8 text is evidence a reviewer could have read"
        );

        let _ = std::fs::remove_dir_all(root);
    }

    #[test]
    fn untracked_inventory_survives_large_tracked_diff_budget() {
        let root = std::env::temp_dir().join(format!(
            "brainrouter-review-budget-{}",
            uuid::Uuid::new_v4()
        ));
        std::fs::create_dir_all(&root).unwrap();
        std::fs::write(root.join("tracked.txt"), "base\n").unwrap();
        git(&root, &["init", "-q"]);
        git(
            &root,
            &["config", "user.email", "brainrouter@example.invalid"],
        );
        git(&root, &["config", "user.name", "Brainrouter Test"]);
        git(&root, &["add", "."]);
        git(&root, &["commit", "-q", "-m", "base"]);

        std::fs::write(root.join("tracked.txt"), "x".repeat(200 * 1024)).unwrap();
        std::fs::write(root.join("important-new.rs"), "pub fn important() {}\n").unwrap();

        let prompt_sized = truncate(load_git_diff(&root), MAX_SECTION_SIZE);
        assert!(prompt_sized.contains("important-new.rs"));
        assert!(prompt_sized.contains("pub fn important()"));

        let _ = std::fs::remove_dir_all(root);
    }
}

#[cfg(test)]
mod history_summary_tests {
    use super::summarize_diff;

    fn diff(files: &[(&str, usize, usize)]) -> String {
        let mut out = String::new();
        for (name, adds, dels) in files {
            out.push_str(&format!(
                "diff --git a/{name} b/{name}\n--- a/{name}\n+++ b/{name}\n@@ -1 +1 @@\n"
            ));
            for _ in 0..*adds {
                out.push_str("+line\n");
            }
            for _ in 0..*dels {
                out.push_str("-line\n");
            }
        }
        out
    }

    #[test]
    fn a_content_line_that_looks_like_a_header_inside_a_hunk_is_counted() {
        let d = "diff --git a/a.md b/a.md\n--- a/a.md\n+++ b/a.md\n@@ -1 +1 @@\n--- old rule\n+++ new rule\n";
        let summary = summarize_diff(d);
        assert!(
            summary.lines().any(|row| row == "a.md (+1/-1)"),
            "got: {summary}"
        );
    }

    #[test]
    fn a_huge_history_is_bounded() {
        let files: Vec<(&str, usize, usize)> = (0..300).map(|_| ("src/x.ts", 1, 0)).collect();
        let summary = summarize_diff(&diff(&files));
        assert!(
            summary.contains("and 180 more file(s)"),
            "rows are capped: {}",
            summary.len()
        );
        assert!(
            summary.len() < 20_000,
            "a summary stays small, got {}",
            summary.len()
        );
    }

    #[test]
    fn content_lines_that_begin_with_plus_or_minus_are_not_mistaken_for_headers() {
        // A removed YAML document marker arrives as "----", an added pre-increment
        // as "+++i;". Counting them as header lines loses exactly the lines the
        // summary is for.
        let d = "diff --git a/a.yml b/a.yml\n--- a/a.yml\n+++ b/a.yml\n@@ -1 +1 @@\n----\n+++i;\n+real\n";
        let summary = summarize_diff(d);
        assert!(
            summary.lines().any(|row| row == "a.yml (+2/-1)"),
            "got: {summary}"
        );
    }

    #[test]
    fn a_large_history_names_its_files_instead_of_cutting_one() {
        let big = diff(&[("src/a.ts", 3, 1), ("src/b.ts", 1, 2)]);
        let summary = summarize_diff(&big);
        assert!(
            summary.contains("COMMITTED HISTORY SUMMARIZED"),
            "it says what it is"
        );
        assert!(
            summary.contains("src/a.ts (+3/-1)"),
            "per-file counts survive"
        );
        assert!(summary.contains("src/b.ts (+1/-2)"));
        assert!(
            !summary.contains("@@"),
            "no hunks: a partial hunk is worse than a name"
        );
        assert!(summary.contains("2 file(s), +4/-3"));
    }
}

#[cfg(test)]
mod rename_summary_tests {
    use super::summarize_diff;

    /// `--find-renames` emits `diff --git a/old b/new`; the row must name the
    /// path that exists in the tree, not the one it left.
    #[test]
    fn a_summarized_history_carries_no_gating_label() {
        let big = "diff --git a/src/a.ts b/src/a.ts\n@@ -1 +1 @@\n".to_string()
            + &"+line\n".repeat(20_000);
        let summary = summarize_diff(&big);
        // History is summarized, not cut: the label would tell a model the
        // diff is truncated when the working diff may be complete. The flag
        // gates; the text does not.
        assert!(
            !summary.contains(super::TRUNCATED_EVIDENCE_MARKER),
            "got: {summary}"
        );
    }

    #[test]
    fn a_quoted_path_is_named_by_its_post_image_not_lost() {
        // core.quotePath quotes non-ASCII bytes. The preceding file makes a
        // header the parser missed fold its hunk into the neighbour's row.
        let d = concat!(
            "diff --git a/src/first.ts b/src/first.ts\n--- a/src/first.ts\n+++ b/src/first.ts\n@@ -1 +1 @@\n-a\n+b\n",
            "diff --git \"a/caf\\303\\251.ts\" \"b/caf\\303\\251.ts\"\n--- \"a/caf\\303\\251.ts\"\n+++ \"b/caf\\303\\251.ts\"\n@@ -1 +1 @@\n-a\n+b\n",
        );
        let summary = summarize_diff(d);
        assert!(
            summary.contains("2 file(s), +2/-2"),
            "two files counted: {summary}"
        );
        assert!(
            summary.lines().any(|row| row == "caf\\303\\251.ts (+1/-1)"),
            "the quoted row names the path, unwrapped from its quotes: {summary}"
        );
        assert!(
            summary.lines().any(|row| row == "src/first.ts (+1/-1)"),
            "the neighbour is not polluted: {summary}"
        );
    }

    #[test]
    fn a_real_git_header_for_a_top_level_b_directory_is_named() {
        // `git diff -M` on b/x.ts writes `diff --git a/b/x.ts b/b/x.ts`.
        let d = "diff --git a/b/x.ts b/b/x.ts\ndeleted file mode 100644\n--- a/b/x.ts\n+++ /dev/null\n@@ -1 +0,0 @@\n-x\n";
        let summary = summarize_diff(d);
        assert!(
            summary.lines().any(|row| row == "b/x.ts (+0/-1)"),
            "got: {summary}"
        );
    }

    #[test]
    fn a_path_containing_a_space_and_b_is_not_split_early() {
        // `docs/a b/c.md`: for a deletion the header is the only source of the
        // name, and the rule is "the first split whose a/… and b/… halves name
        // the same path", not "the last split".
        let d = "diff --git a/docs/a b/c.md b/docs/a b/c.md\ndeleted file mode 100644\n--- a/docs/a b/c.md\n+++ /dev/null\n@@ -1 +0,0 @@\n-a\n";
        let summary = summarize_diff(d);
        assert!(
            summary.lines().any(|row| row == "docs/a b/c.md (+0/-1)"),
            "got: {summary}"
        );
    }

    #[test]
    fn a_deleted_file_keeps_its_pre_image_name() {
        let d = "diff --git a/src/gone.ts b/src/gone.ts\ndeleted file mode 100644\n--- a/src/gone.ts\n+++ /dev/null\n@@ -1 +0,0 @@\n-line\n";
        let summary = summarize_diff(d);
        assert!(summary.contains("src/gone.ts (+0/-1)"), "got: {summary}");
        assert!(
            !summary.contains("/dev/null"),
            "a deletion is not a file called /dev/null"
        );
    }

    #[test]
    fn a_pure_rename_without_a_hunk_is_named_by_its_new_path() {
        let d = "diff --git a/src/old.ts b/src/new.ts\nsimilarity index 100%\nrename from src/old.ts\nrename to src/new.ts\n";
        let summary = summarize_diff(d);
        assert!(
            summary.lines().any(|row| row == "src/new.ts (+0/-0)"),
            "got: {summary}"
        );
    }

    #[test]
    fn a_renamed_file_is_named_by_its_new_path() {
        let d = "diff --git a/src/old.ts b/src/new.ts\nsimilarity index 90%\nrename from src/old.ts\nrename to src/new.ts\n--- a/src/old.ts\n+++ b/src/new.ts\n@@ -1 +1 @@\n-a\n+b\n";
        let summary = summarize_diff(d);
        assert!(summary.contains("src/new.ts (+1/-1)"), "got: {summary}");
        assert!(
            !summary.contains("src/old.ts ("),
            "the pre-image is not a path to look up"
        );
    }
}

#[cfg(test)]
mod incomplete_flag_tests {
    use super::*;

    /// The headline fix: a working diff larger than the hard ceiling is cut and
    /// says so. A test, because a future rewording of `truncate`'s note must not
    /// silently revive a half-seen diff.
    #[test]
    fn a_cut_working_diff_reports_itself_incomplete() {
        let root = std::env::temp_dir().join(format!("brainrouter-cut-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        std::fs::create_dir_all(&root).unwrap();
        let git = |args: &[&str]| {
            std::process::Command::new("git")
                .args(args)
                .current_dir(&root)
                .output()
                .unwrap();
        };
        git(&["init", "-q"]);
        git(&["config", "user.email", "t@t"]);
        git(&["config", "user.name", "t"]);
        std::fs::write(root.join("big.txt"), "one\n").unwrap();
        git(&["add", "."]);
        git(&["commit", "-qm", "base"]);
        let mut huge = String::new();
        for i in 0..80_000 {
            huge.push_str(&format!("line {i}\n"));
        }
        std::fs::write(root.join("big.txt"), huge).unwrap();

        let (diff, incomplete) = load_git_diff_with(&root);
        assert!(incomplete, "a cut working diff must report itself");
        assert!(
            diff.contains(TRUNCATED_EVIDENCE_MARKER),
            "and say so where the reviewer reads it"
        );

        // A small change is complete and unflagged.
        std::fs::write(root.join("big.txt"), "one\ntwo\n").unwrap();
        let (diff, incomplete) = load_git_diff_with(&root);
        assert!(
            !incomplete,
            "a small working diff is the whole change: {diff}"
        );
        let _ = std::fs::remove_dir_all(&root);
    }

    /// A git diff that fails is evidence never gathered, not a clean tree;
    /// and before the first commit, staged files are still shown.
    #[test]
    fn a_failed_git_diff_reports_itself_incomplete() {
        let root = std::env::temp_dir().join(format!("brainrouter-faildiff-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        std::fs::create_dir_all(&root).unwrap();
        let git = |args: &[&str]| {
            std::process::Command::new("git")
                .args(args)
                .current_dir(&root)
                .output()
                .unwrap();
        };
        git(&["init", "-q"]);
        std::fs::write(root.join("staged.rs"), "fn main() {}\n").unwrap();
        git(&["add", "staged.rs"]);
        let (diff, incomplete) = load_git_diff_with(&root);
        assert!(diff.contains("fn main"), "an unborn branch shows its staged file: {diff}");
        assert!(!incomplete, "{diff}");
        // Staged, then deleted from disk: still the staged content.
        std::fs::remove_file(root.join("staged.rs")).unwrap();
        let (diff, _) = load_git_diff_with(&root);
        assert!(diff.contains("+fn main"), "the staged version is shown: {diff}");

        // A config error makes `git diff` fail while the repository and
        // `ls-files` still work.
        git(&["config", "diff.renames", "bogus"]);
        let (diff, incomplete) = load_git_diff_with(&root);
        assert!(!diff.contains("fn main"), "the diff could not be taken: {diff}");
        assert!(incomplete, "so the evidence must say it is incomplete");
        let _ = std::fs::remove_dir_all(&root);
    }

    /// With a clean tree the latest commit is shown: a root commit against
    /// the empty tree; a shallow clone, whose parent is missing, is incomplete.
    #[test]
    fn the_latest_commit_fallback_fails_closed() {
        let root = std::env::temp_dir().join(format!("brainrouter-lastcommit-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        let repo = root.join("repo");
        std::fs::create_dir_all(&repo).unwrap();
        let git = |dir: &Path, args: &[&str]| {
            std::process::Command::new("git")
                .args(args)
                .current_dir(dir)
                .output()
                .unwrap();
        };
        git(&repo, &["init", "-q"]);
        git(&repo, &["config", "user.email", "t@t"]);
        git(&repo, &["config", "user.name", "t"]);
        std::fs::write(repo.join("first.rs"), "fn first() {}\n").unwrap();
        git(&repo, &["add", "."]);
        git(&repo, &["commit", "-qm", "root"]);
        let (diff, incomplete) = load_git_diff_with(&repo);
        assert!(diff.contains("fn first"), "a root commit is its own change: {diff}");
        assert!(!incomplete, "{diff}");

        std::fs::write(repo.join("second.rs"), "fn second() {}\n").unwrap();
        git(&repo, &["add", "."]);
        git(&repo, &["commit", "-qm", "second"]);
        let url = format!("file://{}", repo.display());
        git(&root, &["clone", "-q", "--depth", "1", &url, "shallow"]);
        let (diff, incomplete) = load_git_diff_with(&root.join("shallow"));
        assert!(incomplete, "a shallow boundary hides the latest change: {diff}");
        let _ = std::fs::remove_dir_all(&root);
    }

    /// A diff that merely MENTIONS the marker is not a truncated diff. The flag
    /// is structural, so this file (which defines the literal) reviews normally.
    #[test]
    fn the_marker_literal_in_the_text_is_not_evidence_of_a_cut() {
        let ctx = ReviewContext {
            prd: None,
            prd_cut: false,
            readme: None,
            readme_cut: false,
            git_diff: format!(
                "diff --git a/x b/x\n+const M: &str = \"{TRUNCATED_EVIDENCE_MARKER}\";\n"
            ),
            git_diff_incomplete: false,
            agents_content: None,
        };
        let built =
            crate::review::prompt::build_review_prompt(&ctx, "T1", "s", None, &[], None, false);
        assert!(
            !built.truncated_required,
            "mentioning the marker is not a cut"
        );
    }
}

#[cfg(test)]
mod readme_fallback_tests {
    use super::*;

    /// No PRD here: the README is the PRD fallback and must not also arrive as
    /// repository documentation, or every section ships twice.
    #[test]
    fn a_readme_used_as_the_prd_is_not_loaded_again() {
        let root = std::env::temp_dir().join(format!("brainrouter-readme-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        std::fs::create_dir_all(&root).unwrap();
        std::fs::write(root.join("README.md"), "# Readme\n\nOnly these words.\n").unwrap();
        let ctx = gather(root.to_str().unwrap());
        assert!(ctx.prd.is_some(), "the README stands in for the PRD");
        assert!(ctx.readme.is_none(), "and is not shipped twice");
        let _ = std::fs::remove_dir_all(&root);
    }
}
