//! Operator-only fault injection for failover drills.
//!
//! Off unless a file exists: `$XDG_CONFIG_HOME/brainrouter/inject-429-<name>`
//! (default `~/.config/brainrouter/...`). `<name>` is `synthetic` for
//! Synthetic's endpoint (host synthetic.new, whatever its provider id), and
//! the provider id (`deepinfra`, ...) for every other provider. The file
//! holds a count, optionally followed by `mid` and a review scope:
//!
//! - `N`: the next N review-loop requests to that provider fail at dispatch
//!   with a 429, without reaching the provider.
//! - `N mid`: the next N review-loop requests reach the provider, forward its
//!   first frame, then get a 429 quota frame mid-stream. If that first frame
//!   is already an upstream error, it passes through and no count is spent.
//! - `... session=<id>` / `... task=<id>`: only requests the review loop makes
//!   for the review with that session id (or task id) count; every other
//!   review passes untouched. `... review` is the default: any review.
//!   Seat chat never consumes a drill, and a drilled attempt never moves the
//!   provider's shared health. A repeated or unknown word disarms the file
//!   rather than widening it.
//!
//! Arm with an atomic write (`echo "1 mid task=H3" > f.tmp && mv f.tmp f`).
//! A consumer claims the file by renaming it and puts the remainder back
//! with a no-replace link, so a file the operator writes meanwhile always
//! wins and is never spent under the old scope.
//!
//! Each injection consumes one count, logs a warning, and the file is
//! removed at zero. A request injects only if its count was written back,
//! so an unwritable file cannot cause endless failures. Nothing in any API
//! reads or writes these files: only an operator with shell access can arm
//! a drill.

use std::path::PathBuf;
use std::sync::Mutex;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Injection {
    AtDispatch,
    MidStream,
}

/// The review a request belongs to: (session id, task id).
pub type ReviewScope = Option<(String, String)>;

struct ScopeState {
    session_id: String,
    task_id: String,
    /// Providers whose latest dispatch in this review was drilled: that
    /// attempt's failures are the drill's, not the provider's, and stay out
    /// of shared health. The next dispatch to the provider clears the mark,
    /// so a later real failure there counts again.
    drilled: Mutex<Vec<String>>,
}

tokio::task_local! {
    static REVIEW_SCOPE: std::sync::Arc<ScopeState>;
}

/// Run a review loop with its identity in scope, so a scoped drill can match
/// exactly that review's requests.
pub async fn with_review_scope<F: std::future::Future>(session_id: String, task_id: String, f: F) -> F::Output {
    let state = ScopeState { session_id, task_id, drilled: Mutex::new(Vec::new()) };
    REVIEW_SCOPE.scope(std::sync::Arc::new(state), f).await
}

pub fn current_review_scope() -> ReviewScope {
    REVIEW_SCOPE.try_with(|scope| (scope.session_id.clone(), scope.task_id.clone())).ok()
}

/// True when the current review consumed a drill on `provider`: the
/// failures that follow are the drill's, so shared health must not move
/// (seat chat and other reviews keep using the provider). Drills only fire
/// inside a review, so outside one nothing is ever suppressed.
pub fn drilled_here(provider: &str) -> bool {
    REVIEW_SCOPE
        .try_with(|scope| scope.drilled.lock().map(|list| list.iter().any(|p| p == provider)).unwrap_or(false))
        .unwrap_or(false)
}

/// A new dispatch to `provider`: whatever the previous drilled attempt
/// marked no longer applies.
fn clear_drilled(provider: &str) {
    let _ = REVIEW_SCOPE.try_with(|scope| {
        if let Ok(mut list) = scope.drilled.lock() {
            list.retain(|p| p != provider);
        }
    });
}

fn mark_drilled(provider: &str) {
    let _ = REVIEW_SCOPE.try_with(|scope| {
        if let Ok(mut list) = scope.drilled.lock() {
            if !list.iter().any(|p| p == provider) {
                list.push(provider.to_string());
            }
        }
    });
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum Target {
    AnyReview,
    Session(String),
    Task(String),
}

struct Spec {
    count: u64,
    mid: bool,
    target: Target,
}

fn parse(text: &str) -> Option<Spec> {
    let mut words = text.split_whitespace();
    let count = words.next()?.parse::<u64>().ok()?;
    let mut spec = Spec { count, mid: false, target: Target::AnyReview };
    let mut scoped = false;
    for word in words {
        let target = match word {
            "mid" if !spec.mid => {
                spec.mid = true;
                continue;
            }
            "review" => Target::AnyReview,
            _ => match word.split_once('=') {
                Some(("session", id)) if !id.is_empty() => Target::Session(id.to_string()),
                Some(("task", id)) if !id.is_empty() => Target::Task(id.to_string()),
                // Unknown or repeated: the operator meant something else.
                _ => return None,
            },
        };
        if scoped {
            return None; // two scopes: never pick one silently
        }
        scoped = true;
        spec.target = target;
    }
    Some(spec)
}

fn matches(spec: &Spec, scope: &ReviewScope) -> bool {
    match (&spec.target, scope) {
        (_, None) => false,
        (Target::AnyReview, Some(_)) => true,
        (Target::Session(id), Some((session, _))) => id == session,
        (Target::Task(id), Some((_, task))) => id == task,
    }
}

fn render(spec: &Spec) -> String {
    let mut text = spec.count.to_string();
    if spec.mid {
        text.push_str(" mid");
    }
    match &spec.target {
        Target::AnyReview => {} // the default
        Target::Session(id) => text.push_str(&format!(" session={id}")),
        Target::Task(id) => text.push_str(&format!(" task={id}")),
    }
    text.push('\n');
    text
}

/// Sidecars live in their own directory, so no sidecar name can collide
/// with another provider's live drill file.
fn sidecar(path: &std::path::Path, suffix: &str) -> Option<PathBuf> {
    let dir = path.parent()?.join(".inject-429-state");
    std::fs::create_dir_all(&dir).ok()?;
    Some(dir.join(format!("{}.{suffix}", path.file_name()?.to_string_lossy())))
}

fn claim_path(path: &std::path::Path) -> Option<PathBuf> {
    sidecar(path, "claim")
}

/// Link `from` at `path` unless the operator wrote a new file there
/// meanwhile (a hard link never replaces).
fn link_back(from: &std::path::Path, path: &std::path::Path) -> std::io::Result<()> {
    match std::fs::hard_link(from, path) {
        Err(error) if error.kind() == std::io::ErrorKind::AlreadyExists => Ok(()),
        other => other,
    }
}

/// Return an untouched claim. If that fails the claim file is kept, so the
/// operator's drill is never lost.
fn put_back(claim: &std::path::Path, path: &std::path::Path) {
    match link_back(claim, path) {
        Ok(()) => {
            let _ = std::fs::remove_file(claim);
        }
        Err(error) => tracing::warn!(file = %claim.display(), %error, "fault injection claim could not be returned; kept"),
    }
}

/// Replace the claim with `text` (written to a separate file first); on
/// failure the original claim goes back untouched.
fn replace(claim: &std::path::Path, path: &std::path::Path, text: &str) -> std::io::Result<()> {
    let Some(next) = sidecar(path, "next") else {
        put_back(claim, path);
        return Err(std::io::Error::other("no fault injection state directory"));
    };
    let result = std::fs::write(&next, text).and_then(|()| link_back(&next, path));
    let _ = std::fs::remove_file(&next);
    match result {
        Ok(()) => {
            let _ = std::fs::remove_file(claim);
            Ok(())
        }
        Err(error) => {
            put_back(claim, path);
            Err(error)
        }
    }
}

static LOCK: Mutex<()> = Mutex::new(());

/// Claims begun plus claims ended (odd while one is in progress), so
/// `armed()` can tell "no drill" from "a drill briefly claimed" without a
/// lock. Another daemon's claim can make `armed()` miss a drill for one
/// request (never spend it twice): claims across processes serialize on a
/// lock file.
static CLAIMS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

fn config_dir() -> PathBuf {
    std::env::var_os("XDG_CONFIG_HOME")
        .map(PathBuf::from)
        .unwrap_or_else(|| {
            let home = std::env::var("HOME").unwrap_or_else(|_| "/root".to_string());
            PathBuf::from(home).join(".config")
        })
        .join("brainrouter")
}

/// The drill file for a provider: `synthetic` for Synthetic's endpoint,
/// else the provider id. `None` (one stat, no lock) when no drill is armed
/// or its scope does not match this request.
pub fn armed(provider: &str, base_url: &str) -> Option<(PathBuf, Injection, ReviewScope)> {
    let synthetic = reqwest::Url::parse(base_url)
        .ok()
        .and_then(|url| url.host_str().map(|host| host == "synthetic.new" || host.ends_with(".synthetic.new")))
        .unwrap_or(false);
    let name = if synthetic { "synthetic" } else { provider };
    clear_drilled(provider);
    // Drills only ever fire inside a review: other traffic never looks.
    let scope = current_review_scope();
    scope.as_ref()?;
    let path = config_dir().join(format!("inject-429-{name}"));
    let claims = CLAIMS.load(std::sync::atomic::Ordering::SeqCst);
    if !path.exists() && claims % 2 == 0 && CLAIMS.load(std::sync::atomic::Ordering::SeqCst) == claims {
        // No file and no claim began or ended meanwhile: no drill.
        return None;
    }
    // A drill exists or was claimed meanwhile: read it once claims settle.
    let text = {
        let _guard = LOCK.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
        std::fs::read_to_string(&path).ok()?
    };
    let spec = parse(&text)?;
    if spec.count == 0 || !matches(&spec, &scope) {
        return None;
    }
    let mode = if spec.mid { Injection::MidStream } else { Injection::AtDispatch };
    Some((path, mode, scope))
}

/// Consumes one count of an armed drill; true only if this request may
/// inject (the count was positive and could be written back).
pub fn consume(path: &std::path::Path, provider: &str, expected: Injection, scope: &ReviewScope) -> bool {
    let _guard = LOCK.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
    // Claim the file atomically: what is judged is exactly what is spent.
    let Some(claim) = claim_path(path) else { return false };
    // Other daemons sharing this config directory claim the same paths.
    let Some(lock) = sidecar(path, "lock").and_then(|lock| {
        std::fs::OpenOptions::new().create(true).truncate(false).write(true).open(lock).ok()
    }) else {
        return false;
    };
    // Never wait on another daemon: a contended drill is skipped this time.
    if lock.try_lock().is_err() {
        tracing::warn!(file = %path.display(), "fault injection file is being claimed elsewhere; not injecting");
        return false;
    }
    CLAIMS.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
    let injected = claim_and_spend(path, &claim, expected, scope);
    CLAIMS.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
    let Some(left) = injected else { return false };
    mark_drilled(provider);
    let (session_id, task_id) = scope.clone().unwrap_or_default();
    tracing::warn!(
        provider,
        file = %path.display(),
        remaining = left,
        mode = if expected == Injection::MidStream { "mid-stream" } else { "dispatch" },
        review_session_id = %session_id,
        review_task_id = %task_id,
        "FAULT INJECTION: operator drill, injecting a 429"
    );
    true
}

/// Claim the file, judge it, spend one count. `Some(remaining)` if this
/// request injects. Runs under `LOCK`.
fn claim_and_spend(path: &std::path::Path, claim: &std::path::Path, expected: Injection, scope: &ReviewScope) -> Option<u64> {
    let claim = claim.to_path_buf();
    if std::fs::rename(path, &claim).is_err() {
        return None;
    }
    let Ok(text) = std::fs::read_to_string(&claim) else {
        put_back(&claim, path);
        return None;
    };
    let Some(mut spec) = parse(&text) else {
        tracing::warn!(file = %path.display(), "fault injection file is not `N [mid] [review|session=<id>|task=<id>]`; ignored");
        put_back(&claim, path);
        return None;
    };
    if spec.count == 0 {
        let _ = std::fs::remove_file(&claim);
        return None;
    }
    // Another mode or scope (the operator changed it): leave the count alone.
    if spec.mid != (expected == Injection::MidStream) || !matches(&spec, scope) {
        put_back(&claim, path);
        return None;
    }
    spec.count -= 1;
    let left = spec.count;
    let written = if left == 0 { std::fs::remove_file(&claim) } else { replace(&claim, path, &render(&spec)) };
    if let Err(error) = written {
        tracing::warn!(file = %path.display(), %error, "fault injection count could not be consumed; not injecting");
        return None;
    }
    Some(left)
}

/// Synthetic's own rate-limit wording, so the drill is classified exactly
/// like a real Synthetic 429.
pub const DISPATCH_BODY: &str = "{\"error\":{\"message\":\"You've exceeded your subscription rate limits. Upgrade, or try again later. (injected by operator fault file)\"}}";

/// What one SSE frame from the provider is, as the router reads it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Frame {
    /// Comments, role-only openers, usage: nothing generated yet.
    Preamble,
    /// Generated output: the drill point.
    Output,
    /// An upstream error, the terminal marker, or data the router would not
    /// read as output: passed through untouched, nothing spent.
    Other,
}

pub fn classify_frame(frame: &[u8]) -> Frame {
    let Ok(text) = std::str::from_utf8(frame) else { return Frame::Other };
    // Any SSE line ending, as the router's reader normalizes them (the
    // forwarded bytes stay as sent).
    let text = text.replace("\r\n", "\n").replace('\r', "\n");
    let mut kind = Frame::Preamble;
    for event in crate::router::parse_sse_events(&text) {
        if event.error().is_some() {
            return Frame::Other;
        }
        for payload in event.payloads() {
            match serde_json::from_str::<serde_json::Value>(&payload) {
                Ok(value) if value.is_object() => {
                    // A finished choice (a content-filter verdict, a stop)
                    // ends the read: a drill after it would never be seen.
                    let finished = value.get("choices").and_then(|choices| choices.as_array()).is_some_and(|choices| {
                        choices.iter().any(|choice| choice.get("finish_reason").is_some_and(|reason| !reason.is_null()))
                    });
                    // A refusal is terminal for a review too.
                    let refused = value.get("choices").and_then(|choices| choices.as_array()).is_some_and(|choices| {
                        choices.iter().any(|choice| {
                            choice
                                .get("delta")
                                .or_else(|| choice.get("message"))
                                .and_then(|delta| delta.get("refusal"))
                                .is_some_and(|refusal| !refusal.is_null() && refusal.as_str() != Some(""))
                        })
                    });
                    if finished || refused {
                        return Frame::Other;
                    }
                    if crate::router::is_output_event(&value) {
                        kind = Frame::Output;
                    }
                }
                _ => return Frame::Other, // `[DONE]`, or not an event the router reads
            }
        }
    }
    kind
}

/// Finds SSE frame ends (a blank line, with `\r\n`, `\n` or `\r` line
/// endings) incrementally, scanning each byte once.
#[derive(Default)]
pub struct FrameScanner {
    pos: usize,
    /// The previous line ended (or nothing was read): a terminator now is a
    /// blank line.
    mid_line: bool,
    after_cr: bool,
}

impl FrameScanner {
    /// The end of the next complete frame in `buf` (a growing buffer), or
    /// `None` until more bytes arrive.
    pub fn next_end(&mut self, buf: &[u8]) -> Option<usize> {
        while self.pos < buf.len() {
            let byte = buf[self.pos];
            self.pos += 1;
            if std::mem::take(&mut self.after_cr) && byte == b'\n' {
                continue; // the LF of a CRLF
            }
            match byte {
                b'\r' | b'\n' => {
                    self.after_cr = byte == b'\r';
                    if !std::mem::take(&mut self.mid_line) {
                        if self.after_cr && buf.get(self.pos) == Some(&b'\n') {
                            self.pos += 1;
                            self.after_cr = false;
                        }
                        return Some(self.pos);
                    }
                }
                _ => self.mid_line = true,
            }
        }
        None
    }
}

/// The quota frame a mid-stream injection sends.
pub const MID_STREAM_FRAME: &str = "data: {\"error\":{\"message\":\"You exceeded your current quota (injected by operator fault file)\",\"type\":\"insufficient_quota\",\"code\":429}}\n\n";

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn counts_down_keeps_the_mode_and_removes_the_file_at_zero() {
        let dir = std::env::temp_dir().join(format!("br-inject-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("inject-429-unit-a");
        let mid = Injection::MidStream;
        let none = Some(("s-a".to_string(), "t-a".to_string()));
        assert!(!consume(&path, "unit-a", mid, &none), "absent file: no injection");
        std::fs::write(&path, "2 mid\n").unwrap();
        assert!(!consume(&path, "unit-a", mid, &None), "a bare count is review-only: seat chat spends nothing");
        assert!(!consume(&path, "unit-a", Injection::AtDispatch, &none), "a mode mismatch spends nothing");
        assert!(consume(&path, "unit-a", mid, &none));
        assert_eq!(std::fs::read_to_string(&path).unwrap(), "1 mid\n");
        assert!(consume(&path, "unit-a", mid, &none));
        assert!(!path.exists());
        assert!(!consume(&path, "unit-a", mid, &none));
        std::fs::write(&path, "garbage").unwrap();
        assert!(!consume(&path, "unit-a", mid, &none), "no count: ignored");
    }

    #[test]
    fn a_review_scope_spends_only_on_that_review() {
        let dir = std::env::temp_dir().join(format!("br-inject-scope-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("inject-429-unit-b");
        let mid = Injection::MidStream;
        let seat = None;
        let other = Some(("s-other".to_string(), "t-other".to_string()));
        let target = Some(("s-1".to_string(), "H3".to_string()));
        // A review whose task id equals the target's session id.
        let lookalike = Some(("s-2".to_string(), "s-1".to_string()));
        std::fs::write(&path, "2 mid task=H3\n").unwrap();
        assert!(!consume(&path, "unit-b", mid, &seat), "seat chat never spends a review drill");
        assert!(!consume(&path, "unit-b", mid, &other), "another review never spends it");
        assert_eq!(std::fs::read_to_string(&path).unwrap(), "2 mid task=H3\n", "a refused claim is put back");
        assert!(consume(&path, "unit-b", mid, &target), "matched by task id");
        assert_eq!(std::fs::read_to_string(&path).unwrap(), "1 mid task=H3\n");
        std::fs::write(&path, "1 session=s-1\n").unwrap();
        assert!(!consume(&path, "unit-b", Injection::AtDispatch, &lookalike), "a session scope ignores task ids");
        assert!(consume(&path, "unit-b", Injection::AtDispatch, &target), "matched by session id");
        assert!(!path.exists());
        std::fs::write(&path, "1 review\n").unwrap();
        assert!(!consume(&path, "unit-b", Injection::AtDispatch, &seat));
        assert!(consume(&path, "unit-b", Injection::AtDispatch, &other), "bare review: any review");
        std::fs::write(&path, "2 review\n").unwrap();
        assert!(consume(&path, "unit-b", Injection::AtDispatch, &other));
        assert_eq!(std::fs::read_to_string(&path).unwrap(), "1\n", "`review` is the default scope");
        for bad in ["1 mid revew=H3\n", "1 task=H3 review\n", "1 task=H3 session=s-1\n", "1 mid mid\n", "1 task=\n"] {
            std::fs::write(&path, bad).unwrap();
            assert!(!consume(&path, "unit-b", Injection::AtDispatch, &target), "{bad:?} disarms instead of widening");
            assert!(!consume(&path, "unit-b", mid, &target), "{bad:?}");
            assert_eq!(std::fs::read_to_string(&path).unwrap(), bad, "left for the operator to fix");
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn an_operator_write_during_a_claim_wins() {
        let dir = std::env::temp_dir().join(format!("br-inject-race-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("inject-429-unit-c");
        let claim = claim_path(&path).unwrap();
        std::fs::write(&claim, "2\n").unwrap();
        std::fs::write(&path, "1 mid task=H3\n").unwrap(); // written while claimed
        replace(&claim, &path, "1\n").unwrap();
        assert_eq!(std::fs::read_to_string(&path).unwrap(), "1 mid task=H3\n");
        assert!(!claim.exists());
        std::fs::write(&claim, "3\n").unwrap();
        std::fs::write(&path, "1 review\n").unwrap();
        put_back(&claim, &path);
        assert_eq!(std::fs::read_to_string(&path).unwrap(), "1 review\n", "the operator's file wins");
        std::fs::remove_file(&path).unwrap();
        std::fs::write(&claim, "3\n").unwrap();
        put_back(&claim, &path);
        assert_eq!(std::fs::read_to_string(&path).unwrap(), "3\n", "an untouched claim returns as is");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn sidecars_never_touch_another_providers_drill() {
        let dir = std::env::temp_dir().join(format!("br-inject-side-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let vendor = dir.join("inject-429-vendor");
        let dotted = dir.join("inject-429-vendor.next");
        std::fs::write(&vendor, "2\n").unwrap();
        std::fs::write(&dotted, "5\n").unwrap();
        assert!(consume(&vendor, "vendor", Injection::AtDispatch, &Some(("s".into(), "t".into()))));
        assert_eq!(std::fs::read_to_string(&vendor).unwrap(), "1\n");
        assert_eq!(std::fs::read_to_string(&dotted).unwrap(), "5\n", "another provider's drill is untouched");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn frames_are_read_as_the_router_reads_them() {
        use Frame::*;
        assert_eq!(classify_frame(b": ping\n\n"), Preamble);
        assert_eq!(classify_frame(b"data: {\"choices\":[{\"delta\":{\"role\":\"assistant\"}}]}\n\n"), Preamble);
        assert_eq!(classify_frame(b"data: {\"choices\":[{\"delta\":{\"content\":\"error\"}}],\"error\":null}\n\n"), Output);
        assert_eq!(classify_frame(b"data: {\"error\":{\"message\":\"quota\"}}\n\n"), Other);
        assert_eq!(classify_frame(b"data: {\"error\":\ndata: {\"message\":\"API key expired\"}}\n\n"), Other, "split across data lines");
        assert_eq!(classify_frame(b"event: error\ndata: {\"message\":\"x\"}\n\n"), Other);
        assert_eq!(classify_frame(b"data: {\"choices\":[{\"delta\":{},\"finish_reason\":\"error\"}]}\n\n"), Other);
        assert_eq!(classify_frame(b"data: [DONE]\n\n"), Other);
        assert_eq!(classify_frame(b"event: message\rdata: {\"choices\":[{\"delta\":{\"content\":\"ok\"}}]}\r\r"), Output, "bare CR");
        assert_eq!(classify_frame(b"event: error\rdata: {\"message\":\"x\"}\r\r"), Other);
        assert_eq!(classify_frame(b"data: {\"choices\":[{\"delta\":{\"refusal\":\"no\"},\"finish_reason\":null}]}\n\n"), Other);
        assert_eq!(classify_frame(b"data: {\"choices\":[{\"delta\":{\"content\":\"ok\",\"refusal\":null}}]}\n\n"), Output);
        assert_eq!(classify_frame(b"data: {\"choices\":[{\"delta\":{},\"finish_reason\":\"content_filter\"}]}\n\n"), Other);
        assert_eq!(classify_frame(b"data: {\"choices\":[{\"delta\":{\"content\":\"ok\"},\"finish_reason\":\"stop\"}]}\n\n"), Other);
    }

    #[tokio::test]
    async fn the_drilled_mark_lasts_only_until_the_next_dispatch() {
        with_review_scope("s".into(), "t".into(), async {
            assert!(!drilled_here("p"));
            mark_drilled("p");
            assert!(drilled_here("p"), "the injected attempt's failures stay out of shared health");
            assert!(!drilled_here("q"), "other providers are unaffected");
            // The next dispatch to p (no drill armed for it): real failures count again.
            assert!(armed("p", "https://api.example.test/v1").is_none());
            assert!(!drilled_here("p"));
        })
        .await;
        assert!(!drilled_here("p"), "outside a review nothing is suppressed");
    }

    #[test]
    fn finds_frame_ends_with_any_line_ending() {
        let ends = |buf: &[u8]| {
            let mut scanner = FrameScanner::default();
            std::iter::from_fn(|| scanner.next_end(buf)).collect::<Vec<_>>()
        };
        assert_eq!(ends(b"data: a\n\ndata: b\n\n"), vec![9, 18]);
        assert_eq!(ends(b"data: a\r\n\r\ndata: b"), vec![11]);
        assert_eq!(ends(b"data: a\n\r\ndata: b\r\rdata: c\r\n\n"), vec![10, 19, 29]);
        assert_eq!(ends(b"data: partial"), Vec::<usize>::new());
        // Bytes arriving one at a time: the same ends, each byte read once.
        let all = b"data: a\r\n\r\ndata: b\n\n";
        let mut scanner = FrameScanner::default();
        let found: Vec<usize> = (1..=all.len()).filter_map(|n| scanner.next_end(&all[..n])).collect();
        // (The blank line's CR ends the frame before its LF arrives; that LF
        // is skipped, never read as another blank line.)
        assert_eq!(found, vec![10, 20]);
    }
}
