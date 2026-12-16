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
//! - `... row=<id> head=<hex>` (both) / `... seat=<id>`: only seat chat
//!   requests whose Pimp headers (`X-Pimp-Review-Row` + `X-Pimp-Review-Head`,
//!   or `X-Pimp-Seat`) match count. A dispatch drill there fails the hop and
//!   the request walks its cloud chain; a `mid` drill reaches the seat as an
//!   error after its first output (chat never fails over mid-stream).
//!
//! Seat chat never consumes a review drill, and a drilled attempt never moves
//! the provider's shared health. A repeated or unknown word disarms the file
//! rather than widening it.
//!
//! Drills apply to OpenAI-compatible cloud adapters (Synthetic, DeepInfra,
//! ...), not the native Anthropic adapter.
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

/// Pimp's identity for one seat request, from its `X-Pimp-*` headers.
/// Values are kept verbatim when well-formed (printable ASCII without
/// spaces, at most 128 bytes; a head is 40 or 64 hex) and recorded as
/// `invalid` otherwise, which no drill selector can name.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct PimpTrace {
    pub seat: Option<String>,
    pub request_id: Option<String>,
    pub row: Option<String>,
    pub head: Option<String>,
    /// The review's base commit (`X-Pimp-Review-Base`, 40 or 64 hex).
    pub base: Option<String>,
    /// The prompt (messages and tools) token count Pimp measured for this
    /// exact request (`X-Pimp-Prompt-Tokens`). When present, every cloud hop
    /// must fit it plus the output reserve before it is dialed; a malformed
    /// value is `u64::MAX`, which fits no route.
    pub prompt_tokens: Option<u64>,
    /// `X-Pimp-Prompt-Digest`: `sha256:` and the lowercase hex SHA-256 of the
    /// exact request body bytes the count was measured on, verbatim (checked
    /// against the received bytes only under `cloud.require_review_attestation`).
    /// It binds the count to that payload; it does not show who counted.
    pub prompt_digest: Option<String>,
}

pub const INVALID: &str = "invalid";

fn valid_id(value: &str) -> bool {
    !value.is_empty() && value.len() <= 128 && value.bytes().all(|b| b.is_ascii_graphic()) && value != INVALID
}

/// A model or provider id for the trace: verbatim when well-formed (model
/// ids may hold `/` and `:`), else `invalid`; upstream text never lands raw.
pub fn trace_id(value: &str) -> String {
    if !value.is_empty() && value.len() <= 256 && value.bytes().all(|b| b.is_ascii_graphic()) {
        value.to_string()
    } else {
        INVALID.to_string()
    }
}

fn valid_head(value: &str) -> bool {
    matches!(value.len(), 40 | 64) && value.bytes().all(|b| b.is_ascii_hexdigit())
}

impl PimpTrace {
    /// `None` unless the request carries at least one `X-Pimp-*` header.
    pub fn from_headers(headers: &hyper::HeaderMap) -> Option<Self> {
        let read = |name: &str, head: bool| {
            let value = headers.get(name)?;
            let text = value.to_str().ok().map(str::trim).unwrap_or_default();
            let ok = if head { valid_head(text) } else { valid_id(text) };
            Some(if ok { if head { text.to_ascii_lowercase() } else { text.to_string() } } else { INVALID.to_string() })
        };
        let trace = PimpTrace {
            seat: read("x-pimp-seat", false),
            request_id: read("x-pimp-request-id", false),
            row: read("x-pimp-review-row", false),
            head: read("x-pimp-review-head", true),
            base: read("x-pimp-review-base", true),
            prompt_tokens: headers.get("x-pimp-prompt-tokens").map(|value| {
                value.to_str().ok().and_then(|text| text.trim().parse::<u64>().ok()).unwrap_or(u64::MAX)
            }),
            prompt_digest: headers
                .get("x-pimp-prompt-digest")
                .map(|value| value.to_str().map(|text| text.trim().to_string()).unwrap_or_else(|_| INVALID.to_string())),
        };
        // A digest alone is not a Pimp request: it only binds one that is.
        (PimpTrace { prompt_digest: None, ..trace.clone() } != PimpTrace::default()).then_some(trace)
    }

    fn joinable(&self) -> bool {
        self.request_id.as_deref().is_some_and(|id| id != INVALID)
    }

    /// A field for the log: its value, or `-` when the header was absent.
    pub fn field(value: &Option<String>) -> &str {
        value.as_deref().unwrap_or("-")
    }
}

/// `$XDG_STATE_HOME/brainrouter/pimp-trace.jsonl`: one JSON object per
/// drill injection and per Pimp-tagged hop, for joining a review's failed
/// and served hops offline. Never holds prompt or response text.
pub fn trace_path() -> PathBuf {
    crate::paths::brainrouter_state().join("pimp-trace.jsonl")
}

static TRACE_LOCK: Mutex<()> = Mutex::new(());

/// Append `event` with the trace's ids and `extra` fields (best effort: a
/// write failure is logged, never fails the request).
pub fn record(event: &str, trace: Option<&PimpTrace>, extra: serde_json::Value) {
    let mut line = serde_json::json!({
        "ts": chrono::Local::now().to_rfc3339_opts(chrono::SecondsFormat::Millis, false),
        "event": event,
        "seat": trace.and_then(|t| t.seat.clone()),
        "request_id": trace.and_then(|t| t.request_id.clone()),
        "row": trace.and_then(|t| t.row.clone()),
        "head": trace.and_then(|t| t.head.clone()),
        "base": trace.and_then(|t| t.base.clone()),
        "prompt_tokens": trace.and_then(|t| t.prompt_tokens),
    });
    if let (Some(line), serde_json::Value::Object(extra)) = (line.as_object_mut(), extra) {
        line.extend(extra);
    }
    let path = trace_path();
    let _guard = TRACE_LOCK.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
    let written = (|| {
        use std::io::Write;
        if let Some(dir) = path.parent() {
            std::fs::create_dir_all(dir)?;
        }
        let mut options = std::fs::OpenOptions::new();
        options.create(true).append(true);
        #[cfg(unix)]
        std::os::unix::fs::OpenOptionsExt::mode(&mut options, 0o600);
        let mut file = options.open(&path)?;
        file.write_all(format!("{line}\n").as_bytes())
    })();
    if let Err(error) = written {
        tracing::warn!(file = %path.display(), %error, "pimp trace record not written");
    }
}

/// What a request is, for drill matching and logs: a review-loop review
/// (session id, task id) and/or a Pimp seat request.
#[derive(Debug, Clone, Default)]
pub struct Scope {
    pub review: Option<(String, String)>,
    pub pimp: Option<PimpTrace>,
}

pub type ReviewScope = Option<Scope>;

struct ScopeState {
    review: Option<(String, String)>,
    pimp: Option<PimpTrace>,
    /// Failed hops of a walk whose error does not carry them, in dial order
    /// (logged once with the request's outcome).
    failed_hops: Mutex<Option<Vec<FailedHop>>>,
    /// `sha256:<hex>` of the request body bytes as received, and whether the
    /// parsed request routes them unchanged, set once the handler has read
    /// them ([`bind_payload`]); `None` on a path that converts the body.
    payload: Mutex<Option<(String, bool)>>,
    /// Set once the router has admitted an attested review: its dials must
    /// not follow redirects ([`attested_dispatch`]).
    attested: std::sync::atomic::AtomicBool,
    /// The LAN lane's expose list, set by the LAN handler for an attested
    /// review: every hop it dispatches must be listed ([`egress_expose`]).
    expose: Mutex<Option<std::collections::HashSet<String>>>,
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
    let state = ScopeState { review: Some((session_id, task_id)), pimp: None, failed_hops: Mutex::new(None), payload: Mutex::new(None), attested: Default::default(), expose: Mutex::new(None), drilled: Mutex::new(Vec::new()) };
    REVIEW_SCOPE.scope(std::sync::Arc::new(state), f).await
}

/// Run a seat request with its Pimp identity in scope (nothing without one).
pub async fn with_pimp_scope<F: std::future::Future>(trace: Option<PimpTrace>, f: F) -> F::Output {
    match trace {
        Some(trace) => {
            let state = ScopeState { review: None, pimp: Some(trace), failed_hops: Mutex::new(None), payload: Mutex::new(None), attested: Default::default(), expose: Mutex::new(None), drilled: Mutex::new(Vec::new()) };
            REVIEW_SCOPE.scope(std::sync::Arc::new(state), f).await
        }
        None => f.await,
    }
}

/// `f` with the current scope, for work moved onto a spawned task.
pub fn carry<F: std::future::Future>(f: F) -> impl std::future::Future<Output = F::Output> {
    let state = REVIEW_SCOPE.try_with(std::sync::Arc::clone).ok();
    async move {
        match state {
            Some(state) => REVIEW_SCOPE.scope(state, f).await,
            None => f.await,
        }
    }
}

/// `stream` polled in the current scope, so a mid-stream drill's failure
/// stays out of shared health after the route returned it.
pub fn carry_stream(stream: crate::provider::SseStream) -> crate::provider::SseStream {
    match REVIEW_SCOPE.try_with(std::sync::Arc::clone) {
        Ok(state) => Box::pin(Scoped { state, inner: stream }),
        Err(_) => stream,
    }
}

struct Scoped {
    state: std::sync::Arc<ScopeState>,
    inner: crate::provider::SseStream,
}

impl futures_util::Stream for Scoped {
    type Item = anyhow::Result<bytes::Bytes>;

    fn poll_next(self: std::pin::Pin<&mut Self>, cx: &mut std::task::Context<'_>) -> std::task::Poll<Option<Self::Item>> {
        let this = self.get_mut();
        let state = std::sync::Arc::clone(&this.state);
        REVIEW_SCOPE.sync_scope(state, || this.inner.as_mut().poll_next(cx))
    }
}

pub fn current_review_scope() -> ReviewScope {
    REVIEW_SCOPE.try_with(|scope| Scope { review: scope.review.clone(), pimp: scope.pimp.clone() }).ok()
}

/// A failed hop for the trace: (provider, model if known, error text).
pub type FailedHop = (String, Option<String>, String);

/// Keep a failed walk's hops for the outcome record (Pimp requests only).
pub fn stash_failed_hops(hops: Vec<FailedHop>) {
    let _ = REVIEW_SCOPE.try_with(|scope| {
        if scope.pimp.is_some() {
            if let Ok(mut slot) = scope.failed_hops.lock() {
                *slot = Some(hops);
            }
        }
    });
}

/// Put the walk's primary ahead of stashed hops; false if none are stashed.
pub fn prepend_failed_hop(hop: FailedHop) -> bool {
    REVIEW_SCOPE
        .try_with(|scope| match scope.failed_hops.lock().ok().as_deref_mut() {
            Some(Some(hops)) => {
                hops.insert(0, hop);
                true
            }
            _ => false,
        })
        .unwrap_or(false)
}

pub fn take_failed_hops() -> Option<Vec<FailedHop>> {
    REVIEW_SCOPE.try_with(|scope| scope.failed_hops.lock().ok().and_then(|mut slot| slot.take())).ok().flatten()
}

/// Record the digest of the request body exactly as received, and whether
/// the parsed request preserves it, for the review attestation check. Call
/// it only where those bytes are routed unconverted (OpenAI chat); other
/// paths leave the payload unbound.
pub fn bind_payload(body: &[u8], preserved: bool) {
    use sha2::{Digest, Sha256};
    let _ = REVIEW_SCOPE.try_with(|scope| {
        if let Ok(mut slot) = scope.payload.lock() {
            *slot = Some((format!("sha256:{:x}", Sha256::digest(body)), preserved));
        }
    });
}

/// What [`bind_payload`] recorded in this scope, if anything.
pub fn bound_payload() -> Option<(String, bool)> {
    REVIEW_SCOPE.try_with(|scope| scope.payload.lock().ok().and_then(|slot| slot.clone())).ok().flatten()
}

/// Mark this scope's request as an admitted attested review.
pub fn mark_attested() {
    let _ = REVIEW_SCOPE.try_with(|scope| scope.attested.store(true, std::sync::atomic::Ordering::Relaxed));
}

/// Limit this scope's dispatch to the LAN lane's expose list.
pub fn limit_egress(expose: std::collections::HashSet<String>) {
    let _ = REVIEW_SCOPE.try_with(|scope| {
        if let Ok(mut slot) = scope.expose.lock() {
            *slot = Some(expose);
        }
    });
}

/// What [`limit_egress`] set in this scope, if anything.
pub fn egress_expose() -> Option<std::collections::HashSet<String>> {
    REVIEW_SCOPE.try_with(|scope| scope.expose.lock().ok().and_then(|slot| slot.clone())).ok().flatten()
}

/// True inside an admitted attested review: an upstream redirect would be a
/// dial no route-fit or attestation check has seen.
pub fn attested_dispatch() -> bool {
    REVIEW_SCOPE.try_with(|scope| scope.attested.load(std::sync::atomic::Ordering::Relaxed)).unwrap_or(false)
}

pub fn current_pimp_trace() -> Option<PimpTrace> {
    REVIEW_SCOPE.try_with(|scope| scope.pimp.clone()).ok().flatten()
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
    Row { row: String, head: String },
    Seat(String),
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
    let (mut row, mut head) = (None, None);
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
                Some(("seat", id)) if valid_id(id) => Target::Seat(id.to_string()),
                Some(("row", id)) if valid_id(id) && row.is_none() => {
                    row = Some(id.to_string());
                    continue;
                }
                Some(("head", id)) if valid_head(id) && head.is_none() => {
                    head = Some(id.to_ascii_lowercase());
                    continue;
                }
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
    match (row, head) {
        (Some(row), Some(head)) if !scoped => spec.target = Target::Row { row, head },
        (None, None) => {}
        _ => return None, // half a row/head pair, or with another scope
    }
    Some(spec)
}

fn matches(spec: &Spec, scope: &ReviewScope) -> bool {
    let Some(scope) = scope else { return false };
    let review = scope.review.as_ref();
    let pimp = scope.pimp.as_ref();
    match &spec.target {
        Target::AnyReview => review.is_some(),
        Target::Session(id) => review.is_some_and(|(session, _)| id == session),
        Target::Task(id) => review.is_some_and(|(_, task)| id == task),
        // A Pimp drill spends only on a request its records can be joined
        // on: a well-formed request id.
        Target::Row { row, head } => pimp.is_some_and(|p| {
            p.joinable() && p.row.as_ref() == Some(row) && p.head.as_ref() == Some(head)
        }),
        Target::Seat(id) => pimp.is_some_and(|p| p.joinable() && p.seat.as_ref() == Some(id)),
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
        Target::Row { row, head } => text.push_str(&format!(" row={row} head={head}")),
        Target::Seat(id) => text.push_str(&format!(" seat={id}")),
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
    // Drills only fire inside a review or a Pimp-tagged seat request.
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
    let scope = scope.clone().unwrap_or_default();
    let (session_id, task_id) = scope.review.unwrap_or_default();
    let pimp = scope.pimp.unwrap_or_default();
    tracing::warn!(
        provider,
        file = %path.display(),
        remaining = left,
        mode = if expected == Injection::MidStream { "mid-stream" } else { "dispatch" },
        review_session_id = %session_id,
        review_task_id = %task_id,
        seat = PimpTrace::field(&pimp.seat),
        request_id = PimpTrace::field(&pimp.request_id),
        row = PimpTrace::field(&pimp.row),
        head = PimpTrace::field(&pimp.head),
        "FAULT INJECTION: operator drill, injecting a 429"
    );
    record(
        "injected",
        Some(&pimp),
        serde_json::json!({
            "provider": trace_id(provider),
            "mode": if expected == Injection::MidStream { "mid-stream" } else { "dispatch" },
            "remaining": left,
            "review_session_id": (!session_id.is_empty()).then_some(&session_id),
            "review_task_id": (!task_id.is_empty()).then_some(&task_id),
        }),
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
        tracing::warn!(file = %path.display(), "fault injection file is not `N [mid] [review|session=<id>|task=<id>|row=<id> head=<hex>|seat=<id>]`; ignored");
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
    fn review(session: &str, task: &str) -> ReviewScope {
        Some(Scope { review: Some((session.to_string(), task.to_string())), pimp: None })
    }

    fn seat_req(seat: &str, row: Option<&str>, head: Option<&str>) -> ReviewScope {
        Some(Scope {
            review: None,
            pimp: Some(PimpTrace {
                seat: Some(seat.to_string()),
                request_id: Some("req-1".to_string()),
                row: row.map(str::to_string),
                head: head.map(str::to_string),
                ..Default::default()
            }),
        })
    }

    use super::*;

    #[test]
    fn counts_down_keeps_the_mode_and_removes_the_file_at_zero() {
        let dir = std::env::temp_dir().join(format!("br-inject-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("inject-429-unit-a");
        let mid = Injection::MidStream;
        let none = review("s-a", "t-a");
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
        let other = review("s-other", "t-other");
        let target = review("s-1", "H3");
        // A review whose task id equals the target's session id.
        let lookalike = review("s-2", "s-1");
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
    fn a_pimp_scope_spends_only_on_that_seat_request() {
        let dir = std::env::temp_dir().join(format!("br-inject-pimp-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("inject-429-unit-p");
        let at = Injection::AtDispatch;
        let h = "a".repeat(40);
        let other_head = "b".repeat(40);
        let ray = seat_req("ray", Some("R7"), Some(&h));
        let ray_old = seat_req("ray", Some("R7"), Some(&other_head));
        let dory = seat_req("dory", Some("R8"), Some(&h));
        let plain = seat_req("ray", None, None);
        let mut anonymous = seat_req("ray", Some("R7"), Some(&h));
        anonymous.as_mut().unwrap().pimp.as_mut().unwrap().request_id = None;
        let mut garbled = anonymous.clone();
        garbled.as_mut().unwrap().pimp.as_mut().unwrap().request_id = Some(INVALID.to_string());
        std::fs::write(&path, format!("1 row=R7 head={}\n", h.to_uppercase())).unwrap();
        assert!(!consume(&path, "unit-p", at, &review("s", "t")), "a review never spends a seat drill");
        assert!(!consume(&path, "unit-p", at, &ray_old), "another head of the same row");
        assert!(!consume(&path, "unit-p", at, &dory) && !consume(&path, "unit-p", at, &plain));
        assert!(!consume(&path, "unit-p", at, &anonymous) && !consume(&path, "unit-p", at, &garbled), "no joinable request id");
        assert!(consume(&path, "unit-p", at, &ray), "row and head match (head case-insensitive)");
        assert!(!path.exists());
        std::fs::write(&path, "1 seat=ray\n").unwrap();
        assert!(!consume(&path, "unit-p", at, &dory));
        assert!(consume(&path, "unit-p", at, &plain), "seat drill needs no review row");
        std::fs::write(&path, "1 review\n").unwrap();
        assert!(!consume(&path, "unit-p", at, &ray), "seat chat never spends a review drill");
        let invalid = seat_req(INVALID, Some(INVALID), Some(INVALID));
        for bad in [
            format!("1 row=R7\n"),
            format!("1 head={h}\n"),
            format!("1 row=R7 head={h} seat=ray\n"),
            format!("1 row=R7 head=abc\n"),
            format!("1 seat=invalid\n"),
            format!("1 row=R7 row=R8 head={h}\n"),
        ] {
            std::fs::write(&path, &bad).unwrap();
            assert!(!consume(&path, "unit-p", at, &ray) && !consume(&path, "unit-p", at, &invalid), "{bad:?} disarms");
            assert_eq!(std::fs::read_to_string(&path).unwrap(), bad);
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[tokio::test]
    async fn the_lan_egress_limit_lives_only_in_its_scope() {
        assert_eq!(egress_expose(), None);
        let limited = with_pimp_scope(Some(PimpTrace { seat: Some("s".into()), ..Default::default() }), async {
            let before = egress_expose();
            limit_egress(["m".to_string()].into_iter().collect());
            (before, egress_expose())
        })
        .await;
        assert_eq!(limited, (None, Some(["m".to_string()].into_iter().collect())));
        assert_eq!(egress_expose(), None);
    }

    #[test]
    fn pimp_headers_are_kept_verbatim_or_marked_invalid() {
        let mut headers = hyper::HeaderMap::new();
        assert_eq!(PimpTrace::from_headers(&headers), None);
        let h = "C".repeat(40);
        headers.insert("x-pimp-seat", "ray".parse().unwrap());
        headers.insert("x-pimp-request-id", "9f1c-uuid".parse().unwrap());
        headers.insert("x-pimp-review-row", "has space".parse().unwrap());
        headers.insert("x-pimp-review-head", h.parse().unwrap());
        let trace = PimpTrace::from_headers(&headers).unwrap();
        assert_eq!(trace.seat.as_deref(), Some("ray"));
        assert_eq!(trace.request_id.as_deref(), Some("9f1c-uuid"));
        assert_eq!(trace.row.as_deref(), Some(INVALID));
        assert_eq!(trace.head.as_deref(), Some("c".repeat(40).as_str()));
        headers.insert("x-pimp-review-head", "abc".parse().unwrap());
        headers.insert("x-pimp-seat", "x".repeat(129).parse().unwrap());
        let trace = PimpTrace::from_headers(&headers).unwrap();
        assert_eq!((trace.seat.as_deref(), trace.head.as_deref()), (Some(INVALID), Some(INVALID)));
        assert_eq!((trace.base.as_deref(), trace.prompt_tokens), (None, None));
        headers.insert("x-pimp-review-base", h.parse().unwrap());
        headers.insert("x-pimp-prompt-tokens", " 1200 ".parse().unwrap());
        let trace = PimpTrace::from_headers(&headers).unwrap();
        assert_eq!((trace.base.as_deref(), trace.prompt_tokens), (Some("c".repeat(40).as_str()), Some(1200)));
        // An unreadable count fits no route rather than skipping the check.
        for bad in ["-1", "12k", ""] {
            headers.insert("x-pimp-prompt-tokens", bad.parse().unwrap());
            assert_eq!(PimpTrace::from_headers(&headers).unwrap().prompt_tokens, Some(u64::MAX), "{bad:?}");
        }
        // A digest alone does not make a request Pimp-traced.
        let mut digest_only = hyper::HeaderMap::new();
        digest_only.insert("x-pimp-prompt-digest", "sha256:00".parse().unwrap());
        assert_eq!(PimpTrace::from_headers(&digest_only), None);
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
        assert!(consume(&vendor, "vendor", Injection::AtDispatch, &review("s", "t")));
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
