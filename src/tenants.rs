//! Per-tenant routing and budgets for a hosted multi-tenant deploy.
//!
//! A request carrying `X-Brainrouter-Tenant: <id>` must also carry that
//! tenant's key as `Authorization: Bearer brt_<hex>`. It then routes only on
//! the tenant's cloud chain (never a local engine), dials with the tenant's
//! own provider keys where it has them, and accrues the tenant's rolling USD
//! spend; a tenant at its hard stop is refused before any upstream call.
//! Requests without the header keep the single-tenant behavior unless
//! `tenancy.required` is set.
//!
//! State (0600, `$XDG_STATE_HOME/brainrouter/`): `tenants.json` (registry,
//! written by the `brainrouter tenant` CLI under a lock, re-read per request)
//! and `tenant_spend.json` (UTC-day USD buckets, written by the service only).

use anyhow::{bail, Context, Result};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

pub const REGISTRY_FILE: &str = "tenants.json";
pub const SPEND_FILE: &str = "tenant_spend.json";
pub const TENANT_HEADER: &str = "x-brainrouter-tenant";
pub const BUDGET_HEADER: &str = "x-brainrouter-tenant-budget";
const KEY_PREFIX: &str = "brt_";
const DEFAULT_WINDOW_DAYS: u32 = 30;
/// Day buckets older than this are pruned (the longest allowed window).
const MAX_WINDOW_DAYS: u32 = 366;

pub fn registry_path() -> PathBuf {
    crate::paths::brainrouter_state().join(REGISTRY_FILE)
}

pub fn spend_path() -> PathBuf {
    crate::paths::brainrouter_state().join(SPEND_FILE)
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct Budget {
    pub window_days: u32,
    pub warn_usd: f64,
    pub limit_usd: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct Tenant {
    pub key_sha256: String,
    #[serde(default)]
    pub disabled: bool,
    /// Ordered `cloud/<provider>/<model>` selectors; `None` = the server's
    /// configured cloud chain.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub chain: Option<Vec<String>>,
    /// provider id -> credential reference (`env:NAME`, `file:PATH`, or a
    /// credential-store id). Never a raw key.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub provider_keys: BTreeMap<String, String>,
    pub budget: Budget,
}

#[derive(Debug, Default, Serialize, Deserialize)]
pub struct Registry {
    #[serde(default)]
    pub tenants: BTreeMap<String, Tenant>,
}

pub fn valid_id(id: &str) -> bool {
    let bytes = id.as_bytes();
    !bytes.is_empty()
        && bytes.len() <= 64
        && (bytes[0].is_ascii_lowercase() || bytes[0].is_ascii_digit())
        && bytes.iter().all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || *b == b'_' || *b == b'-')
}

fn sha256_hex(text: &str) -> String {
    Sha256::digest(text.as_bytes()).iter().map(|b| format!("{b:02x}")).collect()
}

fn new_key() -> String {
    // Two v4 UUIDs: 244 random bits from the OS CSPRNG.
    format!("{KEY_PREFIX}{}{}", uuid::Uuid::new_v4().simple(), uuid::Uuid::new_v4().simple())
}

fn constant_time_eq(a: &[u8], b: &[u8]) -> bool {
    a.len() == b.len() && a.iter().zip(b).fold(0u8, |acc, (x, y)| acc | (x ^ y)) == 0
}

/// A missing registry is an empty one.
pub fn load_registry(path: &Path) -> Result<Registry> {
    match std::fs::read(path) {
        Ok(bytes) => serde_json::from_slice(&bytes).with_context(|| format!("parsing {}", path.display())),
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => Ok(Registry::default()),
        Err(error) => Err(error).with_context(|| format!("reading {}", path.display())),
    }
}

/// Read-modify-write of the registry under an exclusive lock, so concurrent
/// CLI calls never lose an update.
fn update_registry<T>(path: &Path, change: impl FnOnce(&mut Registry) -> Result<T>) -> Result<T> {
    use std::os::unix::fs::OpenOptionsExt;
    use std::os::unix::io::AsRawFd;
    let parent = path.parent().context("registry path has no parent")?;
    std::fs::create_dir_all(parent)?;
    let lock_path = path.with_extension("lock");
    let lock = std::fs::OpenOptions::new().create(true).truncate(false).write(true).mode(0o600).open(&lock_path)
        .with_context(|| format!("opening {}", lock_path.display()))?;
    if unsafe { libc::flock(lock.as_raw_fd(), libc::LOCK_EX) } != 0 {
        return Err(std::io::Error::last_os_error()).context("locking the tenant registry");
    }
    let mut registry = load_registry(path)?;
    let out = change(&mut registry)?;
    crate::plugins::store::atomic_write_0600(path, &serde_json::to_vec_pretty(&registry)?)
        .with_context(|| format!("writing {}", path.display()))?;
    Ok(out)
}

pub struct NewTenant {
    pub chain: Option<Vec<String>>,
    pub provider_keys: BTreeMap<String, String>,
    pub limit_usd: f64,
    pub warn_usd: Option<f64>,
    pub window_days: Option<u32>,
}

/// Register a tenant; returns its key (shown once).
pub fn add(path: &Path, id: &str, spec: NewTenant) -> Result<String> {
    if !valid_id(id) {
        bail!("invalid tenant id {id:?}: use [a-z0-9][a-z0-9_-]{{0,63}}");
    }
    if !(spec.limit_usd.is_finite() && spec.limit_usd >= 0.0) {
        bail!("--limit-usd must be a finite amount >= 0");
    }
    let warn_usd = spec.warn_usd.unwrap_or(spec.limit_usd * 0.8);
    if !(warn_usd.is_finite() && (0.0..=spec.limit_usd).contains(&warn_usd)) {
        bail!("--warn-usd must be between 0 and --limit-usd");
    }
    let window_days = spec.window_days.unwrap_or(DEFAULT_WINDOW_DAYS);
    if !(1..=MAX_WINDOW_DAYS).contains(&window_days) {
        bail!("--window-days must be between 1 and {MAX_WINDOW_DAYS}");
    }
    if let Some(chain) = &spec.chain {
        if chain.is_empty() {
            bail!("--chain needs at least one cloud selector");
        }
        for sel in chain {
            if !sel.starts_with("cloud/") || sel.split('/').count() < 3 {
                bail!("--chain members must be cloud/<provider>/<model> selectors, got {sel:?}");
            }
        }
    }
    for (provider, reference) in &spec.provider_keys {
        if provider.is_empty() || reference.trim().is_empty() {
            bail!("--provider-key must be <provider-id>=<credential reference>");
        }
        if let Some(file) = reference.strip_prefix("file:") {
            if !Path::new(file).is_absolute() {
                bail!("--provider-key file: references must be absolute paths");
            }
        }
    }
    let key = new_key();
    let tenant = Tenant {
        key_sha256: sha256_hex(&key),
        disabled: false,
        chain: spec.chain,
        provider_keys: spec.provider_keys,
        budget: Budget { window_days, warn_usd, limit_usd: spec.limit_usd },
    };
    update_registry(path, |registry| {
        if registry.tenants.contains_key(id) {
            bail!("tenant {id:?} already exists");
        }
        registry.tenants.insert(id.to_string(), tenant);
        Ok(())
    })?;
    Ok(key)
}

/// Replace a tenant's key; the old one stops working on the next request.
pub fn rotate(path: &Path, id: &str) -> Result<String> {
    let key = new_key();
    update_registry(path, |registry| {
        let tenant = registry.tenants.get_mut(id).with_context(|| format!("unknown tenant {id:?}"))?;
        tenant.key_sha256 = sha256_hex(&key);
        Ok(())
    })?;
    Ok(key)
}

pub fn set_disabled(path: &Path, id: &str, disabled: bool) -> Result<()> {
    update_registry(path, |registry| {
        registry.tenants.get_mut(id).with_context(|| format!("unknown tenant {id:?}"))?.disabled = disabled;
        Ok(())
    })
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Refusal {
    /// Unknown tenant or wrong key (one answer: no tenant enumeration).
    Unauthorized,
    Disabled,
    BudgetExhausted,
    /// No tenant header while `tenancy.required` is on.
    Required,
    /// The registry or spend ledger cannot be read: tenant traffic fails closed.
    Unavailable,
    /// Tenant traffic is not served on the LAN federation listener.
    LanUnsupported,
    /// The tenant has no chain and `tenancy.default_chain` is unset.
    ChainUnconfigured,
    /// Non-text input (an image or audio part, a message `audio` reference)
    /// or more than one choice: its cost cannot be bounded before dispatch.
    UnsupportedContent,
}

impl Refusal {
    pub fn status(self) -> u16 {
        match self {
            Refusal::Unauthorized | Refusal::Required => 401,
            Refusal::Disabled => 403,
            Refusal::BudgetExhausted => 402,
            Refusal::Unavailable | Refusal::ChainUnconfigured => 503,
            Refusal::UnsupportedContent => 400,
            Refusal::LanUnsupported => 403,
        }
    }

    pub fn kind(self) -> &'static str {
        match self {
            Refusal::Unauthorized => "tenant_unauthorized",
            Refusal::Disabled => "tenant_disabled",
            Refusal::BudgetExhausted => "tenant_budget_exhausted",
            Refusal::Required => "tenant_required",
            Refusal::Unavailable => "tenant_registry_unavailable",
            Refusal::LanUnsupported => "tenant_lan_unsupported",
            Refusal::ChainUnconfigured => "tenant_chain_unconfigured",
            Refusal::UnsupportedContent => "tenant_unsupported_content",
        }
    }

    pub fn message(self) -> &'static str {
        match self {
            Refusal::Unauthorized => "unknown tenant or invalid tenant key",
            Refusal::Disabled => "this tenant is disabled",
            Refusal::BudgetExhausted => "this tenant has reached its spend limit for the current window",
            Refusal::Required => "this server requires the X-Brainrouter-Tenant header and the tenant key",
            Refusal::Unavailable => "the tenant registry is unavailable; try again later",
            Refusal::LanUnsupported => "tenant inference is not served on the LAN listener",
            Refusal::ChainUnconfigured => "this tenant has no provider chain and the server sets no tenancy.default_chain",
            Refusal::UnsupportedContent => "tenant requests accept text messages and a single choice (n = 1) only",
        }
    }
}

/// The tenant a request authenticates as.
pub fn authenticate<'r>(registry: &'r Registry, id: &str, authorization: Option<&str>) -> Result<&'r Tenant, Refusal> {
    let presented = authorization
        .and_then(|value| value.strip_prefix("Bearer ").or_else(|| value.strip_prefix("bearer ")))
        .map(str::trim)
        .unwrap_or("");
    let tenant = registry.tenants.get(id).ok_or(Refusal::Unauthorized)?;
    if !constant_time_eq(sha256_hex(presented).as_bytes(), tenant.key_sha256.as_bytes()) {
        return Err(Refusal::Unauthorized);
    }
    if tenant.disabled {
        return Err(Refusal::Disabled);
    }
    Ok(tenant)
}

// ── Spend ledger ────────────────────────────────────────────────────────────

#[derive(Debug, Default, Serialize, Deserialize)]
struct SpendLedger {
    /// tenant -> UTC day (`YYYY-MM-DD`) -> USD.
    #[serde(default)]
    tenants: BTreeMap<String, BTreeMap<String, f64>>,
}

pub struct TenantSpend {
    path: Option<PathBuf>,
    ledger: Mutex<SpendLedger>,
    /// The ledger file could not be read at boot: tenant traffic is refused
    /// (and the file never overwritten) rather than metered from zero.
    unavailable: bool,
    /// The last snapshot write failed: tenant admission retries it and is
    /// refused while it still fails, so a restart cannot reopen a tenant on
    /// an older balance.
    dirty: std::sync::atomic::AtomicBool,
    /// Exclusive lock held for the daemon's life: one writer per ledger file.
    _writer: Option<std::fs::File>,
}

fn day(offset_days: i64) -> String {
    (chrono::Utc::now() - chrono::Duration::days(offset_days)).format("%Y-%m-%d").to_string()
}

impl TenantSpend {
    pub fn load(path: PathBuf) -> Result<Self> {
        let ledger = match std::fs::read(&path) {
            Ok(bytes) => serde_json::from_slice(&bytes).with_context(|| format!("parsing {}", path.display()))?,
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => SpendLedger::default(),
            Err(error) => return Err(error).with_context(|| format!("reading {}", path.display())),
        };
        Ok(Self { path: Some(path), ledger: Mutex::new(ledger), unavailable: false, dirty: Default::default(), _writer: None })
    }

    /// The daemon's ledger: [`Self::load`] under an exclusive non-blocking
    /// lock, so a second daemon on the same state directory cannot overwrite
    /// this one's spend (it refuses tenant traffic instead).
    fn load_as_writer(path: PathBuf) -> Result<Self> {
        use std::os::unix::fs::OpenOptionsExt;
        use std::os::unix::io::AsRawFd;
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent)?;
        }
        let lock_path = path.with_extension("lock");
        let lock = std::fs::OpenOptions::new().create(true).truncate(false).write(true).mode(0o600).open(&lock_path)
            .with_context(|| format!("opening {}", lock_path.display()))?;
        if unsafe { libc::flock(lock.as_raw_fd(), libc::LOCK_EX | libc::LOCK_NB) } != 0 {
            return Err(std::io::Error::last_os_error())
                .with_context(|| format!("{} is held by another brainrouter", lock_path.display()));
        }
        let mut spend = Self::load(path)?;
        spend._writer = Some(lock);
        Ok(spend)
    }

    /// [`Self::load`], or a ledger that refuses tenant traffic when the file
    /// cannot be read, so untenanted serving still boots.
    pub fn load_or_unavailable(path: PathBuf) -> Self {
        Self::load_as_writer(path).unwrap_or_else(|error| {
            tracing::error!(error = %format!("{error:#}"), "tenant spend ledger unreadable; tenant requests will be refused");
            Self { path: None, ledger: Mutex::new(SpendLedger::default()), unavailable: true, dirty: Default::default(), _writer: None }
        })
    }

    pub fn in_memory() -> Self {
        Self { path: None, ledger: Mutex::new(SpendLedger::default()), unavailable: false, dirty: Default::default(), _writer: None }
    }

    /// Tenant traffic may be admitted: the ledger loaded and its latest
    /// spend is on disk (a pending snapshot is retried here).
    pub fn available(&self) -> bool {
        if self.unavailable {
            return false;
        }
        if !self.dirty.load(std::sync::atomic::Ordering::SeqCst) {
            return true;
        }
        let ledger = self.ledger.lock().unwrap_or_else(|e| e.into_inner());
        self.persist(&ledger).is_ok()
    }

    /// Write the snapshot (callers hold the ledger lock, so snapshots land in
    /// order) and track whether disk is behind memory.
    /// `Err` only when the snapshot was not published (disk keeps the old
    /// one). Published but not yet synced is `Ok`, left dirty for a retry.
    fn persist(&self, ledger: &SpendLedger) -> Result<()> {
        let Some(path) = &self.path else { return Ok(()) };
        let written = serde_json::to_vec_pretty(ledger)
            .map_err(anyhow::Error::from)
            .and_then(|bytes| durable_write_0600(path, &bytes))
            .with_context(|| format!("writing {}", path.display()));
        match written {
            Ok(synced) => {
                self.dirty.store(!synced, std::sync::atomic::Ordering::SeqCst);
                Ok(())
            }
            Err(error) => {
                self.dirty.store(true, std::sync::atomic::Ordering::SeqCst);
                Err(error)
            }
        }
    }

    /// Spend over the last `window_days` UTC days, today included.
    pub fn spent(&self, tenant: &str, window_days: u32) -> f64 {
        let ledger = self.ledger.lock().unwrap_or_else(|e| e.into_inner());
        window_spend(&ledger, tenant, window_days)
    }

    pub(crate) fn can_reserve(&self, tenant: &str, usd: f64, budget: &Budget) -> bool {
        let ledger = self.ledger.lock().unwrap_or_else(|e| e.into_inner());
        !self.dirty.load(std::sync::atomic::Ordering::SeqCst)
            && Self::fits_budget(&ledger, tenant, usd, budget)
    }

    fn fits_budget(ledger: &SpendLedger, tenant: &str, usd: f64, budget: &Budget) -> bool {
        let spent = window_spend(ledger, tenant, budget.window_days);
        spent < budget.limit_usd && spent + usd <= budget.limit_usd
    }

    /// Hold `usd` against the tenant before a dial: refused at the hard stop,
    /// and on disk (or rolled back) before it returns, under one lock.
    pub fn reserve(&self, tenant: &str, usd: f64, budget: &Budget) -> Result<Reservation, Refusal> {
        let mut ledger = self.ledger.lock().unwrap_or_else(|e| e.into_inner());
        // Nothing dials unless disk is durably at memory, a free hop included.
        if self.dirty.load(std::sync::atomic::Ordering::SeqCst) && (self.persist(&ledger).is_err() || self.dirty.load(std::sync::atomic::Ordering::SeqCst)) {
            return Err(Refusal::Unavailable);
        }
        let reservation = Reservation { day: day(0), usd: if usd.is_finite() && usd > 0.0 { usd } else { 0.0 } };
        // At the stop nothing dials, and the reservation must fit what is left.
        if !Self::fits_budget(&ledger, tenant, reservation.usd, budget) {
            return Err(Refusal::BudgetExhausted);
        }
        if reservation.usd == 0.0 {
            return Ok(reservation);
        }
        bump(&mut ledger, tenant, &reservation.day, reservation.usd);
        match self.persist(&ledger) {
            Ok(()) if !self.dirty.load(std::sync::atomic::Ordering::SeqCst) => Ok(reservation),
            // Published but not synced: not dialed, so rolled back and the
            // corrected snapshot republished at once (a reload never sees the
            // charge); the ledger stays dirty until that is durable.
            Ok(()) => {
                bump(&mut ledger, tenant, &reservation.day, -reservation.usd);
                if let Err(error) = self.persist(&ledger) {
                    tracing::warn!(tenant, error = %format!("{error:#}"), "tenant spend rollback not yet on disk");
                }
                Err(Refusal::Unavailable)
            }
            Err(error) => {
                // Never published or dialed: the charge must not land on a retry.
                bump(&mut ledger, tenant, &reservation.day, -reservation.usd);
                tracing::warn!(tenant, error = %format!("{error:#}"), "tenant spend reservation not durable");
                Err(Refusal::Unavailable)
            }
        }
    }

    pub fn record(&self, tenant: &str, usd: f64) -> Result<()> {
        if !(usd.is_finite() && usd > 0.0) {
            return Ok(());
        }
        self.add(tenant, usd)
    }

    /// Bill a served exchange in one snapshot. Upstream-reported usage
    /// replaces the reservation; an estimate (no usage arrived: a disconnect,
    /// a provider that reports none) never bills below it.
    pub fn settle(&self, tenant: &str, usd: f64, reservation: Option<Reservation>, reported: bool) -> Result<()> {
        let usd = if usd.is_finite() && usd > 0.0 { usd } else { 0.0 };
        let held = reservation.filter(|r| r.usd > 0.0);
        let mut ledger = self.ledger.lock().unwrap_or_else(|e| e.into_inner());
        match held {
            // Into the reservation's own day: one bucket changes, so a write
            // that never lands leaves the (larger) reservation where it was.
            Some(held) if reported => bump(&mut ledger, tenant, &held.day, usd - held.usd),
            Some(held) if usd > held.usd => bump(&mut ledger, tenant, &held.day, usd - held.usd),
            Some(_) => {}
            None => bump(&mut ledger, tenant, &day(0), usd),
        }
        self.persist(&ledger)
    }

    /// Return a reservation, to the day it was taken from.
    pub fn refund(&self, tenant: &str, reservation: &Reservation) {
        if reservation.usd > 0.0 {
            let mut ledger = self.ledger.lock().unwrap_or_else(|e| e.into_inner());
            bump(&mut ledger, tenant, &reservation.day, -reservation.usd);
            if let Err(error) = self.persist(&ledger) {
                tracing::warn!(tenant, %error, "tenant spend refund not yet on disk");
            }
        }
    }

    fn add(&self, tenant: &str, usd: f64) -> Result<()> {
        let mut ledger = self.ledger.lock().unwrap_or_else(|e| e.into_inner());
        bump(&mut ledger, tenant, &day(0), usd);
        self.persist(&ledger)
    }
}

/// A prompt estimate held against a tenant (see [`TenantSpend::reserve`]).
pub struct Reservation {
    day: String,
    usd: f64,
}

fn window_spend(ledger: &SpendLedger, tenant: &str, window_days: u32) -> f64 {
    let since = day(i64::from(window_days.max(1)) - 1);
    ledger.tenants.get(tenant).map_or(0.0, |days| days.range(since..).map(|(_, usd)| usd).sum())
}

fn bump(ledger: &mut SpendLedger, tenant: &str, on: &str, usd: f64) {
    let days = ledger.tenants.entry(tenant.to_string()).or_default();
    *days.entry(on.to_string()).or_insert(0.0) += usd;
    let oldest = day(i64::from(MAX_WINDOW_DAYS));
    days.retain(|d, _| *d >= oldest);
}

/// Atomic 0600 write that survives a host crash: the file is synced before
/// the rename and the directory after it. `Err` means nothing was published;
/// `Ok(false)` means published but the directory sync failed.
fn durable_write_0600(path: &Path, bytes: &[u8]) -> Result<bool> {
    use std::io::Write;
    use std::os::unix::fs::PermissionsExt;
    let dir_path = path.parent().context("path has no parent dir")?;
    let dir = std::fs::File::open(dir_path)?;
    let mut tmp = tempfile::NamedTempFile::new_in(dir_path)?;
    tmp.write_all(bytes)?;
    tmp.as_file().set_permissions(std::fs::Permissions::from_mode(0o600))?;
    tmp.as_file().sync_all()?;
    tmp.persist(path).map_err(|error| error.error)?;
    #[cfg(test)]
    if UNSYNCED_DIR.with(std::cell::Cell::get) {
        return Ok(false);
    }
    Ok(dir.sync_all().is_ok())
}

#[cfg(test)]
thread_local! {
    /// Simulates a directory sync failure after a published rename.
    static UNSYNCED_DIR: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Output cap set on a tenant request that names none, so its reservation
/// (prompt + maximum output) bounds the bill.
// shortcut: one server-wide cap; make it `tenancy.max_output_tokens` if tenants need more.
pub const DEFAULT_MAX_OUTPUT_TOKENS: u32 = 16_384;

/// Request fields a tenant may send beyond the typed ones. Anything else
/// (gateway routing such as `models`/`provider`, `n`, `stream_options`, ...)
/// is dropped, so what is dialed is what was reserved for.
const TENANT_FIELDS: &[&str] = &[
    "tools", "tool_choice", "parallel_tool_calls", "response_format", "seed",
    "presence_penalty", "frequency_penalty", "reasoning_effort", "user",
];
/// Message fields beyond the typed ones: assistant echoes only.
const TENANT_MESSAGE_FIELDS: &[&str] = &["reasoning_content", "reasoning", "refusal"];

/// The request a tenant's walk dials: text-only messages, one choice, one
/// output cap (`max_tokens`, defaulted) that the reservation and the wire share.
pub fn tenant_request(mut request: crate::types::ChatCompletionRequest) -> Result<crate::types::ChatCompletionRequest, Refusal> {
    let text = |message: &crate::types::ChatMessage| {
        message.extra.keys().all(|key| TENANT_MESSAGE_FIELDS.contains(&key.as_str()))
            && match &message.content {
                None | Some(serde_json::Value::String(_)) | Some(serde_json::Value::Null) => true,
                Some(serde_json::Value::Array(parts)) => {
                    // `cache_control` would bill cache writes above the input price.
                    parts.iter().all(|part| part.get("type").and_then(|t| t.as_str()) == Some("text") && part.get("cache_control").is_none())
                }
                Some(_) => false,
            }
    };
    if !request.messages.iter().all(text) {
        return Err(Refusal::UnsupportedContent);
    }
    let extra = request.extra.as_object().cloned().unwrap_or_default();
    // Anywhere in the kept options (tool definitions included), a cache
    // directive would bill cache writes above the flat input price.
    fn has_cache_control(value: &serde_json::Value) -> bool {
        match value {
            serde_json::Value::Object(map) => map.iter().any(|(k, v)| k == "cache_control" || has_cache_control(v)),
            serde_json::Value::Array(items) => items.iter().any(has_cache_control),
            _ => false,
        }
    }
    if TENANT_FIELDS.iter().any(|field| extra.get(*field).is_some_and(has_cache_control)) {
        return Err(Refusal::UnsupportedContent);
    }
    if extra.get("n").is_some_and(|n| n.as_u64() != Some(1)) {
        return Err(Refusal::UnsupportedContent);
    }
    let completion = extra.get("max_completion_tokens").and_then(|v| v.as_u64()).and_then(|v| u32::try_from(v).ok());
    let cap = request.max_tokens.max(completion).filter(|cap| *cap > 0).unwrap_or(DEFAULT_MAX_OUTPUT_TOKENS);
    request.max_tokens = Some(cap);
    let mut kept: serde_json::Map<String, serde_json::Value> =
        extra.iter().filter(|(key, _)| TENANT_FIELDS.contains(&key.as_str())).map(|(k, v)| (k.clone(), v.clone())).collect();
    // The caller's spelling goes on the wire (reasoning models refuse
    // `max_tokens`); the OpenAI adapter then sends only this one.
    if extra.contains_key("max_completion_tokens") {
        kept.insert("max_completion_tokens".into(), cap.into());
    }
    request.extra = serde_json::Value::Object(kept);
    Ok(request)
}

/// A tenant's `/v1/messages` body converts without dropping anything:
/// text, assistant `tool_use` and user `tool_result` (text) blocks only.
pub fn anthropic_text_only(request: &crate::anthropic::AnthropicMessagesRequest) -> bool {
    use serde_json::Value;
    // A `cache_control` block would bill cache writes above the input price.
    let kind = |block: &Value| block.get("cache_control").is_none().then(|| block.get("type").and_then(Value::as_str).map(str::to_owned)).flatten();
    let has = |block: &Value, key: &str| block.get(key).is_some_and(Value::is_string);
    let text_blocks = |value: Option<&Value>| match value {
        None | Some(Value::Null) | Some(Value::String(_)) => true,
        Some(Value::Array(blocks)) => blocks.iter().all(|b| kind(b).as_deref() == Some("text") && has(b, "text")),
        Some(_) => false,
    };
    text_blocks(request.system.as_ref())
        && request.messages.iter().all(|message| match (&message.content, message.role.as_str()) {
            (Value::String(_), "user" | "assistant") => true,
            (Value::Array(blocks), role @ ("user" | "assistant")) => blocks.iter().all(|b| match (kind(b).as_deref(), role) {
                (Some("text"), _) => has(b, "text"),
                (Some("tool_use"), "assistant") => has(b, "id") && has(b, "name"),
                (Some("tool_result"), "user") => has(b, "tool_use_id") && text_blocks(b.get("content")),
                _ => false,
            }),
            _ => false,
        })
}

/// `ok` / `warn` / `stopped` for a tenant at `spent`.
pub fn budget_state(budget: &Budget, spent: f64) -> &'static str {
    if spent >= budget.limit_usd {
        "stopped"
    } else if spent >= budget.warn_usd {
        "warn"
    } else {
        "ok"
    }
}

/// `brainrouter tenant spend [id]` payload.
pub fn spend_report(registry: &Registry, spend: &TenantSpend, only: Option<&str>) -> Result<serde_json::Value> {
    if let Some(id) = only {
        if !registry.tenants.contains_key(id) {
            bail!("unknown tenant {id:?}");
        }
    }
    let rows: Vec<serde_json::Value> = registry
        .tenants
        .iter()
        .filter(|(id, _)| only.is_none_or(|want| want == id.as_str()))
        .map(|(id, tenant)| {
            let spent = spend.spent(id, tenant.budget.window_days);
            serde_json::json!({
                "tenant": id,
                "disabled": tenant.disabled,
                "window_days": tenant.budget.window_days,
                "spent_usd": spent,
                "warn_usd": tenant.budget.warn_usd,
                "limit_usd": tenant.budget.limit_usd,
                "state": budget_state(&tenant.budget, spent),
            })
        })
        .collect();
    Ok(serde_json::json!({ "tenants": rows }))
}

// ── Request scope ───────────────────────────────────────────────────────────

/// The authenticated tenant of the request in flight.
pub struct Scope {
    pub id: String,
    pub chain: Option<Vec<String>>,
    pub provider_keys: BTreeMap<String, String>,
    pub budget: Budget,
    pub spend: Arc<TenantSpend>,
    /// Why the walk refused this request (the handler's HTTP answer).
    pub refused: std::sync::OnceLock<Refusal>,
    /// The latest hop decided was dialed (not refused for budget): its
    /// outcome, not an earlier unaffordable hop, is the answer.
    pub dialed: std::sync::atomic::AtomicBool,
    /// (provider, model) pairs this request has reserved for and dialed.
    pub dialed_hops: std::sync::Mutex<Vec<(String, String)>>,
}

impl Scope {
    /// The refusal the handler answers with, if any.
    pub fn refusal(&self) -> Option<Refusal> {
        self.refused
            .get()
            .copied()
            .filter(|r| *r != Refusal::BudgetExhausted || !self.dialed.load(std::sync::atomic::Ordering::SeqCst))
    }
}

/// Whether this traffic may write `provider`'s shared breaker: untenanted
/// traffic, or a tenant on its own key (a breaker of its own). A tenant's
/// failure on the operator's key stays request-scoped: its cause (its cap,
/// its model, its content) may be its alone.
pub fn writes_shared_breaker(provider: &str) -> bool {
    current().is_none_or(|tenant| tenant.provider_keys.contains_key(provider))
}

tokio::task_local! {
    static TENANT: Arc<Scope>;
}

pub fn current() -> Option<Arc<Scope>> {
    TENANT.try_with(Arc::clone).ok()
}

pub async fn scope<F: std::future::Future>(tenant: Option<Arc<Scope>>, f: F) -> F::Output {
    match tenant {
        Some(tenant) => TENANT.scope(tenant, f).await,
        None => f.await,
    }
}

/// `f` with the current tenant, for work moved onto a spawned task.
pub fn carry<F: std::future::Future>(f: F) -> impl std::future::Future<Output = F::Output> {
    let tenant = current();
    scope(tenant, f)
}

/// The credential reference the current tenant dials `provider` with.
pub fn provider_key(provider: &str) -> Option<String> {
    current().and_then(|tenant| tenant.provider_keys.get(provider).cloned())
}

/// The breaker key for `provider`: a tenant dialing on its own key gets its
/// own breaker, so its spent or refused key never cools the shared one.
/// Provider ids never contain `/`, so this key cannot name a shared breaker.
pub fn health_key(provider: &str) -> String {
    match current() {
        Some(tenant) if tenant.provider_keys.contains_key(provider) => format!("{provider}/tenant:{}", tenant.id),
        _ => provider.to_string(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn spec(limit: f64) -> NewTenant {
        NewTenant { chain: None, provider_keys: BTreeMap::new(), limit_usd: limit, warn_usd: None, window_days: None }
    }

    #[test]
    fn reservations_roll_back_unwritten_and_refund_their_own_day() {
        use std::os::unix::fs::PermissionsExt;
        let roomy = Budget { window_days: 30, warn_usd: 1e9, limit_usd: 1e9 };
        let dir = tempfile::tempdir().unwrap();
        let spend = TenantSpend::load(dir.path().join("tenant_spend.json")).unwrap();
        std::fs::set_permissions(dir.path(), std::fs::Permissions::from_mode(0o500)).unwrap();
        assert_eq!(spend.reserve("acme", 1.0, &roomy).err(), Some(Refusal::Unavailable));
        std::fs::set_permissions(dir.path(), std::fs::Permissions::from_mode(0o700)).unwrap();
        assert!(spend.available());
        assert_eq!(spend.spent("acme", 30), 0.0, "a never-dialed reservation is not billed later");

        let yesterday = Reservation { day: day(1), usd: 2.0 };
        spend.add("acme", 0.5).unwrap();
        bump(&mut spend.ledger.lock().unwrap(), "acme", &yesterday.day, yesterday.usd);
        spend.refund("acme", &yesterday);
        assert_eq!(spend.spent("acme", 1), 0.5, "today's bucket is untouched");
        assert_eq!(spend.spent("acme", 2), 0.5);
        assert_eq!(spend.reserve("acme", 1.0, &Budget { window_days: 1, warn_usd: 0.1, limit_usd: 0.5 }).err(), Some(Refusal::BudgetExhausted));
        let fresh = TenantSpend::in_memory();
        let tight = Budget { window_days: 1, warn_usd: 0.5, limit_usd: 1.0 };
        assert_eq!(fresh.reserve("acme", 2.0, &tight).err(), Some(Refusal::BudgetExhausted), "a prompt past what is left");
        assert!(fresh.reserve("acme", 0.5, &tight).is_ok());
    }

    #[test]
    fn a_bill_replaces_its_reservation_and_a_dirty_ledger_dials_nothing() {
        use std::os::unix::fs::PermissionsExt;
        let roomy = Budget { window_days: 30, warn_usd: 1e9, limit_usd: 1e9 };
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("tenant_spend.json");
        let spend = TenantSpend::load(path.clone()).unwrap();
        let held = spend.reserve("acme", 1.0, &roomy).unwrap();
        spend.settle("acme", 3.0, Some(held), true).unwrap();
        assert_eq!(TenantSpend::load(path).unwrap().spent("acme", 1), 3.0, "one snapshot: the bill, not bill + reservation");

        std::fs::set_permissions(dir.path(), std::fs::Permissions::from_mode(0o500)).unwrap();
        assert!(spend.record("acme", 1.0).is_err());
        let free = spend.reserve("acme", 0.0, &roomy).err();
        std::fs::set_permissions(dir.path(), std::fs::Permissions::from_mode(0o700)).unwrap();
        assert_eq!(free, Some(Refusal::Unavailable), "not even a free hop dials on a dirty ledger");
        assert!(spend.reserve("acme", 0.0, &roomy).is_ok(), "the retry flushes it");
    }

    #[test]
    fn a_bill_lands_in_its_reservation_day() {
        let spend = TenantSpend::in_memory();
        // Reserved yesterday, settled today (across UTC midnight).
        bump(&mut spend.ledger.lock().unwrap(), "acme", &day(1), 10.0);
        spend.settle("acme", 4.0, Some(Reservation { day: day(1), usd: 10.0 }), true).unwrap();
        assert_eq!((spend.spent("acme", 1), spend.spent("acme", 2)), (0.0, 4.0));
    }

    #[test]
    fn an_unsynced_reservation_is_never_billed() {
        let roomy = Budget { window_days: 1, warn_usd: 1e9, limit_usd: 1e9 };
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("tenant_spend.json");
        let spend = TenantSpend::load(path.clone()).unwrap();
        UNSYNCED_DIR.with(|c| c.set(true));
        let refused = spend.reserve("acme", 5.0, &roomy).err();
        let reloaded = TenantSpend::load(path.clone()).unwrap().spent("acme", 1);
        UNSYNCED_DIR.with(|c| c.set(false));
        assert_eq!(refused, Some(Refusal::Unavailable));
        assert_eq!(spend.spent("acme", 1), 0.0, "not dialed, not billed");
        assert_eq!(reloaded, 0.0, "a restart right away never sees the charge");
        assert!(spend.reserve("acme", 0.0, &roomy).is_ok(), "the retry flushes the corrected snapshot");
        assert_eq!(TenantSpend::load(path).unwrap().spent("acme", 1), 0.0);
    }

    #[test]
    fn an_unreported_bill_never_lands_below_its_reservation() {
        let spend = TenantSpend::in_memory();
        let roomy = Budget { window_days: 1, warn_usd: 1e9, limit_usd: 1e9 };
        let held = spend.reserve("acme", 5.0, &roomy).unwrap();
        spend.settle("acme", 1.0, Some(held), false).unwrap();
        assert_eq!(spend.spent("acme", 1), 5.0);
        let held = spend.reserve("acme", 5.0, &roomy).unwrap();
        spend.settle("acme", 9.0, Some(held), false).unwrap();
        assert_eq!(spend.spent("acme", 1), 14.0);
        // Exactly at the limit, even a free hop is refused.
        let at = Budget { window_days: 1, warn_usd: 1.0, limit_usd: 14.0 };
        assert_eq!(spend.reserve("acme", 0.0, &at).err(), Some(Refusal::BudgetExhausted));
    }

    #[test]
    fn a_tenant_request_is_text_one_choice_and_one_cap() {
        let request = |body: serde_json::Value| -> crate::types::ChatCompletionRequest { serde_json::from_value(body).unwrap() };
        let ok = tenant_request(request(serde_json::json!({"model": "m", "messages": [
            {"role": "user", "content": "hi"},
            {"role": "user", "content": [{"type": "text", "text": "hi"}]},
            {"role": "assistant", "content": null, "tool_calls": [], "reasoning_content": "r"}
        ], "tools": [], "models": ["other/x"], "provider": {"order": ["x"]}, "n": 1,
           "stream_options": {"continuous_usage_stats": true}, "max_completion_tokens": 99, "max_tokens": 10})))
        .unwrap();
        assert_eq!(ok.max_tokens, Some(99));
        assert_eq!(ok.extra, serde_json::json!({"tools": [], "max_completion_tokens": 99}), "routing overrides and unknown options are dropped");
        let legacy = tenant_request(request(serde_json::json!({"model": "m", "messages": [], "max_tokens": 10}))).unwrap();
        assert_eq!((legacy.max_tokens, legacy.extra), (Some(10), serde_json::json!({})));
        assert_eq!(tenant_request(request(serde_json::json!({"model": "m", "messages": []}))).unwrap().max_tokens, Some(DEFAULT_MAX_OUTPUT_TOKENS));
        for refused in [
            serde_json::json!({"model": "m", "messages": [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": "x"}}]}]}),
            serde_json::json!({"model": "m", "messages": [{"role": "assistant", "content": null, "audio": {"id": "a"}}]}),
            serde_json::json!({"model": "m", "messages": [], "n": 3}),
            serde_json::json!({"model": "m", "messages": [], "tools": [{"type": "function", "function": {"name": "f"}, "cache_control": {"type": "ephemeral"}}]}),
            serde_json::json!({"model": "m", "messages": [{"role": "user", "content": [{"type": "text", "text": "hi", "cache_control": {"type": "ephemeral"}}]}]}),
        ] {
            assert_eq!(tenant_request(request(refused.clone())).err(), Some(Refusal::UnsupportedContent), "{refused}");
        }
    }

    #[test]
    fn hosted_mode_needs_a_default_chain() {
        let config = |required, chain: &[&str]| crate::config::TenancyConfig {
            required,
            default_chain: chain.iter().map(|s| s.to_string()).collect(),
        };
        assert!(config(true, &[]).validate().is_err());
        assert!(config(true, &["cloud/synthetic/m"]).validate().is_ok());
        assert!(config(false, &[]).validate().is_ok());
    }

    #[test]
    fn a_tenant_anthropic_body_must_convert_losslessly() {
        let body = |value: serde_json::Value| -> crate::anthropic::AnthropicMessagesRequest { serde_json::from_value(value).unwrap() };
        assert!(anthropic_text_only(&body(serde_json::json!({"model": "m", "max_tokens": 9, "system": [{"type": "text", "text": "s"}], "messages": [
            {"role": "user", "content": "hi"},
            {"role": "assistant", "content": [{"type": "text", "text": "t"}, {"type": "tool_use", "id": "i", "name": "n", "input": {}}]},
            {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "i", "content": [{"type": "text", "text": "r"}]}]}
        ]}))));
        let image = serde_json::json!({"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": "x"}});
        for messages in [
            serde_json::json!([{"role": "user", "content": [{"type": "text", "text": "hi"}, image]}]),
            serde_json::json!([{"role": "user", "content": [{"type": "tool_result", "tool_use_id": "i", "content": [image]}]}]),
            serde_json::json!([{"role": "assistant", "content": [{"type": "thinking", "thinking": "x"}]}]),
            serde_json::json!([{"role": "user", "content": [{"type": "tool_use", "id": "i", "name": "n"}]}]),
            serde_json::json!([{"role": "user", "content": [{"type": "text", "text": "hi", "cache_control": {"type": "ephemeral"}}]}]),
        ] {
            assert!(!anthropic_text_only(&body(serde_json::json!({"model": "m", "max_tokens": 9, "messages": messages}))), "{messages}");
        }
        assert!(!anthropic_text_only(&body(serde_json::json!({"model": "m", "max_tokens": 9, "messages": [], "system": [image]}))));
    }

    #[test]
    fn one_daemon_writes_a_ledger() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("tenant_spend.json");
        let first = TenantSpend::load_or_unavailable(path.clone());
        assert!(first.available());
        assert!(!TenantSpend::load_or_unavailable(path.clone()).available(), "a second writer is refused");
        drop(first);
        assert!(TenantSpend::load_or_unavailable(path).available());
    }

    #[test]
    fn add_rotate_disable_round_trip() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join(REGISTRY_FILE);
        let key = add(&path, "acme", spec(10.0)).unwrap();
        assert!(key.starts_with("brt_") && key.len() == 4 + 64);
        assert!(add(&path, "acme", spec(10.0)).is_err(), "ids are unique");
        let registry = load_registry(&path).unwrap();
        assert!(!std::fs::read_to_string(&path).unwrap().contains(&key), "only the hash is stored");
        assert_eq!(registry.tenants["acme"].budget, Budget { window_days: 30, warn_usd: 8.0, limit_usd: 10.0 });
        let bearer = format!("Bearer {key}");
        assert!(authenticate(&registry, "acme", Some(&bearer)).is_ok());
        assert_eq!(authenticate(&registry, "acme", Some("Bearer brt_wrong")), Err(Refusal::Unauthorized));
        assert_eq!(authenticate(&registry, "acme", None), Err(Refusal::Unauthorized));
        assert_eq!(authenticate(&registry, "nobody", Some(&bearer)), Err(Refusal::Unauthorized));

        let rotated = rotate(&path, "acme").unwrap();
        let registry = load_registry(&path).unwrap();
        assert_eq!(authenticate(&registry, "acme", Some(&bearer)), Err(Refusal::Unauthorized), "old key dead");
        assert!(authenticate(&registry, "acme", Some(&format!("Bearer {rotated}"))).is_ok());

        set_disabled(&path, "acme", true).unwrap();
        let registry = load_registry(&path).unwrap();
        assert_eq!(authenticate(&registry, "acme", Some(&format!("Bearer {rotated}"))), Err(Refusal::Disabled));
        assert!(rotate(&path, "ghost").is_err());
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            assert_eq!(std::fs::metadata(&path).unwrap().permissions().mode() & 0o777, 0o600);
        }
    }

    #[test]
    fn add_validates_its_inputs() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join(REGISTRY_FILE);
        assert!(add(&path, "Bad Id", spec(1.0)).is_err());
        assert!(add(&path, "a", spec(f64::NAN)).is_err());
        assert!(add(&path, "a", NewTenant { warn_usd: Some(2.0), ..spec(1.0) }).is_err());
        assert!(add(&path, "a", NewTenant { chain: Some(vec!["local".into()]), ..spec(1.0) }).is_err());
        assert!(add(&path, "a", NewTenant { chain: Some(vec![]), ..spec(1.0) }).is_err());
        let relative = BTreeMap::from([("deep".to_string(), "file:key.txt".to_string())]);
        assert!(add(&path, "a", NewTenant { provider_keys: relative, ..spec(1.0) }).is_err());
        assert!(!path.exists(), "nothing was written");
    }

    #[test]
    fn spend_is_a_rolling_window_per_tenant() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join(SPEND_FILE);
        let spend = TenantSpend::load(path.clone()).unwrap();
        spend.record("a", 1.5).unwrap();
        spend.record("a", 0.5).unwrap();
        spend.record("b", 9.0).unwrap();
        spend.record("a", -3.0).unwrap();
        // An old bucket outside a 7-day window but inside 30 days.
        spend.ledger.lock().unwrap().tenants.get_mut("a").unwrap().insert(day(10), 4.0);
        assert_eq!(spend.spent("a", 7), 2.0);
        assert_eq!(spend.spent("a", 30), 6.0);
        assert_eq!(spend.spent("b", 1), 9.0);
        assert_eq!(spend.spent("c", 30), 0.0);
        let reloaded = TenantSpend::load(path).unwrap();
        assert_eq!(reloaded.spent("a", 7), 2.0, "persisted");
        let budget = Budget { window_days: 7, warn_usd: 1.0, limit_usd: 2.0 };
        assert_eq!(budget_state(&budget, 0.5), "ok");
        assert_eq!(budget_state(&budget, 1.0), "warn");
        assert_eq!(budget_state(&budget, 2.0), "stopped");
    }

    #[test]
    fn concurrent_accruals_all_reach_the_file() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join(SPEND_FILE);
        let spend = Arc::new(TenantSpend::load(path.clone()).unwrap());
        let threads: Vec<_> = (0..8)
            .map(|t| {
                let spend = Arc::clone(&spend);
                std::thread::spawn(move || {
                    for _ in 0..40 {
                        spend.record(if t % 2 == 0 { "a" } else { "b" }, 0.25).unwrap();
                    }
                })
            })
            .collect();
        threads.into_iter().for_each(|t| t.join().unwrap());
        let reloaded = TenantSpend::load(path).unwrap();
        assert_eq!((reloaded.spent("a", 1), reloaded.spent("b", 1)), (40.0, 40.0), "no snapshot rolled spend back");
    }

    #[test]
    fn an_unreadable_ledger_refuses_tenants_and_is_never_overwritten() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join(SPEND_FILE);
        std::fs::write(&path, "{not json").unwrap();
        let spend = TenantSpend::load_or_unavailable(path.clone());
        assert!(!spend.available());
        spend.record("a", 1.0).unwrap();
        assert_eq!(std::fs::read_to_string(&path).unwrap(), "{not json");
        assert!(TenantSpend::load_or_unavailable(dir.path().join("absent.json")).available());
    }

    #[test]
    fn a_failed_write_refuses_tenants_until_the_ledger_is_on_disk() {
        use std::os::unix::fs::PermissionsExt;
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join(SPEND_FILE);
        let spend = TenantSpend::load(path.clone()).unwrap();
        spend.record("a", 1.0).unwrap();
        std::fs::set_permissions(dir.path(), std::fs::Permissions::from_mode(0o500)).unwrap();
        assert!(spend.record("a", 2.0).is_err());
        assert!(!spend.available(), "disk is behind memory: refuse");
        std::fs::set_permissions(dir.path(), std::fs::Permissions::from_mode(0o700)).unwrap();
        assert!(spend.available(), "the pending snapshot is flushed on the next admission");
        assert_eq!(TenantSpend::load(path).unwrap().spent("a", 1), 3.0);
    }

    #[tokio::test]
    async fn byo_keys_get_their_own_breaker_and_credential() {
        let tenant = Arc::new(Scope {
            id: "acme".into(),
            chain: None,
            provider_keys: BTreeMap::from([("deep".to_string(), "env:ACME_DEEP".to_string())]),
            budget: Budget { window_days: 1, warn_usd: 1.0, limit_usd: 1.0 },
            spend: Arc::new(TenantSpend::in_memory()),
            refused: Default::default(),
        dialed: Default::default(),
        dialed_hops: Default::default(),
        });
        assert_eq!(health_key("deep"), "deep");
        scope(Some(tenant), async {
            assert_eq!(health_key("deep"), "deep/tenant:acme");
            assert_eq!(health_key("syn"), "syn", "shared key, shared breaker");
            assert_eq!(provider_key("deep").as_deref(), Some("env:ACME_DEEP"));
            let spawned = tokio::spawn(carry(async { provider_key("deep") })).await.unwrap();
            assert_eq!(spawned.as_deref(), Some("env:ACME_DEEP"), "carried onto a spawned task");
        })
        .await;
    }
}
