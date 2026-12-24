//! Request router — role cards, the decision slot, and the v1 selector engine.
//!
//! v2 L3 (design `docs/design/v2-streamlining.L3.md`): every proxied request
//! resolves through ONE grammar.
//!
//!   1. Role: the `x-brainrouter-role` header (default `main`); the `subs`
//!      selector NAMES the subagent role and overrides the header.
//!   2. Cards: a non-explicit selector consults the role card
//!      (project scope > global > default `auto`). Explicit selectors
//!      (`local`/`cloud`/`cloud/<id>`/bare-id) bypass cards and are NEVER
//!      policy-clamped — explicit = owner intent.
//!   3. The card assignment compiles through the SAME selector path: `auto`
//!      runs the decision slot (features → {route, tier} with guardrail
//!      clamps, then a candidate pool + chain), every other selector routes
//!      through the v1 route for that selector.
//!   4. Pinned-card strictness = v1 semantics PER SELECTOR: bare-key cards
//!      are direct picks (strict, no fallback, the error surfaces); `local`
//!      cards keep the managed one-`fallback_model`-retry hop;
//!      `cloud`/`cloud/<id>` cards keep the managed local-fallback hop EXCEPT
//!      for role `review`, where v1's role-specific strict rule (failure
//!      surfaces → the review loop escalates) is preserved. Chain fallback
//!      across pool candidates exists ONLY on the `auto` path, on
//!      connect/response-headline failure — never mid-stream.
//!
//! On success the resulting stream is wrapped in `TimeoutStream` so a stalled
//! provider surfaces as an error instead of hanging the client. KeepaliveStream
//! is applied in server.rs where the wire format (OpenAI/Anthropic) is known.

use crate::{
    classifier::BudgetTier,
    config::NudgeBudgets,
    decision::{DecisionSlot, RequestFeatures, Route as SlotRoute, Tier as SlotTier},
    health::HealthTracker,
    inference_state::{InferenceTracker, Phase},
    prompt_rewriter,
    provider::{openai::OpenAiProvider, Provider, ProviderResponse},
    roles::{parse_selector, project_root_of, Role, RoleCardStore, Selector},
    routing_events::{CompletedStreamMeasurement, RouteEvent, RoutingEvents, Stage},
    serving_identity::{ServingIdentity, ServingIdentityRegistry},
    stream::TimeoutStream,
    types::{ChatCompletionRequest, ChatMessage},
};
use anyhow::{anyhow, Context, Result};
use futures_util::{stream as fstream, StreamExt};
use serde::Serialize;
use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, AtomicU8, Ordering};
use std::{sync::Arc, time::{Duration, Instant}};
use tokio::sync::Mutex;
use tracing::{debug, info, warn};

use crate::server::ScopeClock;

/// Maximum time to wait for the first SSE byte from a provider.
/// Long prompts (37k+ tokens) can spend 7+ minutes in prefill at ~85 tok/s;
/// this must comfortably exceed that worst case.
const TTFT_TIMEOUT: Duration = Duration::from_secs(600);

/// Maximum silence between consecutive SSE chunks once generation has started.
/// 180 s is generous but still catches genuinely hung connections.
const STREAM_STALL_TIMEOUT: Duration = Duration::from_secs(180);
/// Local llama-swap health-tracker key (v1 breaker semantics preserved).
const LLAMA_SWAP_KEY: &str = "llama-swap";
/// Requests above this approximate token count get the known-ctx pool ranking
/// (L3 "pool-by-ctx applies … for large requests"). Below it every candidate
/// is presumed to fit and the configured order stands.
const LARGE_REQUEST_TOKENS: u64 = 4096;

/// The additive event record of the decision slot for one request (L3:
/// `decision {route, tier, confidence}` + `rationale` + `decision_fallback`).
/// A cloud reviewer route could not be served and local fallback was off.
/// Typed so the review loop can tell an open breaker (the primary was skipped,
/// never dialed) from other failures without re-parsing the message.
#[derive(Debug)]
pub struct CloudReviewerUnavailable {
    pub provider: String,
    pub reason: String,
    pub circuit_open: bool,
    /// The provider failed in a way a later attempt may not repeat: a dropped
    /// connection or stream, or a retryable HTTP status. The reason text is
    /// prose, so the review loop's retry decision reads this instead.
    pub transient: bool,
    /// The provider answered HTTP 429.
    pub rate_limited: bool,
}

impl std::fmt::Display for CloudReviewerUnavailable {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "cloud reviewer route: provider `{}` unavailable ({}); local fallback is disabled",
            self.provider, self.reason
        )
    }
}

impl std::error::Error for CloudReviewerUnavailable {}

/// Proxy cloud chat failed on the requested target and every
/// `cloud.fallback_chain` member, and `cloud.local_fallback` is off. The
/// proxy answers 429 (a hop was rate limited) or 503 with `Retry-After`.
#[derive(Debug)]
pub struct CloudChatExhausted {
    /// `(provider, reason)` per failed hop, in walk order.
    pub hops: Vec<(String, String)>,
    pub rate_limited: bool,
    pub retry_after_secs: u64,
}

impl std::fmt::Display for CloudChatExhausted {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "every cloud route failed (local fallback is off for cloud chat):")?;
        for (i, (provider, reason)) in self.hops.iter().enumerate() {
            let sep = if i == 0 { " " } else { "; " };
            write!(f, "{sep}`{provider}`: {reason}")?;
        }
        write!(f, "; retry after {} s", self.retry_after_secs)
    }
}

impl std::error::Error for CloudChatExhausted {}

#[derive(Debug, Clone, Serialize)]
pub struct SlotEvent {
    pub decision: DecisionEvent,
    pub rationale: String,
    pub decision_fallback: Option<&'static str>,
}

#[derive(Debug, Clone, Serialize)]
pub struct DecisionEvent {
    pub route: &'static str,
    pub tier: &'static str,
    pub confidence: f64,
}

/// Summary of what actually happened during a route call.
/// Returned alongside the response so callers (e.g. review loop) can
/// record which model handled the request.
pub struct RouteInfo {
    /// "cloud" or "local" — the Bonsai classification (kept verbatim for
    /// v1 consumers).
    pub bonsai_decision: &'static str,
    /// The backend that served the response, or None on error.
    pub effective_provider: Option<String>,
    /// Model actually used. For Manifest routes this is extracted from the first SSE
    /// response chunk (e.g. "claude-3-7-sonnet-20250219"); falls back to empty string
    /// if the chunk cannot be parsed. For llama-swap this is the model key.
    pub model_key: String,
    /// Failed hops in the fallback chain (e.g. Manifest down → local).
    /// The dashboard emits one RouteEvent per entry so multi-hop routes
    /// render as a hop chain instead of a single collapsed card.
    pub failed_attempts: Vec<FailedAttempt>,
    /// v2 L6: the provider registry id that served the route (additive event
    /// field; `effective_provider` keeps v1 spellings).
    pub provider: Option<String>,
    /// v2 L6: the LAN hop for a non-loopback provider.
    pub hop: Option<crate::routing_events::HopInfo>,
    /// v2 L6: the budget guard's verdict for this request (pre-dispatch
    /// badge; the stream wrapper backfills it post-accrual).
    pub budget: Option<crate::routing_events::BudgetEvent>,
    /// v2 L6: post-response provider metering (budget accrual + breaker on
    /// mid-stream death). Wrapped after the route event is emitted so the
    /// event id can be backfilled.
    pub meter: Option<MeterPlan>,
}

/// Everything the response stream needs to meter one provider attempt.
#[derive(Clone)]
pub struct MeterPlan {
    pub provider_id: String,
    /// The breaker this attempt reports to (a tenant's own for its BYO key).
    pub health_id: String,
    /// The tenant whose spend this attempt accrues, and the prompt
    /// reservation its bill replaces.
    pub tenant: Option<(Arc<crate::tenants::TenantSpend>, String, Arc<std::sync::Mutex<Option<crate::tenants::Reservation>>>)>,
    /// Dialed on the tenant's own key: not the operator's provider spend.
    pub byo: bool,
    pub price: Option<crate::providers::Price>,
    pub request_bytes: usize,
    pub budget_mode: crate::providers::BudgetMode,
    pub monthly_budget_usd: Option<f64>,
}

/// One failed hop in a fallback chain.
#[derive(Clone)]
pub struct FailedAttempt {
    pub stage: Stage,
    pub provider: String,
    pub model_key: String,
    pub error: String,
    /// v2 L6: the LAN hop of the failed provider attempt, when any.
    pub hop: Option<crate::routing_events::HopInfo>,
}

impl RouteInfo {
    /// Human-readable description for the dashboard / session review_model field.
    pub fn display(&self) -> String {
        match self.effective_provider.as_deref() {
            Some("manifest") => {
                let model = if self.model_key.is_empty() { "auto" } else { &self.model_key };
                format!("{} → manifest ({})", self.bonsai_decision, model)
            }
            Some("llama-swap") => format!("{} → llama-swap ({})", self.bonsai_decision, self.model_key),
            Some(other) => {
                if self.model_key.is_empty() {
                    format!("{} → {}", self.bonsai_decision, other)
                } else {
                    format!("{} → {} ({})", self.bonsai_decision, other, self.model_key)
                }
            }
            None => format!("{} → error", self.bonsai_decision),
        }
    }
}

/// Inputs of one resolved route (everything the dispatch and events need).
struct Resolution {
    /// The header role (the event label; `subs` overrides to `subagent`).
    role: Role,
    /// The selector the request will compile through (card assignment for
    /// managed selectors; the request selector for explicit ones).
    target: Selector,
    /// Canonical project scope (the peer-cwd git root), when resolvable.
    project: Option<String>,
    /// True when the REQUEST selector was `subs` (names the subagent role and
    /// keeps the v1 subs-pool behavior: the pool is `subs_model`).
    /// Read in `route_resolved`'s Auto arm; the explicit-bypass bookkeeping
    /// lives in `target` (the request selector itself).
    via_subs: bool,
    /// True only on the PROXY path with role=review (card cloud selector +
    /// review role ⇒ the pinned v1 role-specific strict rule). Review-loop
    /// calls carry the strictness in `allow_local_fallback` (v1 H3) and must
    /// not be double-strict.
    proxy_review_strict: bool,
    /// Proxy traffic: a cloud selector walks `cloud.fallback_chain` and obeys
    /// `cloud.local_fallback`. Review-loop calls carry their own chain.
    cloud_chat_chain: bool,
    /// The caller tagged this request `review` (even when `subs` set the
    /// role), or it is a review-loop call: the triage route never serves it.
    review_tagged: bool,
    /// A review `fallback_chain` member: its cloud selector resolves as a
    /// strict chain hop at dispatch, never as a passthrough id.
    chain_hop: bool,
}

tokio::task_local! {
    /// Set while a review-tagged request is routed, so every hop planned for
    /// it (primary, cloud chain, stand-in walk) skips the triage model.
    static REVIEW_TRAFFIC: ();
}

fn review_traffic() -> bool {
    REVIEW_TRAFFIC.try_with(|_| ()).is_ok()
}

/// v2 L6: one outbound adapter (wire family + resolved credential).
#[derive(Clone)]
enum ProviderAdapter {
    OpenAi(Arc<OpenAiProvider>),
    Anthropic(Arc<crate::provider::anthropic::AnthropicProvider>),
}

impl ProviderAdapter {
    async fn chat(
        &self,
        request: ChatCompletionRequest,
        forwarded_role: Option<&str>,
    ) -> Result<ProviderResponse, crate::provider::ProviderError> {
        match self {
            Self::OpenAi(provider) => {
                provider.chat_completion_with_role(request, forwarded_role).await
            }
            Self::Anthropic(provider) => {
                provider
                    .chat_completion_with_role(request, forwarded_role)
                    .await
            }
        }
    }
}

struct CachedAdapter {
    /// Hash of (kind, base_url, credential) — rebuild on rotation/rebind.
    fingerprint: String,
    adapter: ProviderAdapter,
}

fn fingerprint_of(record: &crate::providers::ProviderRecord, secret: Option<&str>) -> String {
    use std::hash::{Hash, Hasher};
    let mut hasher = std::collections::hash_map::DefaultHasher::new();
    record.kind.as_str().hash(&mut hasher);
    record.base_url.hash(&mut hasher);
    secret.hash(&mut hasher);
    format!("{:016x}", hasher.finish())
}

/// v2 L6: the additive hop descriptor for a provider route (absent for
/// loopback base_urls — the spec's `hop {host, endpoint}`).
fn hop_of(
    base_url: &str,
    kind: crate::providers::ProviderKind,
) -> Option<crate::routing_events::HopInfo> {
    let parsed = reqwest::Url::parse(base_url).ok()?;
    let host = parsed.host_str()?.to_string();
    let loopback = host == "localhost"
        || host == "::1"
        || host
            .parse::<std::net::IpAddr>()
            .map(|ip| ip.is_loopback())
            .unwrap_or(false);
    if loopback {
        return None;
    }
    // The concrete upstream endpoint (not just the base URL) so the Sankey
    // hop names the wire path the request actually used.
    let suffix = match kind {
        crate::providers::ProviderKind::Anthropic => "/messages",
        _ => "/chat/completions",
    };
    Some(crate::routing_events::HopInfo {
        host,
        endpoint: format!("{}{suffix}", base_url.trim_end_matches('/')),
    })
}

tokio::task_local! {
    /// The UDS request's grace clock (`None` for TCP/Router-level callers,
    /// whose grace window starts at the request itself).
    static REQUEST_SCOPE_CLOCK: Option<Arc<ScopeClock>>;
    /// v2 L4: the in-flight row registered by the server at request arrival.
    /// `try_local_once` threads it into `ensure_with_cancel`, so a routed
    /// wait (queue position / load) is abortable from the in-flight row.
    /// Direct `POST /api/engines/ensure` calls carry `None` — their client
    /// owns the request, and a client disconnect drops the future instead.
    static REQUEST_CANCEL: Option<Arc<crate::inflight::InflightHandle>>;
}

/// Run a routing future with the request's in-flight row in scope (server
/// entry points). Without it, routing is exactly v1.
pub async fn with_request_cancel<F: std::future::Future>(
    handle: Option<Arc<crate::inflight::InflightHandle>>,
    f: F,
) -> F::Output {
    REQUEST_CANCEL.scope(handle, f).await
}

fn current_request_cancel() -> Option<Arc<crate::inflight::InflightHandle>> {
    REQUEST_CANCEL.try_with(|h| h.clone()).ok().flatten()
}

/// What a proxied request resolved to, as far as its response headers care.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RouteSignal {
    /// Not resolved yet.
    Pending,
    /// A cloud walk with no local hop after it, ending by this deadline:
    /// the handler holds headers until then, so exhaustion is a real status.
    CloudWalk(tokio::time::Instant),
    /// Anything else (local, auto, a cloud route that may still go local).
    Other,
}

tokio::task_local! {
    /// Set by the HTTP handlers; see [`RouteSignal`].
    static ROUTE_SIGNAL: tokio::sync::watch::Sender<RouteSignal>;
}

/// Run `f` with a [`RouteSignal`] publisher.
pub async fn with_route_signal<F: std::future::Future>(
    tx: tokio::sync::watch::Sender<RouteSignal>,
    f: F,
) -> F::Output {
    ROUTE_SIGNAL.scope(tx, f).await
}

fn publish_route_signal(signal: RouteSignal) {
    let _ = ROUTE_SIGNAL.try_with(|tx| tx.send_replace(signal));
}

/// What one cloud-chat hop has heard from its upstream so far.
#[derive(Default)]
struct HopState {
    /// A success response's headers arrived (only the first frame is pending).
    headers: std::sync::atomic::AtomicBool,
    /// A non-success status arrived (its error body may still be in flight).
    status: std::sync::atomic::AtomicU16,
    retry: std::sync::Mutex<Option<HopRetry>>,
    /// The connection was never established: nothing was transmitted.
    unsent: std::sync::atomic::AtomicBool,
}

#[derive(Clone, Copy)]
enum HopRetry {
    Dispatched(Option<Instant>),
    BreakerSkipped,
}

impl HopState {
    fn retry(&self) -> Option<HopRetry> {
        *self.retry.lock().unwrap()
    }
}

tokio::task_local! {
    /// Scoped to one cloud-chat hop; see [`HopState`].
    static HOP_STATE: Arc<HopState>;
}

fn note_hop_headers() {
    let _ = HOP_STATE.try_with(|hop| hop.headers.store(true, std::sync::atomic::Ordering::SeqCst));
}

/// Called by the provider adapters on a non-success status, before they read
/// its error body, so a hop cut mid-read still knows it was rate limited.
/// Record a send failure on the current hop; a failed connect sent nothing.
pub(crate) fn note_send_error(error: reqwest::Error) -> reqwest::Error {
    if error.is_connect() {
        let _ = HOP_STATE.try_with(|hop| hop.unsent.store(true, std::sync::atomic::Ordering::SeqCst));
    }
    error
}

pub(crate) fn note_hop_status(status: u16, retry_at: Option<Instant>) {
    let _ = HOP_STATE.try_with(|hop| {
        hop.status.store(status, std::sync::atomic::Ordering::SeqCst);
        if let Some(HopRetry::Dispatched(hint)) = hop.retry.lock().unwrap().as_mut() {
            *hint = retry_at;
        }
    });
}

fn note_retry_eligible(retry: HopRetry) {
    let _ = HOP_STATE.try_with(|hop| *hop.retry.lock().unwrap() = Some(retry));
}

/// Provider label for events: the residency source, not a generic "native".
fn resident_provider_name(source: crate::residency::ResidentSource) -> &'static str {
    use crate::residency::ResidentSource;
    match source {
        ResidentSource::Native => "native",
        ResidentSource::Container => "container",
        ResidentSource::External => "external",
        ResidentSource::Shim => "llama-swap",
    }
}

pub struct Router {
    slot: Arc<DecisionSlot>,
    cards: Arc<RoleCardStore>,
    /// v2 L6: the provider registry replaces the hardcoded Manifest backend.
    providers: Arc<crate::providers::ProviderStore>,
    /// Credential vault (provider keys resolve per dispatch — rotation is
    /// immediate).
    credentials: Arc<crate::credentials::CredentialStore>,
    /// Monthly per-provider budget guard.
    budget: Arc<crate::provider_budget::ProviderBudget>,
    /// Cached outbound adapters keyed by provider id (rebuilt when the
    /// resolved credential changes).
    provider_adapters: Mutex<HashMap<String, CachedAdapter>>,
    llama_swap: Arc<OpenAiProvider>,
    fallback_model: String,
    /// Model keys known to belong to llama-swap. Requests for these bypass the slot.
    local_models: Vec<String>,
    /// Subs-pool model key — the `auto`-path compatibility seed for the
    /// subagent pool (v1 `llama_swap.subs_model`; the card assignment wins).
    subs_model: Option<String>,
    health: Arc<HealthTracker>,
    routing_events: Arc<RoutingEvents>,
    /// Last project-scope resolution latency (ms): 0 = instant (resolved on
    /// the first probe — the normal case). Diagnostics for the peer-cwd
    /// scope race; exposed on `/api/decision`.
    scope_lookup_ms: std::sync::atomic::AtomicU64,
    /// Optional custom system prompt for local routing mode.
    local_system_prompt: Option<String>,
    /// Dashboard inference progress tracker.
    pub inference_tracker: Arc<InferenceTracker>,
    /// Reasoning budgets per tier (nudge). Injected as
    /// `reasoning_budget_tokens` on slot-routed local requests when nudge is on.
    nudge_budgets: NudgeBudgets,
    /// Runtime nudge master switch (shared with dashboard).
    nudge_enabled: Arc<AtomicBool>,
    /// Runtime nudge tier override: 0 = auto (slot), 1 = light, 2 = deep.
    nudge_tier: Arc<AtomicU8>,
    /// llama-swap model key that runs the nudge fork (chain seed when the
    /// nudge switch is on — v1 `Classifier::default_local_model` parity).
    nudge_model_key: Option<String>,
    /// llama-swap key for the `fast` decision tier (see `SwapConfig::tiny_model`).
    tiny_model: Option<String>,
    /// (v2 L3 Step 9 I4: the per-request grace clock travels as a tokio
    /// task-local — the Router is shared by every connection, and a slot
    /// on it let a concurrent request clear/overwrite the window of the
    /// request being resolved.)
    /// Runtime prompt-rewrite toggle. When off, local routes forward the
    /// incoming messages untouched (no system-prompt rewrite).
    prompt_rewrite: Arc<AtomicBool>,
    /// llama-swap's own config file, when known — the `parameters.ctx` source
    /// for pool ranking (L3: "known-ctx pool ranking via llama-swap config").
    llama_swap_config_path: Option<std::path::PathBuf>,
    /// Optional in-memory registry of running OpenAI-compatible Server-Mode
    /// backends. `None` preserves the pre-Feature-B llama-swap-only path.
    serving_identities: Option<Arc<ServingIdentityRegistry>>,
    serving_providers: Mutex<HashMap<String, Arc<OpenAiProvider>>>,
    /// v2 L4: the swap supervisor. `None` preserves the v1 llama-swap path
    /// byte-identically (integration tests and shim-only deployments).
    swap: Option<Arc<crate::swap_scheduler::SwapScheduler>>,
    /// Direct providers for native/external residents (outside the shim).
    native_providers: Mutex<HashMap<String, Arc<OpenAiProvider>>>,
    /// v2 L7: which engine serves local traffic. `Shim` = the untouched v1
    /// llama-swap path; `Native` = every local key resolves through the swap
    /// supervisor (no `:8081` dialer).
    swap_mode: crate::config::SwapMode,
    /// v2 L5: the Active-Consumer Set. In-process streams (the review loop)
    /// never create proxy in-flight rows, so the router enters/leaves the
    /// span around its own response stream.
    active_consumers: Option<Arc<crate::active_consumers::ActiveConsumers>>,
    /// `cloud:` failover policy for proxy chat on cloud selectors.
    cloud_chat: crate::config::CloudChatConfig,
}

pub struct RouterArgs {
    pub slot: Arc<DecisionSlot>,
    pub cards: Arc<RoleCardStore>,
    /// v2 L6 provider registry (cloud/LAN endpoints; `cloud_available` is
    /// derived from it — the v1 manifest-only availability flag is gone).
    pub providers: Arc<crate::providers::ProviderStore>,
    pub credentials: Arc<crate::credentials::CredentialStore>,
    pub budget: Arc<crate::provider_budget::ProviderBudget>,
    pub llama_swap: Arc<OpenAiProvider>,
    pub fallback_model: String,
    /// Model keys known to belong to llama-swap. See `LlamaSwapConfig::local_models`.
    pub local_models: Vec<String>,
    /// Subs-pool model key. See `LlamaSwapConfig::subs_model`.
    pub subs_model: Option<String>,
    pub health: Arc<HealthTracker>,
    pub routing_events: Arc<RoutingEvents>,
    pub local_system_prompt: Option<String>,
    pub inference_tracker: Arc<InferenceTracker>,
    pub nudge_budgets: NudgeBudgets,
    pub nudge_enabled: Arc<AtomicBool>,
    pub nudge_tier: Arc<AtomicU8>,
    pub nudge_model_key: Option<String>,
    pub tiny_model: Option<String>,
    pub prompt_rewrite: Arc<AtomicBool>,
    pub llama_swap_config_path: Option<std::path::PathBuf>,
    pub serving_identities: Option<Arc<ServingIdentityRegistry>>,
}

impl Router {
    pub fn new(args: RouterArgs) -> Self {
        Self {
            slot: args.slot,
            cards: args.cards,
            providers: args.providers,
            credentials: args.credentials,
            budget: args.budget,
            provider_adapters: Mutex::new(HashMap::new()),
            llama_swap: args.llama_swap,
            fallback_model: args.fallback_model,
            local_models: args.local_models,
            subs_model: args.subs_model,
            health: args.health,
            routing_events: args.routing_events,
            scope_lookup_ms: std::sync::atomic::AtomicU64::new(0),
            local_system_prompt: args.local_system_prompt,
            inference_tracker: args.inference_tracker,
            nudge_budgets: args.nudge_budgets,
            nudge_enabled: args.nudge_enabled,
            nudge_tier: args.nudge_tier,
            nudge_model_key: args.nudge_model_key,
            tiny_model: args.tiny_model,
            prompt_rewrite: args.prompt_rewrite,
            llama_swap_config_path: args.llama_swap_config_path,
            serving_identities: args.serving_identities,
            serving_providers: Mutex::new(HashMap::new()),
            swap: None,
            native_providers: Mutex::new(HashMap::new()),
            swap_mode: crate::config::SwapMode::Shim,
            active_consumers: None,
            cloud_chat: crate::config::CloudChatConfig::default(),
        }
    }

    /// Install the `cloud:` failover policy for proxy chat.
    /// The explicit opt-in triage route: `cloud/triage` maps to
    /// `cloud.triage_model` for non-review callers. A review (the review
    /// loop, its chain, or a request tagged `review`) is refused before
    /// dispatch when it names the triage route or resolves to the triage
    /// model, so it can never approve a merge or downgrade a review.
    fn triage_route(&self, request: &ChatCompletionRequest, mut resolution: Resolution) -> Result<Resolution> {
        let review = review_traffic();
        let refused = || anyhow!("the triage route ({}) never serves reviews", crate::config::TRIAGE_SELECTOR);
        if resolution.target == parse_selector(crate::config::TRIAGE_SELECTOR) {
            if review {
                return Err(refused());
            }
            let Some(model) = self.cloud_chat.triage_model.as_deref() else {
                return Err(anyhow!("{} is not configured (cloud.triage_model)", crate::config::TRIAGE_SELECTOR));
            };
            if self.triage_identity().is_none() {
                return Err(anyhow!("{}: the provider of {model} is not enabled", crate::config::TRIAGE_SELECTOR));
            }
            resolution.target = parse_selector(model);
            return Ok(resolution);
        }
        if !review {
            return Ok(resolution);
        }
        let requested = match &resolution.target {
            Selector::Cloud => None,
            Selector::CloudId(id) => Some(id.clone()),
            _ => return Ok(resolution),
        };
        let records = self.providers.snapshot();
        let query = self.pool_query(request, None);
        let Some(triage) = self.triage_identity() else { return Ok(resolution) };
        let same = match crate::providers::resolve_cloud_target(&records, requested.as_deref(), &query) {
            Ok(target) => canonical_target(&records, &target) == triage,
            // Unresolvable: the dispatch fails anyway; refuse the spelled-out model.
            Err(_) => requested.is_some_and(|id| self.cloud_chat.is_triage(&format!("cloud/{id}"))),
        };
        if same {
            return Err(refused());
        }
        Ok(resolution)
    }

    pub fn install_cloud_chat(&mut self, cloud_chat: crate::config::CloudChatConfig) {
        self.cloud_chat = cloud_chat;
    }

    /// v2 L4: install the swap supervisor. Without it every local route is
    /// the untouched v1 path.
    pub fn install_swap(&mut self, swap: Arc<crate::swap_scheduler::SwapScheduler>) {
        self.swap = Some(swap);
    }

    pub fn swap(&self) -> Option<&Arc<crate::swap_scheduler::SwapScheduler>> {
        self.swap.as_ref()
    }

    /// v2 L7: pin the serving mode. `Native` retires the shim dialer: the
    /// supervisor owns every local key.
    pub fn install_swap_mode(&mut self, mode: crate::config::SwapMode) {
        self.swap_mode = mode;
    }

    pub fn swap_mode(&self) -> crate::config::SwapMode {
        self.swap_mode
    }

    /// v2 L5: install the Active-Consumer Set (in-process stream protection).
    pub fn install_active_consumers(
        &mut self,
        consumers: Arc<crate::active_consumers::ActiveConsumers>,
    ) {
        self.active_consumers = Some(consumers);
    }

    pub fn cards(&self) -> &Arc<RoleCardStore> {
        &self.cards
    }

    /// Test/bench construction: swap the card store (integration tests seed
    /// project-scope cards directly).
    pub fn with_cards(mut self, cards: Arc<RoleCardStore>) -> Self {
        self.cards = cards;
        self
    }

    pub fn slot(&self) -> &Arc<DecisionSlot> {
        &self.slot
    }

    /// Catalog discovery is metadata-only; never invokes inference or starts a model.
    pub async fn model_catalog(&self) -> serde_json::Value {
        let local = self.local_model_keys().await;
        let cloud_available = self.providers.cloud_available();
        // P5 Part A: grouped entries for the per-role card pickers. Additive —
        // `local`/`cloud` above stay byte-identical for existing consumers.
        let mut cloud_entries: Vec<serde_json::Value> = Vec::new();
        let cloud = if cloud_available {
            let mut models: Vec<String> = Vec::new();
            for provider in self
                .providers
                .snapshot()
                .into_iter()
                .filter(|p| p.enabled && !p.lan_peer)
            {
                // Registry entries are the curated menu; OpenAI-compatible
                // providers additionally answer `/models` (authenticated
                // metadata only — never inference).
                for model in &provider.models {
                    if !models.contains(&model.id) {
                        models.push(model.id.clone());
                    }
                    cloud_entries.push(serde_json::json!({
                        "provider": provider.id,
                        "id": model.id,
                    }));
                }
                if let Ok(ProviderAdapter::OpenAi(adapter)) = self.adapter_for(&provider).await {
                    if let Ok(list) = adapter.list_models().await {
                        for model in list {
                            let known_entry = cloud_entries.iter().any(|e| {
                                e["provider"] == serde_json::Value::String(provider.id.clone())
                                    && e["id"] == serde_json::Value::String(model.clone())
                            });
                            if !known_entry {
                                cloud_entries.push(serde_json::json!({
                                    "provider": provider.id,
                                    "id": model.clone(),
                                }));
                            }
                            if !models.contains(&model) {
                                models.push(model);
                            }
                        }
                    }
                }
            }
            Ok(models)
        } else {
            Err(anyhow!("Cloud is disabled; discovery was not attempted"))
        };
        // LAN peers: registry models merged with the persisted peer-info cache
        // (Part C3). `healthy` = breaker not open AND a short `/models` probe
        // answered — any HTTP status proves the listener is alive, so a 401
        // still counts as reachable (same rule as `chain_member_ready`).
        async fn peer_reachable(base_url: &str, token: Option<String>) -> bool {
            let Ok(client) = reqwest::Client::builder()
                .timeout(std::time::Duration::from_millis(1500))
                .build()
            else {
                return true;
            };
            let url = format!("{}/models", base_url.trim_end_matches('/'));
            let mut request = client.get(&url);
            if let Some(token) = token {
                request = request.bearer_auth(token);
            }
            request.send().await.is_ok()
        }
        let peer_records: Vec<crate::providers::ProviderRecord> = self
            .providers
            .snapshot()
            .into_iter()
            .filter(|p| p.enabled && p.lan_peer)
            .collect();
        let tokens: Vec<Option<String>> = peer_records
            .iter()
            .map(|p| {
                p.credential_id
                    .as_deref()
                    .map(str::trim)
                    .filter(|id| !id.is_empty())
                    .and_then(|id| self.resolve_provider_credential(id).ok())
            })
            .collect();
        let probes = futures_util::future::join_all(
            peer_records
                .iter()
                .zip(tokens.iter())
                .map(|(record, token)| peer_reachable(&record.base_url, token.clone())),
        )
        .await;
        let mut peers: Vec<serde_json::Value> = Vec::new();
        for (record, reachable) in peer_records.into_iter().zip(probes) {
            let mut ids: Vec<String> = record.models.iter().map(|m| m.id.clone()).collect();
            if let Some(info) = &record.peer_info {
                for model in &info.models {
                    if let Some(id) = model.get("id").and_then(|v| v.as_str()) {
                        if !ids.iter().any(|known| known == id) {
                            ids.push(id.to_string());
                        }
                    }
                }
            }
            let breaker = self.health.state(&record.id);
            peers.push(serde_json::json!({
                "provider": record.id,
                "models": ids,
                "healthy": breaker != "open" && reachable,
                "breaker": breaker,
                "reachable": reachable,
                "last_seen": record.peer_info.as_ref().map(|info| info.last_seen.clone()),
            }));
        }
        fn entry(result: Result<Vec<String>>) -> serde_json::Value {
            match result {
                Ok(models) => serde_json::json!({ "models": models, "error": null }),
                Err(error) => serde_json::json!({ "models": [], "error": error.to_string() }),
            }
        }
        serde_json::json!({
            "local": entry(local), "cloud": entry(cloud),
            "cloud_enabled": cloud_available,
            "local_default": self.fallback_model,
            "unknown_model_policy": "Explicit IDs are accepted without discovery; the provider validates availability. Explicit local failures are errors. Cloud failure or disabled cloud uses the existing local fallback.",
            "peers": peers,
            "cloud_entries": cloud_entries,
        })
    }

    /// Model keys known to belong to the local serving layer (from config).
    /// Exposed so the flush-and-reload path can re-establish the local working
    /// set.
    pub fn local_models(&self) -> &Vec<String> {
        &self.local_models
    }

    /// Every local key the engine can serve. Shim mode asks the shim; native
    /// mode reads the swap catalog (zero `:8081` traffic after the flip).
    pub async fn local_model_keys(&self) -> Result<Vec<String>> {
        if !self.swap_mode.is_native() {
            return self.llama_swap.list_models().await;
        }
        Ok(self
            .swap
            .as_ref()
            .map(|swap| swap.catalog().entries().into_iter().map(|e| e.id).collect())
            .unwrap_or_default())
    }

    /// Rewrite the system prompt for local routing, unless the dashboard
    /// prompt-rewrite toggle is off (pass-through mode).
    fn maybe_rewrite_local(&self, messages: Vec<ChatMessage>) -> Vec<ChatMessage> {
        if !self.prompt_rewrite.load(Ordering::Relaxed) {
            return messages;
        }
        prompt_rewriter::rewrite_for_local(messages, self.local_system_prompt.as_deref())
    }

    /// Inject the per-request reasoning budget for slot-routed local requests
    /// when nudge is enabled. The field flows through the request's flattened
    /// `extra` map into llama-swap and on to the nudge fork's
    /// `oaicompat_chat_params_parse`. A client-supplied value is never
    /// overridden, and direct/explicit model requests never reach this path.
    fn inject_nudge_budget(&self, request: &mut ChatCompletionRequest, tier: SlotTier) {
        if !self.nudge_enabled.load(Ordering::Relaxed) {
            return;
        }
        let tier = match self.nudge_tier.load(Ordering::Relaxed) {
            1 => BudgetTier::Light,
            2 => BudgetTier::Deep,
            _ => tier.budget_tier(),
        };
        let budget = match tier {
            BudgetTier::Light => self.nudge_budgets.light,
            BudgetTier::Deep => self.nudge_budgets.deep,
        };
        if !request.extra.is_object() {
            request.extra = serde_json::json!({});
        }
        if let serde_json::Value::Object(map) = &mut request.extra {
            // A client-supplied value is authoritative — never override it.
            if !map.contains_key("reasoning_budget_tokens") {
                map.insert(
                    "reasoning_budget_tokens".to_string(),
                    serde_json::json!(budget),
                );
                debug!(budget, ?tier, "Injected per-request reasoning budget");
            }
        }
    }

    /// Resolve a request's project scope: the peer cwd normalized to its
    /// canonical git root (the relocated `project_key`). Gated: zero
    /// filesystem work when the store has no scoped cards, and always cheap
    /// (one canonicalize + walk).
    /// Run one request's handling with its UDS grace clock installed (the
    /// server sets this at request arrival on the connection's task; the
    /// task-local propagates to the routing future, so concurrent requests
    /// on the shared Router can never clear each other's window).
    pub fn scope_clock_scope<F: std::future::Future>(
        clock: Option<Arc<ScopeClock>>,
        f: F,
    ) -> F {
        REQUEST_SCOPE_CLOCK.sync_scope(clock, || f)
    }

    async fn resolve_project(&self, cwd: &str) -> Option<String> {
        // A UDS request owns its grace window (the CLI peer is alive for
        // the request; the clock was stamped at arrival); Router-level
        // callers (tests, the review loop) start the window at the request.
        let window_start = REQUEST_SCOPE_CLOCK
            .try_with(|c| c.as_ref().and_then(|c| c.elapsed()))
            .ok()
            .flatten();
        self.resolve_project_with(cwd, std::time::Duration::from_secs(120), window_start)
            .await
    }

    /// Retry budget for the canonicalize: the UDS peer's cwd (/proc/<pid>/cwd)
    /// can change between connection accept and this resolution (a test
    /// process that spawned the daemon then chdir'd), and `project_key`
    /// returns None for a cwd it cannot canonicalize. Under parallel load
    /// that race used to drop the project scope for one request. The window
    /// is measured from the connection's ACCEPT time (`accept_elapsed`,
    /// stamped by the UDS accept loop — a connection accepted at t has a
    /// live peer, so a resolvable cwd cannot vanish mid-request; queueing
    /// between accept and request handling does not burn the grace).
    /// Unresolvable cwds (deleted dirs, tmpdirs) return at once.
    async fn resolve_project_with(
        &self,
        cwd: &str,
        grace: std::time::Duration,
        window_start: Option<std::time::Duration>,
    ) -> Option<String> {
        use std::sync::atomic::Ordering::Relaxed;
        if cwd.is_empty() {
            return None;
        }
        // Synchronous probes on THIS task: a saturated default blocking
        // pool (full-suite load: dozens of mocks + daemons per process)
        // used to starve `spawn_blocking` probes for seconds each, burning
        // the entire retry window before the first probe ran. The walk is
        // 2-3 syscalls on a hot dentry (canonicalize + two .git checks).
        // The grace window is absolute from UDS request arrival; the
        // caller-side queue time before this resolution began is charged
        // too, so the total stays bounded by `grace`.
        let mut used = window_start.unwrap_or_default();
        loop {
            let probe_started = std::time::Instant::now();
            let (key, probe_ok) = match std::fs::canonicalize(cwd) {
                Ok(canonical) => {
                    let key = project_root_of(&canonical).map(|p| p.display().to_string());
                    (key, true)
                }
                Err(_) => (None, false),
            };
            used += probe_started.elapsed();
            if key.is_some() {
                self.scope_lookup_ms.store(used.as_millis() as u64, Relaxed);
                return key;
            }
            if !probe_ok {
                // The peer's cwd is gone from the filesystem (tmpdir cleanup
                // of a finished test, a deleted checkout): no retry can make
                // it a git root. Global scope.
                return None;
            }
            if used >= grace {
                // The peer's cwd exists and is a live process's directory,
                // yet canonicalize has not seen it for the whole grace
                // window (a CLI mid chdir-publish under full-suite load).
                // The project-scope answer is not knowable: route GLOBAL —
                // stalling the request further helps no one, and a
                // never-resolving walk must not fail the request outright.
                self.scope_lookup_ms.store(used.as_millis() as u64, Relaxed);
                return None;
            }
            tokio::time::sleep(std::time::Duration::from_millis(25)).await;
            used += std::time::Duration::from_millis(25);
        }
    }

    /// Route a request, returning the response and metadata about the routing decision.
    /// `session_id` tags the emitted RouteEvent (used by the review loop so events are
    /// linkable to review sessions). `role` is the `x-brainrouter-role` header
    /// value (default `main`; the `subs` selector overrides it to `subagent`).
    pub async fn route_tagged(
        &self,
        request: ChatCompletionRequest,
        session_id: Option<String>,
        cwd: String,
        user_agent: String,
    ) -> Result<(ProviderResponse, RouteInfo)> {
        self.route_tagged_role(request, session_id, cwd, user_agent, "main").await
    }

    /// The L3 entry point: same as [`Self::route_tagged`] plus the role
    /// header (L3 spec "Role signal").
    pub async fn route_tagged_role(
        &self,
        request: ChatCompletionRequest,
        session_id: Option<String>,
        cwd: String,
        user_agent: String,
        role_header: &str,
    ) -> Result<(ProviderResponse, RouteInfo)> {
        // Logged inside the request's scope, where the walk stashed its hops.
        crate::provider::fault_inject::with_request_scope(async {
            // Boxed: the routing future is too large for a test thread stack.
            let result = Box::pin(self.route_tagged_role_inner(request, session_id, cwd, user_agent, role_header)).await;
            match crate::provider::fault_inject::current_pimp_trace() {
                Some(trace) => log_pimp_route(&trace, &result),
                None => log_failover(&result),
            }
            result
        })
        .await
    }

    async fn route_tagged_role_inner(
        &self,
        request: ChatCompletionRequest,
        session_id: Option<String>,
        cwd: String,
        user_agent: String,
        role_header: &str,
    ) -> Result<(ProviderResponse, RouteInfo)> {
        let header_role = Role::parse(role_header).unwrap_or(Role::Main);
        if let Some(tenant) = crate::tenants::current() {
            // A tenant walks only its cloud chain: whatever model it names,
            // no card, slot, or local engine is consulted.
            publish_route_signal(RouteSignal::Other);
            let request = match crate::tenants::tenant_request(request) {
                Ok(request) => request,
                Err(refusal) => {
                    let _ = tenant.refused.set(refusal);
                    anyhow::bail!(refusal.message());
                }
            };
            let resolution = Resolution {
                role: header_role,
                target: Selector::Cloud,
                project: None,
                via_subs: false,
                proxy_review_strict: false,
                cloud_chat_chain: true,
                review_tagged: header_role == Role::Review,
                chain_hop: false,
            };
            return self.route_resolved(request, session_id, cwd, user_agent, resolution, false, false, None).await;
        }
        let selector = parse_selector(&request.model);
        // `subs` NAMES the subagent role and overrides the header (L3 spec).
        let role = if selector == Selector::Subs { Role::Subagent } else { header_role };

        let explicit = selector.is_explicit();
        let via_subs = selector == Selector::Subs;
        let project = if explicit || !self.cards.has_scoped_cards() {
            // No scoped cards exist: the git-root walk cannot change the
            // card answer (every card is global), so skip it entirely.
            None
        } else {
            self.resolve_project(&cwd).await
        };
        // Managed selectors (auto/subs) compile through the role card:
        // project > global > default `auto`.
        let target = if explicit {
            selector
        } else {
            let assignment = self.cards.assignment(role, project.as_deref());
            let compiled = parse_selector(&assignment);
            if selector == Selector::Subs && compiled == Selector::Subs {
                // A card must never carry `subs`; treat as auto (pool).
                Selector::Auto
            } else {
                compiled
            }
        };
        if !matches!(target, Selector::Cloud | Selector::CloudId(_)) {
            publish_route_signal(RouteSignal::Other);
        }
        let resolution = Resolution {
            role,
            target,
            project,
            via_subs,
            proxy_review_strict: role == Role::Review,
            cloud_chat_chain: true,
            review_tagged: header_role == Role::Review,
            chain_hop: false,
        };
        self.route_resolved(request, session_id, cwd, user_agent, resolution, true, true, None).await
    }

    /// Review calls use their session snapshot (the review CARD record taken
    /// at session start), never the live cards. L3: the loop calls the router
    /// with role `review` — the event label, and the cloud card's
    /// role-specific strict rule.
    pub async fn route_with_choice(
        &self,
        mut request: ChatCompletionRequest,
        choice: &crate::roles::ModelChoice,
        session_id: Option<String>,
        cwd: String,
        user_agent: String,
        allow_local_fallback: bool,
    ) -> Result<(ProviderResponse, RouteInfo)> {
        choice.validate()?;
        request.model = choice.selector();
        // Reviewer path: never rewrite the local prompt (apply_local_rewrite=false)
        // so the review criteria survive; never fall back to local on a cloud
        // failure (allow_local_fallback threaded from the caller). The review
        // card's project scope was applied upstream into the per-run snapshot.
        self.route_card_choice(request, session_id, cwd, user_agent, choice, allow_local_fallback, false).await
    }

    /// [`Self::route_with_choice`] for a review `fallback_chain` member: a
    /// cloud member is resolved strictly at dispatch ([`crate::providers::resolve_chain_hop`]),
    /// so a provider removed after the readiness check is never replaced by a
    /// passthrough on another provider. Never falls back locally.
    pub async fn route_chain_member(
        &self,
        mut request: ChatCompletionRequest,
        choice: &crate::roles::ModelChoice,
        session_id: Option<String>,
        cwd: String,
    ) -> Result<(ProviderResponse, RouteInfo)> {
        choice.validate()?;
        request.model = choice.selector();
        self.route_card_choice(request, session_id, cwd, String::new(), choice, false, true).await
    }

    async fn route_card_choice(
        &self,
        request: ChatCompletionRequest,
        session_id: Option<String>,
        cwd: String,
        user_agent: String,
        choice: &crate::roles::ModelChoice,
        allow_local_fallback: bool,
        chain_hop: bool,
    ) -> Result<(ProviderResponse, RouteInfo)> {
        let target = parse_selector(&choice.selector());
        let resolution = Resolution {
            role: Role::Review,
            target,
            // The reviewer choice is the owner's card snapshot — explicit.
            project: None,
            via_subs: false,
            proxy_review_strict: false,
            cloud_chat_chain: false,
            review_tagged: true,
            chain_hop,
        };
        // The reviewer's managed hop honors the caller's strictness flag
        // (v1: `route_with_choice(..., allow_local_fallback=false)`).
        self.route_resolved(request, session_id, cwd, user_agent, resolution, allow_local_fallback, false, None)
            .await
    }

    /// v2 L2 plugin RPC entry point. Full router path (slot, fallbacks,
    /// health) identical to the proxy; events carry the additive
    /// `source: "plugin <id>"` tag so the dashboard attributes the hop.
    pub async fn route_plugin(
        &self,
        request: ChatCompletionRequest,
        source: String,
    ) -> Result<(ProviderResponse, RouteInfo)> {
        let ua = source.clone();
        self.route_tagged(request, None, String::new(), ua).await
    }

    /// Review-tagged requests route with [`REVIEW_TRAFFIC`] set, so no hop
    /// planned for them reaches the triage model.
    #[allow(clippy::too_many_arguments)]
    async fn route_resolved(
        &self,
        request: ChatCompletionRequest,
        session_id: Option<String>,
        cwd: String,
        user_agent: String,
        resolution: Resolution,
        allow_local_fallback: bool,
        apply_local_rewrite: bool,
        source: Option<String>,
    ) -> Result<(ProviderResponse, RouteInfo)> {
        let review = resolution.review_tagged || resolution.role == Role::Review;
        let routed = self.route_resolved_inner(request, session_id, cwd, user_agent, resolution, allow_local_fallback, apply_local_rewrite, source);
        if review && !review_traffic() {
            REVIEW_TRAFFIC.scope((), routed).await
        } else {
            routed.await
        }
    }

    #[allow(clippy::too_many_arguments)]
    async fn route_resolved_inner(
        &self,
        mut request: ChatCompletionRequest,
        session_id: Option<String>,
        cwd: String,
        user_agent: String,
        resolution: Resolution,
        allow_local_fallback: bool,
        apply_local_rewrite: bool,
        source: Option<String>,
    ) -> Result<(ProviderResponse, RouteInfo)> {
        let start = Instant::now();
        let resolution = self.triage_route(&request, resolution)?;
        let requested_model = request.model.clone();
        let prompt_excerpt = extract_prompt_excerpt(&request);
        // Conversation id for dashboard grouping: computed from the ORIGINAL
        // messages (before any local rewrite) so every turn of one harness
        // conversation hashes identically.
        let conv_id = conversation_fingerprint(&request);
        let role_str = resolution.role.as_str();

        let tracker = &self.inference_tracker;
        let max_tokens = request.max_tokens;
        let expected_choices = request.extra.get("n").and_then(serde_json::Value::as_u64).unwrap_or(1).max(1);
        // (bonsai_decision, routing_class, slot record, result)
        // A review walks its own `review.fallback_chain`; only other traffic
        // gets the cloud chat chain as a local stand-in, and never a
        // local-only (privacy) project.
        // The in-process review collector reads (and polices) its own
        // stream; a proxied request tagged `review` does not.
        let own_reader = matches!(resolution.role, Role::Review) && !resolution.proxy_review_strict;
        let local_to_cloud = match &resolution.target {
            Selector::Auto if !(resolution.via_subs && self.subs_model.is_some()) => false,
            // Cheap here; the project's privacy is resolved only if the
            // local attempt fails (it can take a while, never before a dial).
            Selector::Local | Selector::Bare(_) | Selector::Subs | Selector::Auto => {
                self.stand_in_possible(resolution.role)
            }
            _ => false,
        };
        let (bonsai_decision, routing_class, slot, result) = match resolution.target {
            // Managed local token: route to the local/fallback model, rewrite prompt.
            Selector::Local => {
                let original = request.clone();
                info!("Direct local mode — rewriting system prompt");
                tracker.set(Phase::LocalWaiting, Some(self.fallback_model.clone()), Some("llama-swap".into()), max_tokens);
                // Reviewer calls (design H9/FR-B) pass apply_local_rewrite=false so
                // the review criteria system prompt survives a local route instead
                // of being replaced by the lean coding prompt.
                if apply_local_rewrite {
                    request.messages = self.maybe_rewrite_local(request.messages);
                }
                request.model = self.fallback_model.clone();
                        let result = self
                    .local_with_stand_in(start, local_to_cloud, (resolution.role, resolution.project.as_deref(), &cwd), own_reader, original, role_str, self.route_local(request, true))
                    .await;
                ("local-direct", "local", None, result)
            }
            // Direct cloud: skip the slot, go straight to Manifest.
            Selector::Cloud => {
                debug!("Direct cloud mode — resolving the provider registry");
                tracker.set(Phase::CloudWaiting, None, Some("Cloud".into()), max_tokens);
                // v1's role-specific strict rule: a `review` cloud selector
                // never hops to the local fallback (the failure surfaces and
                // the review loop maps it to escalated).
                (
                    "cloud-direct",
                    "cloud",
                    None,
                    self.route_cloud_chat(
                        request,
                        allow_local_fallback && !resolution.proxy_review_strict,
                        role_str,
                        None,
                        resolution.cloud_chat_chain,
                        None,
                        None,
                        None,
                        None,
                    )
                    .await,
                )
            }
            Selector::CloudId(model) if resolution.chain_hop => {
                crate::roles::validate_model_id(&model)?;
                tracker.set(Phase::CloudWaiting, Some(model.clone()), Some("Cloud".into()), max_tokens);
                let target = crate::providers::resolve_chain_hop(
                    &self.providers.snapshot(),
                    Some(model.as_str()),
                    &self.pool_query(&request, None),
                )?;
                (
                    "cloud-direct",
                    "cloud",
                    None,
                    self.route_cloud_target(request, false, role_str, Some(model), None, Some(target)).await,
                )
            }
            Selector::CloudId(model) => {
                crate::roles::validate_model_id(&model)?;
                tracker.set(Phase::CloudWaiting, Some(model.clone()), Some("Cloud".into()), max_tokens);
                (
                    "cloud-direct",
                    "cloud",
                    None,
                    self.route_cloud_chat(
                        request,
                        allow_local_fallback && !resolution.proxy_review_strict,
                        role_str,
                        Some(model),
                        resolution.cloud_chat_chain,
                        None,
                        None,
                        None,
                        None,
                    )
                    .await,
                )
            }
            Selector::Subs => {
                // An unmanaged `subs` (only reachable when a card carried it,
                // normalized above) — defensive: pool seed, strict local.
                let subs = self.subs_model.clone().unwrap_or_else(|| self.fallback_model.clone());
                info!(model = %subs, "Subs pool routing — direct to llama-swap");
                tracker.set(Phase::LocalWaiting, Some(subs.clone()), Some("llama-swap".into()), max_tokens);
                let original = request.clone();
                request.model = subs;
                let result = self
                    .local_with_stand_in(start, local_to_cloud, (resolution.role, resolution.project.as_deref(), &cwd), own_reader, original, role_str, self.route_local(request, false))
                    .await;
                ("local-subs", "local · subs", None, result)
            }
            // The `auto` path: the decision slot, then pool + chain.
            Selector::Auto => {
                // `subs` + the auto card + a configured subs pool keeps v1
                // subs-pool semantics: the POOL IS subs_model (direct,
                // strict, `local-subs` tag) — v1 `route_resolved`'s subs arm.
                if resolution.via_subs && self.subs_model.is_some() {
                    let subs = self.subs_model.clone().unwrap();
                    info!(model = %subs, "Subs pool routing — direct to llama-swap");
                    tracker.set(Phase::LocalWaiting, Some(subs.clone()), Some("llama-swap".into()), max_tokens);
                    let original = request.clone();
                    request.model = subs;
                    let result = self
                        .local_with_stand_in(start, local_to_cloud, (resolution.role, resolution.project.as_deref(), &cwd), own_reader, original, role_str, self.route_local(request, false))
                        .await;
                    ("local-subs", "local · subs", None, result)
                } else {
                    let (tag, class, slot, result) =
                        self.route_slot(request, tracker, max_tokens, &resolution, allow_local_fallback && !resolution.proxy_review_strict, start, &cwd).await;
                    (tag, class, slot, result)
                }
            }
            // A bare key (card assignment or direct request). v1: direct picks
            // are authoritative — strict, no fallback.
            Selector::Bare(key) => {
                if self.local_models.contains(&key) {
                    info!(model = %key, "Known local model — routing to local backend (llama-swap unless a running Server-Mode server serves this exact model)");
                } else {
                    info!(model = %key, "Named model — routing to local backend (llama-swap unless a running Server-Mode server serves this exact model)");
                }
                tracker.set(Phase::LocalWaiting, Some(key.clone()), Some("llama-swap".into()), max_tokens);
                let original = request.clone();
                request.model = key;
                let result = self
                    .local_with_stand_in(start, local_to_cloud, (resolution.role, resolution.project.as_deref(), &cwd), own_reader, original, role_str, self.route_local(request, false))
                    .await;
                ("local-specific", "local · selected model", None, result)
            }
        };

        let latency_ms = start.elapsed().as_millis() as u64;
        // v2 L7: through the flip and the soak a supervisor-served local route
        // keeps the v1 `llama-swap` provider spelling (one rename pass at
        // deletion turns it into `local`). Event-only: the internal provider
        // name stays `native` so `swap_source` derives correctly.
        fn local_provider_literal(provider: Option<&str>) -> Option<String> {
            match provider {
                Some("native") => Some("llama-swap".to_string()),
                other => other.map(str::to_string),
            }
        }

        let (response, info) = match result {
            Ok((resp, mut info)) => {
                info.bonsai_decision = bonsai_decision;
                // Transition tracker to streaming phase
                let event_provider = local_provider_literal(info.effective_provider.as_deref());
                let streaming_phase = if event_provider.as_deref() == Some("manifest") {
                    Phase::CloudStreaming
                } else {
                    Phase::LocalStreaming
                };
                tracker.set(streaming_phase, Some(info.model_key.clone()), None, max_tokens);
                // One event per failed hop so the dashboard shows the chain
                // (e.g. manifest ✗ → local ✓) instead of a single card.
                let winner_stage = provider_to_stage(&event_provider, bonsai_decision);
                for f in info.failed_attempts.iter().filter(|f| {
                    f.stage != winner_stage
                        || info.effective_provider.as_deref() != Some(f.provider.as_str())
                }) {
                    let (toolbox_backend, compute_api) = crate::routing_events::derive_serving_identity(
                        Some(f.provider.as_str()),
                        self.served_engine(&f.model_key).as_deref(),
                    );
                    self.routing_events.emit(RouteEvent {
                        id: 0,
                        timestamp: String::new(),
                        prompt_excerpt: prompt_excerpt.clone(),
                        requested_model: requested_model.clone(),
                        effective_provider: Some(f.provider.clone()),
                        model_key: f.model_key.clone(),
                        latency_ms: 0,
                        stage: f.stage,
                        success: false,
                        error: f.error.clone(),
                        bonsai_decision,
                        routing_class,
                        cwd: cwd.clone(),
                        session_id: session_id.clone(),
                        user_agent: user_agent.clone(),
                        source: source.clone(),
                        conv_id: conv_id.clone(),
                        pp_tps: 0.0,
                        tg_tps: 0.0,
                        toolbox_backend,
                        compute_api,
                        role: role_str.to_string(),
                        decision: slot.as_ref().map(|s| s.decision.clone()),
                        rationale: slot.as_ref().map(|s| s.rationale.clone()),
                        decision_fallback: slot.as_ref().and_then(|s| s.decision_fallback),
                        chosen_model: Some(f.model_key.clone()),
                        swap_state: None,
                        swap_source: None,
                        provider: Some(f.provider.clone()),
                        hop: f.hop.clone(),
                        budget: None,
                    });
                }
                let (toolbox_backend, compute_api) = crate::routing_events::derive_serving_identity(
                    event_provider.as_deref(),
                    self.served_engine(&info.model_key).as_deref(),
                );
                let (swap_state, swap_source) = self.swap_event_fields(&info);
                let event_id = self.routing_events.emit(RouteEvent {
                    id: 0, // overwritten by emit()
                    timestamp: String::new(), // overwritten by emit()
                    prompt_excerpt,
                    requested_model,
                    effective_provider: event_provider.clone(),
                    model_key: info.model_key.clone(),
                    latency_ms,
                    stage: provider_to_stage(&event_provider, bonsai_decision),
                    success: true,
                    error: String::new(),
                    bonsai_decision,
                    routing_class,
                    cwd: cwd.clone(),
                    session_id: session_id.clone(),
                    user_agent: user_agent.clone(),
                    source: source.clone(),
                    conv_id: conv_id.clone(),
                    pp_tps: 0.0,
                    tg_tps: 0.0,
                    toolbox_backend,
                    compute_api,
                    role: role_str.to_string(),
                    decision: slot.as_ref().map(|s| s.decision.clone()),
                    rationale: slot.as_ref().map(|s| s.rationale.clone()),
                    decision_fallback: slot.as_ref().and_then(|s| s.decision_fallback),
                    chosen_model: Some(info.model_key.clone()),
                    swap_state,
                    swap_source,
                    provider: info.provider.clone(),
                    hop: info.hop.clone(),
                    budget: info.budget.clone(),
                });
                // v2 L6: meter provider responses from the OUTSIDE in:
                // breaker on mid-stream death + budget accrual with a
                // post-accrual backfill of this event's budget badge.
                let resp = match info.meter.clone() {
                    Some(plan) => wrap_with_budget_capture(
                        resp,
                        Arc::clone(&self.budget),
                        Arc::clone(&self.health),
                        Arc::clone(&self.routing_events),
                        event_id,
                        plan,
                        expected_choices,
                    ),
                    None => resp,
                };
                // Wrap the stream to clear the tracker when it completes
                let tracker_for_stream = Arc::clone(&self.inference_tracker);
                let events = Arc::clone(&self.routing_events);
                let resp = wrap_with_tracker_clear(resp, tracker_for_stream);
                let resp = wrap_with_tps_capture(
                    resp, events, event_id, info.model_key.clone(),
                    info.effective_provider.clone(), start,
                );
                (resp, info)
            }
            Err(e) => {
                tracker.clear();
                let (toolbox_backend, compute_api) =
                    crate::routing_events::derive_serving_identity(None, None);
                self.routing_events.emit(RouteEvent {
                    id: 0,
                    timestamp: String::new(),
                    prompt_excerpt,
                    requested_model,
                    effective_provider: None,
                    model_key: String::new(),
                    latency_ms,
                    stage: if bonsai_decision.starts_with("cloud") { Stage::CloudPrimary } else { Stage::LocalPrimary },
                    success: false,
                    error: e.to_string(),
                    bonsai_decision,
                    routing_class,
                    cwd,
                    session_id: session_id.clone(),
                    user_agent,
                    source,
                    conv_id,
                    pp_tps: 0.0,
                    tg_tps: 0.0,
                    toolbox_backend,
                    compute_api,
                    role: role_str.to_string(),
                    decision: slot.as_ref().map(|s| s.decision.clone()),
                    rationale: slot.as_ref().map(|s| s.rationale.clone()),
                    decision_fallback: slot.as_ref().and_then(|s| s.decision_fallback),
                    chosen_model: None,
                    swap_state: None,
                    swap_source: None,
                    provider: None,
                    hop: None,
                    budget: None,
                });
                return Err(e);
            }
        };

        Ok((response, info))
    }

    /// The `auto` path: features → slot decision (guardrail-clamped) → pool
    /// + chain (local) / Manifest with managed hop (cloud).
    async fn route_slot(
        &self,
        mut request: ChatCompletionRequest,
        tracker: &Arc<InferenceTracker>,
        max_tokens: Option<u32>,
        resolution: &Resolution,
        allow_local_fallback: bool,
        started: Instant,
        cwd: &str,
    ) -> (
        &'static str,
        &'static str,
        Option<SlotEvent>,
        Result<(ProviderResponse, RouteInfo)>,
    ) {
        tracker.set(Phase::Classifying, None, None, max_tokens);
        let policy = self.cards.policy_for(resolution.project.as_deref());
        let raw_bytes = serde_json::to_vec(&request).map(|v| v.len()).unwrap_or(0);
        let features = RequestFeatures::extract(
            &request,
            raw_bytes,
            resolution.role.as_str(),
            "auto",
            policy.privacy,
            policy.quality,
            resolution.project.as_deref().unwrap_or_default(),
        );
        let mut outcome = self.slot.decide(&features).await;
        DecisionSlot::clamp(&mut outcome, policy.privacy, policy.quality);
        let decision = outcome.decision.clone();
        let slot_event = SlotEvent {
            decision: DecisionEvent {
                route: decision.route.as_str(),
                tier: decision.tier.as_str(),
                confidence: decision.confidence,
            },
            rationale: decision.rationale.clone(),
            decision_fallback: outcome.fallback.map(|f| f.as_str()),
        };
        let used_model_kind = self.slot.kind() != "heuristic" && self.slot.config().enabled;
        let routing_local = if used_model_kind { "slot → local" } else { "auto → local" };
        let routing_cloud = if used_model_kind { "slot → cloud" } else { "auto → cloud" };
        match decision.route {
            SlotRoute::Cloud => {
                tracker.set(Phase::CloudWaiting, None, Some("Cloud".into()), max_tokens);
                // Managed auto path keeps the PRD cloud→local fallback
                // guarantee for other roles. A review keeps its caller's
                // strictness: a strict review never lands on the local engine.
                // With a cloud chat chain configured, a failed pick walks it
                // before the managed local fallback.
                let tier = decision.tier.as_str().to_string();
                // A proxied review walks the cloud chat chain like a `cloud`
                // card, never the local engine.
                let result = if resolution.proxy_review_strict {
                    self.route_cloud_chat(request, false, resolution.role.as_str(), None, resolution.cloud_chat_chain, None, None, None, None)
                        .await
                } else {
                    self.slot_cloud(started, request, resolution.role, tier.as_str(), allow_local_fallback).await
                };
                ("cloud", routing_cloud, Some(slot_event), result)
            }
            SlotRoute::Local => {
                let original = request.clone();
                request.messages = self.maybe_rewrite_local(request.messages);
                self.inject_nudge_budget(&mut request, decision.tier);
                let fast = matches!(decision.tier, crate::decision::Tier::Fast);
                let candidates = self
                    .chain_candidates(features.approx_prompt_tokens, fast)
                    .await;
                info!(?candidates, tier = decision.tier.as_str(), "Slot local chain");
                let (class, tag) = (routing_local, "local");
                tracker.set(
                    Phase::LocalWaiting,
                    Some(candidates.first().cloned().unwrap_or_else(|| self.fallback_model.clone())),
                    Some("llama-swap".into()),
                    max_tokens,
                );
                let stand_in = policy.privacy != crate::roles::Privacy::LocalOnly
                    && self.stand_in_possible(resolution.role);
                // The full deadline: the cloud reserve is enforced outside, by
                // `local_with_stand_in`, and only once privacy permits a walk.
                let local_until = tokio::time::Instant::from_std(started) + TTFT_TIMEOUT;
                let result = self
                    .local_with_stand_in(
                        started,
                        stand_in,
                        (resolution.role, resolution.project.as_deref(), cwd),
                        matches!(resolution.role, Role::Review) && !resolution.proxy_review_strict,
                        original,
                        resolution.role.as_str(),
                        self.route_chain(request, candidates, local_until),
                    )
                    .await;
                (tag, class, Some(slot_event), result)
            }
        }
    }

    /// The auto-path candidate chain (L3 "Auto-path selection"): pool =
    /// llama-swap models (config keys + `/v1/models`) + server-mode
    /// identities; the chain seed is `fallback_model` (v1's compat seed;
    /// `nudge_model_key` replaces it when nudge is enabled, and with `fast`
    /// a configured `tiny_model` — pool member, known-ctx fit — is promoted
    /// ahead of both.)
    /// logged deprecated in favor of the L4 catalog). Ranking: the seed, then
    /// known-ctx fits (llama-swap `parameters.ctx` where readable, unknown
    /// ctx ranked last for large requests — logged), then the rest in
    /// configured order.
    async fn chain_candidates(&self, approx_tokens: u64, fast: bool) -> Vec<String> {
        let mut seed = None;
        if self.nudge_enabled.load(Ordering::Relaxed) {
            seed = self.nudge_model_key.clone();
        }
        let seed = seed.unwrap_or_else(|| self.fallback_model.clone());

        let mut pool: Vec<String> = Vec::new();
        pool.push(seed.clone());
        for key in &self.local_models {
            if key != &seed && !pool.contains(key) {
                pool.push(key.clone());
            }
        }
        if let Ok(models) = self.local_model_keys().await {
            for key in models {
                if key != seed && !pool.contains(&key) {
                    pool.push(key);
                }
            }
        }
        if let Some(registry) = &self.serving_identities {
            for key in registry.openai_compatible_served_models().await {
                if key != seed && !pool.contains(&key) {
                    pool.push(key);
                }
            }
        }
        // One ctx read per chain build, but only when something consumes it.
        let need_ctx = pool.len() > 1 || (fast && self.tiny_model.is_some());
        let ctx = if need_ctx { self.ctx_snapshot() } else { None };
        if pool.len() > 1 {
            self.rank_by_ctx(&mut pool, &seed, approx_tokens, ctx.as_ref());
        }
        // `fast` tier (decision slot): the configured tiny model leads the
        // chain when it is in the pool and its KNOWN ctx fits the request
        // (an LFM3-class tiny serving a 30k-token request would be truncated
        // by the chain only after a failed attempt, so known-too-small ctx
        // skips the preference). When nudge is also on, the tiny preference
        // wins over the nudge seed — both are cost-reductions; tiny first is
        // the strictly cheaper ordering.
        if fast {
            if let Some(tiny) = &self.tiny_model {
                match pool.iter().position(|k| k == tiny) {
                    Some(pos) => {
                        let fits = ctx
                            .as_ref()
                            .and_then(|m| m.get(tiny))
                            .map(|known| *known >= approx_tokens)
                            .unwrap_or(true);
                        if fits {
                            let key = pool.remove(pos);
                            pool.insert(0, key);
                        } else {
                            debug!("tiny model {tiny:?} ctx too small for {approx_tokens} tokens; chain seed unchanged");
                        }
                    }
                    None => {
                        debug!("tiny model {tiny:?} not in local pool; chain seed unchanged");
                    }
                }
            }
        }
        pool
    }

    /// One ctx read per chain build (L3 sources: native catalog or the
    /// shim's config file). `None` = source unknown/unreadable; callers skip
    /// ctx-dependent ranking.
    fn ctx_snapshot(&self) -> Option<HashMap<String, u64>> {
        if self.swap_mode.is_native() {
            let entries = self
                .swap
                .as_ref()
                .map(|swap| swap.catalog().entries())
                .unwrap_or_default();
            return Some(
                entries
                    .into_iter()
                    .filter_map(|e| e.ctx.map(|ctx| (e.id, ctx)))
                    .collect(),
            );
        }
        let path = self.llama_swap_config_path.as_ref()?;
        match read_llama_swap_ctx(path) {
            Ok(ctx) => Some(ctx),
            Err(e) => {
                debug!(error = %e, "shim ctx config unreadable; ctx-dependent ranking skipped");
                None
            }
        }
    }

    /// Pool ranking by KNOWN ctx only (L3 spec): "unknown ctx = ranked last
    /// for large requests, clamp not applied, logged". The ctx source is
    /// llama-swap's own config (`parameters.ctx`); when the file is
    /// unreadable every ctx is unknown and the configured order stands.
    fn rank_by_ctx(
        &self,
        pool: &mut Vec<String>,
        seed: &str,
        approx_tokens: u64,
        ctx: Option<&HashMap<String, u64>>,
    ) {
        let Some(ctx) = ctx else {
            debug!("ctx source unknown or unreadable; ctx ranking skipped");
            return;
        };
        if ctx.is_empty() {
            return;
        }
        let known = |key: &str| ctx.get(key).copied();
        if approx_tokens < LARGE_REQUEST_TOKENS {
            // Small requests fit anywhere: keep the configured order.
            return;
        }
        let mut ranked: Vec<String> = Vec::with_capacity(pool.len());
        ranked.push(seed.to_string());
        let mut fits: Vec<String> = pool
            .iter()
            .filter(|k| k.as_str() != seed && known(k).is_some_and(|c| c >= approx_tokens))
            .cloned()
            .collect();
        let known_small: Vec<String> = pool
            .iter()
            .filter(|k| k.as_str() != seed && known(k).is_some_and(|c| c < approx_tokens))
            .cloned()
            .collect();
        let unknown: Vec<String> = pool
            .iter()
            .filter(|k| k.as_str() != seed && known(k).is_none())
            .cloned()
            .collect();
        if !unknown.is_empty() {
            info!(models = ?unknown, "Large request: unknown-ctx models ranked last (ctx clamp not applied)");
        }
        ranked.append(&mut fits);
        ranked.extend(unknown);
        ranked.extend(known_small);
        *pool = ranked;
    }

    /// Chain over local candidates: connect/response-headline failure moves
    /// to the NEXT candidate (never mid-stream — once a stream is returned it
    /// is the caller's). The seed stage is LocalPrimary; retries LocalFallback
    /// (v1 tags).
    async fn route_chain(
        &self,
        mut request: ChatCompletionRequest,
        candidates: Vec<String>,
        until: tokio::time::Instant,
    ) -> Result<(ProviderResponse, RouteInfo)> {
        let candidates = if candidates.is_empty() {
            vec![self.fallback_model.clone()]
        } else {
            candidates
        };
        let mut failed: Vec<FailedAttempt> = Vec::new();
        let mut last_error = None;
        for (index, key) in candidates.iter().enumerate() {
            let stage = if index == 0 { Stage::LocalPrimary } else { Stage::LocalFallback };
            request.model = key.clone();
            // Each candidate gets an equal share of the time left (the last
            // gets the rest), for its headers and its first output together.
            let left = candidates.len() - index;
            let now = tokio::time::Instant::now();
            let share = now + until.saturating_duration_since(now) / left as u32;
            let last = left == 1;
            let attempt = tokio::time::timeout_at(share, async {
                match self.try_local_once(request.clone(), stage).await {
                    // With candidates left, one that errors or ends before
                    // its first output hands over to the next.
                    Ok((ProviderResponse::Stream(stream), provider)) if !last => {
                        let wait = share.saturating_duration_since(tokio::time::Instant::now());
                        match peek_cloud_stream(stream, false, wait).await {
                            ManifestPeek::Accepted { stream, model } => {
                                Ok((ProviderResponse::Stream(stream), provider, model))
                            }
                            ManifestPeek::PseudoError(message) => Err(anyhow!(
                                "local engine sent an error before output: {}",
                                message.unwrap_or_else(|| "unknown".to_string())
                            )),
                            ManifestPeek::Failed(error) => Err(error),
                        }
                    }
                    other => other.map(|(response, provider)| (response, provider, None)),
                }
            })
            .await
            .unwrap_or_else(|_| Err(anyhow!("local model `{key}` sent no output within its share of the deadline")));
            match attempt {
                Ok((resp, provider, served)) => {
                    return Ok((
                        resp,
                        RouteInfo {
                            bonsai_decision: "local",
                            effective_provider: Some(provider),
                            model_key: served.unwrap_or_else(|| key.clone()),
                            failed_attempts: failed,
                            provider: None,
                            hop: None,
                            budget: None,
                            meter: None,
                        },
                    ));
                }
                Err(e) => {
                    warn!(model = %key, error = %e, "Chain candidate failed; trying the next one");
                    failed.push(FailedAttempt {
                        stage,
                        provider: "llama-swap".to_string(),
                        model_key: key.clone(),
                        error: e.to_string(),
                        hop: None,
                    });
                    last_error = Some(e);
                }
            }
        }
        Err(last_error.unwrap_or_else(|| anyhow!("no local candidates")))
    }

    /// One local attempt: server-mode identity wins, then llama-swap.
    async fn try_local_once(
        &self,
        mut request: ChatCompletionRequest,
        stage: Stage,
    ) -> Result<(ProviderResponse, String)> {
        let requested = request.model.clone();
        if let Some(identity) = self.find_server_mode_identity(&requested).await {
            let provider_name = server_mode_provider_name(&identity);
            let provider = self.server_mode_provider(&identity).await;
            let resp = provider.chat_completion(request).await?;
            return Ok((wrap_with_timeout_stream(resp)?, provider_name));
        }
        // v2 L4: catalogued models resolve through the swap supervisor's
        // `ensure` (Residency-first attach / budget-admitted spawn / queue).
        // Catalogued models only — every v1 selector/key keeps the old path.
        //
        // Not gated on `swap_mode`: the mode chooses who *serves* local
        // traffic, while `ensure` owns catalog lifecycle (queue/load rows,
        // residency, cutover) and is what makes a catalog alias observable at
        // all. Gating it on native mode leaves shim-mode catalog requests with
        // no in-flight row, so a stream can never be pinned or evicted.
        if let Some(swap) = &self.swap {
            if let Some(resolved) = swap.catalog().resolve_alias(&requested) {
                use crate::residency::ResidentSource;
                // The in-flight row makes a routed queue/load wait abortable.
                let cancel = current_request_cancel();
                let attempted = match &cancel {
                    Some(handle) => swap.ensure_with_cancel(&resolved, Some(handle)).await,
                    None => swap.ensure(&resolved).await,
                };
                // `ensure` runs in both modes so its in-flight row and
                // residency exist for stream pinning, eviction, and the ACS span
                // an in-process review must hold. Its *verdict* is only
                // authoritative in native mode. In shim mode the shim serves
                // local traffic, so a refusal (a catalog entry in an undecided
                // group answers `blocked:groups-pending`) must not deny a
                // request the shim can serve: fall through to it below.
                let outcome = match attempted {
                    Ok(outcome) => Some(outcome),
                    Err(error) if self.swap_mode.is_native() => return Err(error),
                    Err(_) => None,
                };
                if let Some(outcome) = outcome {
                let source = match &outcome {
                    crate::swap_scheduler::EnsureOutcome::Attach { source, .. } => *source,
                };
                if source != ResidentSource::Shim {
                    let endpoint = outcome.endpoint().to_string();
                    let entry = swap.catalog().entry(&resolved);
                    let served = entry
                        .as_ref()
                        .map(|e| e.served_alias())
                        .unwrap_or_else(|| resolved.clone());
                    let provider = self.native_provider(&endpoint).await;
                    sanitize_for_llama_family(&mut request);
                    request.model = served;
                    // v2 L5 hipfire context math (pre-forward): `max_tokens`
                    // defaults to the engine's remaining context; a prompt
                    // that cannot fit is a typed 400 shortfall.
                    if entry.as_ref().map(|e| e.engine.as_str()) == Some("hipfire") {
                        let bytes =
                            serde_json::to_vec(&request).map(|v| v.len()).unwrap_or(0);
                        let measured =
                            crate::decision::RequestFeatures::approx_tokens_of_body(bytes);
                        let ctx = entry
                            .as_ref()
                            .and_then(|e| e.ctx)
                            .unwrap_or(crate::engine_hipfire::DEFAULT_MAX_SEQ);
                        match crate::engine_hipfire::shape_max_tokens(
                            request.max_tokens,
                            ctx,
                            measured,
                        ) {
                            Ok(tokens) => request.max_tokens = Some(tokens),
                            Err(shortfall) => return Err(anyhow::Error::new(shortfall)),
                        }
                    }
                    // v2 L5: an in-process route creates no proxy in-flight
                    // row: enter the Active-Consumer Set before the upstream
                    // call so a concurrent ensure cannot drain this engine
                    // mid-stream, and release on drop/error.
                    let keys = crate::active_consumers::protection_keys(
                        &resolved,
                        Some(&endpoint),
                    );
                    // Held across the await: a client that disconnects
                    // mid-prefill drops this future, and the guard leaves.
                    let held = self.active_consumers.clone().map(|consumers| {
                        crate::active_consumers::HeldConsumer::hold(consumers, keys)
                    });
                    let resp = provider.chat_completion(request).await?;
                    let resp = match held {
                        Some(held) => held.wrap(resp),
                        None => resp,
                    };
                    return Ok((wrap_with_timeout_stream(resp)?, "native".to_string()));
                }
                }
                // Shim/other resident: the existing shim/identity path below
                // attaches to the same endpoint (single residency). In native
                // mode that fall-through is retired — the shim has been
                // flushed and must never be dialed again.
                if self.swap_mode.is_native() {
                    return Err(anyhow!(
                        "model `{requested}` is held by the llama-swap shim; flush it before \
                         flipping swap.mode to native"
                    ));
                }
            } else if self.swap_mode.is_native() {
                return Err(anyhow!(
                    "local model `{requested}` is not in the swap catalog (swap.mode: native) — \
                     import it with `swap import` or add it through the swap catalog API"
                ));
            }
        } else if self.swap_mode.is_native() {
            return Err(anyhow!(
                "swap.mode is native but no swap supervisor is installed (internal boot error)"
            ));
        }
        let (resp, model_key) = self.try_llama_swap(request, stage).await?;
        let _ = model_key;
        Ok((resp, "llama-swap".to_string()))
    }

    /// Direct provider for a native/external resident endpoint.
    async fn native_provider(&self, endpoint: &str) -> Arc<OpenAiProvider> {
        let mut providers = self.native_providers.lock().await;
        if let Some(provider) = providers.get(endpoint) {
            return Arc::clone(provider);
        }
        let provider = Arc::new(OpenAiProvider::new(
            "native".to_string(),
            format!("{}/v1", endpoint.trim_end_matches('/')),
            None,
        ));
        providers.insert(endpoint.to_string(), Arc::clone(&provider));
        provider
    }

    /// The catalog's real engine when `model_key` is supervisor-served;
    /// `None` for shim/cloud or unknown keys, leaving provider-based
    /// derivation untouched.
    fn served_engine(&self, model_key: &str) -> Option<String> {
        let swap = self.swap.as_ref()?;
        let id = swap.catalog().resolve_alias(model_key)?;
        swap.catalog().entry(&id).map(|e| e.engine)
    }

    /// v2 L4 event fields: the swap lifecycle/source for a routed model, when
    /// the catalog owns it. Additive; `None` for every non-swap route.
    fn swap_event_fields(&self, info: &RouteInfo) -> (Option<String>, Option<String>) {
        let Some(swap) = &self.swap else {
            return (None, None);
        };
        if swap.catalog().resolve_alias(&info.model_key).is_none() {
            return (None, None);
        }
        let source = match info.effective_provider.as_deref() {
            Some("native") => "native",
            Some("container") => "container",
            Some("external") => "external",
            Some("llama-swap") => "shim",
            Some("manifest") => return (None, None),
            // Server-mode identities are containers (gufo/ds4).
            Some(_) => "container",
            None => return (None, None),
        };
        (Some("ready".to_string()), Some(source.to_string()))
    }

    /// Proxy chat on a cloud selector: the requested cloud target, then each
    /// `cloud.fallback_chain` member once (deduplicated on the resolved
    /// provider and model), and the local `fallback_model` hop only after
    /// every cloud hop failed and `cloud.local_fallback` (and the caller)
    /// allow it. An inactive policy is exactly [`Self::route_cloud`].
    async fn route_cloud_chat(
        &self,
        request: ChatCompletionRequest,
        allow_local_fallback: bool,
        role: &str,
        cloud_model: Option<String>,
        use_chain: bool,
        // A caller's absolute deadline for the whole walk (a stand-in walk
        // after a failed primary): split over every target left, the local
        // fallback included.
        walk_until: Option<tokio::time::Instant>,
        // A target that already failed this request (provider, model): never
        // redialed by the walk.
        exclude: Option<(String, String)>,
        // Whether a primary tried before this walk refused the request
        // itself (`None`: no primary was tried).
        primary_refused: Option<bool>,
        primary_retry: Option<(String, HopRetry)>,
    ) -> Result<(ProviderResponse, RouteInfo)> {
        let policy = &self.cloud_chat;
        // The v1 shortcut (single hop, then local) only when a local hop is
        // actually allowed: a strict caller walks the no-local path instead.
        if !use_chain || (!policy.is_active() && allow_local_fallback) {
            publish_route_signal(RouteSignal::Other);
            return self
                .route_cloud(request, allow_local_fallback, role, cloud_model, None)
                .await;
        }
        // Resolve the plan once: members dispatch exactly the target resolved
        // here (never re-resolved), deduplicated on provider and model.
        let query = self.pool_query(&request, None);
        let records = self.providers.snapshot();
        // (selector, pinned target, provider id, model) per hop.
        type Hop = (Option<String>, Option<crate::providers::CloudTarget>, String, String);
        let mut plan: Vec<Hop> = Vec::new();
        let mut dialed: Vec<(String, String)> = exclude.into_iter().collect();
        // A review never dials the triage model, whichever hop names it.
        let triage = if review_traffic() { self.triage_identity() } else { None };
        let is_triage = |target: &crate::providers::CloudTarget| {
            let hit = triage.as_ref().is_some_and(|key| canonical_target(&records, target) == *key);
            if hit {
                warn!(provider = %target.provider_id, model = %target.model, "skipping the triage model for a review");
            }
            hit
        };
        // A primary naming a chain member (a stand-in walk's first hop)
        // resolves strictly and dispatches pinned, never as a passthrough.
        // A tenant never takes the bare `auto`/pool primary: its plan is its
        // chain (its own, else `tenancy.default_chain`), every hop bound to
        // the provider it names.
        let tenant_chain = crate::tenants::current().map(|tenant| tenant.chain.clone().unwrap_or_default());
        let chain_primary = cloud_model.is_some()
            && policy.fallback_chain.iter().filter_map(|sel| cloud_chain_member(sel)).any(|member| member == cloud_model);
        let primary = if tenant_chain.is_some() {
            // A tenant's own chain replaces the server's, primary included.
            None
        } else if chain_primary {
            match crate::providers::resolve_chain_hop(&records, cloud_model.as_deref(), &query) {
                Ok(resolved) => Some(resolved),
                Err(error) => {
                    warn!(member = ?cloud_model, %error, "skipping a chain member that no longer resolves");
                    None
                }
            }
        } else {
            crate::providers::resolve_cloud_target(&records, cloud_model.as_deref(), &query).ok()
        };
        match &primary {
            Some(resolved) if is_triage(resolved) => {}
            Some(resolved) if dialed.contains(&(resolved.provider_id.clone(), resolved.model.clone())) => {
                warn!(provider = %resolved.provider_id, model = %resolved.model, "skipping a target that already failed this request");
            }
            Some(resolved) => {
                dialed.push((resolved.provider_id.clone(), resolved.model.clone()));
                let pinned = chain_primary.then(|| resolved.clone());
                plan.push((cloud_model, pinned, resolved.provider_id.clone(), resolved.model.clone()));
            }
            None if chain_primary || tenant_chain.is_some() => {}
            None => {
                let label = cloud_model.clone().unwrap_or_else(|| "auto".to_string());
                plan.push((cloud_model, None, label.clone(), label));
            }
        }
        let members = tenant_chain.as_ref().unwrap_or(&policy.fallback_chain);
        for member in members.iter().filter_map(|sel| cloud_chain_member(sel)) {
            let resolved = if tenant_chain.is_some() {
                match member.as_deref() {
                    Some(hop) => crate::providers::resolve_bound_hop(&records, hop),
                    None => Err(crate::providers::CloudSelectorError(
                        "a bare `cloud` hop is never dialed for a tenant".to_string(),
                    )),
                }
            } else {
                crate::providers::resolve_chain_hop(&records, member.as_deref(), &query)
            };
            match resolved {
                Ok(resolved) if is_triage(&resolved) => {}
                Ok(resolved) => {
                    // A tenant's alias and exact id are one hop (as dialed and priced).
                    let key = if tenant_chain.is_some() {
                        canonical_target(&records, &resolved)
                    } else {
                        (resolved.provider_id.clone(), resolved.model.clone())
                    };
                    if !dialed.contains(&key) {
                        dialed.push(key);
                        let (provider, model) = (resolved.provider_id.clone(), resolved.model.clone());
                        plan.push((None, Some(resolved), provider, model));
                    }
                }
                Err(error) => {
                    let label = member.unwrap_or_else(|| "auto".to_string());
                    warn!(member = %label, error = %error, "cloud.fallback_chain member does not resolve");
                }
            }
        }
        if plan.is_empty() {
            return Err(anyhow!("no cloud target is left: every one already failed this request"));
        }
        let mut failed: Vec<FailedAttempt> = Vec::new();
        let mut hops: Vec<(String, String)> = Vec::new();
        let (mut rate_limited, mut circuit_open, mut transient) = (false, false, false);
        let mut last_label = String::new();
        let mut retry_times: Vec<_> = primary_retry.into_iter().collect();
        let last = plan.len() - 1;
        // A LAN-peer member (an on-demand local engine: a CPU fallback) loads
        // and prefills for minutes: as the final target it gets the walk's
        // whole first-output budget; anywhere else it is an ordinary hop.
        let slow: Vec<bool> = plan
            .iter()
            .map(|(_, _, provider, _)| self.providers.get(provider).is_some_and(|record| record.lan_peer))
            .collect();
        let local_hop = allow_local_fallback && policy.local_fallback;
        // No local hop: the whole walk shares one header budget, split over
        // the hops still to dial, so exhaustion is a real status code.
        let walk_started = tokio::time::Instant::now();
        let own_deadline = (!local_hop).then(|| walk_started + CLOUD_CHAT_NO_LOCAL_BUDGET);
        publish_route_signal(match own_deadline {
            Some(deadline) => RouteSignal::CloudWalk(deadline),
            None => RouteSignal::Other,
        });
        // A caller's walk deadline replaces the standalone header budget:
        // its hops are held to their shares through first output instead.
        let deadline = walk_until.or(own_deadline);
        // Set once an answered hop ran on past its share of the budget.
        let mut overran = false;
        for (index, (target, pinned, provider, model)) in plan.into_iter().enumerate() {
            last_label = model.clone();
            // Kept as the walk goes, so a caller's deadline dropping it
            // mid-hop still leaves the hops that already failed.
            crate::provider::fault_inject::stash_failed_hops(failed.iter().map(trace_hop).collect());
            if slow[index]
                && primary_refused != Some(false)
                && (primary_refused.is_some() || !hops.is_empty())
                && hops.iter().all(|(_, reason)| request_fault(reason))
            {
                // Every target so far refused the request itself: the same
                // request would fail there too, after minutes of loading.
                let reason = "not dialed: every earlier target refused the request itself".to_string();
                warn!(provider = %provider, "skipping the on-demand CPU member: {reason}");
                failed.push(FailedAttempt { stage: Stage::CloudPrimary, provider: provider.clone(), model_key: model, error: reason.clone(), hop: None });
                hops.push((provider, reason));
                continue;
            }
            let now = tokio::time::Instant::now();
            // The final LAN member waits out its slow start. Without a caller
            // deadline it takes no share of the header budget; under one,
            // it keeps its share so a fast hop cannot spend its time.
            let terminal_slow = |hop: usize| slow[hop] && hop == last && !local_hop;
            let slow_here = terminal_slow(index);
            let fast_left = (index..=last).filter(|&hop| !(terminal_slow(hop) && walk_until.is_none())).count();
            let hop_budget = match deadline {
                // A slow (LAN-peer) member: past the header budget the handler
                // streams keepalives while it loads; it has until the caller's
                // walk deadline, else the first-output deadline counted from
                // the walk's start (the handler's deferred stream starts its
                // own 600 s at the header deadline + 2 s, so it outlasts this).
                _ if slow_here => match walk_until {
                    Some(until) => until.saturating_duration_since(now),
                    None => (walk_started + TTFT_TIMEOUT).saturating_duration_since(now),
                },
                // An overrun that also spent the deadline already sent the
                // handler down its deferred path: later hops get the full
                // hop timeout instead of not being dialed.
                Some(deadline) if overran && deadline <= now => CLOUD_CHAT_HOP_TIMEOUT,
                Some(deadline) => {
                    let left = deadline.saturating_duration_since(now);
                    let targets = fast_left.max(1) + usize::from(local_hop);
                    CLOUD_CHAT_HOP_TIMEOUT.min(left / targets as u32)
                }
                None => CLOUD_CHAT_HOP_TIMEOUT,
            };
            let hop = Arc::new(HopState::default());
            let attempt = HOP_STATE.scope(
                Arc::clone(&hop),
                self.route_cloud_target(request.clone(), false, role, target, None, pinned),
            );
            tokio::pin!(attempt);
            let timed_out = |budget: std::time::Duration| {
                let status = hop.status.load(std::sync::atomic::Ordering::SeqCst);
                anyhow::Error::new(CloudReviewerUnavailable {
                    provider: provider.clone(),
                    reason: if status != 0 {
                        format!("HTTP {status}; its error body did not arrive within {:.1} s", budget.as_secs_f64())
                    } else {
                        format!("no response within {:.1} s", budget.as_secs_f64())
                    },
                    circuit_open: false,
                    transient: true,
                    rate_limited: status == 429,
                })
            };
            // Every cloud hop is bounded, so a stalled hop leaves the rest of
            // the chain (and the local hop, if allowed) time to answer.
            let outcome = if hop_budget.is_zero() {
                Err(anyhow::Error::new(CloudReviewerUnavailable {
                    provider: provider.clone(),
                    reason: "not dialed: the cloud header budget is spent".to_string(),
                    circuit_open: false,
                    transient: true,
                    rate_limited: false,
                }))
            } else {
                match tokio::time::timeout(hop_budget, &mut attempt).await {
                    Ok(outcome) => outcome,
                    // The upstream already answered and only its first frame
                    // (the Manifest peek, bounded on its own) is pending: a
                    // healthy slow start is not cut. Later hops keep the
                    // walk's deadline while it has time left.
                    // Not under a caller's walk deadline: there every hop
                    // keeps to its share, so later targets keep theirs.
                    Err(_) if !slow_here && walk_until.is_none() && hop.headers.load(std::sync::atomic::Ordering::SeqCst) => {
                        overran = true;
                        let rest = CLOUD_CHAT_HOP_TIMEOUT.saturating_sub(hop_budget);
                        match tokio::time::timeout(rest, &mut attempt).await {
                            Ok(outcome) => outcome,
                            Err(_) => {
                                self.health.report_failure(&provider);
                                Err(timed_out(CLOUD_CHAT_HOP_TIMEOUT))
                            }
                        }
                    }
                    Err(_) => {
                        // A full-length stall or a confirmed 429/5xx is the
                        // provider's fault; a cut of a silent hop by this
                        // request's shared budget leaves its breaker alone.
                        let status = hop.status.load(std::sync::atomic::Ordering::SeqCst);
                        if matches!(status, 401 | 402) {
                            // The refusal arrived; only its body is slow.
                            self.health.trip(&provider, crate::health::ACCOUNT_FAULT_COOLDOWN);
                        } else if matches!(hop.retry(), Some(HopRetry::Dispatched(_)))
                            && (hop_budget == CLOUD_CHAT_HOP_TIMEOUT
                                || (slow_here && walk_until.is_none())
                                || status == 429
                                || status >= 500)
                        {
                            self.health.report_failure(&provider);
                        }
                        Err(timed_out(hop_budget))
                    }
                }
            };
            let (hop_provider, reason) = match outcome {
                Ok((response, mut info)) => {
                    failed.append(&mut info.failed_attempts);
                    info.failed_attempts = failed;
                    return Ok((response, info));
                }
                Err(error) => match error.downcast::<CloudReviewerUnavailable>() {
                    Ok(unavailable) => {
                        rate_limited |= unavailable.rate_limited;
                        circuit_open |= unavailable.circuit_open;
                        transient = unavailable.transient;
                        (unavailable.provider, unavailable.reason)
                    }
                    // The requested target's own errors (an ambiguous explicit
                    // selector is a 4xx) surface as they are.
                    Err(error) if index == 0 => return Err(error),
                    // A chain member that cannot resolve is one failed hop.
                    Err(error) => {
                        transient = false;
                        (provider, error.to_string())
                    }
                },
            };
            if let Some(retry) = hop.retry() {
                retry_times.push((hop_provider.clone(), retry));
            }
            if index < last {
                warn!(provider = %hop_provider, reason = %reason, "cloud chat hop failed; trying the next cloud.fallback_chain member");
            }
            failed.push(FailedAttempt {
                stage: Stage::CloudPrimary,
                provider: hop_provider.clone(),
                model_key: model,
                error: reason.clone(),
                hop: None,
            });
            hops.push((hop_provider, reason));
        }
        if local_hop {
            // Kept before the local attempt, so a deadline that drops it
            // still leaves the cloud hops for the request's trail.
            crate::provider::fault_inject::stash_failed_hops(failed.iter().map(trace_hop).collect());
            let (provider, reason) = hops.last().cloned().unwrap_or_default();
            let mut record = placeholder_cloud_record();
            record.id = provider;
            let (response, mut info) = self
                .cloud_fallback(
                    request,
                    true,
                    &record,
                    last_label,
                    reason,
                    None,
                    None,
                    circuit_open,
                    transient,
                )
                .await
                .inspect_err(|error| {
                    // Not an exhausted walk, so its error carries no hops:
                    // keep them (the local one classified by its own cause)
                    // for the request's outcome record.
                    let local = ("local".to_string(), None, format!("{:#}", error.root_cause()));
                    crate::provider::fault_inject::stash_failed_hops(
                        failed.iter().map(trace_hop).chain(std::iter::once(local)).collect(),
                    );
                })?;
            info.failed_attempts = failed;
            return Ok((response, info));
        }
        crate::provider::fault_inject::stash_failed_hops(failed.iter().map(trace_hop).collect());
        Err(anyhow::Error::new(CloudChatExhausted {
            hops,
            rate_limited,
            retry_after_secs: retry_times.into_iter()
                .map(|(provider, retry)| {
                    let breaker = self.health.blocked_until(&provider);
                    match retry {
                        HopRetry::Dispatched(hint) => retry_seconds(breaker.max(hint)).unwrap_or(30),
                        HopRetry::BreakerSkipped => retry_seconds(breaker).unwrap_or(0),
                    }
                })
                .min()
                .unwrap_or(30),
        }))
    }

    /// v2 L6 cloud path: resolve the provider registry, try the cloud target
    /// ONCE, then the single `fallback_model` hop (v1 managed shape — chain
    /// widening applies only to the auto pool, never here).
    async fn route_cloud(
        &self,
        request: ChatCompletionRequest,
        allow_local_fallback: bool,
        role: &str,
        cloud_model: Option<String>,
        tier: Option<&str>,
    ) -> Result<(ProviderResponse, RouteInfo)> {
        self.route_cloud_target(request, allow_local_fallback, role, cloud_model, tier, None)
            .await
    }

    /// [`Self::route_cloud`] with an optional target resolved in advance (a
    /// `cloud.fallback_chain` hop): it is dispatched as is, never re-resolved,
    /// and fails if its provider is no longer enabled.
    async fn route_cloud_target(
        &self,
        request: ChatCompletionRequest,
        allow_local_fallback: bool,
        role: &str,
        cloud_model: Option<String>,
        tier: Option<&str>,
        pinned: Option<crate::providers::CloudTarget>,
    ) -> Result<(ProviderResponse, RouteInfo)> {
        let query = self.pool_query(&request, tier);
        let records = self.providers.snapshot();
        let resolution = match pinned {
            Some(target) => Ok(target),
            None => crate::providers::resolve_cloud_target(&records, cloud_model.as_deref(), &query),
        };
        let resolved = match resolution {
            Ok(resolved) => resolved,
            Err(error) => {
                // v1 parity: no usable cloud target is a MANAGED PRIMARY
                // failure (the `fallback_model` hop fires; a reviewer
                // escalates) — EXCEPT an explicit selector ambiguity, which
                // is a 4xx naming the providers (rule (c)).
                let explicit = cloud_model.is_some();
                if explicit && self.providers.cloud_available() {
                    return Err(anyhow::Error::new(error));
                }
                let requested = cloud_model
                    .clone()
                    .unwrap_or_else(|| "auto".to_string());
                let disabled = crate::providers::ProviderRecord {
                    id: "cloud".to_string(),
                    kind: crate::providers::ProviderKind::Manifest,
                    base_url: String::new(),
                    credential_id: None,
                    auto: false,
                    models: Vec::new(),
                    lan_peer: false,
                    enabled: false,
                    monthly_budget_usd: None,
                    budget_mode: crate::providers::BudgetMode::Warn,
                    peer_info: None,
                };
                return self
                    .cloud_fallback(
                        request,
                        allow_local_fallback,
                        &disabled,
                        requested,
                        format!("cloud unavailable: {error}"),
                        None,
                        None,
                        false,
                        false,
                    )
                    .await;
            }
        };
        let Some(record) = records
            .iter()
            .find(|p| p.id == resolved.provider_id && p.enabled)
            .cloned()
        else {
            anyhow::bail!(
                "provider `{}` is no longer enabled",
                resolved.provider_id
            );
        };
        let requested_cloud_model = resolved.model.clone();
        let hop = hop_of(&record.base_url, record.kind);
        let tenant = crate::tenants::current();
        // An exact model id prices (and dials) first. A tenant hop named by
        // an unambiguous alias dials that model's id at its price; untenanted
        // accounting is unchanged.
        let (price, dial_model) = match record.models.iter().find(|m| m.id == resolved.model) {
            Some(model) => (model.price, resolved.model.clone()),
            None if tenant.is_some() => {
                let mut aliased = record.models.iter().filter(|m| m.alias.as_deref() == Some(resolved.model.as_str()));
                match (aliased.next(), aliased.next()) {
                    (Some(model), None) => (model.price, model.id.clone()),
                    _ => (None, resolved.model.clone()),
                }
            }
            None => (None, resolved.model.clone()),
        };
        // A tenant dialing on its own key pays the provider itself.
        let byo = tenant.as_ref().is_some_and(|t| t.provider_keys.contains_key(&record.id));
        let budget_event = self.budget_event(&record);
        let tenant_cost = || {
            let bytes = serde_json::to_vec(&request).map(|v| v.len()).unwrap_or(0);
            // At least one byte per token; bound prompt plus maximum output.
            crate::provider_budget::cost_of(
                price,
                bytes as u64,
                u64::from(request.max_tokens.unwrap_or(crate::tenants::DEFAULT_MAX_OUTPUT_TOKENS)),
            )
        };
        let tenant_already_dialed = |tenant: &crate::tenants::Scope| {
            let hop = (record.id.clone(), dial_model.clone());
            tenant.dialed_hops.lock().unwrap_or_else(|e| e.into_inner()).contains(&hop)
        };

        let mut primary_error: Option<String> = None;
        let mut primary_transient = false;
        let mut primary_rate_limited = false;
        // Decided before any dial: the primary was skipped because its breaker
        // was already open, not because this request failed and opened it.
        let mut skipped_open_breaker = false;
        if tenant.is_some()
            && !price.is_some_and(|p| p.input.is_finite() && p.output.is_finite() && p.input >= 0.0 && p.output >= 0.0)
        {
            // Tenant spend must be metered: a hop with no valid price for
            // this model (a gateway `auto`, an unpriced model, a legacy
            // negative rate loaded from disk) is never dialed.
            warn!(provider = %record.id, model = %resolved.model, "no price for this model; not dialed for a tenant");
            primary_error = Some(format!(
                "provider `{}` has no price for `{}`; refused before dispatch for a metered tenant",
                record.id, resolved.model
            ));
        } else if tenant.is_some() && dial_model.rsplit('/').next().is_some_and(|m| m.eq_ignore_ascii_case("auto")) {
            // A gateway `auto` picks the model upstream: its price is not the bill.
            warn!(provider = %record.id, "gateway auto model; not dialed for a tenant");
            primary_error = Some(format!(
                "provider `{}` would pick the model itself (`auto`); refused before dispatch for a metered tenant",
                record.id
            ));
        } else if tenant.is_some()
            && record.kind == crate::providers::ProviderKind::Anthropic
            && (request.extra.get("tools").is_some_and(|t| t.as_array().is_none_or(|t| !t.is_empty()))
                || request.messages.iter().any(|m| m.role == "tool" || m.tool_calls.as_ref().is_some_and(|c| !c.is_empty())))
        {
            // shortcut: the Anthropic adapter drops tool calls and unlinks tool
            // results; tenant tool use skips such hops until it maps them.
            warn!(provider = %record.id, "tool exchange on an Anthropic hop; not dialed for a tenant");
            primary_error = Some(format!(
                "provider `{}` cannot carry this tool exchange; refused before dispatch for a tenant",
                record.id
            ));
        } else if !byo
            && self
                .budget
                .stop_exhausted(&record.id, record.monthly_budget_usd, record.budget_mode)
        {
            warn!(
                provider = %record.id,
                "Provider over its monthly budget (stop mode) — managed primary failure"
            );
            primary_error = Some(format!(
                "provider `{}` is over its monthly budget ({} mode); refused before dispatch",
                record.id,
                record.budget_mode.as_str()
            ));
        } else if self.health.blocked_until(&record.id).is_some() {
            if HOP_STATE.try_with(|_| ()).is_ok()
                && tenant.as_ref().is_none_or(|tenant| {
                    !tenant_already_dialed(tenant)
                        && tenant.spend.can_reserve(&tenant.id, tenant_cost(), &tenant.budget)
                })
                && !(review_traffic() && self.is_triage_dial(&record, &dial_model))
                && self.adapter_for(&record).await.is_ok()
            {
                note_retry_eligible(HopRetry::BreakerSkipped);
            }
            warn!(provider = %record.id, "Provider circuit open, skipping");
            primary_error = Some(format!("provider `{}` circuit open", record.id));
            skipped_open_breaker = true;
        }

        let mut model_key = requested_cloud_model.clone();
        let mut accepted: Option<crate::provider::SseStream> = None;
        // A tenant's estimated prompt is on disk before the dial: a cancel,
        // timeout or crash after dispatch can never leave upstream work unbilled.
        let mut charge = PromptCharge(None, HOP_STATE.try_with(Arc::clone).ok());
        let mut held = None;
        // A tenant dials with the adapter checked before reserving, so a
        // credential that changes in between cannot fail after the charge.
        let mut prepared = None;
        if primary_error.is_none() {
            if tenant.is_some() {
                // A hop that cannot be dialed (e.g. its key is missing) is
                // never reserved for.
                match self.adapter_for(&record).await {
                    Ok(adapter) => prepared = Some(adapter),
                    Err(error) => primary_error = Some(format!("provider `{}`: {error}", record.id)),
                }
            }
        }
        // The model this hop would actually dial, once per request: a
        // catalog change mid-walk cannot make two plan hops bill one model.
        if let (None, Some(tenant)) = (&primary_error, tenant.as_ref()) {
            if tenant_already_dialed(tenant) {
                primary_error = Some(format!("provider `{}` model `{}` was already dialed for this request", record.id, dial_model));
            }
        }
        if primary_error.is_none() {
            if let Some(tenant) = tenant.as_ref() {
                match tenant.spend.reserve(&tenant.id, tenant_cost(), &tenant.budget) {
                    Ok(reservation) => {
                        tenant.dialed.store(true, std::sync::atomic::Ordering::SeqCst);
                        tenant.dialed_hops.lock().unwrap_or_else(|e| e.into_inner()).push((record.id.clone(), dial_model.clone()));
                        charge.0 = Some((Arc::clone(tenant), reservation));
                    }
                    Err(refusal) => {
                        if refusal == crate::tenants::Refusal::BudgetExhausted {
                            let _ = tenant.refused.set(refusal);
                            // The latest hop's outcome answers: this stop, not an earlier dial.
                            tenant.dialed.store(false, std::sync::atomic::Ordering::SeqCst);
                        }
                        warn!(tenant = %tenant.id, refusal = refusal.kind(), "tenant hop not dialed");
                        primary_error = Some(format!("{}; refused before dispatch", refusal.message()));
                    }
                }
            }
        }
        if primary_error.is_none() {
            let is_manifest = record.kind == crate::providers::ProviderKind::Manifest;
            // A LAN peer runs a local model whose load or prefill can take
            // minutes; a cloud provider answers and streams within seconds.
            let first_output = if is_manifest || record.lan_peer {
                TTFT_TIMEOUT
            } else {
                cloud_first_output_grace()
            };
            let dispatched = tokio::time::timeout(
                first_output,
                ACCOUNT_SCOPE.scope(
                    (Arc::clone(&self.health), record.id.clone()),
                    self.dispatch_provider(&record, &request, role, &dial_model, prepared.clone()),
                ),
            )
            .await
            .unwrap_or_else(|_| {
                Err(crate::provider::ProviderError {
                    message: format!(
                        "provider `{}` sent no response headers within {}s",
                        record.id,
                        first_output.as_secs()
                    ),
                    is_backend_fault: true,
                    status: None,
                })
            });
            match dispatched {
                Ok(ProviderResponse::Stream(stream)) => {
                    // Every provider's stream is peeked before the route
                    // commits: an error frame (quota, rate limit) or a stream
                    // that dies before output falls back instead of reaching
                    // the caller.
                    note_hop_headers();
                    match peek_cloud_stream(stream, is_manifest, first_output).await {
                        ManifestPeek::Accepted { stream, model } => {
                            if let Some(model) = model {
                                model_key = model;
                            }
                            // The reservation stands until the stream meter
                            // replaces it with the bill.
                            held = charge.0.take().map(|(_, reservation)| reservation);
                            // Breaker success is reported when the stream
                            // completes (BudgetCaptureStream): a 200 that
                            // then stalls or drops is not a success.
                            accepted = Some(stream);
                        }
                        ManifestPeek::PseudoError(None) => {
                            charge.refund();
                            // Manifest's bare `model: manifest` sentinel:
                            // reachable but cannot fulfill. Fall back WITHOUT
                            // a breaker failure report.
                            warn!(
                                provider = %record.id,
                                "Manifest returned pseudo-success (model=manifest) — falling back without a breaker failure"
                            );
                            // Manifest signals spent credits this way: say so,
                            // so a review walks its chain instead of escalating.
                            // No cool-down: v1 parity (l6 corpus) keeps the
                            // breaker healthy for this reachable-but-unable
                            // answer; a review's exhausted set skips it.
                            primary_error = Some(
                                "manifest pseudo-success sentinel (credits exhausted or auth refused)"
                                    .to_string(),
                            );
                        }
                        ManifestPeek::PseudoError(Some(message)) => {
                            // An in-band error may follow billed input (e.g.
                            // Anthropic `message_start`): the reservation stands.
                            // An explicit error frame (quota, rate limit) on a
                            // 200: the details travel with the failure so the
                            // caller can classify it. No breaker report.
                            primary_rate_limited = is_rate_limit_text(&message);
                            primary_transient = true;
                            if account_fault(None, &message) {
                                warn!(provider = %record.id, "account fault (credit/quota/credential) — cooling the provider down");
                                self.health.trip(&record.id, crate::health::ACCOUNT_FAULT_COOLDOWN);
                            }
                            let reason = crate::health::account_fault_marker(&message)
                                .or_else(|| primary_rate_limited.then_some("upstream rate limit"))
                                .unwrap_or("upstream stream error");
                            warn!(provider = %record.id, reason, "Provider answered with an error frame before output — falling back");
                            primary_error = Some(format!("provider sent an error frame before output: {reason}"));
                        }
                        ManifestPeek::Failed(error) => {
                            let empty_finish = error.downcast_ref::<EmptyFinish>();
                            // Finished empty with its final usage: bill exactly that.
                            if let Some(EmptyFinish { usage: Some((input, output)) }) = empty_finish {
                                if let Some((tenant, reservation)) = charge.0.take() {
                                    let cost = crate::provider_budget::cost_of(price, *input, *output);
                                    if let Err(error) = tenant.spend.settle(&tenant.id, cost, Some(reservation), true) {
                                        warn!(tenant = %tenant.id, %error, "tenant spend accrual failed");
                                    }
                                    // On the operator's key it counts toward the provider's month too.
                                    if !byo {
                                        if let Err(error) = self.budget.record(&record.id, cost, false, *input, *output) {
                                            debug!(provider = %record.id, %error, "budget accrual failed");
                                        }
                                    }
                                }
                            }
                            warn!(provider = %record.id, error = %error, "Provider stream failed before output, falling back");
                            // A tenant's completed empty answer is not an outage of the shared provider.
                            if !(tenant.is_some() && empty_finish.is_some()) {
                                self.health.report_failure(&record.id);
                            }
                            primary_error = Some(error.to_string());
                            primary_transient = true;
                        }
                    }
                }
                Err(e) => {
                    // A 4xx refusal was not billed; a 5xx (a gateway may have
                    // forwarded it), a 408, a transport failure or a timeout
                    // may have been, so its reservation stands.
                    if e.status.is_some_and(|status| (400..500).contains(&status) && status != 408) {
                        charge.refund();
                    }
                    warn!(provider = %record.id, error = %e, "Provider failed, falling back");
                    if account_fault(e.status, &e.message) {
                        warn!(provider = %record.id, status = ?e.status, "account fault (credit/quota/credential) — cooling the provider down");
                        self.health.trip(&record.id, crate::health::ACCOUNT_FAULT_COOLDOWN);
                    } else if e.is_backend_fault {
                        self.health.report_failure(&record.id);
                    }
                    primary_transient = e.status.is_none()
                        || matches!(e.status, Some(408 | 409 | 429 | 500 | 502 | 503 | 504));
                    primary_rate_limited = e.status == Some(429);
                    primary_error = Some(e.message);
                }
            }
        }

        if let Some(stream) = accepted {
            let request_bytes = serde_json::to_vec(&request).map(|v| v.len()).unwrap_or(0);
            let meter = MeterPlan {
                provider_id: record.id.clone(),
                health_id: crate::tenants::health_key(&record.id),
                byo,
                tenant: tenant.map(|t| (Arc::clone(&t.spend), t.id.clone(), Arc::new(std::sync::Mutex::new(held)))),
                price,
                request_bytes,
                budget_mode: record.budget_mode,
                monthly_budget_usd: record.monthly_budget_usd,
            };
            let response = wrap_with_timeout(stream);
            return Ok((
                response,
                RouteInfo {
                    bonsai_decision: "cloud",
                    effective_provider: Some(record.id.clone()),
                    model_key,
                    failed_attempts: Vec::new(),
                    provider: Some(record.id.clone()),
                    hop,
                    budget: budget_event,
                    meter: Some(meter),
                },
            ));
        }

        self.cloud_fallback(
            request,
            allow_local_fallback,
            &record,
            requested_cloud_model,
            primary_error.unwrap_or_else(|| "provider unavailable".to_string()),
            hop,
            budget_event,
            skipped_open_breaker,
            primary_transient,
        )
        .await
        .map_err(|error| match error.downcast::<CloudReviewerUnavailable>() {
            Ok(mut unavailable) => {
                unavailable.rate_limited = primary_rate_limited;
                anyhow::Error::new(unavailable)
            }
            Err(error) => error,
        })
    }

    /// The v1 managed second step: one `fallback_model` hop, one
    /// FailedAttempt event, then stop on a second failure.
    #[allow(clippy::too_many_arguments)]
    async fn cloud_fallback(
        &self,
        mut request: ChatCompletionRequest,
        allow_local_fallback: bool,
        record: &crate::providers::ProviderRecord,
        requested_cloud_model: String,
        error: String,
        hop: Option<crate::routing_events::HopInfo>,
        budget_event: Option<crate::routing_events::BudgetEvent>,
        skipped_open_breaker: bool,
        transient: bool,
    ) -> Result<(ProviderResponse, RouteInfo)> {
        // Reviewer calls default to allow_local_fallback=false (PRD H3: a
        // cloud reviewer must not silently execute on a local model — wrong
        // rubric; the failure maps to `escalated`). Operators opt in via
        // `review.allow_local_fallback`; the served backend is recorded in
        // RouteInfo provenance either way.
        {
            if !allow_local_fallback {
                return Err(anyhow::Error::new(CloudReviewerUnavailable {
                    provider: record.id.clone(),
                    reason: error,
                    circuit_open: skipped_open_breaker,
                    transient,
                    rate_limited: false,
                }));
            }
            request.model = self.fallback_model.clone();
            let model_key = self.fallback_model.clone();
            let (resp, local_provider) = self
                .try_local_once(request, Stage::CloudFallback)
                .await
                .map_err(|local| {
                    // Context, not a new error: a typed local failure (a
                    // context shortfall's 400) stays downcastable.
                    let cause = format!("{local:#}");
                    // The cloud hop and this one, for the request's trail (a
                    // walk calling this replaces them with all its hops).
                    crate::provider::fault_inject::stash_failed_hops(vec![
                        (record.id.clone(), Some(requested_cloud_model.clone()), error.clone()),
                        ("local".to_string(), None, cause.clone()),
                    ]);
                    local.context(format!("every target failed: cloud ({error}); local fallback ({cause})"))
                })?;
            // The last target: an empty or broken local stream is exhaustion,
            // not an empty success.
            let ProviderResponse::Stream(stream) = resp;
            let mut model_key = model_key;
            let resp = match peek_cloud_stream(stream, false, TTFT_TIMEOUT).await {
                ManifestPeek::Accepted { stream, model } => {
                    // The model the engine says served, over the alias asked.
                    if let Some(model) = model {
                        model_key = model;
                    }
                    ProviderResponse::Stream(stream)
                }
                ManifestPeek::PseudoError(message) => {
                    let cause = format!("sent an error before output ({})", message.unwrap_or_else(|| "unknown".to_string()));
                    crate::provider::fault_inject::stash_failed_hops(vec![
                        (record.id.clone(), Some(requested_cloud_model.clone()), error.clone()),
                        ("local".to_string(), None, cause.clone()),
                    ]);
                    return Err(anyhow!("every target failed: cloud ({error}); local fallback {cause}"))
                }
                ManifestPeek::Failed(local) => {
                    crate::provider::fault_inject::stash_failed_hops(vec![
                        (record.id.clone(), Some(requested_cloud_model.clone()), error.clone()),
                        ("local".to_string(), None, format!("{local:#}")),
                    ]);
                    return Err(anyhow!("every target failed: cloud ({error}); local fallback ({local:#})"))
                }
            };
            Ok((
                resp,
                RouteInfo {
                    bonsai_decision: "cloud",
                    effective_provider: Some(local_provider),
                    model_key,
                    failed_attempts: vec![FailedAttempt {
                        stage: Stage::CloudPrimary,
                        provider: record.id.clone(),
                        model_key: requested_cloud_model,
                        error,
                        hop,
                    }],
                    provider: None,
                    hop: None,
                    budget: budget_event,
                    meter: None,
                },
            ))
        }
    }

    /// Pool-relevant features of one request (ctx/tools/tier + stop-mode
    /// budget exclusions).
    fn pool_query(
        &self,
        request: &ChatCompletionRequest,
        tier: Option<&str>,
    ) -> crate::providers::PoolQuery {
        let approx_tokens = request
            .messages
            .iter()
            .chain(std::iter::empty())
            .map(|m| {
                serde_json::to_vec(&m.content)
                    .map(|v| (v.len() as u64).div_ceil(4))
                    .unwrap_or(0)
            })
            .sum::<u64>()
            .max(serde_json::to_vec(request).map(|v| v.len() as u64).unwrap_or(0).div_ceil(4));
        let needs_tools = request
            .extra
            .get("tools")
            .and_then(serde_json::Value::as_array)
            .is_some_and(|tools| !tools.is_empty());
        let records = self.providers.snapshot();
        crate::providers::PoolQuery {
            approx_tokens,
            needs_tools,
            tier: tier.and_then(crate::providers::ModelTier::parse),
            over_budget: {
                // A tenant's own key is not held to the operator's budget.
                let mut over = self.budget.stop_excluded(&records);
                over.retain(|id| crate::tenants::provider_key(id).is_none());
                over
            },
            // A review's pool pick never lands on the triage model.
            never: if review_traffic() { self.triage_identity().into_iter().collect() } else { Vec::new() },
        }
    }

    /// The budget badge/event for a provider route (None when the provider has
    /// no configured budget).
    fn budget_event(
        &self,
        record: &crate::providers::ProviderRecord,
    ) -> Option<crate::routing_events::BudgetEvent> {
        let budget = record.monthly_budget_usd?;
        let spent = self.budget.spent(&record.id);
        Some(crate::routing_events::BudgetEvent {
            provider: record.id.clone(),
            mode: record.budget_mode.as_str().to_string(),
            state: if spent >= budget { "over" } else { "ok" }.to_string(),
            month: self.budget.month(),
            spent_usd: spent,
            monthly_budget_usd: budget,
        })
    }

    /// Resolve a provider credential id (`env:NAME` / `file:PATH` references
    /// from the v1 migration, or a credentials-store record id).
    fn resolve_provider_credential(&self, credential_id: &str) -> Result<String> {
        if let Some(var) = credential_id.strip_prefix("env:") {
            return std::env::var(var).with_context(|| {
                format!("provider credential env var `{var}` is unset")
            });
        }
        if let Some(path) = credential_id.strip_prefix("file:") {
            let text = std::fs::read_to_string(path)
                .with_context(|| format!("reading provider credential file `{path}`"))?;
            return Ok(text.trim().to_string());
        }
        // The vault file is authoritative (rotations land immediately);
        // `resolve_live` falls back to the in-memory copy for test stores.
        let secret = self.credentials.resolve_live(credential_id)?;
        Ok(secret.expose().to_string())
    }

    /// Build (or reuse) the outbound adapter for one provider. The cache key
    /// includes a credential fingerprint so rotation takes over immediately.
    async fn adapter_for(
        &self,
        record: &crate::providers::ProviderRecord,
    ) -> Result<ProviderAdapter> {
        let credential = crate::tenants::provider_key(&record.id).or_else(|| record.credential_id.clone());
        let secret = match credential.as_deref() {
            Some(id) => Some(self.resolve_provider_credential(id)?),
            None => None,
        };
        let fingerprint = fingerprint_of(record, secret.as_deref());
        // Tenant traffic gets its own adapter (no redirects);
        // provider ids never contain `/`, so the keys cannot collide.
        let tenant = crate::tenants::current().is_some();
        let anthropic = record.kind == crate::providers::ProviderKind::Anthropic;
        if let Some(secret) = secret.as_deref() {
            let header = if anthropic {
                reqwest::header::HeaderValue::from_str(secret)
            } else {
                reqwest::header::HeaderValue::from_str(&format!("Bearer {secret}"))
            };
            header.map_err(|_| anyhow!("credential is not a valid header value"))?;
        }
        let suffix = if anthropic { "messages" } else { "chat/completions" };
        let base = reqwest::Url::parse(&record.base_url).map_err(|error| anyhow!("base URL is not valid: {error}"))?;
        if !matches!(base.scheme(), "http" | "https") || base.host_str().is_none_or(str::is_empty) {
            anyhow::bail!("base URL is not an http(s) endpoint");
        }
        // Appending the path must not change where the key is sent.
        let endpoint = reqwest::Url::parse(&format!("{}/{suffix}", record.base_url.trim_end_matches('/'))).ok();
        if endpoint.as_ref().map(|e| (e.host_str(), e.port_or_known_default())) != Some((base.host_str(), base.port_or_known_default())) {
            anyhow::bail!("base URL does not keep its host on the {suffix} endpoint");
        }
        let key = if tenant { format!("{}/tenant", record.id) } else { record.id.clone() };
        {
            let cache = self.provider_adapters.lock().await;
            if let Some(cached) = cache.get(&key) {
                if cached.fingerprint == fingerprint {
                    return Ok(cached.adapter.clone());
                }
            }
        }
        let adapter = match record.kind {
            crate::providers::ProviderKind::Anthropic => {
                ProviderAdapter::Anthropic(Arc::new(
                    crate::provider::anthropic::AnthropicProvider::new_for(
                        record.id.clone(),
                        record.base_url.clone(),
                        secret,
                        tenant,
                    ),
                ))
            }
            _ => ProviderAdapter::OpenAi(Arc::new(
                // Operator drills match caller-supplied Pimp identities: never on tenant traffic.
                if tenant {
                    OpenAiProvider::new_for(record.id.clone(), record.base_url.clone(), secret, tenant)
                } else {
                    OpenAiProvider::new_for(record.id.clone(), record.base_url.clone(), secret, tenant).with_drills()
                },
            )),
        };
        let mut cache = self.provider_adapters.lock().await;
        cache.insert(
            key,
            CachedAdapter {
                fingerprint,
                adapter: adapter.clone(),
            },
        );
        Ok(adapter)
    }

    /// One provider dispatch. Only `lan_peer` providers receive the forwarded
    /// effective `x-brainrouter-role` header (distributed roles).
    async fn dispatch_provider(
        &self,
        record: &crate::providers::ProviderRecord,
        request: &ChatCompletionRequest,
        role: &str,
        model: &str,
        prepared: Option<ProviderAdapter>,
    ) -> Result<ProviderResponse, crate::provider::ProviderError> {
        let adapter = match prepared {
            Some(adapter) => Ok(adapter),
            None => self.adapter_for(record).await,
        }
        .map_err(|error| {
            crate::provider::ProviderError {
                message: format!("provider `{}`: {error}", record.id),
                is_backend_fault: false,
                status: None,
            }
        })?;
        let review = review_traffic();
        if review && self.is_triage_dial(record, model) {
            warn!(provider = %record.id, model, "refusing to dial the triage model for a review");
            // Nothing was sent: a tenant's reservation for this hop is refunded.
            let _ = HOP_STATE.try_with(|hop| hop.unsent.store(true, std::sync::atomic::Ordering::SeqCst));
            return Err(crate::provider::ProviderError {
                message: format!("the triage route ({}) never serves reviews", crate::config::TRIAGE_SELECTOR),
                is_backend_fault: false,
                status: None,
            });
        }
        let mut request = request.clone();
        request.model = model.to_string();
        // A review stays a review on the peer (its own triage guard runs),
        // even when `subs` set the local role.
        let forwarded = record.lan_peer.then_some(if review { "review" } else { role });
        note_retry_eligible(HopRetry::Dispatched(None));
        adapter.chat(request, forwarded).await
    }

    /// Whether dialing `model` on `record` reaches the triage model: its
    /// canonical id (an alias counts), or the provider's own `auto` pick when
    /// the triage model lives on that gateway (it could answer with it).
    fn is_triage_dial(&self, record: &crate::providers::ProviderRecord, model: &str) -> bool {
        let Some((provider, triage)) = self.triage_identity() else { return false };
        if record.id != provider {
            return false;
        }
        let canonical = record.model_match(model).map_or(model, |m| m.id.as_str());
        canonical == triage || (model == "auto" && record.kind == crate::providers::ProviderKind::Manifest)
    }

    /// `cloud.triage_model` as (provider, canonical model id), resolved
    /// strictly against its named, enabled provider (never reinterpreted).
    fn triage_identity(&self) -> Option<(String, String)> {
        let Selector::CloudId(id) = parse_selector(self.cloud_chat.triage_model.as_deref()?) else { return None };
        let (provider, model) = id.split_once('/')?;
        let record = self.providers.get(provider).filter(|record| record.enabled)?;
        let canonical = record.model_match(model).map_or_else(|| model.to_string(), |m| m.id.clone());
        Some((provider.to_string(), canonical))
    }

    /// v2 L6 provider Test: one cheap completion probe with the provider's
    /// kind-specific auth headers.
    pub async fn probe_provider(&self, id: &str) -> Result<serde_json::Value> {
        let record = self
            .providers
            .get(id)
            .with_context(|| format!("unknown provider `{id}`"))?;
        let adapter = self.adapter_for(&record).await?;
        // Probe the provider's FIRST declared model; the migrated manifest
        // provider passes its v1 wire value. Never invent a fake model id.
        let model = match record.models.first() {
            Some(model) => model.id.clone(),
            None if record.kind == crate::providers::ProviderKind::Manifest => {
                "auto".to_string()
            }
            None => anyhow::bail!(
                "provider `{}` declares no models to probe; add a model or use the manifest kind",
                record.id
            ),
        };
        let request = match record.kind {
            crate::providers::ProviderKind::Anthropic => {
                crate::provider::anthropic::AnthropicProvider::probe_request(&model)
            }
            _ => ChatCompletionRequest {
                model: model.clone(),
                messages: vec![ChatMessage {
                    role: "user".to_string(),
                    content: Some(serde_json::Value::String("ping".to_string())),
                    name: None,
                    tool_calls: None,
                    tool_call_id: None,
                    extra: Default::default(),
                }],
                stream: Some(true),
                temperature: None,
                max_tokens: Some(16),
                top_p: None,
                stop: None,
                extra: serde_json::Value::Null,
            },
        };
        adapter.chat(request, None).await.map_err(|e| anyhow!(e.message))?;
        Ok(serde_json::json!({
            "ok": true,
            "provider": record.id,
            "kind": record.kind.as_str(),
            "model": model,
        }))
    }

    /// v2 L6 LAN expose preview: every model string this request may
    /// dispatch upstream, computed with the SAME helpers dispatch uses
    /// (card resolution, decision slot, chain, cloud resolution) plus the
    /// alias axes (`swap_catalog` alias, provider id/alias). The LAN listener
    /// requires every candidate to be exposed, so a managed substitution
    /// (local ⇒ `fallback_model`, subs ⇒ `subs_model`, auto ⇒ decision chain,
    /// cloud ⇒ pool top/fallback) cannot escape the expose list.
    pub async fn expose_candidates(
        &self,
        request: &ChatCompletionRequest,
        role_header: &str,
        cwd: &str,
    ) -> Vec<String> {
        // Previewed under the same review scope dispatch uses, so pool picks
        // match (a review never resolves to the triage model).
        let preview = self.expose_candidates_inner(request, role_header, cwd);
        if matches!(Role::parse(role_header), Ok(Role::Review)) && !review_traffic() {
            REVIEW_TRAFFIC.scope((), preview).await
        } else {
            preview.await
        }
    }

    async fn expose_candidates_inner(
        &self,
        request: &ChatCompletionRequest,
        role_header: &str,
        cwd: &str,
    ) -> Vec<String> {
        let mut out: Vec<String> = Vec::new();
        let header_role = Role::parse(role_header).unwrap_or(Role::Main);
        let selector = parse_selector(&request.model);
        let role = if selector == Selector::Subs { Role::Subagent } else { header_role };
        let explicit = selector.is_explicit();
        let via_subs = selector == Selector::Subs;
        let project = if explicit || !self.cards.has_scoped_cards() {
            None
        } else {
            self.resolve_project(cwd).await
        };
        let target = if explicit {
            selector
        } else {
            let assignment = self.cards.assignment(role, project.as_deref());
            let compiled = parse_selector(&assignment);
            if selector == Selector::Subs && compiled == Selector::Subs {
                Selector::Auto
            } else {
                compiled
            }
        };
        // The model `cloud/triage` actually dials (never for a review).
        let target = if target == parse_selector(crate::config::TRIAGE_SELECTOR) {
            match self.cloud_chat.triage_model.as_deref() {
                Some(model) if header_role != Role::Review => parse_selector(model),
                _ => return out,
            }
        } else {
            target
        };
        let review_strict = role == Role::Review;
        // Capture before the match consumes the selector.
        let cloud_model = match &target {
            Selector::CloudId(model) => Some(model.clone()),
            _ => None,
        };
        // Cloud stand-ins a failing local (or auto-cloud) primary may reach.
        let stand_ins = matches!(target, Selector::Local | Selector::Bare(_) | Selector::Subs | Selector::Auto)
            && self.stand_in_allowed(role, project.as_deref(), cwd).await;
        if stand_ins {
            let query = self.pool_query(request, None);
            let records = self.providers.snapshot();
            for member in self.cloud_chat.fallback_chain.iter().filter_map(|sel| cloud_chain_member(sel)) {
                if let Ok(resolved) = crate::providers::resolve_chain_hop(&records, member.as_deref(), &query) {
                    self.push_cloud_candidate(&mut out, &resolved);
                }
            }
        }
        match target {
            Selector::Local => self.push_expose_candidate(&mut out, &self.fallback_model),
            Selector::Subs => {
                let subs = self
                    .subs_model
                    .clone()
                    .unwrap_or_else(|| self.fallback_model.clone());
                self.push_expose_candidate(&mut out, &subs);
            }
            Selector::Bare(key) => self.push_expose_candidate(&mut out, &key),
            Selector::Cloud | Selector::CloudId(_) => {
                let query = self.pool_query(request, None);
                let records = self.providers.snapshot();
                let policy = &self.cloud_chat;
                // Dispatch never dials the triage model for review traffic
                // (a `review` header even when `subs` set the role).
                let triage = if review_strict || header_role == Role::Review { self.triage_identity() } else { None };
                // A primary naming a chain member resolves strictly, as in
                // `route_cloud_chat`.
                let chain_primary = cloud_model.is_some()
                    && policy.fallback_chain.iter().filter_map(|sel| cloud_chain_member(sel)).any(|member| member == cloud_model);
                let mut targets: Vec<_> = if chain_primary {
                    crate::providers::resolve_chain_hop(&records, cloud_model.as_deref(), &query).into_iter().collect()
                } else {
                    crate::providers::resolve_cloud_target(&records, cloud_model.as_deref(), &query).into_iter().collect()
                };
                if policy.is_active() {
                    for member in policy.fallback_chain.iter().filter_map(|sel| cloud_chain_member(sel)) {
                        targets.extend(crate::providers::resolve_chain_hop(&records, member.as_deref(), &query));
                    }
                }
                for resolved in targets {
                    if triage.is_none() || triage != Some(canonical_target(&records, &resolved)) {
                        self.push_cloud_candidate(&mut out, &resolved);
                    }
                }
                if !review_strict && (!policy.is_active() || policy.local_fallback) {
                    self.push_expose_candidate(&mut out, &self.fallback_model);
                }
            }
            Selector::Auto => {
                if via_subs && self.subs_model.is_some() {
                    let subs = self.subs_model.clone().unwrap_or_default();
                    self.push_expose_candidate(&mut out, &subs);
                    return out;
                }
                let policy = self.cards.policy_for(project.as_deref());
                let raw_bytes = serde_json::to_vec(request).map(|v| v.len()).unwrap_or(0);
                let features = RequestFeatures::extract(
                    request,
                    raw_bytes,
                    role.as_str(),
                    "auto",
                    policy.privacy,
                    policy.quality,
                    project.as_deref().unwrap_or_default(),
                );
                let mut outcome = self.slot.decide(&features).await;
                DecisionSlot::clamp(&mut outcome, policy.privacy, policy.quality);
                match outcome.decision.route {
                    // A proxied review walks the cloud chat chain untiered,
                    // with no local hop (route_slot), like a `cloud` card.
                    SlotRoute::Cloud if review_strict => {
                        let query = self.pool_query(request, None);
                        let records = self.providers.snapshot();
                        // Dispatch never dials the triage model for a review.
                        let triage = self.triage_identity();
                        let mut targets: Vec<_> = crate::providers::resolve_cloud_target(&records, None, &query).into_iter().collect();
                        if self.cloud_chat.is_active() {
                            for member in self.cloud_chat.fallback_chain.iter().filter_map(|sel| cloud_chain_member(sel)) {
                                targets.extend(crate::providers::resolve_chain_hop(&records, member.as_deref(), &query));
                            }
                        }
                        for resolved in targets {
                            if triage.as_ref() != Some(&canonical_target(&records, &resolved)) {
                                self.push_cloud_candidate(&mut out, &resolved);
                            }
                        }
                    }
                    SlotRoute::Cloud => {
                        let tier = outcome.decision.tier.as_str().to_string();
                        let query = self.pool_query(request, Some(tier.as_str()));
                        if let Ok(resolved) = crate::providers::resolve_cloud_target(
                            &self.providers.snapshot(),
                            None,
                            &query,
                        ) {
                            self.push_cloud_candidate(&mut out, &resolved);
                        }
                        // route_slot always allows the managed fallback.
                        self.push_expose_candidate(&mut out, &self.fallback_model);
                    }
                    SlotRoute::Local => {
                        let fast = matches!(outcome.decision.tier, crate::decision::Tier::Fast);
                        let candidates = self
                            .chain_candidates(features.approx_prompt_tokens, fast)
                            .await;
                        for candidate in candidates {
                            self.push_expose_candidate(&mut out, &candidate);
                        }
                    }
                }
            }
        }
        out
    }

    /// Add a dispatchable model plus its alias-resolved forms (swap catalog
    /// alias, provider id/alias), so the LAN check covers the POST-alias wire
    /// value, not just the selector spelling.
    /// A resolved cloud target: its wire model and that provider's canonical
    /// id only (an alias is never re-resolved across other providers).
    fn push_cloud_candidate(&self, out: &mut Vec<String>, target: &crate::providers::CloudTarget) {
        let records = self.providers.snapshot();
        let (_, canonical) = canonical_target(&records, target);
        for variant in [target.model.clone(), canonical] {
            if !variant.is_empty() && !out.contains(&variant) {
                out.push(variant);
            }
        }
    }

    fn push_expose_candidate(&self, out: &mut Vec<String>, model: &str) {
        if model.is_empty() {
            return;
        }
        let mut variants = vec![model.to_string()];
        if let Some(swap) = &self.swap {
            if let Some(resolved) = swap.catalog().resolve_alias(model) {
                if resolved != model {
                    variants.push(resolved);
                }
            }
        }
        if let Some((_, resolved)) =
            crate::providers::resolve_bare_model(&self.providers.snapshot(), model)
        {
            if resolved != model {
                variants.push(resolved);
            }
        }
        for variant in variants {
            if !out.contains(&variant) {
                out.push(variant);
            }
        }
    }

    /// v2 L6: `cloud_available` replaces the v1 manifest-only flag at every
    /// admission consumer.
    pub fn cloud_available(&self) -> bool {
        self.providers.cloud_available()
    }

    pub fn providers(&self) -> &Arc<crate::providers::ProviderStore> {
        &self.providers
    }

    pub fn budget(&self) -> &Arc<crate::provider_budget::ProviderBudget> {
        &self.budget
    }

    /// Live per-provider breaker state (`healthy|degraded|open`).
    pub fn health_state(&self, provider_id: &str) -> &'static str {
        self.health.state(provider_id)
    }
    /// Typed selection predicate: would the router dial this provider right
    /// now? Same `is_healthy` rule used by cloud routing (`degraded` still
    /// selectable; `broken` selectable only after the cooldown).
    pub fn provider_is_healthy(&self, provider_id: &str) -> bool {
        self.health.is_healthy(provider_id)
    }

    /// P5 Part C: pre-dispatch probe for a `review.fallback_chain` member.
    /// A member qualified to an enabled LAN-peer provider must pass both the
    /// breaker and a 1.5 s liveness probe against its `/models` endpoint
    /// (ANY HTTP response — including an auth rejection — counts as up; only
    /// connect failure/timeout is down). All other members defer to the
    /// dispatch-time breaker and are admitted here.
    pub async fn chain_member_ready(&self, member: &crate::roles::ModelChoice) -> bool {
        // A hop naming no configured provider or registered model would be
        // dispatched as another provider's passthrough id: skip it.
        if let crate::roles::ModelChoice::Cloud { model } = member {
            let query = crate::providers::PoolQuery::default();
            if crate::providers::resolve_chain_hop(&self.providers.snapshot(), model.as_deref(), &query).is_err() {
                return false;
            }
        }
        let Some(provider_id) = Self::qualified_provider_id(member) else {
            return true;
        };
        let Some(record) = self.providers.get(&provider_id) else {
            return true; // unknown provider: dispatch surfaces the config error
        };
        if !record.lan_peer || !record.enabled {
            return true;
        }
        if !self.health.is_healthy(&provider_id) {
            return false;
        }
        let Ok(client) = reqwest::Client::builder()
            .timeout(std::time::Duration::from_millis(1500))
            .build()
        else {
            return true;
        };
        let url = format!("{}/models", record.base_url.trim_end_matches('/'));
        let mut request = client.get(&url);
        // Auth mirrors the peer-info probe; resolution failure probes unauth —
        // a 401 still proves the peer is alive.
        if let Some(id) = record.credential_id.as_deref().map(str::trim).filter(|v| !v.is_empty()) {
            let token = if let Some(var) = id.strip_prefix("env:") {
                std::env::var(var).ok()
            } else if let Some(path) = id.strip_prefix("file:") {
                std::fs::read_to_string(path).ok().map(|v| v.trim().to_string())
            } else {
                self.credentials
                    .resolve(id)
                    .ok()
                    .map(|secret| secret.expose().to_string())
            };
            if let Some(token) = token {
                request = request.bearer_auth(token);
            }
        }
        match request.send().await {
            Ok(_response) => true,
            Err(_) => false,
        }
    }

    /// First path segment of a qualified `cloud/<provider>/<model>` choice,
    /// when qualified (`Some`).
    fn qualified_provider_id(member: &crate::roles::ModelChoice) -> Option<String> {
        let id = member.model()?;
        let (first, rest) = id.split_once('/')?;
        (!rest.is_empty() && !first.is_empty())
            .then(|| first.to_string())
    }

    /// Managed local path (the `local` selector): v1 semantics — route to
    /// `fallback_model` with the one-`fallback_model`-retry hop
    /// (`allow_fallback`, short-circuited when requested == fallback).
    /// Open a provider's breaker for the account-fault cool-down: a review
    /// whose stream reported spent credit mid-answer calls this so later
    /// requests skip the provider instead of redialing it.
    pub fn cool_down_provider(&self, provider_id: &str) {
        self.health.trip(provider_id, crate::health::ACCOUNT_FAULT_COOLDOWN);
    }

    /// The configured cloud chat chain as stand-ins for a primary that failed
    /// before any output (a local engine down, loading, out of memory, 503 or
    /// refusing; or an auto-selected cloud target). The first stand-in that
    /// resolves leads; the cloud walk takes the rest of the chain after it.
    /// The primary's failure is recorded as the first failed hop; the served
    /// model is the route's `model_key`. The walk ends by the request's
    /// first-output deadline with a clear error, never a hang. Without a
    /// resolvable stand-in the primary's error surfaces.
    #[allow(clippy::too_many_arguments)]
    async fn walk_stand_ins(
        &self,
        started: Instant,
        request: ChatCompletionRequest,
        role: &str,
        primary_error: anyhow::Error,
        allow_local: bool,
        failed_stage: Stage,
        failed_provider: &str,
        exclude: Option<(String, String)>,
        primary_retry: Option<HopRetry>,
    ) -> Result<(ProviderResponse, RouteInfo)> {
        // The failed hop as dialed: a pinned pool pick names its provider and
        // model, not the generic label and the request's selector.
        let (failed_provider, failed_model) = exclude
            .clone()
            .unwrap_or_else(|| (failed_provider.to_string(), request.model.clone()));
        let failed_provider = failed_provider.as_str();
        let query = self.pool_query(&request, None);
        let records = self.providers.snapshot();
        let first = self
            .cloud_chat
            .fallback_chain
            .iter()
            .filter_map(|sel| cloud_chain_member(sel))
            .find(|member| {
                crate::providers::resolve_chain_hop(&records, member.as_deref(), &query).is_ok_and(|target| {
                    exclude.as_ref() != Some(&(target.provider_id.clone(), target.model.clone()))
                })
            });
        let mut until = tokio::time::Instant::from_std(started) + TTFT_TIMEOUT;
        if primary_error.downcast_ref::<crate::engine_hipfire::ContextShortfall>().is_some() {
            // The handler holds headers only for the cloud walk's published
            // budget: finish inside it so an unserved shortfall is still its
            // 400, not a committed 200.
            until = until.min(
                tokio::time::Instant::now() + CLOUD_CHAT_NO_LOCAL_BUDGET.saturating_sub(Duration::from_secs(1)),
            );
        }
        let Some(first) = first else {
            // No stand-in resolves: the permitted local fallback is the last
            // target.
            if allow_local && self.cloud_chat.local_fallback {
                let mut local_request = request;
                local_request.model = self.fallback_model.clone();
                let attempt = async {
                    let (response, provider) = self.try_local_once(local_request, Stage::CloudFallback).await?;
                    let ProviderResponse::Stream(stream) = response;
                    let wait = until.saturating_duration_since(tokio::time::Instant::now());
                    match peek_cloud_stream(stream, false, wait).await {
                        ManifestPeek::Accepted { stream, model } => Ok((ProviderResponse::Stream(stream), provider, model)),
                        ManifestPeek::PseudoError(message) => Err(anyhow!(
                            "local fallback sent an error before output: {}",
                            message.unwrap_or_else(|| "unknown".to_string())
                        )),
                        ManifestPeek::Failed(error) => Err(error),
                    }
                };
                return match tokio::time::timeout_at(until, attempt).await {
                    Ok(Ok((response, provider, model))) => Ok((
                        response,
                        RouteInfo {
                            bonsai_decision: "cloud",
                            effective_provider: Some(provider),
                            model_key: model.unwrap_or_else(|| self.fallback_model.clone()),
                            failed_attempts: vec![FailedAttempt {
                                stage: failed_stage,
                                provider: failed_provider.to_string(),
                                model_key: failed_model.clone(),
                                error: format!("{primary_error:#}"),
                                hop: None,
                            }],
                            provider: None,
                            hop: None,
                            budget: None,
                            meter: None,
                        },
                    )),
                    Ok(Err(local)) => {
                        let cause = format!("{local:#}");
                        crate::provider::fault_inject::stash_failed_hops(vec![
                            (failed_provider.to_string(), Some(failed_model.clone()), format!("{primary_error:#}")),
                            ("local".to_string(), None, cause.clone()),
                        ]);
                        Err(local.context(format!("every target failed: {primary_error:#}; local fallback ({cause})")))
                    }
                    Err(_) => {
                        crate::provider::fault_inject::stash_failed_hops(vec![
                            (failed_provider.to_string(), Some(failed_model.clone()), format!("{primary_error:#}")),
                            ("local".to_string(), None, "no output before the request deadline".to_string()),
                        ]);
                        Err(anyhow!("every target failed: {primary_error:#}; local fallback sent no output before the request deadline"))
                    }
                };
            }
            crate::provider::fault_inject::stash_failed_hops(vec![(failed_provider.to_string(), Some(failed_model.clone()), format!("{primary_error:#}"))]);
            return Err(primary_error);
        };
        let requested = failed_model;
        let primary_hop = || (failed_provider.to_string(), Some(requested.clone()), format!("{primary_error:#}"));
        warn!(error = %primary_error, "primary failed before output; walking the cloud chat chain");
        let primary_refused = Some(primary_request_fault(&primary_error));
        let primary_retry = primary_retry.map(|hint| (failed_provider.to_owned(), hint));
        let walk = self.route_cloud_chat(request, allow_local, role, first, true, Some(until), exclude, primary_refused, primary_retry);
        match tokio::time::timeout_at(until, walk).await {
            Ok(Ok((response, mut info))) => {
                info.failed_attempts.insert(
                    0,
                    FailedAttempt {
                        stage: failed_stage,
                        provider: failed_provider.to_string(),
                        model_key: requested,
                        error: format!("{primary_error:#}"),
                        hop: None,
                    },
                );
                Ok((response, info))
            }
            // A local context shortfall stays the typed cause (a 400 the
            // caller can act on) when no stand-in could take the request.
            Ok(Err(cloud_error))
                if primary_error.downcast_ref::<crate::engine_hipfire::ContextShortfall>().is_some() =>
            {
                // The typed 400 stays the error; its walk's hops are kept.
                keep_primary_hop(primary_hop());
                Err(primary_error.context(format!("every cloud stand-in failed too ({cloud_error:#})")))
            }
            Err(_) if primary_error.downcast_ref::<crate::engine_hipfire::ContextShortfall>().is_some() => {
                keep_primary_hop(primary_hop());
                Err(primary_error.context("no cloud stand-in answered before the request deadline"))
            }
            Ok(Err(mut cloud_error)) => {
                // The primary is hop 0 of the walk's trail (and of the
                // exhausted error the caller sees).
                if let Some(exhausted) = cloud_error.downcast_mut::<CloudChatExhausted>() {
                    exhausted.hops.insert(0, (failed_provider.to_string(), format!("{primary_error:#}")));
                    // A rate-limited primary makes the whole walk rate-limited.
                    exhausted.rate_limited |= match primary_error.downcast_ref::<CloudReviewerUnavailable>() {
                        Some(unavailable) => unavailable.rate_limited,
                        None => hop_failure(&format!("{:#}", primary_error.root_cause())).1 == "rate_limited",
                    };
                }
                keep_primary_hop(primary_hop());
                Err(cloud_error.context(format!(
                    "the primary failed ({primary_error:#}) and every cloud stand-in failed too"
                )))
            }
            Err(_) => {
                keep_primary_hop(primary_hop());
                Err(anyhow!(
                    "the primary failed ({primary_error:#}) and no cloud stand-in answered before the request deadline"
                ))
            }
        }
    }

    /// Whether a request of this role could have a cloud stand-in at all
    /// (no project lookup; `stand_in_allowed` decides before a walk).
    fn stand_in_possible(&self, role: Role) -> bool {
        !matches!(role, Role::Review) && self.has_cloud_stand_in()
    }

    fn has_cloud_stand_in(&self) -> bool {
        // Any configured member counts; whether it resolves is decided per
        // request by `walk_stand_ins`.
        self.cloud_chat.fallback_chain.iter().any(|sel| cloud_chain_member(sel).is_some())
    }

    /// Whether a non-review request may use cloud stand-ins: never for a
    /// local-only (privacy) project. An explicit pick skips card resolution,
    /// so its project is resolved here.
    async fn stand_in_allowed(&self, role: Role, project: Option<&str>, cwd: &str) -> bool {
        if matches!(role, Role::Review) || !self.has_cloud_stand_in() {
            return false;
        }
        let resolved;
        let project = match project {
            Some(project) => Some(project),
            // The cwd is gone: its project (and privacy) cannot be known, so
            // a scoped policy may forbid the cloud. Stay local.
            None if self.cards.has_scoped_cards() && !cwd.is_empty() && std::fs::canonicalize(cwd).is_err() => {
                return false;
            }
            None if self.cards.has_scoped_cards() => {
                // A short grace, not the request path's 120 s: a directory
                // outside any Git checkout must not stall a failover; it
                // takes the global policy.
                resolved = self.resolve_project_with(cwd, STAND_IN_PROJECT_GRACE, None).await;
                resolved.as_deref()
            }
            None => None,
        };
        self.cards.policy_for(project).privacy != crate::roles::Privacy::LocalOnly
    }

    /// An auto-selected cloud target that fails walks the cloud chat chain
    /// (when one is configured) before the managed local fallback.
    async fn slot_cloud(
        &self,
        started: Instant,
        request: ChatCompletionRequest,
        role: Role,
        tier: &str,
        allow_local_fallback: bool,
    ) -> Result<(ProviderResponse, RouteInfo)> {
        if matches!(role, Role::Review) {
            return self.route_cloud(request, allow_local_fallback, role.as_str(), None, Some(tier)).await;
        }
        if !self.has_cloud_stand_in() {
            return self.route_cloud(request, true, role.as_str(), None, Some(tier)).await;
        }
        // The pick gets the first-output deadline minus a reserve for the walk.
        let until = tokio::time::Instant::from_std(started) + TTFT_TIMEOUT.saturating_sub(LOCAL_TO_CLOUD_RESERVE);
        // The tier's target, so the walk never redials it.
        // Resolved once and dispatched pinned, so the excluded target is the
        // one that was dialed.
        let target = crate::providers::resolve_cloud_target(
            &self.providers.snapshot(),
            None,
            &self.pool_query(&request, Some(tier)),
        )
        .ok();
        let tried = target.as_ref().map(|target| (target.provider_id.clone(), target.model.clone()));
        let hop = Arc::new(HopState::default());
        let primary = HOP_STATE.scope(
            Arc::clone(&hop),
            self.route_cloud_target(request.clone(), false, role.as_str(), None, Some(tier), target),
        );
        let error = match tokio::time::timeout_at(until, primary).await {
            Ok(Ok(routed)) => return Ok(routed),
            Ok(Err(error)) => error,
            Err(_) => anyhow!("the selected cloud target sent no output within its share of the deadline"),
        };
        self.walk_stand_ins(started, request, role.as_str(), error, true, Stage::CloudPrimary, "cloud", tried, hop.retry())
            .await
    }

    /// Run a local attempt with the cloud chat chain as its stand-in: a
    /// local engine that is down, refuses, errors, ends or stalls before its
    /// first output fails over (nothing has reached the caller yet). The
    /// local attempt gets the request's first-output budget minus a reserve
    /// for the cloud walk. Without a stand-in (none configured, a review, or
    /// a local-only project) the local result goes to the caller untouched.
    async fn local_with_stand_in(
        &self,
        started: Instant,
        enabled: bool,
        // (role, project, cwd): the privacy a stand-in walk is checked against.
        privacy: (Role, Option<&str>, &str),
        own_reader: bool,
        request: ChatCompletionRequest,
        role: &str,
        local: impl std::future::Future<Output = Result<(ProviderResponse, RouteInfo)>>,
    ) -> Result<(ProviderResponse, RouteInfo)> {
        // No stand-in: the local engine is the only target. Reviews read
        // their own stream; other callers must not get an empty success, so
        // theirs is forwarded as it arrives (no peek: nothing to fail over
        // to) but ends with an error if it ends without output.
        let sole = |result: Result<(ProviderResponse, RouteInfo)>| {
            if own_reader {
                return result;
            }
            let (response, info) = result?;
            let ProviderResponse::Stream(stream) = response;
            let wait = TTFT_TIMEOUT.saturating_sub(started.elapsed());
            Ok((ProviderResponse::Stream(Box::pin(RequireOutput::new(stream, wait)) as crate::provider::SseStream), info))
        };
        if !enabled || !self.has_cloud_stand_in() {
            return sole(local.await);
        }
        let until = tokio::time::Instant::from_std(started)
            + TTFT_TIMEOUT.saturating_sub(LOCAL_TO_CLOUD_RESERVE);
        let deadline = tokio::time::Instant::from_std(started) + TTFT_TIMEOUT;
        // Dial and first-output peek as ONE resumable future with the full
        // deadline: the reserve below only pauses it, so a project that turns
        // out to be local-only keeps waiting on the same attempt.
        let mut attempt = Box::pin(async {
            let (response, info) = local.await?;
            let ProviderResponse::Stream(stream) = response;
            let left = deadline.saturating_duration_since(tokio::time::Instant::now());
            match peek_cloud_stream(stream, false, left).await {
                ManifestPeek::Accepted { stream, model } => {
                    let mut info = info;
                    if let Some(model) = model {
                        info.model_key = model;
                    }
                    Ok((ProviderResponse::Stream(stream), info))
                }
                ManifestPeek::PseudoError(message) => Err(anyhow!(
                    "local engine sent an error before output: {}",
                    message.unwrap_or_else(|| "unknown".to_string())
                )),
                ManifestPeek::Failed(error) => Err(error),
            }
        });
        // The project's privacy is looked up alongside the attempt (never
        // before the dial) and is ready by the time a failover needs it.
        let mut privacy_lookup = Box::pin(self.stand_in_allowed(privacy.0, privacy.1, privacy.2));
        let mut allowed: Option<bool> = None;
        let reserve = tokio::time::sleep_until(until);
        tokio::pin!(reserve);
        let outcome = loop {
            tokio::select! {
                result = attempt.as_mut() => break Some(result),
                verdict = privacy_lookup.as_mut(), if allowed.is_none() => allowed = Some(verdict),
                _ = &mut reserve => break None,
            }
        };
        if let Some(Ok(answered)) = outcome {
            return Ok(answered);
        }
        let allowed = match allowed {
            Some(allowed) => allowed,
            None => privacy_lookup.await,
        };
        let error = match outcome {
            Some(Ok(_)) => unreachable!("answered above"),
            Some(Err(error)) => error,
            // Local-only: no stand-in, so the attempt keeps its full deadline.
            None if !allowed => return attempt.await,
            None => anyhow!("local engine sent no output within its share of the first-output deadline"),
        };
        // The local attempt is abandoned: release what it holds (an engine's
        // active-consumer guard) before the cloud walk.
        drop(attempt);
        if !allowed {
            return Err(error);
        }
        self.walk_stand_ins(started, request, role, error, false, Stage::LocalPrimary, LLAMA_SWAP_KEY, None, None)
            .await
    }

    async fn route_local(
        &self,
        request: ChatCompletionRequest,
        allow_fallback: bool,
    ) -> Result<(ProviderResponse, RouteInfo)> {
        let requested = request.model.clone();
        match self.try_local_once(request.clone(), Stage::LocalPrimary).await {
            Ok((resp, provider)) => Ok((
                resp,
                RouteInfo {
                    bonsai_decision: "local",
                    effective_provider: Some(provider),
                    model_key: requested,
                    failed_attempts: Vec::new(),
                    provider: None,
                    hop: None,
                    budget: None,
                    meter: None,
                },
            )),
            Err(e) => {
                if !allow_fallback || requested == self.fallback_model {
                    return Err(e);
                }
                warn!(
                    requested = %requested,
                    fallback = %self.fallback_model,
                    error = %e,
                    "Local model failed, retrying with fallback"
                );
                let mut fallback_req = request;
                fallback_req.model = self.fallback_model.clone();
                let (resp, provider) =
                    self.try_local_once(fallback_req, Stage::LocalFallback).await?;
                Ok((
                    resp,
                    RouteInfo {
                        bonsai_decision: "local",
                        effective_provider: Some(provider),
                        model_key: self.fallback_model.clone(),
                        failed_attempts: vec![FailedAttempt {
                            stage: Stage::LocalPrimary,
                            provider: "llama-swap".to_string(),
                            model_key: requested,
                            error: e.to_string(),
                            hop: None,
                        }],
                        provider: None,
                        hop: None,
                        budget: None,
                        meter: None,
                    },
                ))
            }
        }
    }

    async fn find_server_mode_identity(&self, model: &str) -> Option<ServingIdentity> {
        self.serving_identities.as_ref()?.find_by_served_model(model).await
    }

    async fn server_mode_provider(&self, identity: &ServingIdentity) -> Arc<OpenAiProvider> {
        let mut providers = self.serving_providers.lock().await;
        if let Some(provider) = providers.get(&identity.endpoint) {
            return Arc::clone(provider);
        }
        let provider = Arc::new(OpenAiProvider::new(
            server_mode_provider_name(identity),
            server_mode_provider_base_url(identity),
            None,
        ));
        providers.insert(identity.endpoint.clone(), Arc::clone(&provider));
        provider
    }

    /// Attempt a llama-swap call. Returns the response and the model key used.
    async fn try_llama_swap(
        &self,
        mut request: ChatCompletionRequest,
        stage: Stage,
    ) -> Result<(ProviderResponse, String)> {
        if !self.health.is_healthy(LLAMA_SWAP_KEY) {
            return Err(anyhow!(
                "llama-swap circuit open, no backend available (stage={:?})",
                stage
            ));
        }
        // Shared llama-server-family shaping (shim + native): the exact same
        // sanitized body must reach both endpoint kinds.
        sanitize_for_llama_family(&mut request);
        let model_key = request.model.clone();
        debug!(
            provider = LLAMA_SWAP_KEY,
            ?stage,
            model = %model_key,
            msg_count = request.messages.len(),
            roles = %request.messages.iter().map(|m| m.role.as_str()).collect::<Vec<_>>().join(","),
            "Messages being sent to llama-swap"
        );
        info!(provider = LLAMA_SWAP_KEY, ?stage, model = %model_key, "Attempting llama-swap");
        match self.llama_swap.chat_completion(request).await {
            Ok(ProviderResponse::Stream(stream)) => {
                self.health.report_success(LLAMA_SWAP_KEY);
                info!(provider = LLAMA_SWAP_KEY, ?stage, "llama-swap accepted request");
                Ok((wrap_with_timeout(stream), model_key))
            }
            Err(e) => {
                warn!(provider = LLAMA_SWAP_KEY, ?stage, error = %e, "llama-swap failed");
                // Only trip the circuit for backend faults (connection errors, server
                // crashes). Application errors (bad request format, wrong message
                // order) mean the backend is healthy — don't penalise it.
                if e.is_backend_fault {
                    self.health.report_failure(LLAMA_SWAP_KEY);
                }
                Err(e.into())
            }
        }
    }
}

/// `parameters.ctx` per model id from llama-swap's config (best-effort:
/// file YAML `models: [{name/id, parameters: {ctx}}]`). Missing file /
/// unparseable = empty map (everything unknown, ranking skipped).
pub fn read_llama_swap_ctx(path: &std::path::Path) -> Result<HashMap<String, u64>> {
    let text = std::fs::read_to_string(path)?;
    let root: serde_yaml::Value = serde_yaml::from_str(&text)?;
    let mut out = HashMap::new();
    if let Some(models) = root.get("models").and_then(|m| m.as_sequence()) {
        for model in models {
            let id = model
                .get("name")
                .or_else(|| model.get("id"))
                .and_then(|v| v.as_str())
                .unwrap_or("")
                .to_string();
            if id.is_empty() {
                continue;
            }
            if let Some(ctx) = model
                .get("parameters")
                .and_then(|p| p.get("ctx"))
                .and_then(|c| c.as_u64())
            {
                out.insert(id, ctx);
            }
        }
    }
    Ok(out)
}

/// Per-hop budget for each cloud hop of an active `cloud:` policy: response
/// headers (and the manifest peek) must arrive within it.
const CLOUD_CHAT_HOP_TIMEOUT: std::time::Duration = std::time::Duration::from_secs(120);

/// Whole-walk header budget for a cloud chat with no local hop after it. The
/// HTTP handlers hold response headers until the walk ends, so this bounds
/// how long a caller waits for headers; an exhausted walk answers as a real
/// 429/503 with `Retry-After`. Cloud headers come back in about 1 s
/// (DeepInfra, 30K-word prompt).
pub const CLOUD_CHAT_NO_LOCAL_BUDGET: std::time::Duration = std::time::Duration::from_secs(12);

fn retry_seconds(at: Option<Instant>) -> Option<u64> {
    let delay = at?.saturating_duration_since(Instant::now());
    Some(delay.as_secs() + u64::from(delay.subsec_nanos() != 0))
}

/// The cloud target a `cloud.fallback_chain` selector names (`None` = the
/// bare `cloud` gateway); `None` overall for a non-cloud selector.
fn cloud_chain_member(selector: &str) -> Option<Option<String>> {
    match parse_selector(selector) {
        Selector::Cloud => Some(None),
        Selector::CloudId(model) => Some(Some(model)),
        _ => None,
    }
}

/// (provider, canonical model id) of a resolved target: an alias names the
/// same model as its id.
fn canonical_target(records: &[crate::providers::ProviderRecord], target: &crate::providers::CloudTarget) -> (String, String) {
    let model = records
        .iter()
        .find(|p| p.id == target.provider_id)
        .and_then(|p| p.model_match(&target.model))
        .map_or_else(|| target.model.clone(), |m| m.id.clone());
    (target.provider_id.clone(), model)
}

/// One `pimp hop` line per failed hop and one for the outcome, each with the
/// request's Pimp identity, so a review's failed and served hops join on
/// (seat, request id, row, head). No upstream text is kept.
///
/// Authoritative for cloud routes (explicit, `cloud`, and the cloud chat
/// chain), where every hop is peeked to first output before `served`. On
/// local-engine routes `served` means the stream was handed to the caller,
/// and a local chain that fails throughout may record only its `error`. A
/// request cancelled mid-walk records its injection, if any, and nothing else.
fn log_pimp_route(trace: &crate::provider::fault_inject::PimpTrace, result: &Result<(ProviderResponse, RouteInfo)>) {
    use crate::provider::fault_inject::{trace_id, PimpTrace};
    let (seat, request_id) = (PimpTrace::field(&trace.seat), PimpTrace::field(&trace.request_id));
    let (row, head) = (PimpTrace::field(&trace.row), PimpTrace::field(&trace.head));
    match result {
        Ok((_, info)) => {
            for (hop, failed) in info.failed_attempts.iter().enumerate() {
                let (status, reason) = hop_failure(&failed.error);
                let (provider, model) = (trace_id(&failed.provider), trace_id(&failed.model_key));
                warn!(seat, request_id, row, head, hop, provider = ?provider, model = ?model, outcome = "failed", status, reason, "pimp hop");
                crate::provider::fault_inject::record(
                    "failed",
                    Some(trace),
                    serde_json::json!({"hop": hop, "provider": provider, "model": model, "status": status, "reason": reason}),
                );
            }
            let (served_provider, served_model) =
                (trace_id(info.provider.as_deref().unwrap_or("local")), trace_id(&info.model_key));
            info!(
                seat, request_id, row, head,
                hop = info.failed_attempts.len(),
                provider = ?served_provider,
                model = ?served_model,
                outcome = "served",
                "pimp hop"
            );
            crate::provider::fault_inject::record(
                "served",
                Some(trace),
                serde_json::json!({
                    "hop": info.failed_attempts.len(),
                    "provider": served_provider,
                    // The model the stream reported, as an id only.
                    "model": served_model,
                }),
            );
        }
        Err(error) => {
            // An exhausted walk keeps its hops: each is recorded, then the
            // outcome with the status the caller gets.
            let exhausted = error.downcast_ref::<CloudChatExhausted>();
            let hops = crate::provider::fault_inject::take_failed_hops().unwrap_or_else(|| {
                exhausted
                    .map(|e| e.hops.iter().map(|(provider, reason)| (provider.clone(), None, reason.clone())).collect())
                    .unwrap_or_default()
            });
            record_pimp_failed_hops(trace, &hops);
            // The router's outcome only: the HTTP status the caller sees is
            // chosen later (and a committed stream carries it in-band).
            let reason = if exhausted.is_some() { "exhausted" } else { hop_failure(&format!("{error:#}")).1 };
            let rate_limited = exhausted.is_some_and(|e| e.rate_limited);
            warn!(seat, request_id, row, head, outcome = "error", reason, rate_limited, "pimp hop");
            crate::provider::fault_inject::record("error", Some(trace), serde_json::json!({"reason": reason, "rate_limited": rate_limited}));
        }
    }
}

/// A request without a Pimp identity: when it failed over or exhausted its
/// cloud walk, each failed hop and the outcome go to the failover trace,
/// joined by a fresh id. A request served by its first target records nothing.
fn log_failover(result: &Result<(ProviderResponse, RouteInfo)>) {
    use crate::provider::fault_inject::{record_failover, take_failed_hops, trace_id};
    // Taken on every outcome, so no stash outlives its request.
    let stashed = take_failed_hops();
    let (hops, outcome): (Vec<crate::provider::fault_inject::FailedHop>, serde_json::Value) = match result {
        Ok((_, info)) if !info.failed_attempts.is_empty() => (
            info.failed_attempts.iter().map(trace_hop).collect(),
            serde_json::json!({
                "event": "served",
                "hop": info.failed_attempts.len(),
                "provider": trace_id(info.provider.as_deref().unwrap_or("local")),
                "model": trace_id(&info.model_key),
            }),
        ),
        Ok(_) => return,
        Err(error) => match (error.downcast_ref::<CloudChatExhausted>(), stashed) {
            (_, Some(hops)) if !hops.is_empty() => (hops, failover_error(error)),
            (Some(exhausted), _) => (
                exhausted.hops.iter().map(|(provider, reason)| (provider.clone(), None, reason.clone())).collect(),
                failover_error(error),
            ),
            _ => return,
        },
    };
    let id = uuid::Uuid::new_v4().to_string();
    let mut events = Vec::new();
    for (hop, (provider, model, text)) in hops.into_iter().enumerate() {
        let (status, reason) = if provider == "local" { (None, "local_failed") } else { hop_failure(&text) };
        let (provider, model) = (trace_id(&provider), model.as_deref().map(trace_id));
        warn!(failover = %id, hop, provider = ?provider, model = ?model, status, reason, "failed hop");
        events.push(("failed", serde_json::json!({"failover": id, "hop": hop, "provider": provider, "model": model, "status": status, "reason": reason})));
    }
    if let serde_json::Value::Object(mut outcome) = outcome {
        let event = match outcome.remove("event").as_ref().and_then(|e| e.as_str()) {
            Some("served") => "served",
            _ => "error",
        };
        outcome.insert("failover".to_string(), serde_json::Value::String(id));
        events.push((event, serde_json::Value::Object(outcome)));
    }
    record_failover(events);
}

/// The failover trace's outcome line for a request that failed.
fn failover_error(error: &anyhow::Error) -> serde_json::Value {
    match error.downcast_ref::<CloudChatExhausted>() {
        Some(exhausted) => serde_json::json!({"event": "error", "reason": "exhausted", "rate_limited": exhausted.rate_limited}),
        None => serde_json::json!({"event": "error", "reason": "failed"}),
    }
}

/// A hop the upstream refused because of the request itself (malformed,
/// too large, unprocessable), not because it was unavailable or its account
/// was. Another target may still accept it; the slow on-demand CPU engine is
/// not woken for it.
fn request_fault(reason: &str) -> bool {
    // Only a refusal whose error body was read: without it (none sent, or it
    // never arrived) a 400 may have been an account refusal.
    let (status, class) = hop_failure(reason);
    let Some(code @ (400 | 413 | 422)) = status else { return false };
    let Some((status_text, body)) = reason.split_once("returned error status ")
        .and_then(|(_, rest)| rest.split_once(": ")) else { return false };
    // An incomplete read annotates the status, not the upstream body.
    class == "upstream_4xx"
        && reqwest::StatusCode::from_u16(code).is_ok_and(|status| status_text == status.to_string())
        && !body.trim().is_empty()
}

/// [`request_fault`] for a primary's error: only a cloud primary, one target
/// judged by its raw reason (its display adds text after the body). A local
/// primary never is: its chain reports only its last error, which may hide an
/// availability failure, and a local context shortfall is the local window's.
fn primary_request_fault(error: &anyhow::Error) -> bool {
    error.downcast_ref::<CloudReviewerUnavailable>().is_some_and(|unavailable| request_fault(&unavailable.reason))
}

/// The walk's primary ahead of any hops its stand-ins left, or alone.
fn trace_hop(failed: &FailedAttempt) -> crate::provider::fault_inject::FailedHop {
    (failed.provider.clone(), Some(failed.model_key.clone()), failed.error.clone())
}

fn keep_primary_hop(primary: crate::provider::fault_inject::FailedHop) {
    if !crate::provider::fault_inject::prepend_failed_hop(primary.clone()) {
        crate::provider::fault_inject::stash_failed_hops(vec![primary]);
    }
}

fn record_pimp_failed_hops<'a>(
    trace: &crate::provider::fault_inject::PimpTrace,
    hops: impl IntoIterator<Item = &'a crate::provider::fault_inject::FailedHop>,
) {
    use crate::provider::fault_inject::PimpTrace;
    let (seat, request_id) = (PimpTrace::field(&trace.seat), PimpTrace::field(&trace.request_id));
    let (row, head) = (PimpTrace::field(&trace.row), PimpTrace::field(&trace.head));
    use crate::provider::fault_inject::trace_id;
    for (hop, (provider, model, text)) in hops.into_iter().enumerate() {
        let (provider, model) = (trace_id(provider), model.as_deref().map(trace_id));
        // A local failure's text can wrap the cloud error before it: never
        // borrow that status.
        let (status, reason) = if provider == "local" { (None, "local_failed") } else { hop_failure(text) };
        warn!(seat, request_id, row, head, hop, provider = ?provider, model = ?model, outcome = "failed", status, reason, "pimp hop");
        crate::provider::fault_inject::record(
            "failed",
            Some(trace),
            serde_json::json!({"hop": hop, "provider": provider, "model": model, "status": status, "reason": reason}),
        );
    }
}

/// A failed hop as (HTTP status if one was reported, router category): never
/// the upstream's error text, which may quote the request.
fn hop_failure(error: &str) -> (Option<u16>, &'static str) {
    // Only the router's own wording carries a real HTTP status: an
    // adapter's "returned error status NNN" or a hop's "HTTP NNN; its error
    // body ...". Whichever router marker comes first wins, so an error frame
    // on a 200 stream (whose text may quote any status) has none.
    let code_after = |at: usize| {
        error[at..].split(|c: char| !c.is_ascii_digit()).find(|part| !part.is_empty()).and_then(|part| part.parse::<u16>().ok())
    };
    let mut markers: Vec<(usize, Option<u16>)> = Vec::new();
    if let Some(at) = error.find("returned error status ") {
        markers.push((at, code_after(at + "returned error status ".len())));
    }
    if let Some(at) = error.find("; its error body") {
        let start = error[..at].rfind("HTTP ").map(|h| h + "HTTP ".len());
        markers.push((start.unwrap_or(at), start.and_then(code_after)));
    }
    for in_band in ["error frame before output", "sent an error before output"] {
        if let Some(at) = error.find(in_band) {
            markers.push((at, None));
        }
    }
    let status = markers.into_iter().min_by_key(|(at, _)| *at).and_then(|(_, code)| code).filter(|code| (100..600).contains(code));
    let lower = error.to_ascii_lowercase();
    let reason = match status {
        // The health classifier's account rule (a model-level 403 is not
        // one; a 400 for spent credit is).
        _ if crate::health::is_account_fault(status, error) => "account",
        Some(429) => "rate_limited",
        Some(code) if code >= 500 => "upstream_5xx",
        Some(_) => "upstream_4xx",
        // An in-band (HTTP 200 stream) rate limit: no status, same class.
        None if is_rate_limit_text(error) || lower.contains("(429)") => "rate_limited",
        None if lower.contains("budget is spent") => "budget_spent",
        None if lower.contains("no response within") || lower.contains("timed out") || lower.contains("no output within") => "timeout",
        None if lower.contains("circuit") || lower.contains("cooling down") || lower.contains("cool-down") => "circuit_open",
        None if lower.contains("connect") => "connect",
        None => "other",
    };
    (status, reason)
}

/// A disabled record naming a failed cloud hop for `cloud_fallback`.
fn placeholder_cloud_record() -> crate::providers::ProviderRecord {
    crate::providers::ProviderRecord {
        id: "cloud".to_string(),
        kind: crate::providers::ProviderKind::Manifest,
        base_url: String::new(),
        credential_id: None,
        auto: false,
        models: Vec::new(),
        lan_peer: false,
        enabled: false,
        monthly_budget_usd: None,
        budget_mode: crate::providers::BudgetMode::Warn,
        peer_info: None,
    }
}

fn wrap_with_timeout_stream(resp: ProviderResponse) -> Result<ProviderResponse> {
    match resp {
        ProviderResponse::Stream(stream) => Ok(wrap_with_timeout(stream)),
    }
}

fn server_mode_provider_name(identity: &ServingIdentity) -> String {
    format!("server-mode:{}", identity.toolbox_backend)
}

fn server_mode_provider_base_url(identity: &ServingIdentity) -> String {
    format!("{}/v1", identity.endpoint.trim_end_matches('/'))
}

/// The shared llama-server-family request shape (v2 L4): applied to BOTH the
/// llama-swap shim and native llama-server endpoints so one request produces a
/// byte-identical sanitized body on either path (golden-body contract).
///
/// 1. Normalize 'developer' role → 'system' (OpenAI-style role that Qwen3
///    templates don't recognize).
/// 2. Merge system messages into one (Qwen3 requires a single system msg at
///    position 0).
/// 3. Ensure assistant messages have content (llama-server rejects assistant
///    messages with neither content nor tool_calls).
pub fn sanitize_for_llama_family(request: &mut ChatCompletionRequest) {
    for msg in &mut request.messages {
        if msg.role == "developer" {
            msg.role = "system".to_string();
        }
    }
    let (sys, rest): (Vec<_>, Vec<_>) = request
        .messages
        .drain(..)
        .partition(|m| m.role == "system");
    request.messages = merge_system_messages(sys)
        .into_iter()
        .chain(rest)
        .collect();
    sanitize_assistant_messages(&mut request.messages);
}

/// Collapse multiple system messages into a single one by concatenating their
/// text content with double newlines. Returns an empty vec if the input is
/// empty, or a single-element vec with the merged message.
///
/// Non-string content (arrays, objects) is serialized to its JSON form so
/// tool-schema payloads embedded in system messages are not silently dropped.
fn merge_system_messages(messages: Vec<ChatMessage>) -> Vec<ChatMessage> {
    if messages.len() <= 1 {
        return messages;
    }

    let mut parts: Vec<String> = Vec::with_capacity(messages.len());
    for msg in &messages {
        match &msg.content {
            Some(serde_json::Value::String(s)) => parts.push(s.clone()),
            Some(other) => parts.push(other.to_string()),
            None => {}
        }
    }

    vec![ChatMessage {
        role: "system".to_string(),
        content: Some(serde_json::Value::String(parts.join("\n\n"))),
        name: None,
        tool_calls: None,
        tool_call_id: None,
        extra: Default::default(),
    }]
}

/// Ensure every assistant message has `content` set. llama-server rejects
/// assistant messages with neither `content` nor `tool_calls`. OMP and other
/// coding harnesses send tool-only assistant turns where content is null.
fn sanitize_assistant_messages(messages: &mut [ChatMessage]) {
    for msg in messages.iter_mut() {
        if msg.role == "assistant" && msg.content.is_none() {
            msg.content = Some(serde_json::Value::String(String::new()));
        }
        // llama-server reads reasoning_content as a string and rejects null.
        if msg.extra.get("reasoning_content").is_some_and(|v| !v.is_string()) {
            msg.extra.remove("reasoning_content");
        }
    }
}

/// Consume a bounded prefix of a Manifest SSE stream, extract the `model`
/// field from complete frames, then reassemble the stream so no bytes are lost.
///
/// Manifest's first SSE frame looks like:
///   `data: {"id":"...","model":"claude-3-7-sonnet-20250219","choices":[...]}\n\n`
///
/// Missing metadata is not an error: fragmented or non-standard events are
/// forwarded unchanged. An explicit error frame (any provider) or Manifest's
/// pseudo-success sentinel triggers the fallback path; heartbeats alone
/// (`: ping` comments, `{"type":"ping"}`) do not commit the route.
/// A stream that finished (`[DONE]`) without output, with the usage it
/// reported, if any: a known bill, not an ambiguous failure.
#[derive(Debug)]
struct EmptyFinish {
    usage: Option<(u64, u64)>,
}

impl std::fmt::Display for EmptyFinish {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("Provider finished the stream without any output")
    }
}

impl std::error::Error for EmptyFinish {}

/// `(prompt_tokens, completion_tokens)` from the last SSE `usage` frame.
fn final_usage(text: &str) -> Option<(u64, u64)> {
    let mut usage = None;
    for event in parse_sse_events(text) {
        for payload in event.payloads() {
            let Ok(value) = serde_json::from_str::<serde_json::Value>(&payload) else { continue };
            if let Some(frame) = value.get("usage") {
                let count = |key: &str| frame.get(key).and_then(serde_json::Value::as_u64);
                if let (Some(input), Some(output)) = (count("prompt_tokens"), count("completion_tokens")) {
                    usage = Some((input, output));
                }
            }
        }
    }
    usage
}

enum ManifestPeek {
    Accepted {
        stream: crate::provider::SseStream,
        model: Option<String>,
    },
    /// `Some(message)`: an explicit error frame; `None`: Manifest's bare
    /// `model: manifest` sentinel.
    PseudoError(Option<String>),
    Failed(anyhow::Error),
}

/// How long a cloud provider that answered 200 may go without real output
/// (role-only frames and keep-alives do not count) before the router falls
/// back to the next hop.
const CLOUD_FIRST_OUTPUT_GRACE: Duration = Duration::from_secs(30);

tokio::task_local! {
    /// The breaker and provider of the cloud dispatch in flight, so a refusal
    /// trips the account cool-down when its headers arrive, before its body
    /// is read (a caller's timeout may cancel the read).
    static ACCOUNT_SCOPE: (Arc<HealthTracker>, String);
}

/// Called by the providers with an error response's status.
pub(crate) fn note_account_status(status: u16) {
    // Not 403: it can be model-level; its body decides (`is_account_fault`).
    if matches!(status, 401 | 402) {
        let _ = ACCOUNT_SCOPE.try_with(|(health, provider)| {
            health.trip(provider, crate::health::ACCOUNT_FAULT_COOLDOWN);
        });
    }
}

/// Of the first-output deadline, the part a failing local primary leaves for
/// its cloud stand-ins.
const LOCAL_TO_CLOUD_RESERVE: Duration = Duration::from_secs(120);

/// How long a stand-in's privacy check may wait for a request's cwd to
/// resolve to its project (a CLI mid-chdir) before the global policy applies.
const STAND_IN_PROJECT_GRACE: Duration = Duration::from_secs(2);

/// A positive millisecond override from the environment. Used only to shorten
/// stall deadlines in tests; unset in production.
pub(crate) fn env_duration_ms(var: &str) -> Option<Duration> {
    std::env::var(var)
        .ok()?
        .trim()
        .parse::<u64>()
        .ok()
        .filter(|ms| *ms > 0)
        .map(Duration::from_millis)
}

/// [`CLOUD_FIRST_OUTPUT_GRACE`], unless `BRAINROUTER_FIRST_OUTPUT_GRACE_MS`
/// overrides it.
fn cloud_first_output_grace() -> Duration {
    env_duration_ms("BRAINROUTER_FIRST_OUTPUT_GRACE_MS").unwrap_or(CLOUD_FIRST_OUTPUT_GRACE)
}

async fn peek_cloud_stream(
    mut stream: crate::provider::SseStream,
    is_manifest: bool,
    first_output: Duration,
) -> ManifestPeek {
    const MAX_PEEK_BYTES: usize = 1024 * 1024;

    let deadline = tokio::time::Instant::now() + first_output;
    let mut chunks = Vec::new();
    // Normalized copy for inspection; the raw chunks are what is forwarded.
    let mut buffered = Vec::new();
    let mut normalizer = SseNormalizer::default();
    let mut complete = 0;
    let mut metadata = ManifestMetadata::default();
    let no_output = || ManifestPeek::Failed(anyhow!(
        "Provider stream sent no output within {}s",
        first_output.as_secs()
    ));
    loop {
        if tokio::time::Instant::now() >= deadline {
            return no_output();
        }
        let chunk = match tokio::time::timeout_at(deadline, stream.next()).await {
            Ok(Some(Ok(chunk))) => chunk,
            Ok(Some(Err(error))) => return ManifestPeek::Failed(error),
            Ok(None) => break,
            Err(_) => return no_output(),
        };

        if chunk.is_empty() {
            continue;
        }
        // Only newly appended bytes can complete an event; the first LF of a
        // separator may have arrived in the previous chunk.
        let scan_from = buffered.len().saturating_sub(1).max(complete);
        normalizer.push(&chunk, &mut buffered);
        chunks.push(chunk);
        let newly_complete = complete_frames_len(&buffered[scan_from..]);
        if newly_complete > 0 {
            let end = scan_from + newly_complete;
            inspect_manifest_metadata(&mut metadata, &buffered[complete..end], true);
            complete = end;
        }
        if tokio::time::Instant::now() >= deadline {
            return no_output();
        }
        if let Some(error) = metadata.error(is_manifest) {
            return ManifestPeek::PseudoError(error);
        }
        if !metadata.output && buffered.len() >= MAX_PEEK_BYTES {
            return ManifestPeek::Failed(anyhow!(
                "Provider sent {} KiB without a complete output frame",
                MAX_PEEK_BYTES / 1024
            ));
        }
        if metadata.done && !metadata.output {
            let usage = final_usage(&String::from_utf8_lossy(&buffered[..complete]));
            return ManifestPeek::Failed(anyhow::Error::new(EmptyFinish { usage }));
        }
        if metadata.output {
            let reassembled: crate::provider::SseStream =
                Box::pin(fstream::iter(chunks.into_iter().map(Ok)).chain(stream));
            return ManifestPeek::Accepted {
                stream: reassembled,
                model: metadata.served_model().map(ToString::to_string),
            };
        }
    }

    // The stream ended inside the peek. An unterminated last frame counts
    // only if it is a valid event.
    if tokio::time::Instant::now() >= deadline {
        return no_output();
    }
    let tail = extract_manifest_metadata(&buffered[complete..], false);
    metadata.output |= tail.output;
    metadata.done |= tail.done;
    metadata.explicit_error = metadata.explicit_error.or(tail.explicit_error);
    metadata.model = metadata.model.or(tail.model);
    metadata.output_model = metadata.output_model.or(tail.output_model);
    if let Some(error) = metadata.error(is_manifest) {
        return ManifestPeek::PseudoError(error);
    }
    // A non-streaming upstream answers with one JSON document, not SSE.
    if !metadata.output && !metadata.done {
        if let Ok(value) = serde_json::from_slice::<serde_json::Value>(buffered.trim_ascii()) {
            if value.is_object() {
                if value.get("error").is_some_and(|error| !error.is_null())
                    || value.get("type").and_then(|kind| kind.as_str()) == Some("error")
                {
                    return ManifestPeek::PseudoError(Some(describe_error_frame(&value)));
                }
                let has_choices = value
                    .get("choices")
                    .and_then(|choices| choices.as_array())
                    .is_some_and(|choices| !choices.is_empty());
                if has_choices && is_output_event(&value) {
                    let model = value.get("model").and_then(|m| m.as_str()).map(ToString::to_string);
                    let sse = completion_as_sse(&value);
                    if let Some(error) = extract_manifest_metadata(sse.as_bytes(), false).error(false) {
                        return ManifestPeek::PseudoError(error);
                    }
                    let converted: crate::provider::SseStream =
                        Box::pin(fstream::iter([Ok(bytes::Bytes::from(sse))]).chain(stream));
                    return ManifestPeek::Accepted { stream: converted, model };
                }
                // A complete empty answer with its usage: a known bill.
                if value.get("choices").is_some_and(serde_json::Value::is_array) {
                    if let Some(usage) = final_usage(&format!("data: {value}\n\n")) {
                        return ManifestPeek::Failed(anyhow::Error::new(EmptyFinish { usage: Some(usage) }));
                    }
                }
            }
        }
    }
    if metadata.done && !metadata.output {
        let usage = final_usage(&format!("{}\n\n", String::from_utf8_lossy(&buffered)));
        return ManifestPeek::Failed(anyhow::Error::new(EmptyFinish { usage }));
    }
    if !metadata.output {
        return ManifestPeek::Failed(anyhow!(if chunks.is_empty() {
            "Provider returned an empty stream"
        } else {
            "Provider closed the stream before any output"
        }));
    }
    // The stream ended: close an unterminated last event so an SSE client
    // dispatches it.
    if !buffered.ends_with(b"\n\n") {
        // A full blank line: the raw tail may end on a lone CR, which one LF
        // would only turn into a CRLF line end. Extra blank lines are no-ops.
        chunks.push(bytes::Bytes::from_static(b"\n\n"));
    }
    let reassembled: crate::provider::SseStream =
        Box::pin(fstream::iter(chunks.into_iter().map(Ok)).chain(stream));
    ManifestPeek::Accepted {
        stream: reassembled,
        model: metadata.served_model().map(ToString::to_string),
    }
}

/// An OpenAI chat completion (non-streaming shape) as the equivalent SSE:
/// one chunk per choice with its message as the delta, usage, then `[DONE]`.
fn completion_as_sse(value: &serde_json::Value) -> String {
    let mut out = String::new();
    let choices = value.get("choices").and_then(|c| c.as_array()).cloned().unwrap_or_default();
    for (position, choice) in choices.iter().enumerate() {
        let mut delta = choice.get("message").cloned().unwrap_or_else(|| serde_json::json!({}));
        if let Some(calls) = delta.get_mut("tool_calls").and_then(|calls| calls.as_array_mut()) {
            for (index, call) in calls.iter_mut().enumerate() {
                if let Some(call) = call.as_object_mut() {
                    call.entry("index").or_insert(serde_json::json!(index));
                }
            }
        }
        let chunk = serde_json::json!({
            "id": value.get("id").cloned().unwrap_or(serde_json::Value::Null),
            "object": "chat.completion.chunk",
            "created": value.get("created").cloned().unwrap_or(serde_json::Value::Null),
            "model": value.get("model").cloned().unwrap_or(serde_json::Value::Null),
            "choices": [{
                "index": choice.get("index").cloned().unwrap_or(serde_json::json!(position)),
                "delta": delta,
                "finish_reason": choice.get("finish_reason").cloned().unwrap_or(serde_json::json!("stop")),
            }],
        });
        out.push_str(&format!("data: {chunk}\n\n"));
    }
    if let Some(usage) = value.get("usage").filter(|usage| !usage.is_null()) {
        let chunk = serde_json::json!({
            "id": value.get("id").cloned().unwrap_or(serde_json::Value::Null),
            "object": "chat.completion.chunk",
            "model": value.get("model").cloned().unwrap_or(serde_json::Value::Null),
            "choices": [],
            "usage": usage,
        });
        out.push_str(&format!("data: {chunk}\n\n"));
    }
    out.push_str("data: [DONE]\n\n");
    out
}

/// Passes a stream through unchanged, but ends a stream without any generated
/// output with an SSE error frame (in place of `[DONE]`), so an empty answer
/// is never a success and the body still ends cleanly.
struct RequireOutput {
    inner: crate::provider::SseStream,
    /// Keep-alives and role frames do not reset it: only generated output
    /// ends the wait.
    first_output: std::pin::Pin<Box<tokio::time::Sleep>>,
    normalizer: SseNormalizer,
    buffer: Vec<u8>,
    output: bool,
    finished: bool,
}

fn no_output_frame() -> bytes::Bytes {
    error_frame("local engine produced no output")
}

fn error_frame(message: &str) -> bytes::Bytes {
    let error = serde_json::json!({
        "error": {"message": message, "type": "brainrouter_error"}
    });
    bytes::Bytes::from(format!("data: {error}\n\n"))
}

impl RequireOutput {
    fn new(inner: crate::provider::SseStream, first_output: Duration) -> Self {
        Self {
            inner,
            first_output: Box::pin(tokio::time::sleep(first_output)),
            normalizer: SseNormalizer::default(),
            buffer: Vec::new(),
            output: false,
            finished: false,
        }
    }
}

impl futures_util::Stream for RequireOutput {
    type Item = Result<bytes::Bytes>;

    fn poll_next(
        self: std::pin::Pin<&mut Self>,
        cx: &mut std::task::Context<'_>,
    ) -> std::task::Poll<Option<Self::Item>> {
        let this = self.get_mut();
        loop {
            if this.finished {
                return std::task::Poll::Ready(None);
            }
            if this.output {
                // Still normalized: a CRLF split at the handoff must not
                // become an extra blank line.
                return match this.inner.as_mut().poll_next(cx) {
                    std::task::Poll::Ready(Some(Ok(chunk))) => {
                        let mut out = Vec::with_capacity(chunk.len());
                        this.normalizer.push(&chunk, &mut out);
                        if out.is_empty() {
                            continue;
                        }
                        std::task::Poll::Ready(Some(Ok(bytes::Bytes::from(out))))
                    }
                    other => other,
                };
            }
            if std::future::Future::poll(this.first_output.as_mut(), cx).is_ready() {
                this.finished = true;
                return std::task::Poll::Ready(Some(Ok(error_frame(
                    "local engine produced no output before the first-output deadline",
                ))));
            }
            // Before any output, whole events only: a `[DONE]` split across
            // chunks is held until it can be replaced as a whole.
            match this.inner.as_mut().poll_next(cx) {
                std::task::Poll::Ready(Some(Ok(chunk))) => {
                    this.normalizer.push(&chunk, &mut this.buffer);
                    let complete = complete_frames_len(&this.buffer);
                    let metadata = extract_manifest_metadata(&this.buffer[..complete], true);
                    if metadata.output {
                        // Output: forward all held bytes, pass the rest through.
                        this.output = true;
                        return std::task::Poll::Ready(Some(Ok(bytes::Bytes::from(std::mem::take(&mut this.buffer)))));
                    }
                    if let Some(error) = metadata.error(false) {
                        this.finished = true;
                        return std::task::Poll::Ready(Some(Ok(error_frame(&format!(
                            "local engine error before output: {}",
                            error.unwrap_or_else(|| "unknown".to_string())
                        )))));
                    }
                    if this.buffer.len() > 1024 * 1024 {
                        this.finished = true;
                        return std::task::Poll::Ready(Some(Ok(error_frame(
                            "local engine sent 1 MiB without any output",
                        ))));
                    }
                    if metadata.done {
                        this.finished = true;
                        return std::task::Poll::Ready(Some(Ok(no_output_frame())));
                    }
                    if complete > 0 {
                        let ready: Vec<u8> = this.buffer.drain(..complete).collect();
                        return std::task::Poll::Ready(Some(Ok(bytes::Bytes::from(ready))));
                    }
                }
                std::task::Poll::Ready(Some(Err(error))) => return std::task::Poll::Ready(Some(Err(error))),
                std::task::Poll::Ready(None) => {
                    this.finished = true;
                    let tail = std::mem::take(&mut this.buffer);
                    // Strict: a cut-off first delta is not output.
                    let tail_metadata = extract_manifest_metadata(&tail, false);
                    let tail_output = tail_metadata.output;
                    if !tail_output {
                        if let Some(error) = tail_metadata.error(false) {
                            return std::task::Poll::Ready(Some(Ok(error_frame(&format!(
                                "local engine error before output: {}",
                                error.unwrap_or_else(|| "unknown".to_string())
                            )))));
                        }
                    }
                    return std::task::Poll::Ready(Some(Ok(if tail_output {
                        // Close the last event so an SSE client dispatches it.
                        let mut tail = tail;
                        if !tail.ends_with(b"\n\n") {
                            tail.extend_from_slice(b"\n\n");
                        }
                        bytes::Bytes::from(tail)
                    } else {
                        no_output_frame()
                    })));
                }
                std::task::Poll::Pending => return std::task::Poll::Pending,
            }
        }
    }
}

/// Bytes of normalized SSE up to the end of its last complete event.
pub(crate) fn complete_frames_len(buffered: &[u8]) -> usize {
    buffered.windows(2).rposition(|w| w == b"\n\n").map(|at| at + 2).unwrap_or(0)
}

/// Incremental SSE line-ending normalizer: CRLF, CR and LF all become LF,
/// also when a CRLF pair is split across chunks, so events end on `\n\n`.
#[derive(Default)]
pub(crate) struct SseNormalizer {
    skip_lf: bool,
}

impl SseNormalizer {
    pub fn push(&mut self, chunk: &[u8], out: &mut Vec<u8>) {
        for &byte in chunk {
            if byte == b'\r' {
                out.push(b'\n');
                self.skip_lf = true;
            } else {
                if !(byte == b'\n' && self.skip_lf) {
                    out.push(byte);
                }
                self.skip_lf = false;
            }
        }
    }
}

/// A provider error frame's message with its `type` and `code` (vendors put
/// the quota signal there, e.g. `insufficient_quota`, next to generic text).
pub(crate) fn describe_error_frame(error: &serde_json::Value) -> String {
    let inner = error.get("error").filter(|inner| inner.is_object()).unwrap_or(error);
    let mut text = inner
        .get("message")
        .and_then(|message| message.as_str())
        .map(ToString::to_string)
        .unwrap_or_else(|| error.to_string());
    for key in ["type", "code"] {
        if let Some(value) = inner.get(key).filter(|value| !value.is_null()) {
            let value = value.as_str().map(ToString::to_string).unwrap_or_else(|| value.to_string());
            // Account codes are always kept: the cool-down classifier reads
            // them as `[code: 4xx]` whatever the message says.
            let account_code = key == "code" && matches!(value.as_str(), "401" | "402" | "403");
            if value != "error" && (account_code || !text.contains(&value)) {
                text.push_str(&format!(" [{key}: {value}]"));
            }
        }
    }
    text
}

/// True for a rate-limit or quota message in a provider error frame.
fn is_rate_limit_text(message: &str) -> bool {
    let lower = message.to_ascii_lowercase();
    ["rate limit", "rate_limit", "too many requests", "quota", "429"]
        .iter()
        .any(|needle| lower.contains(needle))
}

#[derive(Default)]
struct ManifestMetadata {
    /// The first model named by any frame.
    model: Option<String>,
    /// The model named by the first frame that generated output: the one
    /// that answered, when an opening frame only echoed the requested alias.
    output_model: Option<String>,
    explicit_error: Option<String>,
    done: bool,
    /// Generated output (text, reasoning, tool calls, a finish reason) or an
    /// event of unknown shape arrived; role-only frames, stream starts and
    /// keep-alives do not count.
    output: bool,
}

impl ManifestMetadata {
    /// `Some(Some(message))` for an explicit error frame, `Some(None)` for
    /// Manifest's bare sentinel.
    fn error(&self, is_manifest: bool) -> Option<Option<String>> {
        if let Some(message) = &self.explicit_error {
            return Some(Some(message.clone()));
        }
        (is_manifest && self.served_model() == Some("manifest")).then_some(None)
    }

    fn served_model(&self) -> Option<&str> {
        self.output_model.as_deref().or(self.model.as_deref())
    }
}

/// Whether an event carries generated output (or is of a shape this peek does
/// not know, which is forwarded rather than held).
pub(crate) fn is_output_event(value: &serde_json::Value) -> bool {
    if let Some(kind) = value.get("type").and_then(|kind| kind.as_str()) {
        return !matches!(
            kind,
            "ping" | "message_start" | "content_block_start" | "content_block_stop" | "message_delta" | "message_stop"
        );
    }
    let Some(choices) = value.get("choices").and_then(|choices| choices.as_array()) else {
        return true;
    };
    // A finish reason alone generated nothing: a stream that only starts and
    // stops is a failed hop, not an empty success.
    choices.iter().any(|choice| {
        let delta = choice.get("delta").or_else(|| choice.get("message"));
        let generated = delta.is_some_and(|delta| {
            ["content", "reasoning_content", "reasoning", "refusal"].iter().any(|key| {
                delta.get(key).and_then(|text| text.as_str()).is_some_and(|text| !text.is_empty())
            }) || delta
                .get("tool_calls")
                .and_then(|calls| calls.as_array())
                .is_some_and(|calls| !calls.is_empty())
                // Legacy OpenAI function calling.
                || delta.get("function_call").is_some_and(|call| !call.is_null())
        });
        // A content filter's stop is the provider's answer, not an outage:
        // forwarded as is, never failed over (the prompt is not replayed).
        let filtered = choice.get("finish_reason").and_then(|reason| reason.as_str()) == Some("content_filter");
        generated || filtered || choice.get("text").and_then(|t| t.as_str()).is_some_and(|t| !t.is_empty())
    })
}

/// One SSE event: its `event:` name and its `data:` lines.
pub(crate) struct SseEvent {
    pub name: String,
    pub data: Vec<String>,
}

impl SseEvent {
    /// The payloads to read: the joined data when it is one JSON document,
    /// else each data line on its own (tolerates senders that put several
    /// frames in one event).
    pub fn payloads(&self) -> Vec<String> {
        if self.data.len() > 1 {
            let joined = self.data.join("\n");
            if serde_json::from_str::<serde_json::Value>(&joined).is_ok() {
                return vec![joined];
            }
        }
        self.data.clone()
    }

    /// The error this event reports, if any: an `event: error` frame, an
    /// error object, or a choice that finished with `error`.
    pub fn error(&self) -> Option<String> {
        if self.name == "error" {
            let data = self.data.join("\n");
            return Some(
                serde_json::from_str::<serde_json::Value>(&data)
                    .map(|value| describe_error_frame(value.get("error").unwrap_or(&value)))
                    .unwrap_or(data),
            );
        }
        self.payloads().iter().find_map(|payload| {
            let value = serde_json::from_str::<serde_json::Value>(payload).ok()?;
            if let Some(error) = value.get("error").filter(|error| !error.is_null()).or_else(|| {
                (value.get("type").and_then(|kind| kind.as_str()) == Some("error")).then_some(&value)
            }) {
                return Some(describe_error_frame(error));
            }
            value
                .get("choices")
                .and_then(|choices| choices.as_array())
                .is_some_and(|choices| {
                    choices.iter().any(|choice| {
                        choice.get("finish_reason").and_then(|reason| reason.as_str()) == Some("error")
                    })
                })
                .then(|| "provider finished the stream with an error".to_string())
        })
    }
}

/// Split SSE text into events (a blank line ends one; a trailing event
/// without its blank line is returned last). Comments are skipped.
pub(crate) fn parse_sse_events(text: &str) -> Vec<SseEvent> {
    let mut events = Vec::new();
    let mut current = SseEvent { name: String::new(), data: Vec::new() };
    for line in text.lines() {
        if line.trim().is_empty() {
            if !current.name.is_empty() || !current.data.is_empty() {
                events.push(std::mem::replace(&mut current, SseEvent { name: String::new(), data: Vec::new() }));
            }
            continue;
        }
        if let Some(name) = line.strip_prefix("event:") {
            current.name = name.trim().to_string();
        } else if let Some(data) = line.strip_prefix("data:") {
            current.data.push(data.trim().to_string());
        }
    }
    if !current.name.is_empty() || !current.data.is_empty() {
        events.push(current);
    }
    events
}

/// `lenient`: data that is not JSON counts as output (complete frames of an
/// unknown format are forwarded); strict mode ignores it (a truncated frame).
fn extract_manifest_metadata(bytes: &[u8], lenient: bool) -> ManifestMetadata {
    let mut metadata = ManifestMetadata::default();
    inspect_manifest_metadata(&mut metadata, bytes, lenient);
    metadata
}

fn inspect_manifest_metadata(metadata: &mut ManifestMetadata, bytes: &[u8], lenient: bool) {
    let text = String::from_utf8_lossy(bytes);
    for event in parse_sse_events(&text) {
        if let Some(error) = event.error() {
            // In order: an error after the first output (or a filter's
            // verdict) is part of an answer already committed to, not a
            // reason to fail over.
            if !metadata.output {
                metadata.explicit_error.get_or_insert(error);
            }
            continue;
        }
        for payload in event.payloads() {
            if payload.is_empty() {
                continue;
            }
            if payload == "[DONE]" {
                metadata.done = true;
                continue;
            }
            let Ok(value) = serde_json::from_str::<serde_json::Value>(&payload) else {
                metadata.output |= lenient;
                continue;
            };
            let named = value
                .get("model")
                .or_else(|| value.get("message").and_then(|message| message.get("model")))
                .and_then(|value| value.as_str())
                .filter(|value| !value.is_empty())
                .map(ToString::to_string);
            if is_output_event(&value) {
                if !metadata.output {
                    metadata.output_model = named.clone();
                }
                metadata.output = true;
            }
            if metadata.model.is_none() {
                metadata.model = named;
            }
        }
    }
}


fn wrap_with_timeout(
    stream: crate::provider::SseStream,
) -> ProviderResponse {
    let timeout_stream = TimeoutStream::new(stream, TTFT_TIMEOUT, STREAM_STALL_TIMEOUT);
    ProviderResponse::Stream(Box::pin(timeout_stream))
}

/// Whether an upstream failure is the account's (cools the provider down).
/// Tenant traffic trusts only the account statuses: a tenant's request can
/// make an upstream echo quota or credential words in an ordinary error.
fn account_fault(status: Option<u16>, text: &str) -> bool {
    if crate::tenants::current().is_some() {
        matches!(status, Some(401 | 402))
    } else {
        crate::health::is_account_fault(status, text)
    }
}

/// A tenant hop's reservation (prompt + output cap), already on the ledger:
/// refunded on a 4xx refusal, handed to the stream meter on success, kept on
/// any other path (a failed peek, a hop timeout, a cancelled walk).
/// The hop's state is kept so a refusal whose body never arrived (the hop
/// timed out reading it) is still refunded when the attempt is dropped.
struct PromptCharge(Option<(Arc<crate::tenants::Scope>, crate::tenants::Reservation)>, Option<Arc<HopState>>);

impl PromptCharge {
    fn refund(&mut self) {
        if let Some((tenant, reservation)) = self.0.take() {
            tenant.spend.refund(&tenant.id, &reservation);
        }
    }
}

impl Drop for PromptCharge {
    fn drop(&mut self) {
        let Some(hop) = self.1.as_ref() else { return };
        let status = hop.status.load(std::sync::atomic::Ordering::SeqCst);
        // A refusal (not 408), or a connection never made: nothing billable was sent.
        if ((400..500).contains(&status) && status != 408) || hop.unsent.load(std::sync::atomic::Ordering::SeqCst) {
            self.refund();
        }
    }
}



/// v2 L6 provider meter: accrue the provider's monthly spend and report the
/// breaker for a mid-stream death. Usage tokens from the SSE `usage` frame
/// are exact; absent usage accrues the spec's `(bytes+3)/4` estimator,
/// flagged `estimated`. On accrual the route event's `budget` badge is
/// backfilled with POST-accrual spend (the emitted event carries the
/// pre-dispatch view).
fn wrap_with_budget_capture(
    resp: ProviderResponse,
    budget: Arc<crate::provider_budget::ProviderBudget>,
    health: Arc<HealthTracker>,
    events: Arc<RoutingEvents>,
    event_id: u64,
    plan: MeterPlan,
    expected_choices: u64,
) -> ProviderResponse {
    match resp {
        ProviderResponse::Stream(stream) => {
            ProviderResponse::Stream(Box::pin(BudgetCaptureStream {
                inner: stream,
                budget,
                health,
                events,
                event_id,
                plan,
                response_bytes: 0,
                prompt_tokens: None,
                completion_tokens: None,
                buffer: Vec::new(),
                normalizer: SseNormalizer::default(),
                recorded: false,
                settled: false,
                done_seen: false,
                expected_choices,
                finished_choices: std::collections::HashSet::new(),
                eof: false,
            }))
        }
    }
}

struct BudgetCaptureStream {
    inner: crate::provider::SseStream,
    budget: Arc<crate::provider_budget::ProviderBudget>,
    health: Arc<HealthTracker>,
    events: Arc<RoutingEvents>,
    event_id: u64,
    plan: MeterPlan,
    response_bytes: usize,
    prompt_tokens: Option<u64>,
    completion_tokens: Option<u64>,
    buffer: Vec<u8>,
    normalizer: SseNormalizer,
    recorded: bool,
    /// The breaker verdict for this stream is in: success at a complete EOF, or
    /// on drop after the terminal `[DONE]` frame (callers such as the reviewer
    /// stop reading there, so EOF is never polled); failure on a stream error
    /// or an in-band SSE `error` frame. A stream dropped before either is neutral.
    settled: bool,
    /// The terminal `[DONE]` frame arrived. Success is provisional until EOF:
    /// a transport error after it still counts, a drop after it (the
    /// reviewer stops reading there) is a success.
    done_seen: bool,
    expected_choices: u64,
    finished_choices: std::collections::HashSet<u64>,
    eof: bool,
}

impl BudgetCaptureStream {
    fn settle(&mut self, success: bool) {
        if self.settled {
            return;
        }
        self.settled = true;
        // A tenant on the operator's key neither opens nor closes the shared
        // breaker (see `tenants::writes_shared_breaker`).
        if self.plan.tenant.is_some() && !self.plan.byo {
            return;
        }
        if success {
            self.health.report_success(&self.plan.health_id);
        } else {
            self.health.report_failure(&self.plan.health_id);
        }
    }

    fn observe(&mut self, bytes: &[u8]) {
        self.response_bytes += bytes.len();
        const MAX_BUFFER: usize = 1024 * 1024;
        let mut normalized = Vec::with_capacity(bytes.len());
        self.normalizer.push(bytes, &mut normalized);
        self.buffer.extend_from_slice(&normalized);
        let complete = complete_frames_len(&self.buffer);
        if complete > 0 {
            let events: Vec<u8> = self.buffer.drain(..complete).collect();
            self.read_events(&String::from_utf8_lossy(&events));
        }
        if self.buffer.len() > MAX_BUFFER {
            self.buffer.clear();
        }
    }

    /// The unterminated last event, read at the end of the stream.
    fn observe_tail(&mut self) {
        if !self.buffer.is_empty() {
            let tail = std::mem::take(&mut self.buffer);
            self.read_events(&String::from_utf8_lossy(&tail));
        }
    }

    fn read_events(&mut self, text: &str) {
        for event in parse_sse_events(text) {
            if let Some(error) = event.error() {
                // Spent credit or a refused key mid-answer: the chat is not
                // replayed, but later requests skip this account.
                // (A tenant's stream: no status, so never; see `account_fault`.)
                if self.plan.tenant.is_none() && crate::health::is_account_fault(None, &error) {
                    self.health.trip(&self.plan.health_id, crate::health::ACCOUNT_FAULT_COOLDOWN);
                }
                self.settle(false);
                continue;
            }
            for payload in event.payloads() {
                if payload == "[DONE]" {
                    self.done_seen = true;
                    continue;
                }
                let Ok(value) = serde_json::from_str::<serde_json::Value>(&payload) else {
                    continue;
                };
                if let Some(choices) = value.get("choices").and_then(serde_json::Value::as_array) {
                    for choice in choices {
                        match choice.get("finish_reason").and_then(serde_json::Value::as_str) {
                            Some("stop" | "length" | "tool_calls" | "function_call" | "content_filter") => {
                                let index = match choice.get("index") {
                                    None if self.expected_choices == 1 => Some(0),
                                    Some(index) => index.as_u64(),
                                    None => None,
                                };
                                if let Some(index) = index.filter(|&index| index < self.expected_choices) {
                                    self.finished_choices.insert(index);
                                }
                            }
                            Some("cancelled" | "canceled") => self.settle(false),
                            _ => {}
                        }
                    }
                }
                if let Some(usage) = value.get("usage") {
                    if let Some(tokens) = usage.get("prompt_tokens").and_then(serde_json::Value::as_u64) {
                        self.prompt_tokens = Some(tokens);
                    }
                    if let Some(tokens) = usage.get("completion_tokens").and_then(serde_json::Value::as_u64) {
                        self.completion_tokens = Some(tokens);
                    }
                }
            }
        }
    }

    fn record(&mut self) {
        if self.recorded {
            return;
        }
        self.recorded = true;
        let (input, output, estimated) = match (self.prompt_tokens, self.completion_tokens) {
            (Some(input), Some(output)) => (input, output, false),
            _ => (
                crate::provider_budget::estimate_tokens(self.plan.request_bytes),
                crate::provider_budget::estimate_tokens(self.response_bytes),
                true,
            ),
        };
        let cost = crate::provider_budget::cost_of(self.plan.price, input, output);
        if let Some((spend, tenant, held)) = &self.plan.tenant {
            let reservation = held.lock().unwrap_or_else(|e| e.into_inner()).take();
            // Usage is final only with the terminal frame: an interim count on
            // a dropped stream keeps the reservation.
            if let Err(error) = spend.settle(tenant, cost, reservation, !estimated && self.done_seen) {
                warn!(%tenant, %error, "tenant spend accrual failed");
            }
        }
        if self.plan.byo {
            return;
        }
        if let Err(error) = self
            .budget
            .record(&self.plan.provider_id, cost, estimated, input, output)
        {
            debug!(provider = %self.plan.provider_id, %error, "budget accrual failed");
        }
        // Post-accrual badge: the event emitted at headers carried the
        // pre-dispatch spend; backfill it by event id (the TPS capture uses
        // the same correlation).
        if let Some(budget_usd) = self.plan.monthly_budget_usd {
            let spent = self.budget.spent(&self.plan.provider_id);
            self.events.update_budget(
                self.event_id,
                crate::routing_events::BudgetEvent {
                    provider: self.plan.provider_id.clone(),
                    mode: self.plan.budget_mode.as_str().to_string(),
                    state: if spent >= budget_usd { "over" } else { "ok" }.to_string(),
                    month: self.budget.month(),
                    spent_usd: spent,
                    monthly_budget_usd: budget_usd,
                },
            );
        }
    }
}

impl futures_util::Stream for BudgetCaptureStream {
    type Item = anyhow::Result<bytes::Bytes>;

    fn poll_next(
        self: std::pin::Pin<&mut Self>,
        cx: &mut std::task::Context<'_>,
    ) -> std::task::Poll<Option<Self::Item>> {
        let this = self.get_mut();
        if this.eof {
            return std::task::Poll::Ready(None);
        }
        match this.inner.as_mut().poll_next(cx) {
            std::task::Poll::Ready(Some(Ok(chunk))) => {
                this.observe(&chunk);
                std::task::Poll::Ready(Some(Ok(chunk)))
            }
            std::task::Poll::Ready(Some(Err(error))) => {
                // L6-2: a stream that dies mid-flight is a backend fault —
                // the header-time breaker never saw it.
                this.settle(false);
                this.record();
                std::task::Poll::Ready(Some(Err(error)))
            }
            std::task::Poll::Ready(None) => {
                this.eof = true;
                this.observe_tail();
                let truncated = !this.settled && !this.done_seen
                    && (this.finished_choices.len() as u64) < this.expected_choices;
                this.settle(!truncated);
                this.record();
                if truncated {
                    std::task::Poll::Ready(Some(Err(anyhow!("Provider closed the stream without a finish reason or [DONE]"))))
                } else {
                    std::task::Poll::Ready(None)
                }
            }
            std::task::Poll::Pending => std::task::Poll::Pending,
        }
    }
}

impl Drop for BudgetCaptureStream {
    fn drop(&mut self) {
        if self.done_seen {
            self.settle(true);
        }
        self.record();
    }
}

/// Wrap a ProviderResponse stream so the inference tracker is cleared when
/// the stream is dropped (completes, errors, or client disconnects).
fn wrap_with_tracker_clear(
    resp: ProviderResponse,
    tracker: Arc<InferenceTracker>,
) -> ProviderResponse {
    match resp {
        ProviderResponse::Stream(stream) => {
            ProviderResponse::Stream(Box::pin(TrackerClearStream { stream, tracker }))
        }
    }
}

/// Stream wrapper that clears the inference tracker on drop.
struct TrackerClearStream {
    stream: crate::provider::SseStream,
    tracker: Arc<InferenceTracker>,
}

impl futures_util::Stream for TrackerClearStream {
    type Item = <crate::provider::SseStream as futures_util::Stream>::Item;

    fn poll_next(
        mut self: std::pin::Pin<&mut Self>,
        cx: &mut std::task::Context<'_>,
    ) -> std::task::Poll<Option<Self::Item>> {
        self.stream.as_mut().poll_next(cx)
    }
}

impl Drop for TrackerClearStream {
    fn drop(&mut self) {
        self.tracker.clear();
    }
}

/// Observe the exact successful attempt emitted by the routing body. Its start
/// precedes in-body classification, provider connection, and any Manifest peek,
/// but excludes outer profile resolution. Output times are local SSE observations.
fn wrap_with_tps_capture(
    resp: ProviderResponse,
    routing_events: Arc<RoutingEvents>,
    event_id: u64,
    model_key: String,
    effective_provider: Option<String>,
    started: Instant,
) -> ProviderResponse {
    match resp {
        ProviderResponse::Stream(stream) => ProviderResponse::Stream(Box::pin(TpsCaptureStream {
            stream,
            routing_events,
            event_id,
            model_key,
            effective_provider,
            capture: SseMeasurementCapture::new(started),
            finished: false,
        })),
    }
}

/// Pass-through observer: only [DONE] followed by clean EOF records a sample.
/// Drop intentionally does nothing; even a client that stops polling at [DONE]
/// has not supplied clean EOF, so it cannot contribute a completed measurement.
struct TpsCaptureStream {
    stream: crate::provider::SseStream,
    routing_events: Arc<RoutingEvents>,
    event_id: u64,
    model_key: String,
    effective_provider: Option<String>,
    capture: SseMeasurementCapture,
    finished: bool,
}

impl futures_util::Stream for TpsCaptureStream {
    type Item = <crate::provider::SseStream as futures_util::Stream>::Item;

    fn poll_next(
        mut self: std::pin::Pin<&mut Self>,
        cx: &mut std::task::Context<'_>,
    ) -> std::task::Poll<Option<Self::Item>> {
        let item = self.stream.as_mut().poll_next(cx);
        if !self.finished {
            match &item {
                std::task::Poll::Ready(Some(Ok(bytes))) => {
                    self.capture.observe_bytes(bytes, Instant::now());
                }
                std::task::Poll::Ready(Some(Err(_))) => self.capture.invalid = true,
                std::task::Poll::Ready(None) => {
                    self.finished = true;
                    if let Some(sample) = self.capture.measurement(
                        self.event_id, self.model_key.clone(), self.effective_provider.clone(),
                    ) {
                        self.routing_events.record_measurement(sample);
                    }
                }
                std::task::Poll::Pending => {}
            }
        }
        item
    }
}

/// Hard cap on a whole SSE frame (including ignored fields/comments). Exceeding
/// it disables measurement, not forwarding, and releases the decoder buffers.
const MAX_MEASUREMENT_FRAME_BYTES: usize = 256 * 1024;

#[derive(Default)]
struct UsageTokenCount {
    value: Option<u64>,
    invalid: bool,
}

impl UsageTokenCount {
    fn observe(&mut self, value: Option<&serde_json::Value>) {
        let Some(value) = value else { return };
        let count = value.as_u64();
        if self.invalid || count.is_none() || self.value.is_some_and(|old| Some(old) != count) {
            self.invalid = true;
            self.value = None;
            return;
        }
        self.value = count;
    }
}

struct SseMeasurementCapture {
    started: Instant,
    first_output: Option<Instant>,
    last_output: Option<Instant>,
    done_at: Option<Instant>,
    prompt_tokens: UsageTokenCount,
    completion_tokens: UsageTokenCount,
    line: Vec<u8>,
    data: Vec<u8>,
    frame_bytes: usize,
    previous_cr: bool,
    first_line: bool,
    error_event: bool,
    invalid: bool,
}

impl SseMeasurementCapture {
    fn new(started: Instant) -> Self {
        Self {
            started,
            first_output: None,
            last_output: None,
            done_at: None,
            prompt_tokens: UsageTokenCount::default(),
            completion_tokens: UsageTokenCount::default(),
            line: Vec::new(),
            data: Vec::new(),
            frame_bytes: 0,
            previous_cr: false,
            first_line: true,
            error_event: false,
            invalid: false,
        }
    }

    fn observe_bytes(&mut self, bytes: &[u8], now: Instant) {
        for &byte in bytes {
            if self.invalid {
                return;
            }
            if self.previous_cr {
                self.previous_cr = false;
                if byte == b'\n' {
                    continue;
                }
            }
            self.frame_bytes += 1;
            if self.frame_bytes > MAX_MEASUREMENT_FRAME_BYTES {
                self.invalid = true;
                self.line = Vec::new();
                self.data = Vec::new();
                return;
            }
            if byte == b'\r' || byte == b'\n' {
                self.observe_line(now);
                self.previous_cr = byte == b'\r';
            } else {
                self.line.push(byte);
            }
        }
    }

    fn observe_line(&mut self, now: Instant) {
        let mut line = std::mem::take(&mut self.line);
        if self.first_line {
            self.first_line = false;
            if line.starts_with(b"\xef\xbb\xbf") {
                line.drain(..3);
            }
        }
        if line.is_empty() {
            self.frame_bytes = 0;
            if self.error_event {
                self.invalid = true;
            } else if !self.data.is_empty() {
                let mut data = std::mem::take(&mut self.data);
                data.pop(); // SSE joins data fields with LF, omitting the final LF.
                self.observe_frame(&data, now);
            }
            self.error_event = false;
            return;
        }
        let colon = line.iter().position(|&b| b == b':').unwrap_or(line.len());
        let field = &line[..colon];
        let value = line.get(colon + 1..).unwrap_or_default();
        let value = value.strip_prefix(b" ").unwrap_or(value);
        match field {
            b"data" => {
                self.data.extend_from_slice(value);
                self.data.push(b'\n');
            }
            b"event" => self.error_event |= value == b"error",
            _ => {}
        }
    }

    fn observe_frame(&mut self, data: &[u8], now: Instant) {
        let Ok(data) = std::str::from_utf8(data) else {
            self.invalid = true;
            return;
        };
        let data = data.trim();
        if data.is_empty() {
            return;
        }
        if self.done_at.is_some() {
            self.invalid = true; // No further data is valid after the terminal marker.
            return;
        }
        if data == "[DONE]" {
            self.done_at = Some(now);
            return;
        }
        let Ok(value) = serde_json::from_str::<serde_json::Value>(data) else {
            self.invalid = true;
            return;
        };
        if !value.is_object()
            || value.get("error").is_some_and(|error| !error.is_null())
            || matches!(value.get("type").and_then(|v| v.as_str()),
                Some("error" | "response.failed" | "response.incomplete" | "response.cancelled"))
        {
            self.invalid = true;
            return;
        }
        if let Some(usage) = value.get("usage").filter(|usage| !usage.is_null()) {
            if usage.is_object() {
                self.prompt_tokens.observe(usage.get("prompt_tokens"));
                self.completion_tokens.observe(usage.get("completion_tokens"));
            } else {
                self.prompt_tokens.observe(Some(&serde_json::Value::Null));
                self.completion_tokens.observe(Some(&serde_json::Value::Null));
            }
        }
        if let Some(choices) = value.get("choices").and_then(|v| v.as_array()) {
            for choice in choices {
                if matches!(choice.get("finish_reason").and_then(|v| v.as_str()),
                    Some("error" | "cancelled" | "canceled"))
                {
                    self.invalid = true;
                    return;
                }
                if choice.get("delta").is_some_and(delta_has_generated_output) {
                    self.first_output.get_or_insert(now);
                    self.last_output = Some(now);
                }
            }
        }
    }

    fn measurement(
        &self,
        event_id: u64,
        model_key: String,
        effective_provider: Option<String>,
    ) -> Option<CompletedStreamMeasurement> {
        if self.invalid || self.frame_bytes != 0 || !self.line.is_empty() || !self.data.is_empty() {
            return None;
        }
        let done_at = self.done_at?;
        let generation_tps = match (self.completion_tokens.value, self.first_output, self.last_output) {
            (Some(tokens), Some(first), Some(last)) if tokens > 1 && last > first => {
                Some((tokens - 1) as f64 / last.duration_since(first).as_secs_f64())
            }
            _ => None,
        };
        Some(CompletedStreamMeasurement {
            event_id,
            completed_at: chrono::Utc::now().to_rfc3339(),
            model_key,
            effective_provider,
            measured_ttft_ms: self.first_output.map(|first| {
                first.duration_since(self.started).as_secs_f64() * 1000.0
            }),
            generation_tps,
            prompt_tokens: self.prompt_tokens.value,
            completion_tokens: self.completion_tokens.value,
            stream_duration_ms: done_at.duration_since(self.started).as_secs_f64() * 1000.0,
        })
    }
}

fn delta_has_generated_output(delta: &serde_json::Value) -> bool {
    fn nonempty(value: Option<&serde_json::Value>) -> bool {
        value.and_then(|v| v.as_str()).is_some_and(|s| !s.is_empty())
    }
    ["content", "reasoning", "reasoning_content"].iter().any(|key| nonempty(delta.get(key)))
        || nonempty(delta.pointer("/function_call/arguments"))
        || delta.get("tool_calls").and_then(|v| v.as_array()).is_some_and(|calls| {
            calls.iter().any(|call| nonempty(call.pointer("/function/arguments")))
        })
}

/// Derive the Stage from the effective provider and Bonsai decision.
/// This is a best-effort reconstruction — the internal routing methods track
/// stage precisely, but here we reconstruct for the error path.
fn provider_to_stage(effective_provider: &Option<String>, bonsai_decision: &str) -> Stage {
    match (bonsai_decision, effective_provider.as_deref()) {
        // v2 L6: any provider id on a cloud decision is the cloud PRIMARY
        // (the migrated `manifest` key included); llama-swap is the v1
        // managed second step.
        (decision, Some("llama-swap")) if decision.starts_with("cloud") => Stage::CloudFallback,
        (decision, Some(_)) if decision.starts_with("cloud") => Stage::CloudPrimary,
        ("local-direct", Some(_)) | ("local", Some(_)) => Stage::LocalPrimary,
        _ => Stage::LocalPrimary,
    }
}

/// Stable per-conversation fingerprint for dashboard grouping.
///
/// Harnesses (OMP) send no session header, so without this every turn of one
/// conversation is a separate dashboard card. The first system message plus
/// the FIRST user message are identical on every turn of a conversation
/// (the whole history rides along each request), so hashing that prefix
/// yields one id for the whole conversation — stable across turns, retries,
/// and fallbacks. FNV-1a 64-bit: identity only, no security relevance.
/// "" when the request carries no user message.
pub(crate) fn conversation_fingerprint(request: &ChatCompletionRequest) -> String {
    // A system message is NOT required (bare harness requests still group);
    // the first user message is the conversation anchor.
    let sys = request
        .messages
        .iter()
        .find(|m| m.role == "system")
        .map(|m| message_text(&m.content))
        .unwrap_or_default();
    let Some(first_user) = request
        .messages
        .iter()
        .find(|m| m.role == "user")
        .map(|m| message_text(&m.content))
    else {
        return String::new();
    };
    if first_user.is_empty() {
        return String::new();
    }
    let mut h: u64 = 0xcbf29ce484222325;
    for text in [&sys, &first_user] {
        // Truncate at a char boundary — prompts are full of em dashes and
        // CJK; a naive byte slice would panic mid-codepoint.
        let mut end = text.len().min(400);
        while !text.is_char_boundary(end) {
            end -= 1;
        }
        for b in text[..end].as_bytes() {
            h ^= *b as u64;
            h = h.wrapping_mul(0x100000001b3);
        }
    }
    format!("{:016x}", h)
}

/// Flatten a message's content (string or text-part array) to plain text.
fn message_text(content: &Option<serde_json::Value>) -> String {
    match content {
        Some(serde_json::Value::String(s)) => s.clone(),
        Some(serde_json::Value::Array(parts)) => parts
            .iter()
            .filter_map(|p| p.get("text").and_then(|t| t.as_str()))
            .collect::<Vec<_>>()
            .join(" "),
        Some(other) => other.to_string(),
        None => String::new(),
    }
}

/// Extract the last user message from the request, truncated to 200 chars.
/// Mirrors the logic in classifier.rs but with a shorter limit for the event log.
fn extract_prompt_excerpt(request: &ChatCompletionRequest) -> String {
    let last_user = request.messages.iter().rev().find(|m| m.role == "user");
    let raw = match last_user {
        Some(msg) => match &msg.content {
            Some(serde_json::Value::String(s)) => s.clone(),
            Some(serde_json::Value::Array(parts)) => parts
                .iter()
                .filter_map(|p| p.get("text").and_then(|t| t.as_str()))
                .collect::<Vec<_>>()
                .join(" "),
            Some(other) => other.to_string(),
            None => String::new(),
        },
        None => String::new(),
    };

    const MAX: usize = 200;
    if raw.len() > MAX {
        let mut end = MAX;
        while !raw.is_char_boundary(end) && end > 0 {
            end -= 1;
        }
        raw[..end].to_string()
    } else {
        raw
    }
}

#[cfg(test)]
mod prompt_charge_tests {
    use super::*;

    #[test]
    fn a_refusal_whose_body_never_arrived_is_refunded_when_the_hop_is_dropped() {
        for (status, refunded) in [(0u16, false), (400, true), (429, true), (408, false), (503, false)] {
            let scope = Arc::new(crate::tenants::Scope {
                id: "acme".into(),
                chain: None,
                provider_keys: Default::default(),
                budget: crate::tenants::Budget { window_days: 1, warn_usd: 1e9, limit_usd: 1e9 },
                spend: Arc::new(crate::tenants::TenantSpend::in_memory()),
                refused: Default::default(),
        dialed: Default::default(),
        dialed_hops: Default::default(),
            });
            let reservation = scope.spend.reserve("acme", 10.0, &scope.budget).unwrap();
            let hop = Arc::new(HopState::default());
            hop.status.store(status, std::sync::atomic::Ordering::SeqCst);
            drop(PromptCharge(Some((Arc::clone(&scope), reservation)), Some(hop)));
            assert_eq!(scope.spend.spent("acme", 1), if refunded { 0.0 } else { 10.0 }, "HTTP {status}");
        }
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn only_a_refusal_with_its_body_is_a_request_fault() {
        assert!(super::request_fault("deep returned error status 400 Bad Request: maximum context length"));
        assert!(!super::request_fault("HTTP 400; its error body did not arrive within 3.0 s"));
        assert!(!super::request_fault("deep returned error status 400 Bad Request: "));
        assert!(!super::request_fault("deep returned error status 400 Bad Request (error body stalled): maximum context"));
        assert!(super::request_fault("deep returned error status 400 Bad Request: maximum context [error body stalled]"));
        let primary = |reason: &str| {
            anyhow::Error::new(super::CloudReviewerUnavailable {
                provider: "deep".into(),
                reason: reason.into(),
                circuit_open: false,
                transient: false,
                rate_limited: false,
            })
        };
        assert!(super::primary_request_fault(&primary("deep returned error status 400 Bad Request: too long")));
        assert!(!super::primary_request_fault(&primary("deep returned error status 400 Bad Request: ")), "the display's suffix is no body");
        assert!(!super::primary_request_fault(&anyhow::anyhow!("local returned error status 400 Bad Request: too long")), "a local chain's last error");
        assert!(!super::request_fault("deep returned error status 503 Service Unavailable"));
    }

    #[test]
    fn a_failed_hop_is_classified_without_its_text() {
        use super::hop_failure;
        assert_eq!(hop_failure("syn returned error status 429 Too Many Requests: {\"echo\": \"secret prompt\"}"), (Some(429), "rate_limited"));
        assert_eq!(hop_failure("HTTP 402; its error body did not arrive within 3.0 s"), (Some(402), "account"));
        assert_eq!(hop_failure("x returned error status 403 Forbidden: model not allowed"), (Some(403), "upstream_4xx"));
        assert_eq!(hop_failure("x returned error status 503 Service Unavailable"), (Some(503), "upstream_5xx"));
        assert_eq!(hop_failure("no response within 12.0 s"), (None, "timeout"));
        assert_eq!(hop_failure("upstream error event: Rate limit reached (429): too many requests"), (None, "rate_limited"));
        assert_eq!(hop_failure("provider sent an error frame before output: rate_limit_error: slow down"), (None, "rate_limited"));
        assert_eq!(hop_failure("provider sent an error frame before output: HTTP 429 slow down"), (None, "rate_limited"));
        assert_eq!(hop_failure("cloud reviewer route: `syn`: provider sent an error frame before output: status 429"), (None, "rate_limited"));
        assert_eq!(hop_failure("syn returned error status 503 Service Unavailable: error frame before output"), (Some(503), "upstream_5xx"));
        assert_eq!(hop_failure("not dialed: the cloud header budget is spent"), (None, "budget_spent"));
    }

    use super::*;

    fn metered(health: &Arc<HealthTracker>, items: Vec<anyhow::Result<bytes::Bytes>>) -> crate::provider::SseStream {
        metered_choices(health, items, 1)
    }

    fn metered_choices(health: &Arc<HealthTracker>, items: Vec<anyhow::Result<bytes::Bytes>>, count: u64) -> crate::provider::SseStream {
        let plan = MeterPlan {
            provider_id: "p".into(),
            health_id: "p".into(),
            tenant: None,
            byo: false,
            price: None,
            request_bytes: 0,
            budget_mode: crate::providers::BudgetMode::Warn,
            monthly_budget_usd: None,
        };
        match wrap_with_budget_capture(
            ProviderResponse::Stream(Box::pin(futures_util::stream::iter(items))),
            Arc::new(crate::provider_budget::ProviderBudget::in_memory()),
            Arc::clone(health),
            Arc::new(RoutingEvents::new()),
            0,
            plan,
            count,
        ) {
            ProviderResponse::Stream(stream) => stream,
        }
    }

    #[test]
    fn llama_sanitizer_drops_null_reasoning_content_and_keeps_strings() {
        let mut request: ChatCompletionRequest = serde_json::from_value(serde_json::json!({
            "model": "local",
            "messages": [
                {"role": "assistant", "content": null, "reasoning_content": null,
                 "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "ls", "arguments": "{}"}}]},
                {"role": "tool", "tool_call_id": "c1", "content": "a.rs"},
                {"role": "assistant", "content": "done", "reasoning_content": "checked a.rs"}
            ]
        }))
        .unwrap();
        sanitize_for_llama_family(&mut request);
        let wire = serde_json::to_value(&request).unwrap();
        assert!(wire["messages"][0].get("reasoning_content").is_none());
        assert_eq!(wire["messages"][2]["reasoning_content"], "checked a.rs");
    }

    #[tokio::test]
    async fn clean_eof_after_a_partial_sse_answer_counts_as_a_failure() {
        let health = Arc::new(HealthTracker::new());
        for finish_reason in ["null", "\"\"", "\"unknown\""] {
            let first = Bytes::from(format!(
                "data: {{\"choices\":[{{\"delta\":{{\"content\":\"partial\"}},\"finish_reason\":{finish_reason}}}]}}\n\n"
            ));
            let mut stream = metered(&health, vec![Ok(first.clone())]);
            assert_eq!(stream.next().await.unwrap().unwrap(), first);
            assert!(stream.next().await.unwrap().unwrap_err().to_string().contains("without a finish reason or [DONE]"));
            assert!(stream.next().await.is_none());
        }
        assert!(!health.is_healthy("p"), "three truncated answers open the breaker");
    }

    #[tokio::test]
    async fn clean_eof_requires_a_finish_for_each_requested_choice() {
        let health = Arc::new(HealthTracker::new());
        let first = Bytes::from_static(b"data: {\"choices\":[{\"index\":0,\"finish_reason\":\"stop\"},{\"index\":1,\"delta\":{\"content\":\"partial\"}}]}\n\n");
        let repeated = Bytes::from_static(b"data: {\"choices\":[{\"index\":0,\"finish_reason\":\"stop\"},{\"index\":2,\"finish_reason\":\"stop\"}]}\n\n");
        let last = Bytes::from_static(b"data: {\"choices\":[{\"index\":1,\"finish_reason\":\"stop\"}]}\n\n");
        let truncated = metered_choices(&health, vec![Ok(first.clone()), Ok(repeated)], 2).collect::<Vec<_>>().await;
        assert!(truncated.last().unwrap().is_err());
        let finished = metered_choices(&health, vec![Ok(first), Ok(last)], 2).collect::<Vec<_>>().await;
        assert_eq!(finished.len(), 2);
        assert!(finished.iter().all(Result::is_ok));
    }

    #[tokio::test]
    async fn breaker_accepts_a_finish_reason_at_eof_and_ignores_client_drop_before_it() {
        let health = Arc::new(HealthTracker::new());
        for _ in 0..3 {
            let mut stream = metered(&health, vec![Ok(Bytes::from_static(b"data: {}\n\n"))]);
            assert!(stream.next().await.unwrap().is_ok());
        }
        assert!(health.is_healthy("p"), "the client dropping the stream is neutral");
        health.report_failure("p");
        health.report_failure("p");
        let mut finished = metered(&health, vec![
            Ok(Bytes::from_static(b"data: {\"choices\":[{\"finish_rea")),
            Ok(Bytes::from_static(b"son\":\"stop\"}]}")),
        ]);
        assert!(finished.next().await.unwrap().is_ok());
        assert!(finished.next().await.unwrap().is_ok());
        assert!(finished.next().await.is_none());
        health.report_failure("p");
        assert!(health.is_healthy("p"), "the valid unterminated event resets failures at EOF");
    }

    #[tokio::test]
    async fn breaker_counts_streams_that_die_after_a_200() {
        use futures_util::StreamExt;
        let health = Arc::new(HealthTracker::new());
        let dying = || vec![Ok(bytes::Bytes::from_static(b"data: {}\n\n")), Err(anyhow::anyhow!("reset"))];
        for _ in 0..3 {
            metered(&health, dying()).collect::<Vec<_>>().await;
        }
        assert!(!health.is_healthy("p"), "three mid-stream deaths open the breaker");

        let health = Arc::new(HealthTracker::new());
        metered(&health, dying()).collect::<Vec<_>>().await;
        metered(&health, dying()).collect::<Vec<_>>().await;
        metered(&health, vec![Ok(bytes::Bytes::from_static(b"data: [DONE]\n\n"))]).collect::<Vec<_>>().await;
        metered(&health, dying()).collect::<Vec<_>>().await;
        assert!(health.is_healthy("p"), "a completed stream resets the failure count");

        // The reviewer stops reading at [DONE] and drops the stream: still a success.
        let health = Arc::new(HealthTracker::new());
        metered(&health, dying()).collect::<Vec<_>>().await;
        metered(&health, dying()).collect::<Vec<_>>().await;
        let mut stream = metered(&health, vec![
            Ok(bytes::Bytes::from_static(b"data: [DONE]\n\n")),
            Err(anyhow::anyhow!("never polled")),
        ]);
        stream.next().await;
        drop(stream);
        metered(&health, dying()).collect::<Vec<_>>().await;
        assert!(health.is_healthy("p"), "[DONE] settles the stream as a success");

        // A transport error after [DONE] still counts.
        let health = Arc::new(HealthTracker::new());
        for _ in 0..3 {
            metered(&health, vec![
                Ok(bytes::Bytes::from_static(b"data: [DONE]\n\n")),
                Err(anyhow::anyhow!("reset")),
            ]).collect::<Vec<_>>().await;
        }
        assert!(!health.is_healthy("p"), "[DONE] is provisional until EOF");

        // An in-band SSE error frame then a clean EOF is a failure.
        let health = Arc::new(HealthTracker::new());
        let in_band = || vec![Ok(bytes::Bytes::from_static(b"data: {\"error\":{\"message\":\"overloaded\"}}\n\n"))];
        for _ in 0..3 {
            metered(&health, in_band()).collect::<Vec<_>>().await;
        }
        assert!(!health.is_healthy("p"), "in-band error frames open the breaker");
    }
    use bytes::Bytes;
    use chrono::Utc;

    fn user(content: &str) -> ChatMessage {
        ChatMessage {
            role: "user".to_string(),
            content: Some(serde_json::Value::String(content.to_string())),
            name: None,
            tool_calls: None,
            tool_call_id: None,
            extra: Default::default(),
        }
    }

    fn asst(content: &str) -> ChatMessage {
        ChatMessage {
            role: "assistant".to_string(),
            content: Some(serde_json::Value::String(content.to_string())),
            name: None,
            tool_calls: None,
            tool_call_id: None,
            extra: Default::default(),
        }
    }

    fn req(messages: Vec<ChatMessage>) -> ChatCompletionRequest {
        ChatCompletionRequest {
            model: "auto".into(),
            messages,
            stream: None,
            temperature: None,
            max_tokens: None,
            top_p: None,
            stop: None,
            extra: serde_json::Value::Null,
        }
    }

    #[tokio::test]
    async fn manifest_peek_reassembles_fragmented_model_frame() {
        let chunks = vec![
            Ok(Bytes::from_static(b"data: {\"id\":\"x\",\"mo")),
            Ok(Bytes::from_static(b"del\":\"claude-test\",\"choices\":[{\"delta\":{\"content\":\"hi\"}}]}\n\n")),
        ];
        let peek = peek_cloud_stream(Box::pin(fstream::iter(chunks)), true, TTFT_TIMEOUT).await;
        let ManifestPeek::Accepted { mut stream, model } = peek else {
            panic!("fragmented metadata should be accepted");
        };
        assert_eq!(model.as_deref(), Some("claude-test"));
        let mut forwarded = Vec::new();
        while let Some(chunk) = stream.next().await {
            forwarded.extend_from_slice(&chunk.unwrap());
        }
        assert_eq!(
            forwarded,
            b"data: {\"id\":\"x\",\"model\":\"claude-test\",\"choices\":[{\"delta\":{\"content\":\"hi\"}}]}\n\n"
        );
    }

    #[tokio::test]
    async fn manifest_peek_does_not_treat_unknown_metadata_as_error() {
        let stream = Box::pin(fstream::iter(vec![Ok(Bytes::from_static(
            b"data: {\"choices\":[{\"delta\":{\"role\":\"assistant\",\"content\":\"hi\"}}]}\n\n",
        ))]));
        match peek_cloud_stream(stream, true, TTFT_TIMEOUT).await {
            ManifestPeek::Accepted { model, .. } => assert!(model.is_none()),
            _ => panic!("missing model metadata must not trigger fallback"),
        }
    }

    #[tokio::test]
    async fn manifest_peek_rejects_explicit_pseudo_success() {
        let stream = Box::pin(fstream::iter(vec![Ok(Bytes::from_static(
            b"data: {\"model\":\"manifest\",\"error\":{\"message\":\"credits exhausted\"}}\n\n",
        ))]));
        assert!(matches!(
            peek_cloud_stream(stream, true, TTFT_TIMEOUT).await,
            ManifestPeek::PseudoError(Some(message)) if message == "credits exhausted"
        ));
        let stream = Box::pin(fstream::iter(vec![Ok(Bytes::from_static(
            b"data: {\"model\":\"manifest\",\"choices\":[]}\n\n",
        ))]));
        assert!(matches!(
            peek_cloud_stream(stream, true, TTFT_TIMEOUT).await,
            ManifestPeek::PseudoError(None)
        ));
    }

    #[tokio::test]
    async fn heartbeats_do_not_commit_the_route_and_a_stream_of_only_heartbeats_fails() {
        let stream = Box::pin(fstream::iter(vec![
            Ok(Bytes::from_static(b": ping\n\n")),
            Ok(Bytes::from_static(b"data: {\"type\":\"ping\"}\n\n")),
        ]));
        assert!(matches!(peek_cloud_stream(stream, false, TTFT_TIMEOUT).await, ManifestPeek::Failed(_)));

        let stream = Box::pin(fstream::iter(vec![
            Ok(Bytes::from_static(b": ping\n\n")),
            Ok(Bytes::from_static(b"data: {\"model\":\"deep\",\"choices\":[{\"delta\":{\"content\":\"hi\"}}]}\n\n")),
        ]));
        let ManifestPeek::Accepted { mut stream, model } = peek_cloud_stream(stream, false, TTFT_TIMEOUT).await else {
            panic!("output after a heartbeat commits the route");
        };
        assert_eq!(model.as_deref(), Some("deep"));
        let mut replay = Vec::new();
        while let Some(chunk) = stream.next().await {
            replay.extend_from_slice(&chunk.unwrap());
        }
        assert!(replay.starts_with(b": ping"), "nothing peeked is lost");
    }

    #[tokio::test]
    async fn a_role_only_start_does_not_commit_before_a_quota_error() {
        let stream = Box::pin(fstream::iter(vec![
            Ok(Bytes::from_static(b"data: {\"model\":\"m\",\"choices\":[{\"delta\":{\"role\":\"assistant\"}}]}\n\n")),
            Ok(Bytes::from_static(b"data: {\"error\":{\"message\":\"quota exceeded\"}}\n\n")),
        ]));
        assert!(matches!(
            peek_cloud_stream(stream, false, TTFT_TIMEOUT).await,
            ManifestPeek::PseudoError(Some(_))
        ));
    }

    #[tokio::test]
    async fn a_truncated_first_frame_at_eof_is_not_output() {
        let stream = Box::pin(fstream::iter(vec![Ok(Bytes::from_static(
            b"data: {\"choices\":[{\"delta\":{\"content\":\"hal",
        ))]));
        assert!(matches!(peek_cloud_stream(stream, false, TTFT_TIMEOUT).await, ManifestPeek::Failed(_)));
        // A complete event without the trailing blank line is output.
        let stream = Box::pin(fstream::iter(vec![Ok(Bytes::from_static(
            b"data: {\"choices\":[{\"delta\":{\"content\":\"ok\"},\"finish_reason\":\"length\"}]}",
        ))]));
        assert!(matches!(peek_cloud_stream(stream, false, TTFT_TIMEOUT).await, ManifestPeek::Accepted { .. }));
    }

    #[tokio::test]
    async fn a_silent_cloud_stream_fails_within_its_first_output_grace() {
        let stream = Box::pin(
            fstream::iter(vec![Ok(Bytes::from_static(b": ping\n\n"))]).chain(fstream::pending()),
        );
        let started = std::time::Instant::now();
        assert!(matches!(
            peek_cloud_stream(stream, false, Duration::from_millis(200)).await,
            ManifestPeek::Failed(_)
        ));
        assert!(started.elapsed() < Duration::from_secs(2));
    }

    #[tokio::test]
    async fn a_ready_chunk_does_not_override_an_expired_first_output_budget() {
        let output = Bytes::from_static(b"data: {\"choices\":[{\"delta\":{\"content\":\"late\"}}]}\n\n");
        let stream = Box::pin(fstream::iter([Ok(output)]));
        assert!(matches!(
            peek_cloud_stream(stream, false, Duration::ZERO).await,
            ManifestPeek::Failed(_)
        ));
    }

    #[tokio::test]
    async fn a_fragmented_peek_keeps_the_original_bytes_and_serving_model() {
        let wire = b"data: {\"model\":\"echo\",\"choices\":[{\"delta\":{\"role\":\"assistant\"}}]}\r\n\r\n: ping\r\n\r\ndata: {\"model\":\"served\",\"choices\":[{\"delta\":{\"content\":\"ok\"}}]}\r\n\r\n";
        let chunks: Vec<_> = wire.iter().map(|byte| Ok(Bytes::copy_from_slice(&[*byte]))).collect();
        let ManifestPeek::Accepted { stream, model } =
            peek_cloud_stream(Box::pin(fstream::iter(chunks)), false, TTFT_TIMEOUT).await
        else {
            panic!("the answer should be accepted");
        };
        assert_eq!(model.as_deref(), Some("served"));
        let actual: Vec<_> = stream.flat_map(|chunk| fstream::iter(chunk.unwrap().to_vec())).collect().await;
        assert_eq!(actual, wire);
    }

    #[tokio::test]
    async fn an_sse_error_event_and_an_unbounded_partial_frame_do_not_commit() {
        let stream = Box::pin(fstream::iter(vec![Ok(Bytes::from_static(
            b"event: error\ndata: {\"type\":\"rate_limit_error\",\"message\":\"slow down\"}\n\n",
        ))]));
        assert!(matches!(
            peek_cloud_stream(stream, false, TTFT_TIMEOUT).await,
            ManifestPeek::PseudoError(Some(message)) if message.contains("slow down")
        ));
        let big = vec![b'x'; 1024 * 1024 + 1];
        let stream = Box::pin(fstream::iter(vec![
            Ok(Bytes::from_static(b"data: {\"choices\":[{\"delta\":{\"content\":\"")),
            Ok(Bytes::from(big)),
        ]));
        assert!(matches!(peek_cloud_stream(stream, false, TTFT_TIMEOUT).await, ManifestPeek::Failed(_)));
    }

    #[tokio::test]
    async fn event_fields_in_any_order_and_a_bare_done_are_judged_per_event() {
        // `data:` before `event: error` in one event is still an error.
        let stream = Box::pin(fstream::iter(vec![Ok(Bytes::from_static(
            b"data: {\"message\":\"quota exceeded\"}\nevent: error\n\n",
        ))]));
        assert!(matches!(
            peek_cloud_stream(stream, false, TTFT_TIMEOUT).await,
            ManifestPeek::PseudoError(Some(_))
        ));
        // A role-only start then [DONE] produced nothing.
        let stream = Box::pin(fstream::iter(vec![Ok(Bytes::from_static(
            b"data: {\"choices\":[{\"delta\":{\"role\":\"assistant\"}}]}\n\ndata: [DONE]\n\n",
        ))]));
        assert!(matches!(peek_cloud_stream(stream, false, TTFT_TIMEOUT).await, ManifestPeek::Failed(_)));
    }

    #[tokio::test]
    async fn a_finish_only_stream_fails_and_any_line_ending_frames_an_event() {
        let stream = Box::pin(fstream::iter(vec![Ok(Bytes::from_static(
            b"data: {\"choices\":[{\"delta\":{\"role\":\"assistant\"}}]}\n\ndata: {\"choices\":[{\"delta\":{},\"finish_reason\":\"stop\"}]}\n\ndata: [DONE]\n\n",
        ))]));
        assert!(matches!(peek_cloud_stream(stream, false, TTFT_TIMEOUT).await, ManifestPeek::Failed(_)));
        // A rate-limit event ended by `\n\r\n` or CR-only, on a stream that
        // stays open, is read without waiting for more bytes.
        for frame in [
            &b"data: {\"error\":{\"message\":\"rate limit\"}}\n\r\n"[..],
            &b"data: {\"error\":{\"message\":\"rate limit\"}}\r\r"[..],
        ] {
            let stream = Box::pin(fstream::iter(vec![Ok(Bytes::copy_from_slice(frame))]).chain(fstream::pending()));
            let peek = tokio::time::timeout(Duration::from_secs(2), peek_cloud_stream(stream, false, TTFT_TIMEOUT))
                .await
                .expect("framed without more bytes");
            assert!(matches!(peek, ManifestPeek::PseudoError(Some(_))));
        }
        let mut out = Vec::new();
        let mut normalizer = SseNormalizer::default();
        normalizer.push(b"a\r", &mut out);
        normalizer.push(b"\nb\r\rc\n", &mut out);
        assert_eq!(out, b"a\nb\n\nc\n");
    }

    #[test]
    fn an_error_frame_keeps_its_type_and_code() {
        let frame = serde_json::json!({"error":{"message":"Request failed","type":"insufficient_quota","code":429}});
        let text = describe_error_frame(&frame["error"]);
        assert!(text.contains("insufficient_quota") && text.contains("429"), "{text}");
    }

    #[tokio::test]
    async fn an_error_frame_from_any_provider_falls_back_before_output() {
        let stream = Box::pin(fstream::iter(vec![Ok(Bytes::from_static(
            b"data: {\"error\":{\"message\":\"You exceeded your current quota\",\"code\":429}}\n\n",
        ))]));
        match peek_cloud_stream(stream, false, TTFT_TIMEOUT).await {
            ManifestPeek::PseudoError(Some(message)) => {
                assert!(message.contains("quota"), "{message}");
                assert!(is_rate_limit_text(&message));
            }
            _ => panic!("an error frame must not reach the caller"),
        }
        // A model literally named `manifest` is only Manifest's sentinel.
        let stream = Box::pin(fstream::iter(vec![Ok(Bytes::from_static(
            b"data: {\"model\":\"manifest\",\"choices\":[{\"delta\":{\"content\":\"hi\"}}]}\n\n",
        ))]));
        assert!(matches!(peek_cloud_stream(stream, false, TTFT_TIMEOUT).await, ManifestPeek::Accepted { .. }));
    }

    #[test]
    fn server_mode_provider_metadata_uses_backend_name_and_v1_base_url() {
        let identity = ServingIdentity {
            toolbox_backend: "gufo",
            compute_api: "rocm".to_string(),
            runtime_profile_id: "strix-gufo".to_string(),
            served_model: "gufo-qwen38-27b-q4kxl".to_string(),
            endpoint: "http://127.0.0.1:8001/".to_string(),
            openai_compatible: true,
            registered_at: Utc::now(),
        };

        assert_eq!(server_mode_provider_name(&identity), "server-mode:gufo");
        assert_eq!(server_mode_provider_base_url(&identity), "http://127.0.0.1:8001/v1");
    }

    #[test]
    fn fingerprint_stable_across_turns_and_differs_per_conversation() {
        let sysm = sys("SYSTEM PROMPT");
        let turn1 = req(vec![
            sysm.clone(),
            user("first turn"),
            asst("ok"),
            user("second turn"),
        ]);
        // Same conversation, later turn: fingerprint must match (system + FIRST user unchanged).
        let mut later = turn1.clone();
        later.messages.push(asst("ok2"));
        later.messages.push(user("third turn"));
        assert_eq!(conversation_fingerprint(&turn1), conversation_fingerprint(&later));

        // Different conversation (different first user message) → different id.
        let other = req(vec![sysm, user("totally different")]);
        assert_ne!(conversation_fingerprint(&turn1), conversation_fingerprint(&other));

        // No user message → empty (falls back to old prompt-bucket grouping).
        assert_eq!(conversation_fingerprint(&req(vec![sys("only system")])), "");

        // Non-ASCII beyond the 400-byte cap: truncation must land on a char
        // boundary (a naive byte slice panics mid-codepoint).
        let wide = req(vec![
            sys(&"系统提示".repeat(200)),
            user(&format!("Automated capture turn — 用户 — {}", "…".repeat(200))),
        ]);
        let fp = conversation_fingerprint(&wide);
        assert_eq!(fp.len(), 16);

        // Truncation cap must not merge distinct conversations that share
        // the first 400 bytes: differ inside the cap → different id.
        let a = req(vec![sys("S"), user(&format!("X{}tail1", "p".repeat(300)))]);
        let b = req(vec![sys("S"), user(&format!("X{}tail2", "p".repeat(300)))]);
        assert_ne!(conversation_fingerprint(&a), conversation_fingerprint(&b));
    }

    fn sys(content: &str) -> ChatMessage {
        ChatMessage {
            role: "system".to_string(),
            content: Some(serde_json::Value::String(content.to_string())),
            name: None,
            tool_calls: None,
            tool_call_id: None,
            extra: Default::default(),
        }
    }

    #[test]
    fn merge_empty() {
        let result = merge_system_messages(vec![]);
        assert!(result.is_empty());
    }

    #[test]
    fn merge_single_passthrough() {
        let msgs = vec![sys("You are helpful.")];
        let result = merge_system_messages(msgs);
        assert_eq!(result.len(), 1);
        assert_eq!(
            result[0].content.as_ref().unwrap().as_str().unwrap(),
            "You are helpful."
        );
    }

    #[test]
    fn merge_multiple_concatenates() {
        let msgs = vec![
            sys("You are a coding assistant."),
            sys("{\"type\":\"function\",\"function\":{\"name\":\"read\"}}"),
            sys("Extra instructions."),
        ];
        let result = merge_system_messages(msgs);
        assert_eq!(result.len(), 1);
        let text = result[0].content.as_ref().unwrap().as_str().unwrap();
        assert!(text.contains("coding assistant"));
        assert!(text.contains("\"function\""));
        assert!(text.contains("Extra instructions"));
        // Sections separated by double newlines
        assert!(text.contains("\n\n"));
    }

    #[test]
    fn merge_preserves_non_string_content() {
        let mut msgs = vec![sys("Prompt")];
        msgs.push(ChatMessage {
            role: "system".to_string(),
            content: Some(serde_json::json!({"tool": "schema"})),
            name: None,
            tool_calls: None,
            tool_call_id: None,
            extra: Default::default(),
        });
        let result = merge_system_messages(msgs);
        assert_eq!(result.len(), 1);
        let text = result[0].content.as_ref().unwrap().as_str().unwrap();
        assert!(text.contains("Prompt"));
        assert!(text.contains("tool"));
        assert!(text.contains("schema"));
    }

    #[test]
    fn merge_skips_none_content() {
        let msgs = vec![
            sys("Prompt"),
            ChatMessage {
                role: "system".to_string(),
                content: None,
                name: None,
                tool_calls: None,
                tool_call_id: None,
                extra: Default::default(),
            },
            sys("More"),
        ];
        let result = merge_system_messages(msgs);
        assert_eq!(result.len(), 1);
        let text = result[0].content.as_ref().unwrap().as_str().unwrap();
        assert_eq!(text, "Prompt\n\nMore");
    }

    #[test]
    fn sanitize_fills_empty_assistant_content() {
        let mut msgs = vec![
            sys("Prompt"),
            ChatMessage {
                role: "assistant".to_string(),
                content: None,
                name: None,
                tool_calls: Some(vec![serde_json::json!({"id": "1", "function": {"name": "read"}})]),
                tool_call_id: None,
                extra: Default::default(),
            },
            ChatMessage {
                role: "assistant".to_string(),
                content: Some(serde_json::Value::String("Hello".to_string())),
                name: None,
                tool_calls: None,
                tool_call_id: None,
                extra: Default::default(),
            },
        ];
        sanitize_assistant_messages(&mut msgs);
        // First assistant had None content → now empty string
        assert_eq!(msgs[1].content.as_ref().unwrap().as_str().unwrap(), "");
        // Second assistant already had content → unchanged
        assert_eq!(msgs[2].content.as_ref().unwrap().as_str().unwrap(), "Hello");
        // System message untouched
        assert_eq!(msgs[0].role, "system");
    }

    #[tokio::test]
    async fn update_tps_backfills_matching_success_event() {
        let events = RoutingEvents::new();
        events.emit(RouteEvent {
            id: 0,
            timestamp: String::new(),
            prompt_excerpt: "hi".to_string(),
            requested_model: "auto".to_string(),
            effective_provider: Some("llama-swap".to_string()),
            model_key: "m".to_string(),
            latency_ms: 1,
            stage: Stage::LocalPrimary,
            success: true,
            error: String::new(),
            bonsai_decision: "local",
            routing_class: "bonsai → local",
            cwd: String::new(),
            session_id: None,
            user_agent: String::new(),
            source: None,
            conv_id: "abc123".to_string(),
            pp_tps: 0.0,
            tg_tps: 0.0,
            toolbox_backend: Some("llama_cpp".to_string()),
            compute_api: Some("vulkan".to_string()),
            role: "main".to_string(),
            decision: None,
            rationale: None,
            decision_fallback: None,
            chosen_model: None,
            swap_state: None,
            swap_source: None,
            provider: None,
            hop: None,
            budget: None,
        });
        // Matching conversation backfills.
        assert!(events.update_tps("abc123", 41.5, 77.0));
        let evs = events.get_all();
        assert_eq!(evs[0].pp_tps, 41.5);
        assert_eq!(evs[0].tg_tps, 77.0);
        // Unknown conversation is a no-op.
        assert!(!events.update_tps("nope", 1.0, 1.0));
    }

    fn tps_test_event(model: &str) -> RouteEvent {
        RouteEvent {
            id: 0,
            timestamp: String::new(),
            prompt_excerpt: "hi".to_string(),
            requested_model: "auto".to_string(),
            effective_provider: Some("llama-swap".to_string()),
            model_key: model.to_string(),
            latency_ms: 1,
            stage: Stage::LocalPrimary,
            success: true,
            error: String::new(),
            bonsai_decision: "local",
            routing_class: "bonsai → local",
            cwd: String::new(),
            session_id: None,
            user_agent: String::new(),
            source: None,
            conv_id: "same-conversation".to_string(),
            pp_tps: 0.0,
            tg_tps: 0.0,
            toolbox_backend: Some("llama_cpp".to_string()),
            compute_api: Some("vulkan".to_string()),
            role: "main".to_string(),
            decision: None,
            rationale: None,
            decision_fallback: None,
            chosen_model: None,
            swap_state: None,
            swap_source: None,
            provider: None,
            hop: None,
            budget: None,
        }
    }

    fn tps_fixture(
        events: &Arc<RoutingEvents>,
        model: &str,
        stream: crate::provider::SseStream,
    ) -> (u64, crate::provider::SseStream) {
        let event = tps_test_event(model);
        let provider = event.effective_provider.clone();
        let id = events.emit(event);
        let ProviderResponse::Stream(stream) = wrap_with_tps_capture(
            ProviderResponse::Stream(stream), Arc::clone(events), id,
            model.to_string(), provider, Instant::now() - Duration::from_millis(25),
        );
        (id, stream)
    }

    fn tps_output(content: &str) -> Bytes {
        Bytes::from(format!(
            "data: {}\n\n",
            serde_json::json!({"choices": [{"delta": {"content": content}}]}),
        ))
    }

    #[tokio::test]
    async fn tps_capture_stream_correlates_overlapping_same_conversation_requests() {
        use tokio_stream::wrappers::ReceiverStream;

        let events = Arc::new(RoutingEvents::new());
        let (tx_a, rx_a) = tokio::sync::mpsc::channel::<anyhow::Result<Bytes>>(8);
        let (tx_b, rx_b) = tokio::sync::mpsc::channel::<anyhow::Result<Bytes>>(8);
        let (id_a, mut stream_a) = tps_fixture(&events, "model-a", Box::pin(ReceiverStream::new(rx_a)));
        let (id_b, mut stream_b) = tps_fixture(&events, "model-b", Box::pin(ReceiverStream::new(rx_b)));
        assert_ne!(id_a, id_b);
        tx_a.send(Ok(tps_output("a"))).await.unwrap();
        tx_b.send(Ok(tps_output("b"))).await.unwrap();
        stream_a.next().await.unwrap().unwrap();
        stream_b.next().await.unwrap().unwrap();
        assert!(events.get_measurements().is_empty());

        // Finish the newer request first, then the older one. Conversation-based
        // backfill would overwrite model-b's rate with model-a's measurement.
        for (tx, stream, tokens) in [
            (tx_b, &mut stream_b, 11),
            (tx_a, &mut stream_a, 3),
        ] {
            tx.send(Ok(tps_output("tail"))).await.unwrap();
            tx.send(Ok(Bytes::from(format!(
                "data: {{\"usage\":{{\"prompt_tokens\":100,\"completion_tokens\":{tokens}}}}}\n\n",
            )))).await.unwrap();
            tx.send(Ok(Bytes::from_static(b"data: [DONE]\n\n"))).await.unwrap();
            drop(tx);
            while let Some(item) = stream.next().await {
                item.unwrap();
            }
        }
        let samples = events.get_measurements();
        assert_eq!(samples.len(), 2);
        assert_eq!((samples[0].event_id, samples[0].model_key.as_str()), (id_a, "model-a"));
        assert_eq!((samples[1].event_id, samples[1].model_key.as_str()), (id_b, "model-b"));
        assert_eq!(samples[0].completion_tokens, Some(3));
        assert_eq!(samples[1].completion_tokens, Some(11));
        for sample in &samples {
            assert!(sample.measured_ttft_ms.unwrap() >= 25.0);
            assert!(sample.generation_tps.unwrap() > 0.0);
            assert!(sample.stream_duration_ms >= sample.measured_ttft_ms.unwrap());
            assert_eq!(sample.effective_provider.as_deref(), Some("llama-swap"));
            chrono::DateTime::parse_from_rfc3339(&sample.completed_at).unwrap();
            let event = events.get_all().into_iter().find(|e| e.id == sample.event_id).unwrap();
            assert_eq!(event.tg_tps, sample.generation_tps.unwrap());
            assert_eq!(event.pp_tps, 0.0);
        }
        // Samples already exist before Drop, and subsequent EOF polls do not duplicate them.
        assert!(stream_a.next().await.is_none());
        drop((stream_a, stream_b));
        assert_eq!(events.get_measurements().len(), 2);
    }

    #[test]
    fn tps_capture_ignores_role_heartbeat_and_measures_exact_output_interval() {
        let start = Instant::now();
        let mut capture = SseMeasurementCapture::new(start);
        for bytes in [
            b": heartbeat with \"quotes\"\n\n".as_slice(),
            b"event: ping\ndata: {\"type\":\"ping\"}\n\n",
            b"data: {\"choices\":[{\"delta\":{\"role\":\"assistant\",\"content\":\"\"}}]}\n\n",
            b"data: {\"choices\":[{\"delta\":{\"tool_calls\":[{\"id\":\"x\",\"function\":{\"name\":\"f\",\"arguments\":\"\"}}]}}]}\n\n",
        ] {
            capture.observe_bytes(bytes, start + Duration::from_millis(10));
            assert!(capture.first_output.is_none());
        }
        capture.observe_bytes(
            b"data: {\"choices\":[{\"delta\":{\"reasoning_content\":\"think\"}}]}\n\n",
            start + Duration::from_millis(100),
        );
        capture.observe_bytes(&tps_output("answer"), start + Duration::from_millis(300));
        capture.observe_bytes(
            b"data: {\"choices\":[{\"delta\":{},\"finish_reason\":\"stop\"}],\"usage\":{\"prompt_tokens\":100,\"completion_tokens\":5}}\n\n",
            start + Duration::from_millis(600),
        );
        capture.observe_bytes(b"data: [DONE]\n\n", start + Duration::from_millis(800));
        let sample = capture.measurement(1, "model".into(), None).unwrap();
        assert_eq!(sample.measured_ttft_ms, Some(100.0));
        assert_eq!(sample.generation_tps, Some(20.0)); // (5 - 1) / 0.2; excludes usage/DONE tail.
        assert_eq!(sample.stream_duration_ms, 800.0);
        assert_eq!(sample.prompt_tokens, Some(100));
        assert_eq!(sample.completion_tokens, Some(5));
    }

    #[test]
    fn tps_capture_recognizes_reasoning_and_tool_argument_output() {
        for delta in [
            serde_json::json!({"content": " "}),
            serde_json::json!({"reasoning": "think"}),
            serde_json::json!({"reasoning_content": "think"}),
            serde_json::json!({"tool_calls": [{"function": {"arguments": "{\"a\":"}}]}),
            serde_json::json!({"function_call": {"arguments": "{}"}}),
        ] {
            let start = Instant::now();
            let mut capture = SseMeasurementCapture::new(start);
            let frame = format!("data: {}\n\n", serde_json::json!({"choices": [{"delta": delta}]}));
            capture.observe_bytes(frame.as_bytes(), start + Duration::from_millis(50));
            capture.observe_bytes(b"data: [DONE]\n\n", start + Duration::from_millis(100));
            let sample = capture.measurement(1, String::new(), None).unwrap();
            assert_eq!(sample.measured_ttft_ms, Some(50.0));
            assert_eq!(sample.generation_tps, None);
        }
    }

    #[test]
    fn tps_capture_decodes_split_utf8_crlf_multiline_and_multiple_frames() {
        let start = Instant::now();
        let wire = concat!(
            "\u{feff}: greeting\r\n\r\n",
            "data: {\"choices\":\r\n",
            "data: [{\"delta\":{\"content\":\"héllo\"}}]}\r\n\r\n",
            "data: {\"usage\":{\"prompt_tokens\":7,\"completion_tokens\":3}}\r\n\r\n",
            "data: [DONE]\r\n\r\n",
        );
        // Every split position includes UTF-8, CRLF, JSON, and DONE boundaries.
        for split in 0..=wire.len() {
            let mut capture = SseMeasurementCapture::new(start);
            capture.observe_bytes(&wire.as_bytes()[..split], start + Duration::from_millis(10));
            capture.observe_bytes(&wire.as_bytes()[split..], start + Duration::from_millis(20));
            let sample = capture.measurement(1, String::new(), None).unwrap();
            assert!(sample.measured_ttft_ms.is_some());
            assert_eq!(sample.prompt_tokens, Some(7));
            assert_eq!(sample.completion_tokens, Some(3));
            assert_eq!(sample.generation_tps, None);
        }
        for separator in ["\r", "\n", "\r\n"] {
            let wire = format!("data: {{\"choices\":[{{\"delta\":{{\"content\":\"é\"}}}}]}}{separator}{separator}data: [DONE]{separator}{separator}");
            let mut capture = SseMeasurementCapture::new(start);
            for (index, byte) in wire.bytes().enumerate() {
                capture.observe_bytes(&[byte], start + Duration::from_millis(index as u64 + 1));
            }
            assert!(capture.measurement(1, String::new(), None).unwrap().measured_ttft_ms.is_some());
        }
    }

    #[test]
    fn tps_capture_missing_malformed_conflicting_usage_stays_unknown() {
        for usage in [
            "",
            "data: {\"usage\":null}\n\n",
            "data: {\"usage\":{}}\n\n",
            "data: {\"usage\":false}\n\n",
            "data: {\"usage\":{\"prompt_tokens\":\"10\",\"completion_tokens\":-3}}\n\n",
            "data: {\"usage\":{\"prompt_tokens\":1.5,\"completion_tokens\":2.0}}\n\n",
            "data: {\"usage\":{\"prompt_tokens\":10,\"completion_tokens\":4}}\n\ndata: {\"usage\":{\"prompt_tokens\":11,\"completion_tokens\":5}}\n\n",
        ] {
            let start = Instant::now();
            let mut capture = SseMeasurementCapture::new(start);
            capture.observe_bytes(&tps_output("a"), start + Duration::from_millis(10));
            capture.observe_bytes(&tps_output("b"), start + Duration::from_millis(20));
            capture.observe_bytes(usage.as_bytes(), start + Duration::from_millis(30));
            capture.observe_bytes(b"data: [DONE]\n\n", start + Duration::from_millis(40));
            let sample = capture.measurement(1, String::new(), None).unwrap();
            assert_eq!(sample.measured_ttft_ms, Some(10.0), "{usage}");
            assert_eq!(sample.prompt_tokens, None, "{usage}");
            assert_eq!(sample.completion_tokens, None, "{usage}");
            assert_eq!(sample.generation_tps, None, "{usage}");
        }
        let start = Instant::now();
        let mut capture = SseMeasurementCapture::new(start);
        capture.observe_bytes(&tps_output("a"), start);
        capture.observe_bytes(&tps_output("b"), start + Duration::from_millis(100));
        capture.observe_bytes(
            b"data: {\"usage\":{\"prompt_tokens\":null,\"completion_tokens\":11}}\n\ndata: [DONE]\n\n",
            start + Duration::from_millis(200),
        );
        let sample = capture.measurement(1, String::new(), None).unwrap();
        assert_eq!(sample.prompt_tokens, None);
        assert_eq!(sample.completion_tokens, Some(11));
        assert_eq!(sample.generation_tps, Some(100.0));
    }

    #[test]
    fn tps_capture_requires_enough_tokens_and_distinct_output_times() {
        for tokens in [0, 1, 2] {
            for separate_times in [false, true] {
                let start = Instant::now();
                let mut capture = SseMeasurementCapture::new(start);
                capture.observe_bytes(&tps_output("a"), start);
                let last = start + Duration::from_millis(if separate_times { 100 } else { 0 });
                capture.observe_bytes(&tps_output("b"), last);
                let ending = format!("data: {{\"usage\":{{\"completion_tokens\":{tokens}}}}}\n\ndata: [DONE]\n\n");
                capture.observe_bytes(ending.as_bytes(), last);
                let sample = capture.measurement(1, String::new(), None).unwrap();
                assert_eq!(sample.completion_tokens, Some(tokens));
                assert_eq!(sample.generation_tps.is_some(), tokens > 1 && separate_times);
            }
        }
        let start = Instant::now();
        let mut capture = SseMeasurementCapture::new(start);
        capture.observe_bytes(b"data: [DONE]\n\n", start);
        let sample = capture.measurement(1, String::new(), None).unwrap();
        assert_eq!(sample.measured_ttft_ms, None);
        assert_eq!(sample.generation_tps, None);
    }

    #[tokio::test]
    async fn tps_capture_excludes_errors_incomplete_streams_and_cancellation() {
        let cases: Vec<Vec<anyhow::Result<Bytes>>> = vec![
            vec![],
            vec![Ok(tps_output("unfinished"))],
            vec![Ok(Bytes::from_static(b"data: {\"choices\":[{\"finish_reason\":\"stop\"}]}\n\n"))],
            vec![Ok(Bytes::from_static(b"data: [DONE]"))],
            vec![Ok(Bytes::from_static(b"data: [DONE]\n"))],
            vec![Ok(Bytes::from_static(b"data: [DONE]\n\ndata: {"))],
            vec![Ok(Bytes::from_static(b"data: {bad json}\n\ndata: [DONE]\n\n"))],
            vec![Ok(Bytes::from_static(b"data: {\"error\":{\"message\":\"bad\"}}\n\ndata: [DONE]\n\n"))],
            vec![Ok(Bytes::from_static(b"event: error\ndata: {}\n\ndata: [DONE]\n\n"))],
            vec![Ok(Bytes::from_static(b"data: {\"type\":\"response.incomplete\"}\n\ndata: [DONE]\n\n"))],
            vec![Ok(Bytes::from_static(b"data: {\"choices\":[{\"finish_reason\":\"error\"}]}\n\ndata: [DONE]\n\n"))],
            vec![Err(anyhow!("transport failed")), Ok(Bytes::from_static(b"data: [DONE]\n\n"))],
            vec![Ok(Bytes::from_static(b"data: [DONE]\n\n")), Err(anyhow!("late transport failure"))],
            vec![Ok(Bytes::from_static(b"data: [DONE]\n\ndata: {\"error\":\"late failure\"}\n\n"))],
            vec![Ok(Bytes::from_static(b"data: \"\xff\"\n\ndata: [DONE]\n\n"))],
        ];
        for chunks in cases {
            let events = Arc::new(RoutingEvents::new());
            let (_, mut stream) = tps_fixture(&events, "model", Box::pin(fstream::iter(chunks)));
            while stream.next().await.is_some() {}
            drop(stream);
            assert!(events.get_measurements().is_empty());
            assert_eq!(events.get_all()[0].tg_tps, 0.0);
        }
        // Explicit cancellation before EOF, both before and after the DONE marker.
        for ending in ["", "data: [DONE]\n\n"] {
            let events = Arc::new(RoutingEvents::new());
            let chunks = vec![
                Ok(tps_output("a")), Ok(tps_output("b")),
                Ok(Bytes::from(format!(
                    "data: {{\"usage\":{{\"prompt_tokens\":10,\"completion_tokens\":20}}}}\n\n{ending}",
                ))),
            ];
            let (_, mut stream) = tps_fixture(&events, "model", Box::pin(fstream::iter(chunks)));
            for _ in 0..3 {
                stream.next().await.unwrap().unwrap();
            }
            drop(stream);
            assert!(events.get_measurements().is_empty());
            assert_eq!(events.get_all()[0].tg_tps, 0.0);
        }
    }

    #[tokio::test]
    async fn tps_capture_bounds_decoder_without_changing_forwarded_bytes() {
        for bytes in [
            vec![b'x'; MAX_MEASUREMENT_FRAME_BYTES + 1],
            b"data: \n".repeat(MAX_MEASUREMENT_FRAME_BYTES / 7 + 1),
            b": comment\n".repeat(MAX_MEASUREMENT_FRAME_BYTES / 10 + 1),
        ] {
            let start = Instant::now();
            let mut capture = SseMeasurementCapture::new(start);
            capture.observe_bytes(&bytes, start);
            assert!(capture.invalid);
            assert!(capture.line.is_empty());
            assert!(capture.data.is_empty());
            capture.observe_bytes(b"\n\ndata: [DONE]\n\n", start);
            assert!(capture.measurement(1, String::new(), None).is_none());

            let events = Arc::new(RoutingEvents::new());
            let input = Bytes::from(bytes);
            let chunks = vec![Ok(input.clone()), Ok(Bytes::from_static(b"\n\ndata: [DONE]\n\n"))];
            let (_, mut stream) = tps_fixture(&events, "model", Box::pin(fstream::iter(chunks)));
            assert_eq!(stream.next().await.unwrap().unwrap(), input);
            while stream.next().await.is_some() {}
            assert!(events.get_measurements().is_empty());
        }
    }

    #[tokio::test]
    async fn tps_capture_missing_usage_still_records_ttft_with_empty_conversation() {
        let events = Arc::new(RoutingEvents::new());
        let mut event = tps_test_event("model");
        event.conv_id.clear();
        event.session_id = Some("review-session".into());
        let id = events.emit(event);
        let chunks = vec![Ok(tps_output("a")), Ok(Bytes::from_static(b"data: [DONE]\n\n"))];
        let ProviderResponse::Stream(mut stream) = wrap_with_tps_capture(
            ProviderResponse::Stream(Box::pin(fstream::iter(chunks))),
            Arc::clone(&events), id, "model".into(), Some("llama-swap".into()), Instant::now(),
        );
        while let Some(item) = stream.next().await {
            item.unwrap();
        };
        let samples = events.get_measurements();
        assert_eq!(samples.len(), 1);
        assert_eq!(samples[0].event_id, id);
        assert!(samples[0].measured_ttft_ms.is_some());
        assert_eq!(samples[0].generation_tps, None);
        assert_eq!(samples[0].prompt_tokens, None);
        assert_eq!(samples[0].completion_tokens, None);
    }

    #[tokio::test]
    async fn tps_capture_anthropic_drains_usage_and_eof_before_terminal_events() {
        use crate::anthropic::AnthropicSseAdapter;
        use futures_util::FutureExt;
        use tokio_stream::wrappers::ReceiverStream;

        let events = Arc::new(RoutingEvents::new());
        let (tx, rx) = tokio::sync::mpsc::channel::<anyhow::Result<Bytes>>(8);
        let (id, stream) = tps_fixture(&events, "model", Box::pin(ReceiverStream::new(rx)));
        let mut adapter = AnthropicSseAdapter::new(stream, "model".into());
        tx.send(Ok(tps_output("hello"))).await.unwrap();
        loop {
            let frame = adapter.next().await.unwrap().unwrap();
            assert!(!String::from_utf8_lossy(&frame).contains("message_stop"));
            if String::from_utf8_lossy(&frame).contains("content_block_delta") {
                break;
            }
        }
        tx.send(Ok(tps_output(" world"))).await.unwrap();
        assert!(String::from_utf8_lossy(&adapter.next().await.unwrap().unwrap()).contains(" world"));
        for chunk in [
            "data: {\"choices\":[{\"delta\":{},\"finish_reason\":\"length\"}]}\n\n",
            "data: {\"usage\":{\"prompt_tokens\":100,\"completion_tokens\":9}}\n\n",
            "data: [DO",
            "NE]\r\n\r\n",
        ] {
            tx.send(Ok(Bytes::from(chunk))).await.unwrap();
            assert!(adapter.next().now_or_never().is_none(), "terminal output before EOF");
            assert!(events.get_measurements().is_empty());
        }
        drop(tx);
        let closing = adapter.next().await.unwrap().unwrap();
        assert!(String::from_utf8_lossy(&closing).contains("content_block_stop"));
        // Even a client stopping at the terminal event cannot bypass the inner EOF.
        let samples = events.get_measurements();
        assert_eq!(samples.len(), 1);
        assert_eq!(samples[0].event_id, id);
        assert_eq!(samples[0].completion_tokens, Some(9));
        assert!(samples[0].generation_tps.unwrap() > 0.0);
        let delta = adapter.next().await.unwrap().unwrap();
        let delta = String::from_utf8_lossy(&delta);
        assert!(delta.contains("\"stop_reason\":\"max_tokens\""));
        assert!(delta.contains("\"output_tokens\":9"));
        assert!(String::from_utf8_lossy(&adapter.next().await.unwrap().unwrap()).contains("message_stop"));
        assert!(adapter.next().await.is_none());
        assert_eq!(events.get_measurements().len(), 1);
    }

    #[tokio::test]
    async fn tps_capture_anthropic_preserves_split_utf8_and_ending_frames() {
        let events = Arc::new(RoutingEvents::new());
        let wire = concat!(
            "data: {\"choices\":[{\"delta\":{\"content\":\"héllo\"}}]}\r\n\r\n",
            "data: {\"choices\":[{\"delta\":{},\"finish_reason\":\"stop\"}]}\r\n\r\n",
            "data: {\"usage\":{\"prompt_tokens\":100,\"completion_tokens\":5}}\r\n\r\n",
            "data: [DONE]\r\n\r\n",
        );
        let chunks: Vec<anyhow::Result<Bytes>> = wire.bytes().map(|byte| Ok(Bytes::from(vec![byte]))).collect();
        let (_, stream) = tps_fixture(&events, "model", Box::pin(fstream::iter(chunks)));
        let mut adapter = crate::anthropic::AnthropicSseAdapter::new(stream, "model".into());
        let mut output = String::new();
        while let Some(frame) = adapter.next().await {
            output.push_str(std::str::from_utf8(&frame.unwrap()).unwrap());
        }
        assert!(output.contains("héllo"));
        assert_eq!(output.matches("event: message_stop").count(), 1);
        assert!(output.contains("\"output_tokens\":5"));
        assert_eq!(events.get_measurements().len(), 1);
        assert_eq!(events.get_measurements()[0].completion_tokens, Some(5));
    }

    #[tokio::test]
    async fn tps_capture_anthropic_excludes_late_errors_and_missing_done() {
        let cases: Vec<(Vec<anyhow::Result<Bytes>>, bool)> = vec![
            (vec![Err(anyhow!("late provider failure"))], true),
            (vec![Ok(Bytes::from_static(b"data: {\"error\":\"late SSE error\"}\n\n"))], true),
            (vec![Ok(Bytes::from_static(b"event: error\ndata: {}\n\n"))], true),
            (vec![Ok(Bytes::from_static(b"data: {\"type\":\"response.cancelled\"}\n\n"))], true),
            (vec![Ok(Bytes::from_static(b"data: [DONE]\n\n")), Err(anyhow!("error after DONE"))], true),
            (vec![Ok(Bytes::from_static(b"data: {\"usage\":"))], true),
            (vec![], false),
        ];
        for (tail, expect_error) in cases {
            let events = Arc::new(RoutingEvents::new());
            let mut chunks = vec![
                Ok(tps_output("hello")),
                Ok(Bytes::from_static(b"data: {\"choices\":[{\"delta\":{},\"finish_reason\":\"stop\"}]}\n\n")),
                Ok(Bytes::from_static(b"data: {\"usage\":{\"prompt_tokens\":100,\"completion_tokens\":5}}\n\n")),
            ];
            chunks.extend(tail);
            let (_, stream) = tps_fixture(&events, "model", Box::pin(fstream::iter(chunks)));
            let adapter = crate::anthropic::AnthropicSseAdapter::new(stream, "model".into());
            let frames: Vec<_> = adapter.collect().await;
            assert_eq!(frames.iter().any(|frame| frame.is_err()), expect_error);
            let terminal = frames.iter().filter_map(|frame| frame.as_ref().ok())
                .any(|frame| String::from_utf8_lossy(frame).contains("message_stop"));
            assert_eq!(terminal, !expect_error);
            assert!(events.get_measurements().is_empty());
        }
    }

    #[tokio::test]
    async fn tps_capture_anthropic_cancellation_during_tail_drain_records_nothing() {
        use futures_util::FutureExt;
        use tokio_stream::wrappers::ReceiverStream;

        for done in ["", "data: [DONE]\n\n"] {
            let events = Arc::new(RoutingEvents::new());
            let (tx, rx) = tokio::sync::mpsc::channel::<anyhow::Result<Bytes>>(8);
            let (_, stream) = tps_fixture(&events, "model", Box::pin(ReceiverStream::new(rx)));
            let mut adapter = crate::anthropic::AnthropicSseAdapter::new(stream, "model".into());
            tx.send(Ok(tps_output("hello"))).await.unwrap();
            loop {
                let frame = adapter.next().await.unwrap().unwrap();
                if String::from_utf8_lossy(&frame).contains("content_block_delta") {
                    break;
                }
            }
            tx.send(Ok(Bytes::from(format!(
                "data: {{\"choices\":[{{\"delta\":{{}},\"finish_reason\":\"stop\"}}]}}\n\ndata: {{\"usage\":{{\"completion_tokens\":5}}}}\n\n{done}",
            )))).await.unwrap();
            assert!(adapter.next().now_or_never().is_none());
            drop(adapter);
            drop(tx);
            assert!(events.get_measurements().is_empty());
        }
    }

    #[tokio::test(start_paused = true)]
    async fn tps_capture_anthropic_bounds_tail_after_finish_or_done() {
        use crate::anthropic::{AnthropicSseAdapter, ANTHROPIC_EOF_GRACE};
        use futures_util::FutureExt;

        for ending in [
            "data: {\"choices\":[{\"delta\":{},\"finish_reason\":\"stop\"}]}\n\n",
            "data: [DONE]\n\n",
            "data: {\"choices\":[{\"delta\":{},\"finish_reason\":\"stop\"}]}\n\ndata: [DONE]\n\n",
        ] {
            let events = Arc::new(RoutingEvents::new());
            let chunks = vec![Ok(tps_output("hello")), Ok(Bytes::from(ending))];
            let source = fstream::iter(chunks).chain(fstream::pending());
            let (_, stream) = tps_fixture(&events, "model", Box::pin(source));
            let mut adapter = AnthropicSseAdapter::new(stream, "model".into());
            loop {
                let frame = adapter.next().await.unwrap().unwrap();
                if String::from_utf8_lossy(&frame).contains("content_block_delta") {
                    break;
                }
            }
            assert!(adapter.next().now_or_never().is_none());
            tokio::time::advance(ANTHROPIC_EOF_GRACE + Duration::from_millis(1)).await;
            let error = adapter.next().await.unwrap().unwrap_err();
            assert!(error.to_string().contains("tail-drain deadline"));
            assert!(adapter.next().await.is_none());
            assert!(events.get_measurements().is_empty());
        }
    }

    #[tokio::test(start_paused = true)]
    async fn tps_capture_anthropic_done_does_not_extend_finish_deadline() {
        use crate::anthropic::{AnthropicSseAdapter, ANTHROPIC_EOF_GRACE};
        use futures_util::FutureExt;
        use tokio_stream::wrappers::ReceiverStream;

        let events = Arc::new(RoutingEvents::new());
        let (tx, rx) = tokio::sync::mpsc::channel::<anyhow::Result<Bytes>>(8);
        let (_, stream) = tps_fixture(&events, "model", Box::pin(ReceiverStream::new(rx)));
        let mut adapter = AnthropicSseAdapter::new(stream, "model".into());
        tx.send(Ok(tps_output("hello"))).await.unwrap();
        loop {
            let frame = adapter.next().await.unwrap().unwrap();
            if String::from_utf8_lossy(&frame).contains("content_block_delta") {
                break;
            }
        }
        tx.send(Ok(Bytes::from_static(
            b"data: {\"choices\":[{\"delta\":{},\"finish_reason\":\"stop\"}]}\n\n",
        ))).await.unwrap();
        assert!(adapter.next().now_or_never().is_none());
        tokio::time::advance(ANTHROPIC_EOF_GRACE / 2).await;
        tx.send(Ok(Bytes::from_static(
            b"data: {\"usage\":{\"completion_tokens\":5}}\n\ndata: [DONE]\n\n",
        ))).await.unwrap();
        assert!(adapter.next().now_or_never().is_none());
        tokio::time::advance(ANTHROPIC_EOF_GRACE / 2 + Duration::from_millis(1)).await;
        let error = adapter.next().await.unwrap().unwrap_err();
        assert!(error.to_string().contains("tail-drain deadline"));
        assert!(adapter.next().await.is_none());
        assert!(events.get_measurements().is_empty());
    }

    #[tokio::test(start_paused = true)]
    async fn tps_capture_anthropic_ready_tail_wins_after_consumer_backpressure() {
        use crate::anthropic::{AnthropicSseAdapter, ANTHROPIC_EOF_GRACE};

        for ending in ["ready-eof", "ready-data", "ready-error"] {
            let events = Arc::new(RoutingEvents::new());
            let first = "data: {\"choices\":[{\"delta\":{\"content\":\"hello\"},\"finish_reason\":\"stop\"}]}\n\n";
            let usage = "data: {\"usage\":{\"prompt_tokens\":100,\"completion_tokens\":5}}\n\n";
            let done = "data: [DONE]\n\n";
            let chunks = match ending {
                "ready-eof" => vec![Ok(Bytes::from(format!("{first}{usage}{done}")))],
                "ready-data" => vec![Ok(Bytes::from(first)), Ok(Bytes::from(usage)), Ok(Bytes::from(done))],
                _ => vec![Ok(Bytes::from(first)), Err(anyhow!("original upstream failure"))],
            };
            let (id, stream) = tps_fixture(&events, "model", Box::pin(fstream::iter(chunks)));
            let mut adapter = AnthropicSseAdapter::new(stream, "model".into());
            let first_frame = adapter.next().await.unwrap().unwrap();
            assert!(String::from_utf8_lossy(&first_frame).contains("message_start"));
            assert!(events.get_measurements().is_empty());
            // finish_reason was already decoded, but downstream has not yet
            // consumed the queued content/start frames or polled the ready tail.
            tokio::time::advance(ANTHROPIC_EOF_GRACE + Duration::from_secs(1)).await;
            let frames: Vec<_> = adapter.collect().await;
            if ending == "ready-error" {
                let error = frames.iter().find_map(|frame| frame.as_ref().err()).unwrap();
                assert_eq!(error.to_string(), "original upstream failure");
                assert!(events.get_measurements().is_empty());
            } else {
                assert!(frames.iter().all(|frame| frame.is_ok()));
                let text: String = frames.iter().map(|frame| {
                    String::from_utf8_lossy(frame.as_ref().unwrap()).into_owned()
                }).collect();
                assert!(text.contains("\"output_tokens\":5"));
                assert_eq!(text.matches("event: message_stop").count(), 1);
                let samples = events.get_measurements();
                assert_eq!(samples.len(), 1);
                assert_eq!(samples[0].event_id, id);
                assert_eq!(samples[0].completion_tokens, Some(5));
            }
        }
    }

    #[tokio::test]
    async fn tps_capture_anthropic_caps_ready_tail_bytes_and_partial_lines() {
        use crate::anthropic::{
            AnthropicSseAdapter, ANTHROPIC_TAIL_MAX_BYTES, ANTHROPIC_TAIL_MAX_LINE_BYTES,
        };

        for (tail, expected_error) in [
            (vec![b'x'; ANTHROPIC_TAIL_MAX_LINE_BYTES + 1], "line budget"),
            (b":\n".repeat(ANTHROPIC_TAIL_MAX_BYTES / 2 + 1), "byte budget"),
        ] {
            for same_chunk in [false, true] {
                let events = Arc::new(RoutingEvents::new());
                let finish = b"data: {\"choices\":[{\"delta\":{},\"finish_reason\":\"stop\"}]}\n\n";
                let mut chunks = vec![Ok(tps_output("hello"))];
                if same_chunk {
                    let mut bytes = finish.to_vec();
                    bytes.extend_from_slice(&tail);
                    chunks.push(Ok(Bytes::from(bytes)));
                } else {
                    chunks.push(Ok(Bytes::from_static(finish)));
                    // Split the tail across chunks to exercise cumulative limits.
                    chunks.extend(tail.chunks(1024).map(|bytes| Ok(Bytes::copy_from_slice(bytes))));
                }
                let (_, stream) = tps_fixture(&events, "model", Box::pin(fstream::iter(chunks)));
                let adapter = AnthropicSseAdapter::new(stream, "model".into());
                let frames: Vec<_> = adapter.collect().await;
                let error = frames.iter().find_map(|frame| frame.as_ref().err()).unwrap();
                assert!(error.to_string().contains(expected_error), "{error}");
                assert!(events.get_measurements().is_empty());
                assert!(!frames.iter().filter_map(|frame| frame.as_ref().ok())
                    .any(|frame| String::from_utf8_lossy(frame).contains("message_stop")));
            }
        }
    }

    #[tokio::test]
    async fn tps_capture_anthropic_caps_always_ready_empty_tail_work() {
        use crate::anthropic::{AnthropicSseAdapter, ANTHROPIC_TAIL_MAX_CHUNKS};
        use std::sync::atomic::AtomicUsize;

        let events = Arc::new(RoutingEvents::new());
        let polls = Arc::new(AtomicUsize::new(0));
        let tail_polls = Arc::clone(&polls);
        let tail = fstream::poll_fn(move |_| {
            let count = tail_polls.fetch_add(1, Ordering::Relaxed) + 1;
            // Fail rather than spin forever if the work guard regresses.
            assert!(count <= ANTHROPIC_TAIL_MAX_CHUNKS + 1);
            std::task::Poll::Ready(Some(Ok(Bytes::new())))
        });
        let chunks = vec![
            Ok(tps_output("hello")),
            Ok(Bytes::from_static(b"data: {\"choices\":[{\"delta\":{},\"finish_reason\":\"stop\"}]}\n\n")),
        ];
        let (_, stream) = tps_fixture(&events, "model", Box::pin(fstream::iter(chunks).chain(tail)));
        let adapter = AnthropicSseAdapter::new(stream, "model".into());
        let frames: Vec<_> = adapter.collect().await;
        let error = frames.iter().find_map(|frame| frame.as_ref().err()).unwrap();
        assert!(error.to_string().contains("chunk budget"));
        assert_eq!(polls.load(Ordering::Relaxed), ANTHROPIC_TAIL_MAX_CHUNKS + 1);
        assert!(events.get_measurements().is_empty());
    }

    #[tokio::test]
    async fn tps_capture_anthropic_tail_line_cap_does_not_restrict_prefinish_content() {
        use crate::anthropic::{AnthropicSseAdapter, ANTHROPIC_TAIL_MAX_LINE_BYTES};

        let events = Arc::new(RoutingEvents::new());
        let content = "x".repeat(ANTHROPIC_TAIL_MAX_LINE_BYTES + 1);
        let chunks = vec![
            Ok(tps_output(&content)),
            Ok(Bytes::from_static(b"data: {\"choices\":[{\"delta\":{},\"finish_reason\":\"stop\"}]}\n\ndata: [DONE]\n\n")),
        ];
        let (_, stream) = tps_fixture(&events, "model", Box::pin(fstream::iter(chunks)));
        let adapter = AnthropicSseAdapter::new(stream, "model".into());
        let frames: Vec<_> = adapter.collect().await;
        assert!(frames.iter().all(|frame| frame.is_ok()));
        assert!(frames.iter().any(|frame| String::from_utf8_lossy(frame.as_ref().unwrap()).contains(&content)));
        assert_eq!(events.get_measurements().len(), 1);
    }

    fn chain_router(tiny: Option<&str>) -> Router {
        chain_router_ex(tiny, None, None)
    }

    fn chain_router_ex(
        tiny: Option<&str>,
        swap_ctx_file: Option<&std::path::Path>,
        nudge: Option<&str>,
    ) -> Router {
        use crate::config::{DecisionKind, DecisionModelConfig};
        let classifier = Arc::new(crate::classifier::Classifier::new(
            "http://127.0.0.1:1/classifier".into(),
            "default-local".into(),
            Arc::new(std::sync::atomic::AtomicBool::new(false)),
            Arc::new(std::sync::atomic::AtomicBool::new(false)),
            None,
        ));
        let slot = Arc::new(crate::decision::DecisionSlot::new(
            DecisionModelConfig {
                enabled: false,
                kind: DecisionKind::Heuristic,
                ..Default::default()
            },
            classifier,
            None,
        ));
        Router::new(RouterArgs {
            slot,
            cards: Arc::new(crate::roles::RoleCardStore::memory(Default::default())),
            providers: Arc::new(crate::providers::ProviderStore::in_memory_with(vec![])),
            credentials: Arc::new(crate::credentials::CredentialStore::in_memory()),
            budget: Arc::new(crate::provider_budget::ProviderBudget::in_memory()),
            llama_swap: Arc::new(crate::provider::openai::OpenAiProvider::new(
                "test-shim".into(),
                "http://127.0.0.1:1/v1".into(),
                None,
            )),
            fallback_model: "big-model".into(),
            local_models: vec!["big-model".into(), "lfm3-1.7b".into()],
            subs_model: None,
            health: Arc::new(crate::health::HealthTracker::new()),
            routing_events: Arc::new(RoutingEvents::new()),
            local_system_prompt: None,
            inference_tracker: Arc::new(crate::inference_state::InferenceTracker::new()),
            nudge_budgets: Default::default(),
            nudge_enabled: Arc::new(std::sync::atomic::AtomicBool::new(nudge.is_some())),
            nudge_tier: Arc::new(std::sync::atomic::AtomicU8::new(0)),
            nudge_model_key: nudge.map(str::to_string),
            tiny_model: tiny.map(str::to_string),
            prompt_rewrite: Arc::new(std::sync::atomic::AtomicBool::new(false)),
            llama_swap_config_path: swap_ctx_file.map(std::path::PathBuf::from),
            serving_identities: None,
        })
    }

    #[tokio::test]
    async fn tenant_adapters_never_take_operator_drills() {
        let router = chain_router(None);
        let mut record = placeholder_cloud_record();
        record.id = "p".into();
        record.kind = crate::providers::ProviderKind::OpenaiCompatible;
        record.base_url = "http://127.0.0.1:1/v1".into();
        record.enabled = true;
        let ProviderAdapter::OpenAi(operator) = router.adapter_for(&record).await.unwrap() else { panic!("openai") };
        assert!(operator.drills_on());
        let tenant = std::sync::Arc::new(crate::tenants::Scope {
            id: "acme".into(),
            chain: None,
            provider_keys: Default::default(),
            budget: crate::tenants::Budget { window_days: 1, warn_usd: 1e9, limit_usd: 1e9 },
            spend: std::sync::Arc::new(crate::tenants::TenantSpend::in_memory()),
            refused: Default::default(),
            dialed: Default::default(),
        dialed_hops: Default::default(),
        });
        let drilled = crate::tenants::scope(Some(tenant), async {
            let ProviderAdapter::OpenAi(adapter) = router.adapter_for(&record).await.unwrap() else { panic!("openai") };
            adapter.drills_on()
        })
        .await;
        assert!(!drilled);
    }

    #[tokio::test]
    async fn fast_tier_leads_chain_with_tiny_model_when_configured() {
        let router = chain_router(Some("lfm3-1.7b"));
        let chain = router.chain_candidates(100, true).await;
        assert_eq!(chain.first().map(String::as_str), Some("lfm3-1.7b"));
        assert!(chain.contains(&"big-model".to_string()));
    }

    #[tokio::test]
    async fn non_fast_tier_and_missing_tiny_keep_seed_first() {
        let router = chain_router(Some("lfm3-1.7b"));
        let chain = router.chain_candidates(100, false).await;
        assert_eq!(chain.first().map(String::as_str), Some("big-model"));
        // tiny unset: fast changes nothing
        let router = chain_router(None);
        let chain = router.chain_candidates(100, true).await;
        assert_eq!(chain.first().map(String::as_str), Some("big-model"));
        // tiny configured but NOT in the pool (misconfiguration): seed stays first
        let router = chain_router(Some("not-in-pool"));
        let chain = router.chain_candidates(100, true).await;
        assert_eq!(chain.first().map(String::as_str), Some("big-model"));
        assert!(!chain.iter().any(|k| k == "not-in-pool"));
    }

    #[tokio::test]
    async fn fast_tiny_skipped_when_known_ctx_too_small_but_stays_in_chain() {
        let dir = std::env::temp_dir().join(format!(
            "br-ctx-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("config.yaml");
        std::fs::write(
            &path,
            "models:\n  - name: lfm3-1.7b\n    parameters:\n      ctx: 4096\n  - name: big-model\n    parameters:\n      ctx: 131072\n",
        )
        .unwrap();
        let router = chain_router_ex(Some("lfm3-1.7b"), Some(&path), None);
        // Request too large for the tiny's known ctx: seed stays first, tiny still present.
        let chain = router.chain_candidates(8_000, true).await;
        assert_eq!(chain.first().map(String::as_str), Some("big-model"));
        let tiny_pos = chain.iter().position(|k| k == "lfm3-1.7b").expect("tiny in chain");
        assert!(tiny_pos > 0);
        // Same config, small request: tiny preference applies.
        let chain = router.chain_candidates(100, true).await;
        assert_eq!(chain.first().map(String::as_str), Some("lfm3-1.7b"));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[tokio::test]
    async fn fast_tiny_wins_over_nudge_seed() {
        // Documented precedence: with nudge on AND a fast-tier tiny hit, the
        // tiny key leads the chain ahead of the nudge seed.
        let router = chain_router_ex(Some("lfm3-1.7b"), None, Some("nudge-model"));
        let chain = router.chain_candidates(100, true).await;
        assert_eq!(chain.first().map(String::as_str), Some("lfm3-1.7b"));
        assert!(chain.contains(&"nudge-model".to_string()));
        // Non-fast with nudge: nudge seed leads.
        let chain = router.chain_candidates(100, false).await;
        assert_eq!(chain.first().map(String::as_str), Some("nudge-model"));
    }
}

#[cfg(test)]
mod failover_peek_tests {
    use super::*;

    fn stream_of(body: &str) -> crate::provider::SseStream {
        Box::pin(fstream::iter(vec![Ok(bytes::Bytes::from(body.to_string()))]))
    }

    #[tokio::test]
    async fn a_legacy_function_call_stream_is_output() {
        let body = "data: {\"choices\":[{\"delta\":{\"function_call\":{\"name\":\"f\",\"arguments\":\"{}\"}}}]}\n\n\
                    data: {\"choices\":[{\"delta\":{},\"finish_reason\":\"function_call\"}]}\n\ndata: [DONE]\n\n";
        assert!(matches!(
            peek_cloud_stream(stream_of(body), false, Duration::from_secs(1)).await,
            ManifestPeek::Accepted { .. }
        ));
    }

    #[tokio::test]
    async fn the_served_model_is_the_one_that_answered() {
        let body = "data: {\"model\":\"alias\",\"choices\":[{\"delta\":{\"role\":\"assistant\"}}]}\n\n\
                    data: {\"model\":\"vendor/real-model\",\"choices\":[{\"delta\":{\"content\":\"hi\"}}]}\n\n";
        match peek_cloud_stream(stream_of(body), false, Duration::from_secs(1)).await {
            ManifestPeek::Accepted { model, .. } => assert_eq!(model.as_deref(), Some("vendor/real-model")),
            _ => panic!("accepted"),
        }
    }

    #[tokio::test]
    async fn a_plain_json_answer_is_accepted_and_a_json_error_is_not() {
        let answer = r#"{"model":"m","choices":[{"index":0,"message":{"role":"assistant","content":"ok"},"finish_reason":"stop"}]}"#;
        let ManifestPeek::Accepted { mut stream, .. } =
            peek_cloud_stream(stream_of(answer), false, Duration::from_secs(1)).await
        else {
            panic!("accepted");
        };
        // Callers get SSE, not the raw JSON document.
        let mut sse = Vec::new();
        while let Some(chunk) = stream.next().await {
            sse.extend_from_slice(&chunk.unwrap());
        }
        let sse = String::from_utf8(sse).unwrap();
        assert!(sse.starts_with("data: {"), "{sse}");
        assert!(sse.contains(r#""delta":{"content":"ok","role":"assistant"}"#), "{sse}");
        assert!(sse.ends_with("data: [DONE]\n\n"), "{sse}");
        for error in [
            r#"{"error":{"message":"Insufficient credit","type":"billing_error"}}"#,
            r#"{"type":"error","message":"Insufficient credit"}"#,
        ] {
            assert!(matches!(
                peek_cloud_stream(stream_of(error), false, Duration::from_secs(1)).await,
                ManifestPeek::PseudoError(Some(_))
            ), "{error}");
        }
        // JSON with no completion choice is not an answer.
        assert!(matches!(
            peek_cloud_stream(stream_of(r#"{"status":"ok"}"#), false, Duration::from_secs(1)).await,
            ManifestPeek::Failed(_)
        ));
    }

    #[tokio::test]
    async fn a_split_done_without_output_is_replaced_whole() {
        let chunks = vec![
            Ok(bytes::Bytes::from("data: {\"choices\":[{\"delta\":{\"role\":\"assistant\"}}]}\n\ndata: [DO")),
            Ok(bytes::Bytes::from("NE]\n\n")),
        ];
        let mut stream = RequireOutput::new(Box::pin(fstream::iter(chunks)), Duration::from_secs(5));
        let mut body = Vec::new();
        while let Some(chunk) = stream.next().await {
            body.extend_from_slice(&chunk.unwrap());
        }
        let body = String::from_utf8(body).unwrap();
        assert!(!body.contains("[DO"), "{body}");
        assert!(body.ends_with("\"type\":\"brainrouter_error\"}}\n\n") || body.contains("local engine produced no output"), "{body}");
        // With output, every byte passes through.
        let chunks = vec![Ok(bytes::Bytes::from("data: {\"choices\":[{\"delta\":{\"content\":\"hi\"}}]}\n\ndata: [DONE]\n\n"))];
        let mut stream = RequireOutput::new(Box::pin(fstream::iter(chunks)), Duration::from_secs(5));
        let mut body = Vec::new();
        while let Some(chunk) = stream.next().await {
            body.extend_from_slice(&chunk.unwrap());
        }
        assert!(String::from_utf8(body).unwrap().ends_with("data: [DONE]\n\n"));
        // Keep-alives forever: the first-output deadline ends it with an error.
        let beats = fstream::iter(vec![Ok(bytes::Bytes::from(": ping\n\n"))]).chain(fstream::pending());
        let mut stream = RequireOutput::new(Box::pin(beats), Duration::from_millis(50));
        let mut body = Vec::new();
        while let Some(chunk) = stream.next().await {
            body.extend_from_slice(&chunk.unwrap());
        }
        assert!(String::from_utf8(body).unwrap().contains("produced no output"));
        // A JSON completion that finished with an error is not accepted.
        let failed = vec![Ok(bytes::Bytes::from_static(
            b"{\"model\":\"m\",\"choices\":[{\"message\":{\"content\":\"part\"},\"finish_reason\":\"error\"}]}",
        ))];
        assert!(matches!(
            peek_cloud_stream(Box::pin(fstream::iter(failed)), false, Duration::from_secs(5)).await,
            ManifestPeek::PseudoError(_)
        ));
        // A content filter's stop is a result, not a failed hop.
        let filtered = vec![Ok(bytes::Bytes::from_static(
            b"data: {\"model\":\"m\",\"choices\":[{\"delta\":{},\"finish_reason\":\"content_filter\"}]}\n\ndata: [DONE]\n\n",
        ))];
        assert!(matches!(
            peek_cloud_stream(Box::pin(fstream::iter(filtered)), false, Duration::from_secs(5)).await,
            ManifestPeek::Accepted { .. }
        ));
        // ...also with an error in the same chunk after it.
        let filtered = vec![Ok(bytes::Bytes::from_static(
            b"data: {\"choices\":[{\"delta\":{},\"finish_reason\":\"content_filter\"}]}\n\ndata: {\"error\":{\"message\":\"late\"}}\n\n",
        ))];
        assert!(matches!(
            peek_cloud_stream(Box::pin(fstream::iter(filtered)), false, Duration::from_secs(5)).await,
            ManifestPeek::Accepted { .. }
        ));
        // An explicit error with [DONE] keeps its cause.
        let err = vec![Ok(bytes::Bytes::from_static(b"data: {\"error\":{\"message\":\"out of memory\"}}\n\ndata: [DONE]\n\n"))];
        let mut stream = RequireOutput::new(Box::pin(fstream::iter(err)), Duration::from_secs(5));
        let mut body = Vec::new();
        while let Some(chunk) = stream.next().await {
            body.extend_from_slice(&chunk.unwrap());
        }
        assert!(String::from_utf8(body).unwrap().contains("out of memory"));
        // A CRLF split at the output handoff stays one line end.
        let split = vec![
            Ok(bytes::Bytes::from_static(b"data: {\"choices\":[{\"delta\":{\"content\":\"hi\"}}]}\r\n\r")),
            Ok(bytes::Bytes::from_static(b"\ndata: [DONE]\r\n\r\n")),
        ];
        let mut stream = RequireOutput::new(Box::pin(fstream::iter(split)), Duration::from_secs(5));
        let mut body = Vec::new();
        while let Some(chunk) = stream.next().await {
            body.extend_from_slice(&chunk.unwrap());
        }
        assert_eq!(
            String::from_utf8(body).unwrap(),
            "data: {\"choices\":[{\"delta\":{\"content\":\"hi\"}}]}\n\ndata: [DONE]\n\n"
        );
        // Past 1 MiB without output it ends with an error.
        let big = vec![Ok(bytes::Bytes::from(format!(": {}\n\n", "x".repeat(1024 * 1024 + 10))))];
        let mut stream = RequireOutput::new(Box::pin(fstream::iter(big).chain(fstream::pending())), Duration::from_secs(5));
        let mut body = Vec::new();
        while let Some(chunk) = stream.next().await {
            body.extend_from_slice(&chunk.unwrap());
        }
        assert!(String::from_utf8(body).unwrap().contains("without any output"));
        // A first delta cut off mid-JSON at EOF is not output.
        let cut = vec![Ok(bytes::Bytes::from("data: {\"choices\":[{\"delta\":{\"content\":\"hi"))];
        let mut stream = RequireOutput::new(Box::pin(fstream::iter(cut)), Duration::from_secs(5));
        let mut body = Vec::new();
        while let Some(chunk) = stream.next().await {
            body.extend_from_slice(&chunk.unwrap());
        }
        assert!(String::from_utf8(body).unwrap().contains("produced no output"));
    }

    #[test]
    fn an_account_code_survives_a_message_that_repeats_it() {
        let frame = serde_json::json!({"error":{"message":"HTTP 401 Unauthorized","code":401}});
        assert!(crate::health::is_account_fault(None, &describe_error_frame(&frame)));
        // A bare 403 frame may be model-level: not provider-wide.
        let frame = serde_json::json!({"error":{"message":"HTTP 403 Forbidden","code":403}});
        assert!(!crate::health::is_account_fault(None, &describe_error_frame(&frame)));
    }

    #[tokio::test]
    async fn an_empty_tool_call_list_is_not_output() {
        let body = "data: {\"choices\":[{\"delta\":{\"role\":\"assistant\",\"tool_calls\":[]}}]}\n\n\
                    data: {\"error\":{\"message\":\"quota exceeded\"}}\n\n";
        assert!(matches!(
            peek_cloud_stream(stream_of(body), false, Duration::from_secs(1)).await,
            ManifestPeek::PseudoError(Some(_))
        ));
    }

    #[tokio::test]
    async fn a_refusal_trips_the_cooldown_when_its_headers_arrive() {
        let health = Arc::new(HealthTracker::new());
        ACCOUNT_SCOPE
            .scope((Arc::clone(&health), "p".to_string()), async { note_account_status(402) })
            .await;
        assert_eq!(health.state("p"), "open");
        ACCOUNT_SCOPE
            .scope((Arc::clone(&health), "m".to_string()), async { note_account_status(403) })
            .await;
        assert_ne!(health.state("m"), "open");
        // Outside a dispatch it is a no-op.
        note_account_status(401);
        ACCOUNT_SCOPE
            .scope((Arc::clone(&health), "q".to_string()), async { note_account_status(429) })
            .await;
        assert_eq!(health.state("q"), "healthy", "a throttle is not an account fault");
    }
}
