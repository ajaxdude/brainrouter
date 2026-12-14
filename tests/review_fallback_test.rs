//! `review.fallback_selector` — infra reviewer failover.
//!
//! Contract (config.rs `ReviewConfig::fallback_selector`): when the primary
//! reviewer backend fails, the review retries ONCE on the configured cloud
//! selector; a second failure escalates; a healthy primary never dials the
//! fallback; a local review never migrates. Driven through the real
//! ReviewService → review_loop → Router path against synthetic providers.

use brainrouter::{
    classifier::Classifier,
    config::{DecisionKind, DecisionModelConfig, NudgeBudgets, ReviewConfig},
    health::HealthTracker,
    inference_state::InferenceTracker,
    providers::{BudgetMode, ProviderKind, ProviderRecord, ProviderStore},
    review::ReviewService,
    roles::{ModelChoice, Role, RoleCardStore, GLOBAL_SCOPE},
    router::{Router, RouterArgs},
    routing_events::RoutingEvents,
    session::{ReviewStatus, SessionManager},
};
use bytes::Bytes;
use http_body_util::{BodyExt, Full};
use hyper::{body::Incoming, server::conn::http1, service::service_fn, Request, Response};
use hyper_util::rt::TokioIo;
use serde_json::{json, Value};
use std::{
    convert::Infallible,
    fs,
    sync::{
        atomic::{AtomicBool, AtomicU8},
        Arc, Mutex,
    },
};
use tokio::{net::TcpListener, task::JoinHandle};

/// Canned reviewer answer the review loop parses as a verdict.
fn approved_sse(model: &Value) -> String {
    let chunk = json!({
        "id":"fb","model":model,
        "choices":[{"index":0,"delta":{"content":"{\"status\":\"approved\",\"feedback\":\"failover approved\"}"},"finish_reason":null}]
    });
    format!("data: {chunk}\n\ndata: [DONE]\n\n")
}

fn verdict_sse(model: &Value, status: &str, feedback: &str) -> String {
    let verdict = json!({"status": status, "feedback": feedback}).to_string();
    let chunk = json!({
        "id":"fb","model":model,
        "choices":[{"index":0,"delta":{"content":verdict},"finish_reason":"stop"}]
    });
    format!("data: {chunk}\n\ndata: [DONE]\n\n")
}

/// A reasoning model stuck thinking: 140K characters of reasoning before a
/// `needs_revision` answer it would only reach at the output limit.
fn runaway_thinking_sse(model: &Value) -> String {
    let thought = "x".repeat(1000);
    let mut out = String::new();
    for _ in 0..140 {
        let chunk = json!({
            "id":"fb","model":model,
            "choices":[{"index":0,"delta":{"reasoning_content":thought},"finish_reason":null}]
        });
        out.push_str(&format!("data: {chunk}\n\n"));
    }
    out + &verdict_sse(model, "needs_revision", "reached only after runaway thinking")
}

/// Only `a_spent_primary_then_a_blip_on_the_member_is_retried` dials `/flaky`.
static FLAKY_FAILED: AtomicBool = AtomicBool::new(false);

/// Synthetic provider fleet: any path containing `/down` fails with 503;
/// everything else returns the approved-review SSE.
struct MockFleet {
    url: String,
    seen: Arc<Mutex<Vec<(String, String)>>>,
    task: JoinHandle<()>,
}

impl MockFleet {
    async fn start() -> Self {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let url = format!("http://{}", listener.local_addr().unwrap());
        let seen = Arc::new(Mutex::new(Vec::new()));
        let captured = Arc::clone(&seen);
        let task = tokio::spawn(async move {
            let mut connections = tokio::task::JoinSet::new();
            loop {
                tokio::select! {
                    connection = listener.accept() => {
                        let (stream, _) = connection.unwrap();
                        let captured = Arc::clone(&captured);
                        connections.spawn(async move {
                            let service = service_fn(move |request: Request<Incoming>| {
                                let captured = Arc::clone(&captured);
                                async move {
                                    let path = request.uri().path().to_string();
                                    let bytes = request.collect().await.unwrap().to_bytes();
                                    let body: Value = serde_json::from_slice(&bytes).unwrap_or(Value::Null);
                                    captured.lock().unwrap().push((
                                        path.clone(),
                                        body["model"].as_str().unwrap_or_default().to_string(),
                                    ));
                                    let (status, text) = if path.contains("/down") {
                                        (503, "{}".to_string())
                                    } else if path.contains("/limited") {
                                        // A spent subscription window: the shape
                                        // Synthetic answers a rate-limited review with.
                                        (
                                            429,
                                            r#"{"error":{"message":"You've exceeded your subscription rate limits. Upgrade, or try again later."}}"#.to_string(),
                                        )
                                    } else if path.contains("/flaky") {
                                        // 503 on the first dial only.
                                        if FLAKY_FAILED.swap(true, std::sync::atomic::Ordering::SeqCst) {
                                            (200, approved_sse(&body["model"]))
                                        } else {
                                            (503, "{}".to_string())
                                        }
                                    } else if path.contains("/cutoff") {
                                        // A whole approval in a final frame that reports the
                                        // length stop and has no trailing newline.
                                        let chunk = json!({
                                            "id":"fb","model":body["model"],
                                            "choices":[{"index":0,"delta":{"content":"{\"status\":\"approved\",\"feedback\":\"ok\"}"},"finish_reason":"length"}]
                                        });
                                        (200, format!("data: {chunk}"))
                                    } else if path.contains("/thinker") {
                                        let thinking_off = body["chat_template_kwargs"]["thinking"] == Value::Bool(false);
                                        if thinking_off {
                                            (200, approved_sse(&body["model"]))
                                        } else {
                                            (200, runaway_thinking_sse(&body["model"]))
                                        }
                                    } else if path.contains("/hang") {
                                        // Never sends headers within any cloud budget.
                                        tokio::time::sleep(std::time::Duration::from_secs(600)).await;
                                        (200, approved_sse(&body["model"]))
                                    } else if path.contains("/slow") {
                                        tokio::time::sleep(std::time::Duration::from_millis(500)).await;
                                        (200, approved_sse(&body["model"]))
                                    } else if path.contains("/revise") {
                                        (200, verdict_sse(&body["model"], "needs_revision", "add a test"))
                                    } else {
                                        (200, approved_sse(&body["model"]))
                                    };
                                    Ok::<_, Infallible>(
                                        Response::builder().status(status)
                                            .body(Full::new(Bytes::from(text))).unwrap(),
                                    )
                                }
                            });
                            http1::Builder::new().serve_connection(TokioIo::new(stream), service).await.unwrap();
                        });
                    }
                    Some(result) = connections.join_next() => { result.unwrap(); }
                }
            }
        });
        Self { url, seen, task }
    }

    fn calls(&self) -> Vec<(String, String)> {
        self.seen
            .lock()
            .unwrap()
            .iter()
            .filter(|(path, _)| path.ends_with("/chat/completions"))
            .cloned()
            .collect()
    }
}

impl Drop for MockFleet {
    fn drop(&mut self) {
        self.task.abort();
    }
}

fn record(id: &str, url: String) -> ProviderRecord {
    record_with(id, url, false)
}

fn record_with(id: &str, url: String, lan_peer: bool) -> ProviderRecord {
    ProviderRecord {
        id: id.into(),
        kind: ProviderKind::OpenaiCompatible,
        base_url: url,
        credential_id: None,
        auto: false,
        models: Vec::new(),
        lan_peer,
        enabled: true,
        monthly_budget_usd: None,
        budget_mode: BudgetMode::Warn,
        peer_info: None,
    }
}

fn fleet(url: &str) -> Arc<ProviderStore> {
    Arc::new(ProviderStore::in_memory_with(vec![
        record("syn", format!("{url}/syn/v1")),
        record("down", format!("{url}/down/v1")),
        record("deep", format!("{url}/deep/v1")),
        // A provider that answers every dial with 429 (rate limit), for the
        // chain-walk coverage below.
        record("limited", format!("{url}/limited/v1")),
        // Fails its first dial with 503, then answers.
        record("flaky", format!("{url}/flaky/v1")),
        // Approves in a final, length-stopped frame.
        record("cutoff", format!("{url}/cutoff/v1")),
        // Thinks without end unless thinking is switched off.
        record("thinker", format!("{url}/thinker/v1")),
        // Always asks for revisions.
        record("revise", format!("{url}/revise/v1")),
        // Approves after half a second, so a run can be caught in flight.
        record("slow", format!("{url}/slow/v1")),
        // P5 Part C chain members: a LIVE peer (serves the fleet) and a peer
        // on a dead port (the listener was closed — connect-refused).
        record_with("peerup", format!("{url}/syn/v1"), true),
        record_with("peerdead", "http://127.0.0.1:9/v1".into(), true),
    ]))
}

fn router_with(
    fleet_url: &str,
    cards: Arc<RoleCardStore>,
    health: Arc<HealthTracker>,
) -> Arc<Router> {
    Arc::new(build_router(fleet_url, cards, health, fleet(fleet_url)))
}

fn build_router(
    fleet_url: &str,
    cards: Arc<RoleCardStore>,
    health: Arc<HealthTracker>,
    providers: Arc<ProviderStore>,
) -> Router {
    let classifier = Arc::new(Classifier::new(
        format!("{fleet_url}/classifier"),
        "default-local".into(),
        Arc::new(AtomicBool::new(false)),
        Arc::new(AtomicBool::new(false)),
        None,
    ));
    let slot = Arc::new(brainrouter::decision::DecisionSlot::new(
        DecisionModelConfig {
            enabled: false,
            kind: DecisionKind::OpenaiCompatible,
            base_url: None,
            model: None,
            prompt_profile: None,
            timeout_ms: None,
            ..Default::default()
        },
        classifier,
        None,
    ));
    Router::new(RouterArgs {
        slot,
        cards,
        providers,
        credentials: Arc::new(brainrouter::credentials::CredentialStore::in_memory()),
        budget: Arc::new(brainrouter::provider_budget::ProviderBudget::in_memory()),
        llama_swap: Arc::new(brainrouter::provider::openai::OpenAiProvider::new(
            "llama-swap".into(),
            format!("{fleet_url}/local/v1"),
            None,
        )),
        fallback_model: "default-local".into(),
        local_models: vec!["known-local".into()],
        subs_model: None,
        health,
        routing_events: Arc::new(RoutingEvents::new()),
        local_system_prompt: None,
        inference_tracker: Arc::new(InferenceTracker::new()),
        nudge_budgets: NudgeBudgets::default(),
        nudge_enabled: Arc::new(AtomicBool::new(false)),
        nudge_tier: Arc::new(AtomicU8::new(0)),
        nudge_model_key: None,
        tiny_model: None,
        prompt_rewrite: Arc::new(AtomicBool::new(false)),
        llama_swap_config_path: None,
        serving_identities: None,
    })
}

struct Dir(std::path::PathBuf);

impl Dir {
    fn new() -> (Self, std::path::PathBuf) {
        let path = std::env::temp_dir().join(format!("br-fb-{}", uuid::Uuid::new_v4()));
        fs::create_dir(&path).unwrap();
        // A repository with nothing to review: outside git the gatherer marks
        // the evidence incomplete, which turns every approval into a parked
        // escalation and hangs the approval-path tests.
        let git = std::process::Command::new("git").arg("init").arg("-q").arg(&path).status();
        assert!(git.map(|s| s.success()).unwrap_or(false), "git init");
        (Self(path.clone()), path)
    }
}

impl Drop for Dir {
    fn drop(&mut self) {
        // Best effort — a leftover temp dir must never fail a test.
        let _ = fs::remove_dir_all(&self.0);
    }
}

/// In-process reviews append to the review ledger and read agent files under
/// HOME/XDG. Point them at a per-process scratch root so a plain `cargo test`
/// never writes the developer's live state. Every test in the file calls this
/// first: `Once` blocks each one until the variables are set, so no test
/// thread reads the environment while it changes.
fn isolate_user_state() {
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| {
        let root =
            std::env::temp_dir().join(format!("brainrouter-test-home-{}", std::process::id()));
        for (var, sub) in [
            ("HOME", "home"),
            ("XDG_CONFIG_HOME", "config"),
            ("XDG_STATE_HOME", "state"),
            ("XDG_DATA_HOME", "data"),
            ("XDG_CACHE_HOME", "cache"),
        ] {
            let dir = root.join(sub);
            std::fs::create_dir_all(&dir).unwrap();
            std::env::set_var(var, dir);
        }
    });
}

/// `human_resolves`: escalated reviews park until a human resolves the
/// session (the MCP wait-for-human contract), so the escalation tests run a
/// background "human" that resolves as soon as the session escalates.
/// `trip_open`: pre-trip that provider's breaker (three failures) — P5
/// chain tests for the pre-dispatch skip.
async fn run_review(
    fleet_url: &str,
    review_selector: &str,
    config: ReviewConfig,
    human_resolves: bool,
    trip_open: Option<&str>,
) -> (
    brainrouter::review::RequestReviewResult,
    Arc<SessionManager>,
) {
    run_review_admitted(fleet_url, review_selector, config, human_resolves, trip_open, Default::default()).await
}

async fn run_review_admitted(
    fleet_url: &str,
    review_selector: &str,
    config: ReviewConfig,
    human_resolves: bool,
    trip_open: Option<&str>,
    admission: brainrouter::config::ReviewAdmissionConfig,
) -> (
    brainrouter::review::RequestReviewResult,
    Arc<SessionManager>,
) {
    isolate_user_state();
    let (_dir, cwd) = Dir::new();
    let cards = Arc::new(RoleCardStore::memory(Default::default()));
    cards
        .set_assignment(GLOBAL_SCOPE, Role::Review, review_selector)
        .unwrap();
    let sessions = Arc::new(SessionManager::new());
    let health = Arc::new(HealthTracker::new());
    let router = router_with(fleet_url, cards.clone(), Arc::clone(&health));
    if let Some(id) = trip_open {
        for _ in 0..3 {
            health.report_failure(id);
        }
    }
    let service = Arc::new(ReviewService::new(
        router,
        sessions.clone(),
        cards,
        config,
        admission,
        fleet(fleet_url),
        "default-local".to_string(),
    ));
    if human_resolves {
        let svc = Arc::clone(&service);
        let watchers = Arc::clone(&sessions);
        tokio::spawn(async move {
            for _ in 0..5000 {
                let escalated = watchers
                    .list_sessions()
                    .into_iter()
                    .find(|s| s.task_id == "fb-test" && s.status == ReviewStatus::Escalated);
                if let Some(s) = escalated {
                    svc.resolve_session(&s.id, "test human: ok".into()).unwrap();
                    return;
                }
                tokio::time::sleep(std::time::Duration::from_millis(2)).await;
            }
        });
    }
    // An escalation nobody resolves waits forever; fail instead of hanging.
    let result = tokio::time::timeout(
        std::time::Duration::from_secs(30),
        service.start_review(
            "fb-test".into(),
            "fallback selector coverage".into(),
            None,
            vec![],
            cwd.to_str().unwrap().into(),
        ),
    )
    .await
    .unwrap_or_else(|_| {
        panic!(
            "review did not finish in 30 s (escalated with no resolver?): {:?}",
            sessions.list_sessions()
        )
    })
    .unwrap();
    (result, sessions)
}

fn config_with_chain(chain: &[&str]) -> ReviewConfig {
    ReviewConfig {
        fallback_chain: chain.iter().map(|s| s.to_string()).collect(),
        ..Default::default()
    }
}

#[tokio::test]
async fn spent_primary_hops_to_the_single_chain_member() {
    isolate_user_state();
    let fleet = MockFleet::start().await;
    let (result, sessions) = run_review(
        &fleet.url,
        "cloud/limited/spent-reviewer",
        config_with_chain(&["cloud/deep/model-b"]),
        false,
        None,
    )
    .await;
    assert_eq!(
        result.status,
        ReviewStatus::Approved,
        "chain member verdict must complete the review: {:?}",
        result.feedback
    );
    assert_eq!(
        fleet.calls(),
        vec![
            (
                "/limited/v1/chat/completions".to_string(),
                "spent-reviewer".into()
            ),
            ("/deep/v1/chat/completions".to_string(), "model-b".into()),
        ],
        "exactly one primary attempt then one chain hop"
    );
    let provenance = sessions
        .get_session(&result.session_id)
        .unwrap()
        .review_model
        .expect("review_model recorded");
    assert!(
        provenance.contains("fell back to cloud/deep/model-b"),
        "session must record the failover hop: {provenance}"
    );
}

/// A 429 from the primary is a backend fault (`provider/openai.rs`), so the
/// review must walk `review.fallback_chain` instead of escalating: this is the
/// owner's rate-limit leg (Synthetic spends its window, DeepInfra answers).
#[tokio::test]
async fn rate_limited_primary_hops_to_the_chain_member() {
    isolate_user_state();
    let fleet = MockFleet::start().await;
    let (result, sessions) = run_review(
        &fleet.url,
        "cloud/limited/gpt-oss-120b",
        config_with_chain(&["cloud/deep/model-b"]),
        false,
        None,
    )
    .await;
    assert_eq!(
        result.status,
        ReviewStatus::Approved,
        "a rate-limited primary must still land a verdict through the chain: {:?}",
        result.feedback
    );
    assert_eq!(
        fleet.calls(),
        vec![
            (
                "/limited/v1/chat/completions".to_string(),
                "gpt-oss-120b".into()
            ),
            ("/deep/v1/chat/completions".to_string(), "model-b".into()),
        ],
        "exactly one primary attempt then one chain hop"
    );
    let provenance = sessions
        .get_session(&result.session_id)
        .unwrap()
        .review_model
        .expect("review_model recorded");
    assert!(
        provenance.contains("fell back to cloud/deep/model-b"),
        "the session must record the rate-limit hop: {provenance}"
    );
}

/// When every hop is rate-limited the review escalates, and the reason the
/// owner sees is the rate limit itself (not a generic backend failure).
#[tokio::test]
async fn rate_limit_on_every_hop_escalates_with_the_rate_limit_reason() {
    isolate_user_state();
    let fleet = MockFleet::start().await;
    let (result, sessions) = run_review(
        &fleet.url,
        "cloud/limited/gpt-oss-120b",
        config_with_chain(&["cloud/limited/model-b"]),
        true,
        None,
    )
    .await;
    let session = sessions.get_session(&result.session_id).unwrap();
    assert_eq!(
        session
            .escalation_reason
            .map(|r| format!("{r:?}"))
            .as_deref(),
        Some("LlmError"),
        "a fully rate-limited chain must escalate, never approve: {:?}",
        session.llm_feedback
    );
    let feedback = session.llm_feedback.unwrap_or_default();
    assert!(
        feedback.contains("status 429") && feedback.contains("subscription rate limits"),
        "the escalation must carry the rate-limit reason: {feedback}"
    );
}

#[tokio::test]
async fn chain_walks_past_a_dead_member() {
    isolate_user_state();
    let fleet = MockFleet::start().await;
    let (result, sessions) = run_review(
        &fleet.url,
        "cloud/limited/spent-reviewer",
        config_with_chain(&["cloud/down/model-b", "cloud/deep/model-c"]),
        false,
        None,
    )
    .await;
    assert_eq!(
        result.status,
        ReviewStatus::Approved,
        "second chain member must complete the review: {:?}",
        result.feedback
    );
    assert_eq!(
        fleet.calls(),
        vec![
            (
                "/limited/v1/chat/completions".to_string(),
                "spent-reviewer".into()
            ),
            ("/down/v1/chat/completions".to_string(), "model-b".into()),
            ("/deep/v1/chat/completions".to_string(), "model-c".into()),
        ],
        "one attempt per member in order — the chain never rewinds"
    );
    let provenance = sessions
        .get_session(&result.session_id)
        .unwrap()
        .review_model
        .expect("review_model recorded");
    assert!(
        provenance.contains("fell back to cloud/down/model-b, then cloud/deep/model-c"),
        "session must record every hop: {provenance}"
    );
}

#[tokio::test]
async fn unreachable_peer_member_is_skipped_not_dialed() {
    isolate_user_state();
    let fleet = MockFleet::start().await;
    let (result, sessions) = run_review(
        &fleet.url,
        "cloud/limited/spent-reviewer",
        config_with_chain(&["cloud/peerdead/reviewer", "cloud/peerup/reviewer"]),
        false,
        None,
    )
    .await;
    assert_eq!(
        result.status,
        ReviewStatus::Approved,
        "the live peer must finish the review: {:?}",
        result.feedback
    );
    assert_eq!(
        fleet.calls(),
        vec![
            (
                "/limited/v1/chat/completions".to_string(),
                "spent-reviewer".into()
            ),
            ("/syn/v1/chat/completions".to_string(), "reviewer".into()),
        ],
        "the dead peer is probed (connect-refused) and skipped — never dialed"
    );
    let provenance = sessions
        .get_session(&result.session_id)
        .unwrap()
        .review_model
        .expect("review_model recorded");
    assert!(
        provenance.contains("fell back to cloud/peerup/reviewer")
            && provenance.contains("skipped unhealthy: cloud/peerdead/reviewer"),
        "session must record the hop and the skipped peer: {provenance}"
    );
}

#[tokio::test]
async fn open_breaker_skips_peer_member_before_any_dial() {
    isolate_user_state();
    let fleet = MockFleet::start().await;
    let (result, sessions) = run_review(
        &fleet.url,
        "cloud/limited/spent-reviewer",
        config_with_chain(&["cloud/peerup/reviewer"]),
        true,
        Some("peerup"),
    )
    .await;
    let _ = result;
    let session = sessions
        .get_session(&sessions
            .list_sessions()
            .into_iter()
            .find(|s| s.task_id == "fb-test")
            .expect("session")
            .id)
        .unwrap();
    assert!(
        session
            .llm_feedback
            .unwrap_or_default()
            .contains("skipped unhealthy: cloud/peerup/reviewer"),
        "breaker-open peer must be named as skipped, not attempted"
    );
    assert_eq!(
        fleet.calls(),
        vec![(
            "/limited/v1/chat/completions".to_string(),
            "spent-reviewer".into()
        )],
        "breaker rule short-circuits the peer member before any HTTP dial"
    );
}

#[tokio::test]
async fn healthy_primary_never_dials_the_chain() {
    isolate_user_state();
    let fleet = MockFleet::start().await;
    let (result, sessions) = run_review(
        &fleet.url,
        "cloud/syn/healthy-reviewer",
        config_with_chain(&["cloud/deep/model-b"]),
        false,
        None,
    )
    .await;
    assert_eq!(result.status, ReviewStatus::Approved);
    assert_eq!(
        fleet.calls(),
        vec![(
            "/syn/v1/chat/completions".to_string(),
            "healthy-reviewer".into()
        )],
        "chain members must be inert while the primary is healthy"
    );
    assert!(
        !sessions
            .get_session(&result.session_id)
            .unwrap()
            .review_model
            .unwrap()
            .contains("fell back"),
        "no failover note without a failure"
    );
}

#[tokio::test]
async fn spent_primary_and_dead_chain_escalate_naming_every_hop() {
    isolate_user_state();
    let fleet = MockFleet::start().await;
    let (result, sessions) = run_review(
        &fleet.url,
        "cloud/limited/spent-reviewer",
        ReviewConfig {
            max_iterations: 1,
            ..config_with_chain(&["cloud/down/model-b"])
        },
        true,
        None,
    )
    .await;
    let session = sessions.get_session(&result.session_id).unwrap();
    assert_eq!(
        session
            .escalation_reason
            .map(|r| format!("{r:?}"))
            .as_deref(),
        Some("LlmError"),
        "full-chain backend failure must land as an LLM-error escalation"
    );
    let feedback = session.llm_feedback.unwrap_or_default();
    assert!(
        feedback.contains("fallback `cloud/down/model-b` failed too"),
        "escalation must report the chain attempt: {feedback}"
    );
    assert_eq!(
        fleet
            .calls()
            .iter()
            .filter(|c| c.0.ends_with("/chat/completions"))
            .count(),
        2,
        "one primary + one chain attempt, then stop"
    );
}

#[tokio::test]
async fn no_chain_keeps_the_single_attempt_contract() {
    isolate_user_state();
    let fleet = MockFleet::start().await;
    let (result, sessions) = run_review(
        &fleet.url,
        "cloud/down/dead-reviewer",
        ReviewConfig {
            max_iterations: 1,
            ..Default::default()
        },
        true,
        None,
    )
    .await;
    let _ = result;
    let session = sessions
        .get_session(&sessions
            .list_sessions()
            .into_iter()
            .find(|s| s.task_id == "fb-test")
            .expect("session")
            .id)
        .unwrap();
    assert!(
        session
            .llm_feedback
            .unwrap_or_default()
            .contains("LLM error"),
        "terminal single-attempt escalation with no chain configured"
    );
    assert_eq!(
        fleet.calls(),
        vec![(
            "/down/v1/chat/completions".to_string(),
            "dead-reviewer".into()
        )],
        "empty fallback_chain: the terminal single attempt"
    );
}

#[test]
fn chain_members_must_be_cloud() {
    isolate_user_state();
    // Qualified and plain cloud selectors (peers included) are accepted.
    assert!(config_with_chain(&[
        "cloud/deepseek-ai/DeepSeek-V4-Flash",
        "cloud/fedora1/swift-1.5-qwen3.8-27b.mq4"
    ])
    .validate()
    .is_ok());
    let bare = config_with_chain(&["cloud/deep/m1", "some-local-model"])
        .validate()
        .unwrap_err();
    assert!(bare.to_string().contains("cloud"), "{bare}");
    let local = config_with_chain(&["local/model"]).validate().unwrap_err();
    assert!(local.to_string().contains("cloud"), "{local}");
    assert!(config_with_chain(&[]).validate().is_ok());
}

#[test]
fn chain_parses_from_yaml_and_the_old_key_is_migration_owned() {
    isolate_user_state();
    let plain: ReviewConfig = serde_yaml::from_str("max_iterations: 4\n").unwrap();
    assert!(plain.fallback_chain.is_empty());
    let with: ReviewConfig = serde_yaml::from_str(
        "fallback_chain:\n  - cloud/deepseek-ai/DeepSeek-V4-Flash\n  - cloud/fedora1/swift.mq4\n",
    )
    .unwrap();
    assert_eq!(with.fallback_chain.len(), 2);
    assert!(with.validate().is_ok());
    // The pre-chain spelling no longer parses — the v2.0-p8 boot migration
    // owns the rewrite (deny_unknown_fields is the enforcement point).
    assert!(serde_yaml::from_str::<ReviewConfig>(
        "fallback_selector: cloud/deepseek-ai/DeepSeek-V4-Flash\n"
    )
    .is_err());
    let _ = ModelChoice::from_selector("cloud/x").unwrap(); // selector path sanity
}


/// A `needs_revision` verdict goes back to the caller after one dial:
/// re-reviewing the unchanged diff only repeats the verdict until
/// `max_iterations` escalates it and parks the caller on a human.
#[tokio::test]
async fn needs_revision_returns_to_the_caller_after_one_dial() {
    isolate_user_state();
    let fleet = MockFleet::start().await;
    let (result, sessions) = run_review(
        &fleet.url,
        "cloud/revise/model-r",
        config_with_chain(&[]),
        false,
        None,
    )
    .await;
    assert_eq!(result.status, ReviewStatus::NeedsRevision, "{:?}", result.feedback);
    assert_eq!(fleet.calls().len(), 1, "one dial, not max_iterations re-reviews");
    let session = sessions.get_session(&result.session_id).unwrap();
    assert_eq!(session.status, ReviewStatus::NeedsRevision);
    assert!(session.escalation_reason.is_none());
}

/// Runaway reasoning is cut off mid-stream and retried once with thinking
/// off, instead of streaming to the output limit for minutes.
#[tokio::test]
async fn runaway_reasoning_is_cut_short_and_retried_without_thinking() {
    isolate_user_state();
    let fleet = MockFleet::start().await;
    let (result, sessions) = run_review(
        &fleet.url,
        "cloud/thinker/model-t",
        config_with_chain(&[]),
        false,
        None,
    )
    .await;
    assert_eq!(result.status, ReviewStatus::Approved, "{:?}", result.feedback);
    assert_eq!(fleet.calls().len(), 2, "the thinking dial, then the direct one");
    let session = sessions.get_session(&result.session_id).unwrap();
    assert!(
        session.llm_turns.iter().any(|t| t.contains("runaway reasoning")),
        "the history names the cut-off: {:?}",
        session.llm_turns
    );
}

/// With no attempt left for the retry, runaway thinking is allowed to finish:
/// a late verdict beats an escalation.
#[tokio::test]
async fn runaway_reasoning_on_the_last_attempt_is_not_cut() {
    isolate_user_state();
    let fleet = MockFleet::start().await;
    let (result, _sessions) = run_review(
        &fleet.url,
        "cloud/thinker/model-t",
        ReviewConfig {
            max_iterations: 1,
            ..config_with_chain(&[])
        },
        false,
        None,
    )
    .await;
    assert_eq!(result.status, ReviewStatus::NeedsRevision, "{:?}", result.feedback);
    assert_eq!(fleet.calls().len(), 1);
}

/// A backend fault on the primary is not a licence to change vendor: only a
/// spent balance or an open breaker walks the chain (`may_walk_chain`). The
/// run retries the primary and escalates rather than answering from another
/// vendor's model.
#[tokio::test]
async fn dead_primary_escalates_without_walking_the_chain() {
    isolate_user_state();
    let fleet = MockFleet::start().await;
    let (result, sessions) = run_review(
        &fleet.url,
        "cloud/down/dead-reviewer",
        config_with_chain(&["cloud/deep/model-b"]),
        true,
        None,
    )
    .await;
    let session = sessions.get_session(&result.session_id).unwrap();
    assert_eq!(
        session.escalation_reason.map(|r| format!("{r:?}")).as_deref(),
        Some("LlmError"),
        "{:?}",
        session.llm_feedback
    );
    assert!(
        fleet.calls().iter().all(|(path, _)| path.starts_with("/down/")),
        "a 503 must not dial the chain: {:?}",
        fleet.calls()
    );
}

/// A 503 from the cloud reviewer is transient: the run retries the primary
/// once before escalating, instead of parking the caller on the first blip.
#[tokio::test]
async fn a_dead_primary_gets_one_transient_retry() {
    isolate_user_state();
    let fleet = MockFleet::start().await;
    let (result, sessions) = run_review(
        &fleet.url,
        "cloud/down/dead-reviewer",
        ReviewConfig::default(),
        true,
        None,
    )
    .await;
    let session = sessions.get_session(&result.session_id).unwrap();
    assert_eq!(
        session
            .escalation_reason
            .map(|r| format!("{r:?}"))
            .as_deref(),
        Some("LlmError")
    );
    assert_eq!(
        fleet.calls(),
        vec![
            (
                "/down/v1/chat/completions".to_string(),
                "dead-reviewer".to_string()
            ),
            (
                "/down/v1/chat/completions".to_string(),
                "dead-reviewer".to_string()
            ),
        ],
        "one attempt plus exactly one transient retry"
    );
}

/// An approval whose last, unterminated frame reports the output limit is not
/// trusted: the reviewer may have been cut off before it finished.
#[tokio::test]
async fn a_length_stopped_approval_in_the_last_frame_is_not_trusted() {
    isolate_user_state();
    let fleet = MockFleet::start().await;
    let (result, _sessions) = run_review(
        &fleet.url,
        "cloud/cutoff/model-c",
        ReviewConfig {
            max_iterations: 1,
            ..config_with_chain(&[])
        },
        true,
        None,
    )
    .await;
    assert_ne!(result.status, ReviewStatus::Approved, "{:?}", result.feedback);
}

/// The primary's spent balance licenses the walk but says nothing about the
/// member: a 503 there is a blip, and the run retries instead of escalating.
#[tokio::test]
async fn a_spent_primary_then_a_blip_on_the_member_is_retried() {
    isolate_user_state();
    let fleet = MockFleet::start().await;
    let (result, _sessions) = run_review(
        &fleet.url,
        "cloud/limited/spent-reviewer",
        config_with_chain(&["cloud/flaky/model-f"]),
        false,
        None,
    )
    .await;
    assert_eq!(result.status, ReviewStatus::Approved, "{:?}", result.feedback);
    let models: Vec<String> = fleet.calls().into_iter().map(|(_, m)| m).collect();
    assert_eq!(models, ["spent-reviewer", "model-f", "spent-reviewer", "model-f"]);
}

/// The local leg after a spent chain passes local admission: a resident
/// model whose measured budget does not fit is never dialed.
#[tokio::test]
async fn the_local_leg_needs_local_admission() {
    isolate_user_state();
    let local_dials = |fleet: &MockFleet| {
        fleet
            .calls()
            .iter()
            .filter(|c| c.0.contains("/local/") && c.0.ends_with("/chat/completions"))
            .count()
    };
    let config = || ReviewConfig {
        max_iterations: 1,
        allow_local_fallback: true,
        ..config_with_chain(&["cloud/down/model-b"])
    };

    // Ungated (no measured budget): the leg runs.
    let fleet = MockFleet::start().await;
    run_review(&fleet.url, "cloud/limited/spent-reviewer", config(), true, None).await;
    assert_eq!(local_dials(&fleet), 1, "an ungated local leg is dialed");

    // A budget far beyond any machine's memory: not admitted, not dialed.
    let fleet = MockFleet::start().await;
    let mut admission = brainrouter::config::ReviewAdmissionConfig::default();
    admission.local_model_budget_mb.insert("default-local".into(), u64::MAX / 4);
    let (result, sessions) = run_review_admitted(
        &fleet.url,
        "cloud/limited/spent-reviewer",
        config(),
        true,
        None,
        admission,
    )
    .await;
    assert_eq!(local_dials(&fleet), 0, "an over-budget local leg is skipped");
    let feedback = sessions.get_session(&result.session_id).unwrap().llm_feedback.unwrap_or_default();
    assert!(feedback.contains("skipped unhealthy: local"), "the skip is named: {feedback}");
}

/// A human resolve that lands while the LLM run is in flight is refused
/// (the run's verdict would otherwise overwrite it), and the run's verdict
/// stands.
#[tokio::test]
async fn a_human_resolve_during_a_running_review_is_refused() {
    isolate_user_state();
    let mock = MockFleet::start().await;
    let (_dir, cwd) = Dir::new();
    let cards = Arc::new(RoleCardStore::memory(Default::default()));
    cards
        .set_assignment(GLOBAL_SCOPE, Role::Review, "cloud/slow/model-s")
        .unwrap();
    let sessions = Arc::new(SessionManager::new());
    let router = router_with(&mock.url, cards.clone(), Arc::new(HealthTracker::new()));
    let service = Arc::new(ReviewService::new(
        router,
        sessions.clone(),
        cards,
        config_with_chain(&[]),
        Default::default(),
        fleet(&mock.url),
        "default-local".to_string(),
    ));
    let svc = Arc::clone(&service);
    let cwd = cwd.to_str().unwrap().to_string();
    let run = tokio::spawn(async move {
        svc.start_review("fb-test".into(), "race".into(), None, vec![], cwd)
            .await
    });
    let mut session_id = None;
    for _ in 0..5000 {
        if let Some(s) = sessions.list_sessions().into_iter().find(|s| s.task_id == "fb-test") {
            session_id = Some(s.id);
            break;
        }
        assert!(!run.is_finished(), "the review ended before its session appeared");
        tokio::time::sleep(std::time::Duration::from_millis(2)).await;
    }
    let session_id = session_id.expect("the review session never appeared");
    let error = service
        .resolve_session(&session_id, "needs work".into())
        .expect_err("a resolve during the run must be refused");
    assert!(error.downcast_ref::<brainrouter::review::ReviewBusy>().is_some(), "{error}");
    let result = tokio::time::timeout(std::time::Duration::from_secs(30), run)
        .await
        .unwrap()
        .unwrap()
        .unwrap();
    assert_eq!(result.status, ReviewStatus::Approved);
    assert_eq!(sessions.get_session(&session_id).unwrap().status, ReviewStatus::Approved);
    // Once the run is over, the human may resolve.
    service.resolve_session(&session_id, "needs work".into()).unwrap();
    assert_eq!(sessions.get_session(&session_id).unwrap().status, ReviewStatus::NeedsRevision);
}

/// A reviewer that streams reasoning forever never trips an idle timeout;
/// the run's wall-clock deadline ends it as an `llm_error` escalation.
#[tokio::test]
async fn a_review_that_never_finishes_escalates_at_its_deadline() {
    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    isolate_user_state();
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let url = format!("http://{}", listener.local_addr().unwrap());
    let server = tokio::spawn(async move {
        loop {
            let (mut socket, _) = listener.accept().await.unwrap();
            tokio::spawn(async move {
                let mut buf = vec![0u8; 64 * 1024];
                let _ = socket.read(&mut buf).await;
                let head = "HTTP/1.1 200 OK\r\ncontent-type: text/event-stream\r\ntransfer-encoding: chunked\r\n\r\n";
                if socket.write_all(head.as_bytes()).await.is_err() {
                    return;
                }
                let event = "data: {\"choices\":[{\"index\":0,\"delta\":{\"reasoning_content\":\"hmm \"}}]}\n\n";
                let chunk = format!("{:x}\r\n{event}\r\n", event.len());
                while socket.write_all(chunk.as_bytes()).await.is_ok() {
                    tokio::time::sleep(std::time::Duration::from_millis(50)).await;
                }
            });
        }
    });
    let (_dir, cwd) = Dir::new();
    let cards = Arc::new(RoleCardStore::memory(Default::default()));
    cards
        .set_assignment(GLOBAL_SCOPE, Role::Review, "cloud/syn/model-forever")
        .unwrap();
    let sessions = Arc::new(SessionManager::new());
    let router = router_with(&url, cards.clone(), Arc::new(HealthTracker::new()));
    let service = Arc::new(ReviewService::new(
        router,
        sessions.clone(),
        cards,
        ReviewConfig { deadline_secs: 1, ..Default::default() },
        Default::default(),
        fleet(&url),
        "default-local".to_string(),
    ));
    let started = std::time::Instant::now();
    let id = service.start_review_async(
        "fb-test".into(),
        "deadline".into(),
        None,
        vec![],
        cwd.to_str().unwrap().into(),
    );
    let session = loop {
        let session = sessions.get_session(&id).unwrap();
        if session.status != ReviewStatus::Pending {
            break session;
        }
        assert!(started.elapsed().as_secs() < 30, "the review ran past its deadline: {session:?}");
        tokio::time::sleep(std::time::Duration::from_millis(20)).await;
    };
    server.abort();
    assert_eq!(session.status, ReviewStatus::Escalated, "{session:?}");
    assert_eq!(session.escalation_reason, Some(brainrouter::session::EscalationReason::LlmError));
    assert!(session.llm_feedback.as_deref().unwrap_or_default().contains("deadline"), "{session:?}");
    assert!(started.elapsed().as_secs() < 10);
}


/// Proxy chat on the bare `cloud` selector, served by a rate-limited
/// Synthetic-style gateway (a `manifest`-kind auto provider), with the given
/// `cloud:` policy. Returns the route result and every upstream dial.
async fn cloud_chat(
    policy: Option<brainrouter::config::CloudChatConfig>,
    chain: &[&str],
) -> (
    anyhow::Result<(brainrouter::provider::ProviderResponse, brainrouter::router::RouteInfo)>,
    Vec<(String, String)>,
) {
    cloud_chat_via(None, policy, chain).await
}

/// [`cloud_chat`] with the `synthetic` Manifest gateway at `gateway_base`
/// (default: the fleet's rate-limited `/limited/v1`).
async fn cloud_chat_via(
    gateway_base: Option<String>,
    policy: Option<brainrouter::config::CloudChatConfig>,
    chain: &[&str],
) -> (
    anyhow::Result<(brainrouter::provider::ProviderResponse, brainrouter::router::RouteInfo)>,
    Vec<(String, String)>,
) {
    isolate_user_state();
    let fleet_srv = MockFleet::start().await;
    let gateway_base = gateway_base.unwrap_or_else(|| format!("{}/limited/v1", fleet_srv.url));
    let mut gateway = record("synthetic", gateway_base);
    gateway.kind = ProviderKind::Manifest;
    gateway.auto = true;
    let providers = Arc::new(ProviderStore::in_memory_with(vec![
        gateway,
        record("deep", format!("{}/deep/v1", fleet_srv.url)),
        record("down", format!("{}/down/v1", fleet_srv.url)),
        record("hang", format!("{}/hang/v1", fleet_srv.url)),
    ]));
    let cards = Arc::new(RoleCardStore::memory(Default::default()));
    let mut router = build_router(&fleet_srv.url, cards, Arc::new(HealthTracker::new()), providers);
    if let Some(mut policy) = policy {
        policy.fallback_chain = chain.iter().map(|sel| sel.to_string()).collect();
        router.install_cloud_chat(policy);
    }
    let request: brainrouter::types::ChatCompletionRequest = serde_json::from_value(json!({
        "model": "cloud",
        "stream": true,
        "messages": [{"role": "user", "content": "hi"}]
    }))
    .unwrap();
    let result = router
        .route_tagged_role(request, None, String::new(), "test".into(), "main")
        .await;
    (result, fleet_srv.calls())
}

#[tokio::test]
async fn rate_limited_cloud_chat_walks_the_cloud_chain_and_never_runs_locally() {
    let policy = brainrouter::config::CloudChatConfig { fallback_chain: Vec::new(), local_fallback: false };
    let (result, calls) = cloud_chat(Some(policy), &["cloud/deep/deepseek-v4"]).await;
    let (_, info) = result.expect("the chain member serves the chat");
    assert_eq!(info.provider.as_deref(), Some("deep"));
    assert_eq!(info.model_key, "deepseek-v4");
    assert_eq!(info.failed_attempts.len(), 1, "the rate-limited hop is recorded");
    assert_eq!(info.failed_attempts[0].provider, "synthetic");
    let paths: Vec<&str> = calls.iter().map(|(path, _)| path.as_str()).collect();
    assert_eq!(paths, vec!["/limited/v1/chat/completions", "/deep/v1/chat/completions"]);
}

#[tokio::test]
async fn exhausted_cloud_chat_errors_with_retry_after_instead_of_running_locally() {
    let policy = brainrouter::config::CloudChatConfig { fallback_chain: Vec::new(), local_fallback: false };
    let (result, calls) = cloud_chat(Some(policy), &["cloud/down/deepseek-v4"]).await;
    let error = result.err().expect("every cloud hop failed");
    let exhausted = error
        .downcast_ref::<brainrouter::router::CloudChatExhausted>()
        .expect("typed exhaustion error");
    assert!(exhausted.rate_limited, "the gateway hop was a 429");
    assert!(exhausted.retry_after_secs > 0);
    assert_eq!(exhausted.hops.len(), 2);
    assert!(
        calls.iter().all(|(path, _)| !path.starts_with("/local")),
        "cloud chat must never dial the local engine: {calls:?}"
    );
}

#[tokio::test]
async fn without_a_cloud_policy_cloud_chat_never_runs_locally() {
    let (result, calls) = cloud_chat(None, &[]).await;
    let error = match result {
        Ok(_) => panic!("a rate-limited cloud chat must not be served locally"),
        Err(error) => error,
    };
    let exhausted = error
        .downcast_ref::<brainrouter::router::CloudChatExhausted>()
        .expect("the caller gets the exhausted-cloud error");
    assert!(exhausted.rate_limited);
    assert!(!calls.iter().any(|(path, _)| path.starts_with("/local")), "{calls:?}");
}

/// Read one HTTP/1.1 request (head, then its Content-Length body); false if
/// the peer closed first.
async fn read_raw_request(socket: &mut tokio::net::TcpStream) -> bool {
    use tokio::io::AsyncReadExt;
    let mut request = Vec::new();
    let mut buf = [0u8; 8192];
    loop {
        let n = socket.read(&mut buf).await.unwrap_or(0);
        if n == 0 { return false; }
        request.extend_from_slice(&buf[..n]);
        if let Some(end) = request.windows(4).position(|w| w == b"\r\n\r\n") {
            let head = String::from_utf8_lossy(&request[..end]).to_ascii_lowercase();
            let length = head
                .lines()
                .find_map(|l| l.strip_prefix("content-length:").map(|v| v.trim().parse::<usize>().unwrap_or(0)))
                .unwrap_or(0);
            while request.len() < end + 4 + length {
                let n = socket.read(&mut buf).await.unwrap_or(0);
                if n == 0 { return false; }
                request.extend_from_slice(&buf[..n]);
            }
            return true;
        }
    }
}

/// A Manifest gateway that answers 429 at once and never finishes the error
/// body; returns its `/v1` base URL.
async fn stalled_429_gateway() -> String {
    use tokio::io::AsyncWriteExt;
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let url = format!("http://{}/v1", listener.local_addr().unwrap());
    tokio::spawn(async move {
        while let Ok((mut socket, _)) = listener.accept().await {
            tokio::spawn(async move {
                if !read_raw_request(&mut socket).await { return; }
                let head = "HTTP/1.1 429 Too Many Requests\r\ncontent-type: application/json\r\ncontent-length: 100\r\n\r\n";
                let _ = socket.write_all(head.as_bytes()).await;
                let _ = socket.flush().await;
                tokio::time::sleep(std::time::Duration::from_secs(600)).await;
            });
        }
    });
    url
}

/// A Manifest gateway that sends 200 headers at once and its first SSE frame
/// only after `delay`; returns its `/v1` base URL.
async fn late_first_frame_gateway(delay: std::time::Duration) -> String {
    use tokio::io::AsyncWriteExt;
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let url = format!("http://{}/v1", listener.local_addr().unwrap());
    tokio::spawn(async move {
        while let Ok((mut socket, _)) = listener.accept().await {
            tokio::spawn(async move {
                if !read_raw_request(&mut socket).await { return; }
                let head = "HTTP/1.1 200 OK\r\ncontent-type: text/event-stream\r\ntransfer-encoding: chunked\r\n\r\n";
                if socket.write_all(head.as_bytes()).await.is_err() { return; }
                let _ = socket.flush().await;
                tokio::time::sleep(delay).await;
                let body = approved_sse(&json!("late-model"));
                let chunk = format!("{:x}\r\n{}\r\n0\r\n\r\n", body.len(), body);
                let _ = socket.write_all(chunk.as_bytes()).await;
                let _ = socket.flush().await;
            });
        }
    });
    url
}

#[tokio::test]
async fn an_answered_manifest_hop_keeps_its_slow_first_frame_past_the_budget_share() {
    let gateway = late_first_frame_gateway(std::time::Duration::from_secs(7)).await;
    let policy = brainrouter::config::CloudChatConfig { fallback_chain: Vec::new(), local_fallback: false };
    let (result, calls) = cloud_chat_via(Some(gateway), Some(policy), &["cloud/deep/deepseek-v4"]).await;
    let (_, info) = result.expect("the healthy primary serves the chat");
    assert_eq!(info.provider.as_deref(), Some("synthetic"));
    assert!(info.failed_attempts.is_empty(), "the primary is not recorded as failed");
    assert!(calls.is_empty(), "the chain member is not dialed: {calls:?}");
}

#[tokio::test]
async fn a_429_cut_off_mid_error_body_still_counts_as_rate_limited() {
    // Three hops: the primary's 4 s share ends inside the 5 s error-body read.
    let gateway = stalled_429_gateway().await;
    let policy = brainrouter::config::CloudChatConfig { fallback_chain: Vec::new(), local_fallback: false };
    let (result, _) =
        cloud_chat_via(Some(gateway), Some(policy), &["cloud/down/deepseek-v4", "cloud/hang/deepseek-v4"]).await;
    let error = match result {
        Ok(_) => panic!("no hop can serve the chat"),
        Err(error) => error,
    };
    let exhausted = error
        .downcast_ref::<brainrouter::router::CloudChatExhausted>()
        .expect("the caller gets the exhausted-cloud error");
    assert!(exhausted.rate_limited, "{exhausted}");
}

#[tokio::test]
async fn a_stalled_cloud_hop_exhausts_inside_the_no_local_budget() {
    let policy = brainrouter::config::CloudChatConfig { fallback_chain: Vec::new(), local_fallback: false };
    let started = std::time::Instant::now();
    let (result, calls) = cloud_chat(Some(policy), &["cloud/hang/deepseek-v4"]).await;
    let elapsed = started.elapsed();
    let error = match result {
        Ok(_) => panic!("a hung chain member must not serve the chat"),
        Err(error) => error,
    };
    let exhausted = error
        .downcast_ref::<brainrouter::router::CloudChatExhausted>()
        .expect("the caller gets the exhausted-cloud error");
    assert!(exhausted.rate_limited, "the primary was rate limited");
    assert_eq!(exhausted.hops.len(), 2);
    assert!(
        elapsed <= brainrouter::router::CLOUD_CHAT_NO_LOCAL_BUDGET + std::time::Duration::from_secs(1),
        "the walk took {elapsed:?}"
    );
    assert!(!calls.iter().any(|(path, _)| path.starts_with("/local")), "{calls:?}");
}

#[tokio::test]
async fn a_chain_member_naming_the_failed_target_is_not_dialed_again() {
    let policy = brainrouter::config::CloudChatConfig { fallback_chain: Vec::new(), local_fallback: false };
    let (result, calls) =
        cloud_chat(Some(policy), &["cloud/synthetic/auto", "cloud/deep/deepseek-v4"]).await;
    let (_, info) = result.expect("the second member serves the chat");
    assert_eq!(info.provider.as_deref(), Some("deep"));
    let paths: Vec<&str> = calls.iter().map(|(path, _)| path.as_str()).collect();
    assert_eq!(paths, vec!["/limited/v1/chat/completions", "/deep/v1/chat/completions"]);
}

#[tokio::test]
async fn with_local_fallback_on_the_local_hop_comes_only_after_the_whole_cloud_chain() {
    let policy = brainrouter::config::CloudChatConfig { fallback_chain: Vec::new(), local_fallback: true };
    let (result, calls) = cloud_chat(Some(policy), &["cloud/down/deepseek-v4"]).await;
    let (_, info) = result.expect("the local hop serves the chat");
    assert_eq!(info.effective_provider.as_deref(), Some("llama-swap"));
    let providers: Vec<&str> = info.failed_attempts.iter().map(|f| f.provider.as_str()).collect();
    assert_eq!(providers, vec!["synthetic", "down"]);
    let paths: Vec<&str> = calls.iter().map(|(path, _)| path.as_str()).collect();
    assert_eq!(paths[..2], ["/limited/v1/chat/completions", "/down/v1/chat/completions"]);
    assert!(paths[2].starts_with("/local"), "{paths:?}");
}
