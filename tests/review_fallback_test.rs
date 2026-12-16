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
use http_body_util::{combinators::BoxBody, BodyExt, Full, StreamBody};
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

/// A provider whose connections are reset: before any response (`mid` false)
/// or after the first chunk of a started answer (`mid` true). A plain thread
/// so the listener outlives every test's runtime; started once per process.
fn reset_server(mid: bool) -> String {
    static URLS: std::sync::OnceLock<(String, String)> = std::sync::OnceLock::new();
    let (pre, mid_url) = URLS.get_or_init(|| {
        let start = |mid: bool| {
            let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
            let url = format!("http://{}", listener.local_addr().unwrap());
            std::thread::spawn(move || {
                for stream in listener.incoming() {
                    let Ok(mut stream) = stream else { continue };
                    std::thread::spawn(move || {
                        use std::io::Write;
                        // Let the request arrive unread: closing a socket with
                        // unread input sends RST, not FIN.
                        std::thread::sleep(std::time::Duration::from_millis(50));
                        if mid {
                            let chunk = "data: {\"choices\":[{\"index\":0,\"delta\":{\"content\":\"{\\\"status\\\":\\\"appro\"},\"finish_reason\":null}]}\n\n";
                            let _ = write!(
                                stream,
                                "HTTP/1.1 200 OK\r\ncontent-type: text/event-stream\r\ntransfer-encoding: chunked\r\n\r\n{:x}\r\n{chunk}\r\n",
                                chunk.len()
                            );
                            let _ = stream.flush();
                            std::thread::sleep(std::time::Duration::from_millis(100));
                        }
                        drop(stream);
                    });
                }
            });
            format!("{url}/v1")
        };
        (start(false), start(true))
    });
    if mid { mid_url.clone() } else { pre.clone() }
}

thread_local! {
    /// The local engine path for routers built on this test's thread
    /// (`tokio::test` runs on one thread): `local` answers, `down` is 503.
    static LOCAL_BASE: std::cell::RefCell<Option<String>> = const { std::cell::RefCell::new(None) };
}

/// Point routers built on this thread at `base` as their local engine.
fn set_local_base(base: Option<String>) {
    LOCAL_BASE.with(|cell| *cell.borrow_mut() = base);
}

/// Only `a_spent_primary_then_a_blip_on_the_member_is_retried` dials `/flaky`.
static FLAKY_FAILED: AtomicBool = AtomicBool::new(false);

/// Synthetic provider fleet: any path containing `/down` fails with 503;
/// everything else returns the approved-review SSE.
struct MockFleet {
    url: String,
    seen: Arc<Mutex<Vec<(String, String, Value)>>>,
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
                                    // Keep the stream open after `text`, sending nothing more.
                                    let mut hold_open = false;
                                    // Sent 300 ms after `text`, once the router has
                                    // committed to the stream on its first output.
                                    let mut later: Option<String> = None;
                                    let bytes = request.collect().await.unwrap().to_bytes();
                                    let body: Value = serde_json::from_slice(&bytes).unwrap_or(Value::Null);
                                    captured.lock().unwrap().push((
                                        path.clone(),
                                        body["model"].as_str().unwrap_or_default().to_string(),
                                        body.clone(),
                                    ));
                                    let started = |model: &Value| {
                                        let chunk = json!({
                                            "id":"fb","model":model,
                                            "choices":[{"index":0,"delta":{"content":"{\"status\":\"appro"},"finish_reason":null}]
                                        });
                                        format!("data: {chunk}\n\n")
                                    };
                                    let error_body = |message: &str, kind: &str| {
                                        json!({"error":{"message":message,"type":kind}}).to_string()
                                    };
                                    let (status, text) = if path.contains("/down") {
                                        (503, "{}".to_string())
                                    } else if path.contains("/http401") {
                                        (401, error_body("Invalid API key provided", "invalid_api_key"))
                                    } else if path.contains("/http403") {
                                        (403, error_body("API key expired or revoked", "permission_error"))
                                    } else if path.contains("/http402") {
                                        (402, error_body("Insufficient credit balance for this request", "billing_error"))
                                    } else if path.contains("/http500") {
                                        (500, error_body("internal server error", "server_error"))
                                    } else if path.contains("/loading") {
                                        (503, error_body("Loading model", "unavailable_error"))
                                    } else if path.contains("/oom") {
                                        (500, error_body("failed to allocate KV cache: out of memory", "server_error"))
                                    } else if path.contains("/midauth") {
                                        let frame = error_body("API key expired", "authentication_error");
                                        later = Some(format!("data: {frame}\n\n"));
                                        (200, started(&body["model"]))
                                    } else if path.contains("/midcredit") {
                                        let frame = error_body("Insufficient credit: add funds to continue", "billing_error");
                                        later = Some(format!("data: {frame}\n\n"));
                                        (200, started(&body["model"]))
                                    } else if path.contains("/midevent") {
                                        // An account error named only by its SSE event.
                                        later = Some("event: error\ndata: {\"message\":\"Insufficient credit\"}\n\n".to_string());
                                        (200, started(&body["model"]))
                                    } else if path.contains("/mid5xx") {
                                        let frame = error_body("upstream overloaded (500)", "server_error");
                                        later = Some(format!("data: {frame}\n\n"));
                                        (200, started(&body["model"]))
                                    } else if path.contains("/midstall") {
                                        // Starts answering, then goes silent for good.
                                        hold_open = true;
                                        (200, started(&body["model"]))
                                    } else if path.contains("/stall") {
                                        // Headers, then not a single byte.
                                        hold_open = true;
                                        (200, String::new())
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
                                    } else if path.contains("/cpuslow") && path.ends_with("/models") {
                                        // The gateway lists its model instantly.
                                        (200, json!({"object":"list","data":[{"id":"cpu-model"}]}).to_string())
                                    } else if path.contains("/cpuslow") {
                                        // An on-demand CPU engine: loads and prefills for
                                        // longer than the whole cloud header budget.
                                        tokio::time::sleep(std::time::Duration::from_secs(14)).await;
                                        // The gateway serves whichever model fits in memory.
                                        (200, approved_sse(&json!("cpu-served-model")))
                                    } else if path.contains("/hang") {
                                        // Never sends headers within any cloud budget.
                                        tokio::time::sleep(std::time::Duration::from_secs(600)).await;
                                        (200, approved_sse(&body["model"]))
                                    } else if path.contains("/midquota") {
                                        // Starts answering, then the account runs out:
                                        // the quota error arrives as a later frame on the 200.
                                        let quota = json!({"error":{"message":"You exceeded your current quota, please check your plan and billing details.","type":"insufficient_quota","code":429}});
                                        // `data:` without the optional space is valid SSE.
                                        later = Some(format!("data:{quota}\n\n"));
                                        (200, started(&body["model"]))
                                    } else if path.contains("/eventerr") {
                                        // A complete approval, then a rate-limit error
                                        // named only by its SSE event, then [DONE].
                                        (200, format!(
                                            "{}event: error\ndata: {}\n\ndata: [DONE]\n\n",
                                            approved_sse(&body["model"]).replace("data: [DONE]\n\n", ""),
                                            json!({"type":"rate_limit_error","message":"Too many requests"})
                                        ))
                                    } else if path.contains("/cutmid") {
                                        // A whole approval, then the connection just ends:
                                        // no finish reason, no [DONE].
                                        let chunk = json!({
                                            "id":"fb","model":body["model"],
                                            "choices":[{"index":0,"delta":{"content":"{\"status\":\"approved\",\"feedback\":\"cut\"}"},"finish_reason":null}]
                                        });
                                        (200, format!("data: {chunk}\n\n"))
                                    } else if path.contains("/rolequota") {
                                        // A role-only opener, then a quota error split
                                        // across two data lines, before any output.
                                        (200, "data: {\"choices\":[{\"delta\":{\"role\":\"assistant\"}}]}\n\ndata: {\"error\":\ndata: {\"message\":\"You exceeded your current quota\",\"code\":429}}\n\n".to_string())
                                    } else if path.contains("/frame429") {
                                        // A rate-limit error frame before any output.
                                        let limited = json!({"error":{"message":"Rate limit reached (429): too many requests"}});
                                        (200, format!(": ping\n\ndata: {limited}\n\n"))
                                    } else if path.contains("/heartbeats") {
                                        // Keep-alives only, then the stream closes.
                                        (200, ": ping\n\n: ping\n\n".to_string())
                                    } else if path.contains("/bare") {
                                        // A role frame and [DONE]: nothing generated.
                                        (200, "data: {\"choices\":[{\"delta\":{\"role\":\"assistant\"}}]}\n\ndata: [DONE]\n\n".to_string())
                                    } else if path.contains("/empty") {
                                        (200, String::new())
                                    } else if path.contains("/redirect") {
                                        // Sends the POST on to a path no route names.
                                        (307, String::new())
                                    } else if path.contains("/slow") {
                                        tokio::time::sleep(std::time::Duration::from_millis(500)).await;
                                        (200, approved_sse(&body["model"]))
                                    } else if path.contains("/revise") {
                                        (200, verdict_sse(&body["model"], "needs_revision", "add a test"))
                                    } else {
                                        (200, approved_sse(&body["model"]))
                                    };
                                    let body: BoxBody<Bytes, Infallible> = if let Some(later) = later {
                                        let first = futures_util::stream::iter([Ok::<_, Infallible>(hyper::body::Frame::data(Bytes::from(text)))]);
                                        let rest = futures_util::stream::once(async move {
                                            tokio::time::sleep(std::time::Duration::from_millis(300)).await;
                                            Ok::<_, Infallible>(hyper::body::Frame::data(Bytes::from(later)))
                                        });
                                        StreamBody::new(futures_util::StreamExt::chain(first, rest)).boxed()
                                    } else if hold_open {
                                        let first = (!text.is_empty())
                                            .then(|| Ok::<_, Infallible>(hyper::body::Frame::data(Bytes::from(text))));
                                        StreamBody::new(
                                            futures_util::StreamExt::chain(futures_util::stream::iter(first), futures_util::stream::pending()),
                                        )
                                        .boxed()
                                    } else {
                                        Full::new(Bytes::from(text)).boxed()
                                    };
                                    let mut response = Response::builder().status(status);
                                    if status == 307 {
                                        response = response.header("location", "/hopped/v1/chat/completions");
                                    }
                                    Ok::<_, Infallible>(response.body(body).unwrap())
                                }
                            });
                            // The router drops a connection it abandons (a
                            // failed-over hop): that is not a fixture failure.
                            if let Err(error) = http1::Builder::new().serve_connection(TokioIo::new(stream), service).await {
                                assert!(error.is_incomplete_message() || error.is_canceled(), "{error}");
                            }
                        });
                    }
                    Some(result) = connections.join_next() => { result.unwrap(); }
                }
            }
        });
        Self { url, seen, task }
    }

    fn calls(&self) -> Vec<(String, String)> {
        self.bodies().into_iter().map(|(path, model, _)| (path, model)).collect()
    }

    /// Every request path the fleet received, chat or not, in order.
    fn all_paths(&self) -> Vec<String> {
        self.seen.lock().unwrap().iter().map(|(path, _, _)| path.clone()).collect()
    }

    /// Every chat dial with the exact JSON body the upstream received.
    fn bodies(&self) -> Vec<(String, String, Value)> {
        self.seen
            .lock()
            .unwrap()
            .iter()
            .filter(|(path, _, _)| path.ends_with("/chat/completions"))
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
    Arc::new(ProviderStore::in_memory_with(fleet_records(url)))
}

fn fleet_records(url: &str) -> Vec<ProviderRecord> {
    vec![
        record("syn", format!("{url}/syn/v1")),
        record("down", format!("{url}/down/v1")),
        record("deep", format!("{url}/deep/v1")),
        record("midquota", format!("{url}/midquota/v1")),
        record("frame429", format!("{url}/frame429/v1")),
        record("heartbeats", format!("{url}/heartbeats/v1")),
        record("empty", format!("{url}/empty/v1")),
        record("cutmid", format!("{url}/cutmid/v1")),
        record("eventerr", format!("{url}/eventerr/v1")),
        record("http401", format!("{url}/http401/v1")),
        record("http403", format!("{url}/http403/v1")),
        record("http402", format!("{url}/http402/v1")),
        record("http500", format!("{url}/http500/v1")),
        record("midauth", format!("{url}/midauth/v1")),
        record("midcredit", format!("{url}/midcredit/v1")),
        record("mid5xx", format!("{url}/mid5xx/v1")),
        record("midevent", format!("{url}/midevent/v1")),
        record("stall", format!("{url}/stall/v1")),
        record("midstall", format!("{url}/midstall/v1")),
        record("hang", format!("{url}/hang/v1")),
        record("reset", reset_server(false)),
        record("midreset", reset_server(true)),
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
        // Healthy Synthetic stand-ins for the operator fault-injection drills
        // (one per test: the drill files are shared by the test process).
        record("injdispatch", format!("{url}/syn/v1")),
        record("injmid", format!("{url}/syn/v1")),
        record("injnone", format!("{url}/syn/v1")),
        record("injscope", format!("{url}/syn/v1")),
        record("injscope2", format!("{url}/syn/v1")),
        record("injpimp", format!("{url}/syn/v1")),
        record("injerr", format!("{url}/frame429/v1")),
        record("injrole", format!("{url}/rolequota/v1")),
        // An on-demand CPU fallback engine (slow first output).
        record_with("cpu", format!("{url}/cpuslow/v1"), true),
    ]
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
            LOCAL_BASE
                .with(|cell| cell.borrow().clone())
                .unwrap_or_else(|| format!("{fleet_url}/local/v1")),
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
        // Stall deadlines in milliseconds so the stall classes run fast.
        std::env::set_var("BRAINROUTER_FIRST_OUTPUT_GRACE_MS", "1500");
        std::env::set_var("BRAINROUTER_REVIEW_FIRST_OUTPUT_MS", "1500");
        std::env::set_var("BRAINROUTER_REVIEW_IDLE_MS", "1500");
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

/// A plain review run on a caller-held health tracker.
async fn run_review_with_health(
    fleet_url: &str,
    review_selector: &str,
    config: ReviewConfig,
    health: Arc<HealthTracker>,
) -> (brainrouter::review::RequestReviewResult, Arc<SessionManager>) {
    let (_dir, cwd) = Dir::new();
    let cards = Arc::new(RoleCardStore::memory(Default::default()));
    cards.set_assignment(GLOBAL_SCOPE, Role::Review, review_selector).unwrap();
    let sessions = Arc::new(SessionManager::new());
    let router = router_with(fleet_url, cards.clone(), health);
    let service = Arc::new(ReviewService::new(
        router,
        sessions.clone(),
        cards,
        config,
        Default::default(),
        fleet(fleet_url),
        "default-local".to_string(),
    ));
    let result = tokio::time::timeout(
        std::time::Duration::from_secs(30),
        service.start_review("fb-test".into(), "fallback selector coverage".into(), None, vec![], cwd.to_str().unwrap().into()),
    )
    .await
    .expect("review finishes")
    .unwrap();
    (result, sessions)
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

fn drill_file(provider: &str) -> std::path::PathBuf {
    let dir = std::path::PathBuf::from(std::env::var_os("XDG_CONFIG_HOME").expect("isolated")).join("brainrouter");
    std::fs::create_dir_all(&dir).unwrap();
    dir.join(format!("inject-429-{provider}"))
}

async fn drill_review(provider: &str) -> (brainrouter::review::RequestReviewResult, String, Vec<(String, String)>) {
    let fleet = MockFleet::start().await;
    let (result, sessions) = run_review(
        &fleet.url,
        &format!("cloud/{provider}/reviewer"),
        config_with_chain(&["cloud/deep/model-b"]),
        false,
        None,
    )
    .await;
    let provenance = sessions.get_session(&result.session_id).unwrap().review_model.unwrap_or_default();
    (result, provenance, fleet.calls())
}

/// Operator drill: `inject-429-<provider>` holding 1 fails the next request
/// to that provider with a 429 before it is sent; the review completes on
/// the next chain member, records it, and the drill file is consumed.
#[tokio::test]
async fn an_injected_429_fails_over_and_is_consumed() {
    isolate_user_state();
    let file = drill_file("injdispatch");
    std::fs::write(&file, "1\n").unwrap();
    let (result, provenance, calls) = drill_review("injdispatch").await;
    assert_eq!(result.status, ReviewStatus::Approved, "{:?}", result.feedback);
    assert_eq!(calls, vec![("/deep/v1/chat/completions".to_string(), "model-b".into())], "the injected hop is never sent");
    assert!(provenance.contains("fell back to cloud/deep/model-b"), "{provenance}");
    assert!(!file.exists(), "the drill count is consumed");
}

/// `1 mid`: the request reaches the provider, then a 429 quota frame arrives
/// mid-stream; the review still completes on the next chain member.
#[tokio::test]
async fn an_injected_mid_stream_429_fails_over() {
    isolate_user_state();
    let file = drill_file("injmid");
    std::fs::write(&file, "1 mid\n").unwrap();
    let (result, provenance, calls) = drill_review("injmid").await;
    assert_eq!(result.status, ReviewStatus::Approved, "{:?}", result.feedback);
    assert_eq!(calls[0], ("/syn/v1/chat/completions".to_string(), "reviewer".into()), "{calls:?}");
    assert_eq!(calls.last().unwrap(), &("/deep/v1/chat/completions".to_string(), "model-b".into()), "{calls:?}");
    assert!(provenance.contains("fell back to cloud/deep/model-b"), "{provenance}");
    assert!(!file.exists());
}

/// `task=<id>`: only the named review's request spends the drill. Seat
/// chat and another review to the same provider pass through untouched;
/// the target review then fails over mid-stream and records the hop.
#[tokio::test]
async fn a_scoped_drill_hits_only_the_named_review() {
    isolate_user_state();
    let file = drill_file("injscope");
    std::fs::write(&file, "1 mid task=other-task\n").unwrap();
    let (result, provenance, calls) = drill_review("injscope").await;
    assert_eq!(result.status, ReviewStatus::Approved, "{:?}", result.feedback);
    assert_eq!(calls, vec![("/syn/v1/chat/completions".to_string(), "reviewer".into())], "another review is untouched");
    assert!(!provenance.contains("fell back"), "{provenance}");
    assert_eq!(std::fs::read_to_string(&file).unwrap(), "1 mid task=other-task\n", "nothing spent");

    let fleet = MockFleet::start().await;
    let router = proxy_router(&fleet, format!("{}/down/v1", fleet.url), &["cloud/deep/model-b"], false, Arc::new(HealthTracker::new()));
    for drill in ["1 mid review\n", "1\n", "1 mid\n"] {
        std::fs::write(&file, drill).unwrap();
        let (_, info) = proxy_chat(&router, "cloud/injscope/model-a").await.expect("seat chat serves");
        assert_eq!(info.model_key, "model-a", "seat chat is never drilled ({drill:?})");
        assert_eq!(std::fs::read_to_string(&file).unwrap(), drill, "seat chat spends nothing");
    }

    std::fs::write(&file, "1 mid task=fb-test\n").unwrap();
    let (result, provenance, calls) = drill_review("injscope").await;
    assert_eq!(result.status, ReviewStatus::Approved, "{:?}", result.feedback);
    assert_eq!(calls.last().unwrap(), &("/deep/v1/chat/completions".to_string(), "model-b".into()), "{calls:?}");
    assert!(provenance.contains("fell back to cloud/deep/model-b"), "{provenance}");
    assert!(!file.exists(), "the named review spent the drill");
}

/// A scoped drill leaves shared health alone: the drilled provider stays
/// usable for seat chat right after the drilled review failed over.
#[tokio::test]
async fn a_scoped_drill_does_not_cool_down_the_provider() {
    isolate_user_state();
    let file = drill_file("injscope2");
    std::fs::write(&file, "1 mid task=fb-test\n").unwrap();
    let health = Arc::new(HealthTracker::new());
    let fleet = MockFleet::start().await;
    let (result, sessions) = run_review_with_health(&fleet.url, "cloud/injscope2/reviewer", config_with_chain(&["cloud/deep/model-b"]), Arc::clone(&health)).await;
    assert_eq!(result.status, ReviewStatus::Approved, "{:?}", result.feedback);
    let provenance = sessions.get_session(&result.session_id).unwrap().review_model.unwrap_or_default();
    assert!(provenance.contains("fell back to cloud/deep/model-b"), "{provenance}");
    assert!(health.is_healthy("injscope2"), "the drill never reaches shared health: {}", health.state("injscope2"));
}

/// A real upstream error ahead of the drill point (after a keep-alive) is
/// passed through untouched: it drives the failover and no count is spent.
#[tokio::test]
async fn a_mid_stream_drill_never_masks_a_real_error_frame() {
    isolate_user_state();
    let file = drill_file("injerr");
    std::fs::write(&file, "1 mid\n").unwrap();
    let (result, provenance, calls) = drill_review("injerr").await;
    assert_eq!(result.status, ReviewStatus::Approved, "{:?}", result.feedback);
    assert_eq!(calls.last().unwrap(), &("/deep/v1/chat/completions".to_string(), "model-b".into()), "{calls:?}");
    assert!(provenance.contains("fell back to cloud/deep/model-b"), "{provenance}");
    assert_eq!(std::fs::read_to_string(&file).unwrap(), "1 mid\n", "the real error spent nothing");

    // A role-only opener is not output: the real (multi-line) error after it
    // still wins.
    let file = drill_file("injrole");
    std::fs::write(&file, "1 mid\n").unwrap();
    let (result, provenance, calls) = drill_review("injrole").await;
    assert_eq!(result.status, ReviewStatus::Approved, "{:?}", result.feedback);
    assert_eq!(calls.last().unwrap(), &("/deep/v1/chat/completions".to_string(), "model-b".into()), "{calls:?}");
    assert!(provenance.contains("fell back to cloud/deep/model-b"), "{provenance}");
    assert_eq!(std::fs::read_to_string(&file).unwrap(), "1 mid\n", "the real error spent nothing");
}

/// No drill file: traffic is unchanged; the primary serves, no fallback.
#[tokio::test]
async fn without_a_drill_file_traffic_is_unchanged() {
    isolate_user_state();
    assert!(!drill_file("injnone").exists());
    let (result, provenance, calls) = drill_review("injnone").await;
    assert_eq!(result.status, ReviewStatus::Approved, "{:?}", result.feedback);
    assert_eq!(calls, vec![("/syn/v1/chat/completions".to_string(), "reviewer".into())]);
    assert!(!provenance.contains("fell back"), "{provenance}");
}

/// Synthetic -> DeepInfra -> CPU for reviews: with both clouds refusing
/// (quota, credit), the review completes on the slow on-demand CPU engine
/// at the end of the chain and records the hop that served it.
#[tokio::test]
async fn spent_clouds_review_completes_on_the_slow_cpu_engine() {
    isolate_user_state();
    let fleet = MockFleet::start().await;
    let (result, sessions) = run_review(
        &fleet.url,
        "cloud/limited/spent-reviewer",
        config_with_chain(&["cloud/http402/model-b", "cloud/cpu/cpu-model"]),
        false,
        None,
    )
    .await;
    assert_eq!(result.status, ReviewStatus::Approved, "{:?}", result.feedback);
    assert!(
        fleet.calls().iter().any(|(path, model)| path == "/cpuslow/v1/chat/completions" && model == "cpu-model"),
        "{:?}",
        fleet.calls()
    );
    let provenance = sessions
        .get_session(&result.session_id)
        .unwrap()
        .review_model
        .expect("review_model recorded");
    assert!(provenance.contains("fell back to cloud/http402/model-b, then cloud/cpu/cpu-model"), "{provenance}");
    assert!(provenance.contains("cpu-served-model"), "the model that answered is recorded: {provenance}");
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

/// An unavailable primary (503) is an outage: the review walks the chain and
/// completes on the next model, which the session records.
#[tokio::test]
async fn dead_primary_walks_the_chain_and_completes() {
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
    assert_eq!(result.status, ReviewStatus::Approved, "{:?}", result.feedback);
    assert_eq!(
        fleet.calls(),
        [
            ("/down/v1/chat/completions".to_string(), "dead-reviewer".to_string()),
            ("/deep/v1/chat/completions".to_string(), "model-b".to_string()),
        ]
    );
    let provenance = sessions.get_session(&result.session_id).unwrap().review_model.unwrap();
    assert!(provenance.contains("fell back to cloud/deep/model-b"), "{provenance}");
}

/// The headline failover case: the reviewer runs out of quota in the middle
/// of its answer. The review still completes on the next model, promptly,
/// and the session names the model that actually served it.
#[tokio::test]
async fn quota_exhausted_mid_stream_completes_on_the_next_model() {
    isolate_user_state();
    let fleet = MockFleet::start().await;
    let started = std::time::Instant::now();
    let (result, sessions) = run_review(
        &fleet.url,
        "cloud/midquota/primary-reviewer",
        config_with_chain(&["cloud/deep/model-b"]),
        false,
        None,
    )
    .await;
    assert!(started.elapsed() < std::time::Duration::from_secs(10), "no stall: {:?}", started.elapsed());
    assert_eq!(result.status, ReviewStatus::Approved, "{:?}", result.feedback);
    assert_eq!(
        fleet.calls(),
        [
            ("/midquota/v1/chat/completions".to_string(), "primary-reviewer".to_string()),
            ("/deep/v1/chat/completions".to_string(), "model-b".to_string()),
        ],
        "the exhausted primary is not redialed"
    );
    let provenance = sessions.get_session(&result.session_id).unwrap().review_model.unwrap();
    assert!(
        provenance.contains("fell back to cloud/deep/model-b"),
        "the served model is recorded: {provenance}"
    );
}

/// A reviewer that ran out of quota is not redialed by the review's retry:
/// with nothing to fall back to, the review ends at once instead of paying
/// for the same refusal again.
#[tokio::test]
async fn an_exhausted_reviewer_is_not_redialed_on_retry() {
    isolate_user_state();
    let fleet = MockFleet::start().await;
    let config = ReviewConfig { max_iterations: 3, ..config_with_chain(&[]) };
    let (_result, _) = run_review(&fleet.url, "cloud/midquota/only-reviewer", config, true, None).await;
    assert_eq!(fleet.calls().len(), 1, "{:?}", fleet.calls());
}

/// A 200 whose first real frame is a rate-limit error, a stream that only
/// ever sends keep-alives or nothing, or one cut off before it finished, is an
/// unavailable reviewer too.
#[tokio::test]
async fn unusable_first_streams_fail_over_to_the_next_model() {
    isolate_user_state();
    for primary in ["frame429", "heartbeats", "empty", "cutmid", "eventerr"] {
        let fleet = MockFleet::start().await;
        let started = std::time::Instant::now();
        let (result, sessions) = run_review(
            &fleet.url,
            &format!("cloud/{primary}/model-a"),
            config_with_chain(&["cloud/deep/model-b"]),
            false,
            None,
        )
        .await;
        assert!(started.elapsed() < std::time::Duration::from_secs(10), "{primary}: {:?}", started.elapsed());
        assert_eq!(result.status, ReviewStatus::Approved, "{primary}: {:?}", result.feedback);
        assert_eq!(
            fleet.calls().last().cloned(),
            Some(("/deep/v1/chat/completions".to_string(), "model-b".to_string())),
            "{primary}"
        );
        let provenance = sessions.get_session(&result.session_id).unwrap().review_model.unwrap();
        assert!(provenance.contains("fell back to cloud/deep/model-b"), "{primary}: {provenance}");
    }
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
/// The retry skips the primary it already knows is out of quota.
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
    assert_eq!(models, ["spent-reviewer", "model-f", "model-f"]);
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
    let policy = brainrouter::config::CloudChatConfig { fallback_chain: Vec::new(), local_fallback: false, ..Default::default() };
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
    let policy = brainrouter::config::CloudChatConfig { fallback_chain: Vec::new(), local_fallback: false, ..Default::default() };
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
    let policy = brainrouter::config::CloudChatConfig { fallback_chain: Vec::new(), local_fallback: false, ..Default::default() };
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
    let policy = brainrouter::config::CloudChatConfig { fallback_chain: Vec::new(), local_fallback: false, ..Default::default() };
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
    let policy = brainrouter::config::CloudChatConfig { fallback_chain: Vec::new(), local_fallback: false, ..Default::default() };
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
    let policy = brainrouter::config::CloudChatConfig { fallback_chain: Vec::new(), local_fallback: false, ..Default::default() };
    let (result, calls) =
        cloud_chat(Some(policy), &["cloud/synthetic/auto", "cloud/deep/deepseek-v4"]).await;
    let (_, info) = result.expect("the second member serves the chat");
    assert_eq!(info.provider.as_deref(), Some("deep"));
    let paths: Vec<&str> = calls.iter().map(|(path, _)| path.as_str()).collect();
    assert_eq!(paths, vec!["/limited/v1/chat/completions", "/deep/v1/chat/completions"]);
}

#[tokio::test]
async fn with_local_fallback_on_the_local_hop_comes_only_after_the_whole_cloud_chain() {
    let policy = brainrouter::config::CloudChatConfig { fallback_chain: Vec::new(), local_fallback: true, ..Default::default() };
    let (result, calls) = cloud_chat(Some(policy), &["cloud/down/deepseek-v4"]).await;
    let (_, info) = result.expect("the local hop serves the chat");
    assert_eq!(info.effective_provider.as_deref(), Some("llama-swap"));
    let providers: Vec<&str> = info.failed_attempts.iter().map(|f| f.provider.as_str()).collect();
    assert_eq!(providers, vec!["synthetic", "down"]);
    let paths: Vec<&str> = calls.iter().map(|(path, _)| path.as_str()).collect();
    assert_eq!(paths[..2], ["/limited/v1/chat/completions", "/down/v1/chat/completions"]);
    assert!(paths[2].starts_with("/local"), "{paths:?}");
}


// ---------------------------------------------------------------------------
// Seamless failover: one case per error class, before the first token and
// mid-stream. Each must complete on the next model and record who served it.
// ---------------------------------------------------------------------------

/// (error class, primary provider path, where it fails)
const ERROR_CLASSES: [(&str, &str, &str); 17] = [
    ("quota", "limited", "before first token (429)"),
    ("quota", "frame429", "before first token (error frame)"),
    ("quota", "midquota", "mid-stream (quota frame)"),
    ("auth", "http401", "before first token (401)"),
    ("auth", "http403", "before first token (403 expired/revoked key)"),
    ("auth", "midauth", "mid-stream (auth error frame)"),
    ("credit", "http402", "before first token (402)"),
    ("credit", "midcredit", "mid-stream (insufficient credit frame)"),
    ("5xx", "http500", "before first token (500)"),
    ("5xx", "down", "before first token (503)"),
    ("5xx", "mid5xx", "mid-stream (5xx error frame)"),
    ("timeout", "hang", "before first token (no headers)"),
    ("stall", "stall", "before first token (headers, no bytes)"),
    ("stall", "midstall", "mid-stream (output, then silence)"),
    ("reset", "reset", "before first token (connection reset)"),
    ("reset", "midreset", "mid-stream (connection reset)"),
    ("reset", "cutmid", "mid-stream (stream ends without [DONE])"),
];

#[tokio::test]
async fn every_error_class_fails_over_before_and_mid_stream() {
    isolate_user_state();
    let mut failures = Vec::new();
    for (class, primary, when) in ERROR_CLASSES {
        let fleet = MockFleet::start().await;
        let started = std::time::Instant::now();
        let (result, sessions) = run_review(
            &fleet.url,
            &format!("cloud/{primary}/model-a"),
            config_with_chain(&["cloud/deep/model-b"]),
            true,
            None,
        )
        .await;
        let elapsed = started.elapsed();
        let provenance = sessions
            .get_session(&result.session_id)
            .and_then(|s| s.review_model)
            .unwrap_or_default();
        let ok = result.status == ReviewStatus::Approved
            && provenance.contains("fell back to cloud/deep/model-b")
            && elapsed < std::time::Duration::from_secs(15);
        eprintln!(
            "{} {class:<8} {when:<48} served={provenance} in {:.1}s",
            if ok { "PASS" } else { "FAIL" },
            elapsed.as_secs_f64()
        );
        if !ok {
            failures.push(format!("{class}/{primary}: {:?} {provenance} {elapsed:?} {:?}", result.status, result.feedback));
        }
    }
    assert!(failures.is_empty(), "{failures:#?}");
}

/// Failover chains: every failing model hands the review to the next one
/// until a model answers.
#[tokio::test]
async fn failover_chains_through_every_failing_model() {
    isolate_user_state();
    let fleet = MockFleet::start().await;
    let started = std::time::Instant::now();
    let (result, sessions) = run_review(
        &fleet.url,
        "cloud/http401/model-a",
        config_with_chain(&[
            "cloud/http402/model-b",
            "cloud/midcredit/model-c",
            "cloud/stall/model-d",
            "cloud/reset/model-e",
            "cloud/deep/model-f",
        ]),
        true,
        None,
    )
    .await;
    assert_eq!(result.status, ReviewStatus::Approved, "{:?}", result.feedback);
    assert!(started.elapsed() < std::time::Duration::from_secs(20), "{:?}", started.elapsed());
    let provenance = sessions.get_session(&result.session_id).unwrap().review_model.unwrap();
    assert!(
        provenance.contains(
            "fell back to cloud/http402/model-b, then cloud/midcredit/model-c, then cloud/stall/model-d, then cloud/reset/model-e, then cloud/deep/model-f"
        ),
        "{provenance}"
    );
}

/// A local reviewer that is down, still loading, out of memory, or refusing
/// connections hands the review to the cloud chain.
#[tokio::test]
async fn a_failing_local_reviewer_fails_over_to_the_cloud() {
    isolate_user_state();
    for (what, path) in [("down", "down"), ("loading", "loading"), ("out of memory", "oom"), ("refused", "")] {
        let fleet = MockFleet::start().await;
        set_local_base(Some(if path.is_empty() {
            "http://127.0.0.1:9/v1".to_string()
        } else {
            format!("{}/{path}/v1", fleet.url)
        }));
        let (result, sessions) = run_review(
            &fleet.url,
            "local",
            config_with_chain(&["cloud/deep/model-b"]),
            true,
            None,
        )
        .await;
        set_local_base(None);
        assert_eq!(result.status, ReviewStatus::Approved, "{what}: {:?}", result.feedback);
        let provenance = sessions.get_session(&result.session_id).unwrap().review_model.unwrap();
        assert!(provenance.contains("fell back to cloud/deep/model-b"), "{what}: {provenance}");
    }
}

/// When every cloud reviewer fails, the local engine takes the review.
#[tokio::test]
async fn a_spent_cloud_chain_completes_on_local_inference() {
    isolate_user_state();
    let fleet = MockFleet::start().await;
    let config = ReviewConfig {
        allow_local_fallback: true,
        ..config_with_chain(&["cloud/midcredit/model-b", "cloud/http403/model-c"])
    };
    let (result, sessions) = run_review(&fleet.url, "cloud/http402/model-a", config, true, None).await;
    assert_eq!(result.status, ReviewStatus::Approved, "{:?}", result.feedback);
    let provenance = sessions.get_session(&result.session_id).unwrap().review_model.unwrap();
    assert!(provenance.contains("then local)") && provenance.contains("llama-swap (default-local)"), "{provenance}");
    assert!(fleet.calls().iter().any(|(path, _)| path.starts_with("/local/")), "{:?}", fleet.calls());
}

/// With every target exhausted the review ends promptly with a clear error
/// naming each failure, never a hang.
#[tokio::test]
async fn every_target_exhausted_fails_fast_with_a_clear_error() {
    isolate_user_state();
    let fleet = MockFleet::start().await;
    set_local_base(Some(format!("{}/down/v1", fleet.url)));
    let config = ReviewConfig {
        allow_local_fallback: true,
        ..config_with_chain(&["cloud/http402/model-b", "cloud/stall/model-c"])
    };
    let started = std::time::Instant::now();
    let (result, sessions) = run_review(&fleet.url, "cloud/http401/model-a", config, true, None).await;
    set_local_base(None);
    assert!(started.elapsed() < std::time::Duration::from_secs(30), "{:?}", started.elapsed());
    let session = sessions.get_session(&result.session_id).unwrap();
    assert_eq!(session.escalation_reason.map(|r| format!("{r:?}")).as_deref(), Some("LlmError"));
    let history = session.llm_feedback.unwrap_or_default();
    for hop in ["cloud/http402/model-b", "cloud/stall/model-c", "local"] {
        assert!(history.contains(hop), "the error names {hop}: {history}");
    }
}

/// Build a router for proxy-chat failover tests: cloud chat chain `chain`,
/// local engine at `local_base`, cloud-to-local per `local_fallback`.
fn proxy_router(
    mock: &MockFleet,
    local_base: String,
    chain: &[&str],
    local_fallback: bool,
    health: Arc<HealthTracker>,
) -> Router {
    set_local_base(Some(local_base));
    let mut router = build_router(&mock.url, Arc::new(RoleCardStore::memory(Default::default())), health, fleet(&mock.url));
    set_local_base(None);
    router.install_cloud_chat(brainrouter::config::CloudChatConfig {
        fallback_chain: chain.iter().map(|sel| sel.to_string()).collect(),
        local_fallback,
        ..Default::default()
    });
    router
}

async fn proxy_chat(
    router: &Router,
    model: &str,
) -> anyhow::Result<(brainrouter::provider::ProviderResponse, brainrouter::router::RouteInfo)> {
    let request: brainrouter::types::ChatCompletionRequest = serde_json::from_value(json!({
        "model": model,
        "stream": true,
        "messages": [{"role": "user", "content": "hi"}]
    }))
    .unwrap();
    router.route_tagged_role(request, None, String::new(), "test".into(), "main").await
}

/// Local inference as the primary: its own failures before output (down,
/// loading, out of memory, refused) fail over to the cloud chain, and the
/// route names the cloud model that served.
#[tokio::test]
async fn a_failing_local_chat_fails_over_to_the_cloud() {
    isolate_user_state();
    for (what, path) in [
        ("down", "down"),
        ("loading", "loading"),
        ("out of memory", "oom"),
        ("refused", ""),
        ("error frame after headers", "frame429"),
        ("closed before output", "empty"),
    ] {
        let fleet = MockFleet::start().await;
        let base = if path.is_empty() { "http://127.0.0.1:9/v1".to_string() } else { format!("{}/{path}/v1", fleet.url) };
        let router = proxy_router(&fleet, base, &["cloud/deep/model-b"], false, Arc::new(HealthTracker::new()));
        let (_, info) = proxy_chat(&router, "local").await.unwrap_or_else(|e| panic!("{what}: {e:#}"));
        assert_eq!(info.model_key, "model-b", "{what}");
        assert_eq!(info.effective_provider.as_deref(), Some("deep"), "{what}");
        assert_eq!(info.failed_attempts[0].provider, "llama-swap", "{what}");
    }
}

/// Cloud chat whose whole chain fails runs on local inference when
/// `cloud.local_fallback` allows it; with local down too, it fails fast.
#[tokio::test]
async fn a_spent_cloud_chat_runs_locally_and_fails_fast_when_nothing_is_left() {
    isolate_user_state();
    let fleet = MockFleet::start().await;
    let router = proxy_router(
        &fleet,
        format!("{}/local/v1", fleet.url),
        &["cloud/http401/model-b", "cloud/http403/model-c"],
        true,
        Arc::new(HealthTracker::new()),
    );
    let (_, info) = proxy_chat(&router, "cloud/http402/model-a").await.expect("local serves");
    assert_eq!(info.effective_provider.as_deref(), Some("llama-swap"));
    assert_eq!(info.model_key, "default-local");

    let router = proxy_router(
        &fleet,
        format!("{}/down/v1", fleet.url),
        &["cloud/http401/model-b", "cloud/stall/model-c"],
        true,
        Arc::new(HealthTracker::new()),
    );
    let started = std::time::Instant::now();
    let error = proxy_chat(&router, "cloud/http402/model-a").await.err().expect("nothing left");
    assert!(started.elapsed() < std::time::Duration::from_secs(20), "{:?}", started.elapsed());
    assert!(!format!("{error:#}").is_empty());
}

/// A provider that answered "no credit" or "bad key" is cooled down: the next
/// request skips it instead of paying for the same refusal.
#[tokio::test]
async fn an_account_fault_cools_the_provider_down() {
    isolate_user_state();
    for (provider, model) in [("http402", "cloud/http402/model-a"), ("http401", "cloud/http401/model-a")] {
        let fleet = MockFleet::start().await;
        let health = Arc::new(HealthTracker::new());
        let router = proxy_router(&fleet, format!("{}/down/v1", fleet.url), &["cloud/deep/model-b"], false, Arc::clone(&health));
        for _ in 0..2 {
            let (_, info) = proxy_chat(&router, model).await.expect("the chain serves");
            assert_eq!(info.model_key, "model-b");
        }
        assert_eq!(health.state(provider), "open", "{provider}");
        let dials = fleet.calls().iter().filter(|(path, _)| path.contains(provider)).count();
        assert_eq!(dials, 1, "{provider} is dialed once, then skipped: {:?}", fleet.calls());
    }
}

/// Synthetic -> DeepInfra -> CPU: with both clouds refusing (quota, credit),
/// cloud chat completes on the slow on-demand CPU engine at the end of the
/// chain, past the cloud header budget, and records the model it served.
#[tokio::test]
async fn spent_clouds_complete_on_the_slow_cpu_engine() {
    isolate_user_state();
    let mock = MockFleet::start().await;
    let router = proxy_router(
        &mock,
        format!("{}/down/v1", mock.url),
        &["cloud/http402/model-b", "cloud/cpu/cpu-model"],
        false,
        Arc::new(HealthTracker::new()),
    );
    let started = std::time::Instant::now();
    let (_, info) = proxy_chat(&router, "cloud/limited/model-a").await.expect("the CPU engine serves");
    assert!(started.elapsed() >= std::time::Duration::from_secs(14), "{:?}", started.elapsed());
    assert_eq!(info.model_key, "cpu-served-model", "the model that answered is recorded");
    assert!(info.display().contains("cpu"), "{}", info.display());
    assert!(mock.calls().iter().any(|(path, _)| path.starts_with("/cpuslow/")), "{:?}", mock.calls());
}

/// A configured stand-in that no longer resolves does not block the healthy
/// one after it.
#[tokio::test]
async fn an_unresolvable_first_stand_in_does_not_block_the_next() {
    isolate_user_state();
    let fleet = MockFleet::start().await;
    let router = proxy_router(
        &fleet,
        format!("{}/down/v1", fleet.url),
        &["cloud/nosuchprovider/model-x", "cloud/deep/model-b"],
        false,
        Arc::new(HealthTracker::new()),
    );
    let (_, info) = proxy_chat(&router, "local").await.expect("the second stand-in serves");
    assert_eq!(info.model_key, "model-b");
}

/// A chat that already streamed output is not replayed when the account
/// runs out mid-answer, but the provider is cooled down for the next request.
#[tokio::test]
async fn a_mid_stream_account_fault_in_chat_cools_the_provider_down() {
    isolate_user_state();
    for provider in ["midcredit", "midevent"] {
        let fleet = MockFleet::start().await;
        let health = Arc::new(HealthTracker::new());
        let router = proxy_router(&fleet, format!("{}/down/v1", fleet.url), &["cloud/deep/model-b"], false, Arc::clone(&health));
        let model = format!("cloud/{provider}/model-a");
        let (response, info) = proxy_chat(&router, &model).await.expect("committed on output");
        assert_eq!(info.effective_provider.as_deref(), Some(provider));
        let brainrouter::provider::ProviderResponse::Stream(mut stream) = response;
        while let Some(_chunk) = futures_util::StreamExt::next(&mut stream).await {}
        drop(stream);
        assert_eq!(health.state(provider), "open", "{provider}");
        let (_, info) = proxy_chat(&router, &model).await.expect("the chain serves");
        assert_eq!(info.model_key, "model-b", "{provider}");
    }
}

/// An auto-routed chat that lands on a failing local engine reaches the
/// cloud chain too.
#[tokio::test]
async fn an_auto_routed_local_failure_fails_over_to_the_cloud() {
    isolate_user_state();
    let fleet = MockFleet::start().await;
    let router = proxy_router(&fleet, format!("{}/down/v1", fleet.url), &["cloud/deep/model-b"], false, Arc::new(HealthTracker::new()));
    let (_, info) = proxy_chat(&router, "auto").await.expect("the cloud stand-in serves");
    assert_eq!(info.model_key, "model-b");
    assert_eq!(info.failed_attempts[0].provider, "llama-swap", "local was tried first: {:?}", info.failed_attempts.iter().map(|f| &f.provider).collect::<Vec<_>>());
}

/// When every cloud hop and the local fallback fail, the error names the
/// local failure's cause, not just that it was tried.
#[tokio::test]
async fn exhaustion_error_names_the_local_cause() {
    isolate_user_state();
    let fleet = MockFleet::start().await;
    let router = proxy_router(&fleet, format!("{}/oom/v1", fleet.url), &["cloud/http401/model-b"], true, Arc::new(HealthTracker::new()));
    let error = proxy_chat(&router, "cloud/http402/model-a").await.err().expect("every target failed");
    let text = format!("{error:#}");
    assert!(text.contains("every target failed"), "{text}");
    assert!(text.contains("local fallback (") && text.contains("out of memory"), "{text}");
}

/// The last target, a local engine that answers 200 and closes without
/// output, is exhaustion: an error, not an empty success.
#[tokio::test]
async fn an_empty_terminal_local_hop_is_an_error() {
    isolate_user_state();
    let fleet = MockFleet::start().await;
    let router = proxy_router(&fleet, format!("{}/empty/v1", fleet.url), &["cloud/http401/model-b"], true, Arc::new(HealthTracker::new()));
    let error = proxy_chat(&router, "cloud/http402/model-a").await.err().expect("every target failed");
    assert!(format!("{error:#}").contains("every target failed"), "{error:#}");
}

/// A local-only (privacy) policy never sends a failing local request to a
/// cloud stand-in: the local error surfaces instead.
#[tokio::test]
async fn a_local_only_policy_never_fails_over_to_the_cloud() {
    isolate_user_state();
    let mock = MockFleet::start().await;
    let cards = Arc::new(RoleCardStore::memory(Default::default()));
    cards
        .set_policy(GLOBAL_SCOPE, brainrouter::roles::Privacy::LocalOnly, brainrouter::roles::Quality::Balanced)
        .unwrap();
    set_local_base(Some(format!("{}/down/v1", mock.url)));
    let mut router = build_router(&mock.url, cards, Arc::new(HealthTracker::new()), fleet(&mock.url));
    set_local_base(None);
    router.install_cloud_chat(brainrouter::config::CloudChatConfig {
        fallback_chain: vec!["cloud/deep/model-b".into()],
        local_fallback: false,
        ..Default::default()
    });
    for model in ["local", "known-local"] {
        assert!(proxy_chat(&router, model).await.is_err(), "{model}");
    }
    assert!(
        !mock.calls().iter().any(|(path, _)| path.starts_with("/deep/")),
        "no cloud dial: {:?}",
        mock.calls()
    );
}

/// With no stand-in, a local engine that answers 200 and closes without
/// output is an error, not an empty success.
#[tokio::test]
async fn an_empty_local_stream_without_a_stand_in_is_an_error() {
    isolate_user_state();
    let fleet = MockFleet::start().await;
    let router = proxy_router(&fleet, format!("{}/empty/v1", fleet.url), &[], false, Arc::new(HealthTracker::new()));
    let (response, _) = proxy_chat(&router, "local").await.expect("routed");
    let brainrouter::provider::ProviderResponse::Stream(mut stream) = response;
    let mut body = Vec::new();
    while let Some(item) = futures_util::StreamExt::next(&mut stream).await {
        body.extend_from_slice(&item.expect("the body ends cleanly"));
    }
    let body = String::from_utf8_lossy(&body);
    assert!(body.contains(r#""message":"local engine produced no output""#), "{body}");
    // A healthy local engine still serves.
    let router = proxy_router(&fleet, format!("{}/local/v1", fleet.url), &[], false, Arc::new(HealthTracker::new()));
    let (_, info) = proxy_chat(&router, "local").await.expect("local serves");
    assert_eq!(info.model_key, "default-local");
}

/// Without a stand-in, a local stream of only a role frame and `[DONE]`
/// ends with an error in place of `[DONE]`.
#[tokio::test]
async fn a_done_without_output_is_replaced_by_an_error() {
    isolate_user_state();
    let fleet = MockFleet::start().await;
    let router = proxy_router(&fleet, format!("{}/bare/v1", fleet.url), &[], false, Arc::new(HealthTracker::new()));
    let (response, _) = proxy_chat(&router, "local").await.expect("routed");
    let brainrouter::provider::ProviderResponse::Stream(mut stream) = response;
    let mut body = Vec::new();
    while let Some(item) = futures_util::StreamExt::next(&mut stream).await {
        body.extend_from_slice(&item.expect("the body ends cleanly"));
    }
    let body = String::from_utf8_lossy(&body);
    assert!(body.contains("local engine produced no output"), "{body}");
    assert!(!body.contains("[DONE]"), "the error replaces [DONE]: {body}");
}


// ── Explicit opt-in triage route (`cloud/triage` -> cloud.triage_model) ─────

fn triage_policy() -> brainrouter::config::CloudChatConfig {
    brainrouter::config::CloudChatConfig {
        fallback_chain: vec!["cloud/deep/model-b".into()],
        local_fallback: false,
        triage_model: Some("cloud/deep/triage-model".into()),
        ..Default::default()
    }
}

async fn chat_as(router: &Router, model: &str, role: &str) -> anyhow::Result<brainrouter::router::RouteInfo> {
    let request: brainrouter::types::ChatCompletionRequest = serde_json::from_value(json!({
        "model": model, "stream": true, "messages": [{"role": "user", "content": "hi"}]
    }))
    .unwrap();
    router.route_tagged_role(request, None, String::new(), "test".into(), role).await.map(|(_, info)| info)
}

/// `cloud/triage` serves only callers that name it, on the configured
/// triage model; nothing else routes there.
#[tokio::test]
async fn the_triage_route_is_explicit_opt_in_only() {
    isolate_user_state();
    let fleet = MockFleet::start().await;
    let mut router = proxy_router(&fleet, format!("{}/down/v1", fleet.url), &[], false, Arc::new(HealthTracker::new()));
    router.install_cloud_chat(triage_policy());
    let info = chat_as(&router, "cloud/triage", "main").await.expect("triage serves");
    assert_eq!(info.model_key, "triage-model");
    assert_eq!(fleet.calls(), vec![("/deep/v1/chat/completions".to_string(), "triage-model".into())]);
    // A plain cloud chat never lands on it.
    let info = chat_as(&router, "cloud/syn/model-a", "main").await.expect("cloud chat serves");
    assert_eq!(info.model_key, "model-a");
    // The LAN expose preview sees the model it will dial; a review sees none.
    let request: brainrouter::types::ChatCompletionRequest = serde_json::from_value(json!({
        "model": "cloud/triage", "messages": [{"role": "user", "content": "hi"}]
    }))
    .unwrap();
    assert!(router.expose_candidates(&request, "main", "").await.contains(&"triage-model".to_string()));
    assert!(router.expose_candidates(&request, "review", "").await.is_empty());
    // A missing or disabled triage provider: refused, never reinterpreted.
    let mut missing = proxy_router(&fleet, format!("{}/down/v1", fleet.url), &[], false, Arc::new(HealthTracker::new()));
    missing.install_cloud_chat(brainrouter::config::CloudChatConfig {
        triage_model: Some("cloud/nosuch/deep/triage-model".into()),
        ..Default::default()
    });
    assert!(chat_as(&missing, "cloud/triage", "main").await.is_err());
    // Unconfigured: refused, never guessed.
    let mut bare = proxy_router(&fleet, format!("{}/down/v1", fleet.url), &[], false, Arc::new(HealthTracker::new()));
    bare.install_cloud_chat(Default::default());
    assert!(chat_as(&bare, "cloud/triage", "main").await.is_err());
}

/// A request tagged `review` can't reach the triage model by the alias or
/// by its full selector.
#[tokio::test]
async fn a_review_request_never_reaches_the_triage_model() {
    isolate_user_state();
    let fleet = MockFleet::start().await;
    // The triage model is also reachable by its bare id and a provider alias.
    let mut records = fleet_records(&fleet.url);
    let deep = records.iter_mut().find(|r| r.id == "deep").unwrap();
    deep.models.push(serde_json::from_value(json!({"id": "triage-model", "alias": "oss"})).unwrap());
    let providers = Arc::new(ProviderStore::in_memory_with(records));
    let mut router = build_router(&fleet.url, Arc::new(RoleCardStore::memory(Default::default())), Arc::new(HealthTracker::new()), providers);
    router.install_cloud_chat(triage_policy());
    for model in ["cloud/triage", "cloud/deep/triage-model", "cloud/triage-model", "cloud/oss", "cloud/deep/oss"] {
        let Err(error) = chat_as(&router, model, "review").await else { panic!("{model} must be refused") };
        assert!(error.to_string().contains("never serves reviews"), "{model}: {error}");
    }
    assert!(fleet.calls().is_empty(), "nothing dispatched: {:?}", fleet.calls());
}

/// The review loop: a triage card or chain member never serves; the review
/// completes on the next real reviewer instead.
#[tokio::test]
async fn the_review_loop_skips_the_triage_model() {
    isolate_user_state();
    let cards = Arc::new(RoleCardStore::memory(Default::default()));
    assert!(cards.set_assignment(GLOBAL_SCOPE, Role::Review, "cloud/triage").is_err(), "no triage review card");
    cards.set_assignment(GLOBAL_SCOPE, Role::Main, "cloud/triage").expect("other roles may opt in");
    cards.set_assignment(GLOBAL_SCOPE, Role::Review, "cloud/deep/triage-model").unwrap();
    let mock = MockFleet::start().await;
    let mut router = build_router(&mock.url, cards.clone(), Arc::new(HealthTracker::new()), fleet(&mock.url));
    router.install_cloud_chat(triage_policy());
    let sessions = Arc::new(SessionManager::new());
    let (_dir, cwd) = Dir::new();
    let service = Arc::new(ReviewService::new(
        Arc::new(router),
        sessions.clone(),
        cards,
        config_with_chain(&["cloud/triage", "cloud/deep/triage-model", "cloud/deep/model-b"]),
        Default::default(),
        fleet(&mock.url),
        "default-local".to_string(),
    ));
    let result = tokio::time::timeout(
        std::time::Duration::from_secs(30),
        service.start_review("fb-test".into(), "triage guard".into(), None, vec![], cwd.to_str().unwrap().into()),
    )
    .await
    .expect("review finishes")
    .unwrap();
    assert_eq!(result.status, ReviewStatus::Approved, "{:?}", result.feedback);
    assert_eq!(mock.calls(), vec![("/deep/v1/chat/completions".to_string(), "model-b".into())], "only the real reviewer ran");
    let provenance = sessions.get_session(&result.session_id).unwrap().review_model.unwrap_or_default();
    assert!(provenance.contains("cloud/deep/model-b") && !provenance.contains("actual cloud/deep/triage-model"), "{provenance}");
}

/// A proxied review whose primary fails never walks onto the triage model,
/// even when a chain member names it by a provider alias; seat chat may.
/// `subs` with a `review` tag is still a review.
#[tokio::test]
async fn a_review_chain_or_subs_card_never_lands_on_the_triage_model() {
    isolate_user_state();
    let fleet = MockFleet::start().await;
    let mut records = fleet_records(&fleet.url);
    let deep = records.iter_mut().find(|r| r.id == "deep").unwrap();
    deep.models.push(serde_json::from_value(json!({"id": "triage-model", "alias": "oss"})).unwrap());
    let cards = Arc::new(RoleCardStore::memory(Default::default()));
    cards.set_assignment(GLOBAL_SCOPE, Role::Subagent, "cloud/triage").unwrap();
    let mut router = build_router(&fleet.url, cards, Arc::new(HealthTracker::new()), Arc::new(ProviderStore::in_memory_with(records)));
    router.install_cloud_chat(brainrouter::config::CloudChatConfig {
        fallback_chain: vec!["cloud/deep/oss".into(), "cloud/deep/model-b".into()],
        local_fallback: false,
        triage_model: Some("cloud/deep/triage-model".into()),
        ..Default::default()
    });
    let info = chat_as(&router, "cloud/down/model-a", "review").await.expect("review completes on the chain");
    assert_eq!(info.model_key, "model-b");
    assert!(!fleet.calls().iter().any(|(_, model)| model == "triage-model" || model == "oss"), "{:?}", fleet.calls());
    let info = chat_as(&router, "cloud/down/model-a", "main").await.expect("seat chat completes");
    assert_eq!(info.model_key, "oss", "seat chat keeps the chain as configured");
    let error = chat_as(&router, "subs", "review").await.err().expect("subs + review tag refused");
    assert!(error.to_string().contains("never serves reviews"), "{error}");
    assert!(chat_as(&router, "subs", "main").await.is_ok(), "subs without the tag may opt in");
}

/// A review card left unset (`auto`) or reset to bare `cloud` picks from the
/// pool: even with the triage model listed first, a review lands on the next
/// real reviewer and never dials the triage model. Seat chat keeps the order.
#[tokio::test]
async fn an_unpinned_review_pool_pick_skips_the_triage_model() {
    isolate_user_state();
    for card in ["cloud", "auto"] {
        let mock = MockFleet::start().await;
        let mut records = fleet_records(&mock.url);
        let deep = records.iter_mut().find(|r| r.id == "deep").unwrap();
        deep.models = vec![
            serde_json::from_value(json!({"id": "triage-model"})).unwrap(),
            serde_json::from_value(json!({"id": "model-b"})).unwrap(),
        ];
        // `deep` first, so the pool's top pick is the triage model.
        records.sort_by_key(|r| r.id != "deep");
        let cards = Arc::new(RoleCardStore::memory(Default::default()));
        if card != "auto" {
            cards.set_assignment(GLOBAL_SCOPE, Role::Review, card).unwrap();
        }
        let mut router = build_router(&mock.url, cards.clone(), Arc::new(HealthTracker::new()), Arc::new(ProviderStore::in_memory_with(records.clone())));
        router.install_cloud_chat(brainrouter::config::CloudChatConfig {
            triage_model: Some("cloud/deep/triage-model".into()),
            ..Default::default()
        });
        let router = Arc::new(router);
        let info = chat_as(&router, "cloud", "main").await.expect("seat chat serves");
        assert_eq!(info.model_key, "triage-model", "seat chat pool order unchanged");
        let preview: brainrouter::types::ChatCompletionRequest =
            serde_json::from_value(json!({"model": "cloud", "messages": [{"role": "user", "content": "hi"}]})).unwrap();
        let seen = router.expose_candidates(&preview, "review", "").await;
        assert!(seen.contains(&"model-b".to_string()) && !seen.contains(&"triage-model".to_string()), "LAN review preview: {seen:?}");
        let sessions = Arc::new(SessionManager::new());
        let (_dir, cwd) = Dir::new();
        let service = Arc::new(ReviewService::new(
            Arc::clone(&router),
            sessions.clone(),
            cards,
            Default::default(),
            Default::default(),
            Arc::new(ProviderStore::in_memory_with(records)),
            "default-local".to_string(),
        ));
        let before = mock.calls().len();
        let result = tokio::time::timeout(
            std::time::Duration::from_secs(30),
            service.start_review("fb-test".into(), "pool guard".into(), None, vec![], cwd.to_str().unwrap().into()),
        )
        .await
        .expect("review finishes")
        .unwrap();
        let review_calls = mock.calls()[before..].to_vec();
        assert!(!review_calls.iter().any(|(_, model)| model == "triage-model"), "{card}: {review_calls:?}");
        if card == "cloud" {
            assert_eq!(result.status, ReviewStatus::Approved, "{:?}", result.feedback);
            assert_eq!(review_calls, vec![("/deep/v1/chat/completions".to_string(), "model-b".into())], "{card}");
        }
        eprintln!("{card}: status={:?} calls={review_calls:?}", result.status);
    }
}

#[derive(Clone, Default)]
struct LogBuf(Arc<std::sync::Mutex<Vec<u8>>>);

impl std::io::Write for LogBuf {
    fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
        self.0.lock().unwrap().extend_from_slice(bytes);
        Ok(bytes.len())
    }
    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

impl<'a> tracing_subscriber::fmt::MakeWriter<'a> for LogBuf {
    type Writer = LogBuf;
    fn make_writer(&'a self) -> LogBuf {
        self.clone()
    }
}

fn pimp_trace(seat: &str, request_id: &str, row: &str, head: &str) -> brainrouter::provider::fault_inject::PimpTrace {
    brainrouter::provider::fault_inject::PimpTrace {
        seat: Some(seat.into()),
        request_id: Some(request_id.into()),
        row: Some(row.into()),
        head: Some(head.into()),
        ..Default::default()
    }
}

/// The shakedown's mid-review hop is seat chat tagged with Pimp's headers.
/// A `row=<id> head=<hex>` drill fails only that review's request at
/// dispatch; it walks on to the chain, and the injection, the failed hop and
/// the served hop all log the same seat, request id, row and head. Another
/// head is untouched, and shared health never moves.
#[tokio::test]
async fn a_pimp_review_drill_fails_over_with_a_joinable_trail() {
    use brainrouter::provider::fault_inject::{carry_stream, with_pimp_scope};
    isolate_user_state();
    let logs = LogBuf::default();
    let subscriber = tracing_subscriber::fmt().with_writer(logs.clone()).with_ansi(false).finish();
    let _guard = tracing::subscriber::set_default(subscriber);
    let head = "0123456789abcdef0123456789abcdef01234567";
    let file = drill_file("injpimp");
    std::fs::write(&file, format!("1 row=R7 head={head}\n")).unwrap();
    let health = Arc::new(HealthTracker::new());
    let mock = MockFleet::start().await;
    let router = proxy_router(&mock, format!("{}/down/v1", mock.url), &["cloud/deep/model-b"], false, Arc::clone(&health));

    let other = pimp_trace("ray", "req-old", "R7", &"f".repeat(40));
    let (_, info) = with_pimp_scope(Some(other), proxy_chat(&router, "cloud/injpimp/model-a")).await.expect("serves");
    assert_eq!(info.model_key, "model-a", "another head of the row is untouched");
    assert!(file.exists(), "nothing spent");

    let target = pimp_trace("ray", "req-42", "R7", head);
    let (_, info) = with_pimp_scope(Some(target), proxy_chat(&router, "cloud/injpimp/model-a")).await.expect("fails over");
    assert_eq!(info.model_key, "model-b", "served by the chain");
    assert_eq!(info.failed_attempts.len(), 1, "{:?}", info.failed_attempts.iter().map(|f| &f.error).collect::<Vec<_>>());
    assert!(!file.exists(), "the drill is spent");
    assert!(health.is_healthy("injpimp"), "{}", health.state("injpimp"));

    let text = String::from_utf8(logs.0.lock().unwrap().clone()).unwrap();
    let ids = format!("seat=\"ray\" request_id=\"req-42\" row=\"R7\" head=\"{head}\"");
    let ids_plain = format!("seat=ray request_id=req-42 row=R7 head={head}");
    let has = |needle: &str| text.lines().any(|line| line.contains(needle) && (line.contains(&ids) || line.contains(&ids_plain)));
    assert!(has("FAULT INJECTION"), "injection carries the trace:\n{text}");
    assert!(has("outcome=\"failed\"") || has("outcome=failed"), "the failed hop carries it:\n{text}");
    assert!(has("outcome=\"served\"") || has("outcome=served"), "the served hop carries it:\n{text}");
    assert!(text.lines().filter(|line| line.contains("pimp hop") && line.contains("model-b")).count() == 1, "{text}");
    let records: Vec<Value> = std::fs::read_to_string(brainrouter::provider::fault_inject::trace_path())
        .expect("trace file")
        .lines()
        .map(|line| serde_json::from_str(line).expect("one JSON object per line"))
        .filter(|record: &Value| record["request_id"] == "req-42")
        .collect();
    let shape: Vec<(String, Value, String)> = records
        .iter()
        .map(|r| {
            assert_eq!((&r["seat"], &r["row"], &r["head"]), (&json!("ray"), &json!("R7"), &json!(head)), "{r}");
            (r["event"].as_str().unwrap().to_string(), r["hop"].clone(), r["provider"].as_str().unwrap().to_string())
        })
        .collect();
    assert_eq!(
        shape,
        vec![
            ("injected".into(), Value::Null, "injpimp".into()),
            ("failed".into(), json!(0), "injpimp".into()),
            ("served".into(), json!(1), "deep".into()),
        ],
        "{records:?}"
    );

    // `mid` on seat chat: the seat gets its first output, then the 429; the
    // stream is polled in the request's scope, so health stays untouched.
    std::fs::write(&file, "1 mid seat=ray\n").unwrap();
    let seat = pimp_trace("ray", "req-43", "R7", head);
    let stream = with_pimp_scope(Some(seat), async {
        let (response, info) = proxy_chat(&router, "cloud/injpimp/model-a").await.expect("serves first output");
        assert_eq!(info.model_key, "model-a");
        let brainrouter::provider::ProviderResponse::Stream(stream) = response;
        carry_stream(stream)
    })
    .await;
    let body: Vec<u8> = futures_util::StreamExt::collect::<Vec<_>>(stream)
        .await
        .into_iter()
        .filter_map(Result::ok)
        .flat_map(|chunk| chunk.to_vec())
        .collect();
    assert!(String::from_utf8_lossy(&body).contains("429") || String::from_utf8_lossy(&body).to_lowercase().contains("quota"), "{}", String::from_utf8_lossy(&body));
    assert!(!file.exists());
    assert!(health.is_healthy("injpimp"), "{}", health.state("injpimp"));

    // Every hop refused: each failed hop is recorded, then the outcome with
    // the status the caller gets.
    std::fs::write(&file, "1 seat=ray\n").unwrap();
    let deep = drill_file("deep");
    std::fs::write(&deep, "1 seat=ray\n").unwrap();
    let all = pimp_trace("ray", "req-44", "R7", head);
    assert!(with_pimp_scope(Some(all), proxy_chat(&router, "cloud/injpimp/model-a")).await.is_err());
    let records: Vec<Value> = std::fs::read_to_string(brainrouter::provider::fault_inject::trace_path())
        .unwrap()
        .lines()
        .map(|line| serde_json::from_str::<Value>(line).unwrap())
        .filter(|record| record["request_id"] == "req-44" && record["event"] != "injected")
        .collect();
    let shape: Vec<_> = records.iter().map(|r| (r["event"].clone(), r["hop"].clone(), r["provider"].clone(), r["status"].clone())).collect();
    assert_eq!(
        shape,
        vec![
            (json!("failed"), json!(0), json!("injpimp"), json!(429)),
            (json!("failed"), json!(1), json!("deep"), json!(429)),
            (json!("error"), Value::Null, Value::Null, Value::Null),
        ],
        "{records:?}"
    );
    assert!(records.iter().all(|r| r.get("error").is_none()), "no upstream text: {records:?}");
    assert_eq!((&records[2]["reason"], &records[2]["rate_limited"]), (&json!("exhausted"), &json!(true)));

    // With a local hop that fails too, the trail still lists every hop once,
    // in order, and the local hop is classified by its own cause.
    let local = proxy_router(&mock, format!("{}/down/v1", mock.url), &["cloud/deep/model-b"], true, Arc::clone(&health));
    std::fs::write(&file, "1 seat=ray\n").unwrap();
    std::fs::write(&deep, "1 seat=ray\n").unwrap();
    let all = pimp_trace("ray", "req-45", "R7", head);
    assert!(with_pimp_scope(Some(all), proxy_chat(&local, "cloud/injpimp/model-a")).await.is_err());
    let records: Vec<Value> = std::fs::read_to_string(brainrouter::provider::fault_inject::trace_path())
        .unwrap()
        .lines()
        .map(|line| serde_json::from_str::<Value>(line).unwrap())
        .filter(|record| record["request_id"] == "req-45" && record["event"] != "injected")
        .collect();
    let shape: Vec<_> = records.iter().map(|r| (r["event"].clone(), r["hop"].clone(), r["provider"].clone())).collect();
    assert_eq!(
        shape,
        vec![
            (json!("failed"), json!(0), json!("injpimp")),
            (json!("failed"), json!(1), json!("deep")),
            (json!("failed"), json!(2), json!("local")),
            (json!("error"), Value::Null, Value::Null),
        ],
        "{records:?}"
    );
    assert_ne!(records[2]["reason"], json!("rate_limited"), "the local hop keeps its own cause: {records:?}");
}

/// Fleet providers for the route-fit walk: a Synthetic-style primary the
/// drill can fail, then DeepInfra, then the CPU engine (a LAN peer), each
/// declaring `(model, ctx)`.
fn fit_router(mock: &MockFleet, deep: (&str, u64), cpu_ctx: u64, local_fallback: bool) -> Router {
    fit_router_at(mock, "injfit", deep, cpu_ctx, local_fallback, "cpu", "local")
}

/// [`fit_router`] with its own primary id (and drill file), and the CPU and
/// local engines at other fleet paths.
fn fit_router_at(mock: &MockFleet, primary: &str, deep: (&str, u64), cpu_ctx: u64, local_fallback: bool, cpu_path: &str, local_path: &str) -> Router {
    let declare = |model: &str, ctx: u64| -> brainrouter::providers::ProviderModel {
        serde_json::from_value(json!({"id": model, "ctx": ctx})).unwrap()
    };
    let mut syn = record(primary, format!("{}/syn/v1", mock.url));
    syn.models = vec![declare("model-a", 200_000)];
    let mut deepinfra = record("deep", format!("{}/deep/v1", mock.url));
    deepinfra.models = vec![declare(deep.0, deep.1)];
    let mut cpu = record_with("cpu", format!("{}/{cpu_path}/v1", mock.url), true);
    cpu.models = vec![declare("cpu-review", cpu_ctx)];
    let providers = Arc::new(ProviderStore::in_memory_with(vec![syn, deepinfra, cpu]));
    set_local_base(Some(format!("{}/{local_path}/v1", mock.url)));
    let mut router =
        build_router(&mock.url, Arc::new(RoleCardStore::memory(Default::default())), Arc::new(HealthTracker::new()), providers);
    set_local_base(None);
    router.install_cloud_chat(brainrouter::config::CloudChatConfig {
        fallback_chain: vec!["cloud/deep/model-b".into(), "cloud/cpu/cpu-review".into()],
        local_fallback,
        ..Default::default()
    });
    router
}

/// The forced mid-review failure (the sanctioned row/head drill on the
/// Synthetic hop) hands the same review to a stand-in only when that route
/// declares room for Pimp's counted prompt plus at least 2,048 output tokens.
/// An undersized, unknown (no window) or stale (model no longer declared)
/// stand-in is refused before it is dialed; the fallback that serves gets the
/// request unchanged; the trace names every hop, the review's head and base,
/// and the route that served.
#[tokio::test]
async fn a_drilled_review_falls_back_only_to_a_route_that_fits() {
    use brainrouter::provider::fault_inject::{with_pimp_scope, PimpTrace};
    isolate_user_state();
    // Run under a subscriber: without one, the trail test running alongside
    // loses its injection log line (tracing caches a callsite's interest).
    let _guard = tracing::subscriber::set_default(tracing_subscriber::fmt().with_writer(LogBuf::default()).finish());
    // Its own seat, row and head: drills are shared state across this file's tests.
    let (head, base) = ("fedcba9876543210fedcba9876543210fedcba98", "89abcdef0123456789abcdef0123456789abcdef");
    let file = drill_file("injfit");
    let messages = json!([{"role": "system", "content": "review exactly this head"}, {"role": "user", "content": "diff and evidence"}]);
    let review = |request_id: &str, prompt_tokens: Option<u64>| PimpTrace {
        base: Some(base.into()),
        prompt_tokens,
        ..pimp_trace("gill", request_id, "R9", head)
    };
    async fn chat(
        router: &Router,
        trace: PimpTrace,
        max_tokens: u32,
        messages: &Value,
    ) -> anyhow::Result<(brainrouter::provider::ProviderResponse, brainrouter::router::RouteInfo)> {
        let request: brainrouter::types::ChatCompletionRequest = serde_json::from_value(json!({
            "model": "cloud/injfit/model-a", "stream": true, "max_tokens": max_tokens, "messages": messages,
        }))
        .unwrap();
        with_pimp_scope(Some(trace), router.route_tagged_role(request, None, String::new(), "test".into(), "main")).await
    }
    let trail = |request_id: &str| -> Vec<Value> {
        std::fs::read_to_string(brainrouter::provider::fault_inject::trace_path())
            .unwrap()
            .lines()
            .map(|line| serde_json::from_str::<Value>(line).unwrap())
            .filter(|record| record["request_id"] == request_id)
            .collect()
    };
    let shape = |records: &[Value]| -> Vec<(String, Value, Value, Value)> {
        records
            .iter()
            .map(|r| {
                assert_eq!((&r["seat"], &r["row"], &r["head"], &r["base"]), (&json!("gill"), &json!("R9"), &json!(head), &json!(base)), "{r}");
                (r["event"].as_str().unwrap().to_string(), r["hop"].clone(), r["provider"].clone(), r["reason"].clone())
            })
            .collect()
    };

    // DeepInfra holds 100,000 + 4,096: it serves the same request, unchanged.
    let mock = MockFleet::start().await;
    let router = fit_router(&mock, ("model-b", 131_072), 0, false);
    std::fs::write(&file, format!("1 row=R9 head={head}\n")).unwrap();
    let (response, info) = chat(&router, review("req-fit", Some(100_000)), 4096, &messages).await.expect("DeepInfra serves");
    let brainrouter::provider::ProviderResponse::Stream(stream) = response;
    let _: Vec<_> = futures_util::StreamExt::collect(stream).await;
    assert!(!file.exists(), "the drill is spent");
    assert_eq!((info.provider.as_deref(), info.model_key.as_str()), (Some("deep"), "model-b"));
    let dials = mock.bodies();
    assert_eq!(dials.len(), 1, "only the fallback is dialed: {dials:?}");
    let (path, _, body) = &dials[0];
    assert_eq!(path, "/deep/v1/chat/completions");
    assert_eq!((&body["messages"], &body["max_tokens"]), (&messages, &json!(4096)), "the fallback gets the review unchanged");
    let records = trail("req-fit");
    assert!(records.iter().all(|r| r["prompt_tokens"] == json!(100_000)), "{records:?}");
    assert_eq!(
        shape(&records),
        vec![
            ("injected".into(), Value::Null, json!("injfit"), Value::Null),
            // The drill's 429 is worded as a subscription limit.
            ("failed".into(), json!(0), json!("injfit"), json!("account")),
            ("served".into(), json!(1), json!("deep"), Value::Null),
        ],
        "{records:?}"
    );
    assert_eq!(records[2]["model"], json!("model-b"), "the route that served");

    // 130,000 + the 2,048 floor (max_tokens asks for less) overflows
    // DeepInfra's 131,072; the CPU engine declares no window. Neither is
    // dialed, and the walk ends with both refusals on record.
    let mock = MockFleet::start().await;
    let router = fit_router(&mock, ("model-b", 131_072), 0, false);
    std::fs::write(&file, format!("1 row=R9 head={head}\n")).unwrap();
    let error = chat(&router, review("req-big", Some(130_000)), 1024, &messages).await.err().expect("no route fits");
    assert!(!file.exists());
    assert_eq!(mock.bodies(), Vec::new(), "nothing is dialed");
    let exhausted = error.downcast_ref::<brainrouter::router::CloudChatExhausted>().expect("the exhausted-cloud error");
    let refusals: Vec<(&str, bool)> =
        exhausted.hops.iter().map(|(provider, reason)| (provider.as_str(), reason.contains("route does not fit"))).collect();
    assert_eq!(refusals, vec![("injfit", false), ("deep", true), ("cpu", true)], "{exhausted}");
    assert!(exhausted.rate_limited, "the drilled primary was a 429: {exhausted}");
    assert!(exhausted.hops[1].1.contains("130000 prompt + 2048 output tokens exceed the 131072-token context"), "{exhausted}");
    assert!(exhausted.hops[2].1.contains("declares no context window"), "{exhausted}");
    let records = trail("req-big");
    let reasons: Vec<(String, Value, Value, Value)> = shape(&records).into_iter().skip(2).collect();
    assert_eq!(
        reasons,
        vec![
            ("failed".into(), json!(1), json!("deep"), json!("route_unfit")),
            ("failed".into(), json!(2), json!("cpu"), json!("route_unfit")),
            ("error".into(), Value::Null, Value::Null, json!("exhausted")),
        ],
        "{records:?}"
    );

    // 4,096 requested with only 3,072 of headroom: the reserve is what the
    // request asks for, not just the floor. A permitted local fallback is not
    // taken either: the local engine declares no window.
    let mock = MockFleet::start().await;
    let router = fit_router(&mock, ("model-b", 131_072), 0, true);
    std::fs::write(&file, format!("1 row=R9 head={head}\n")).unwrap();
    let error = chat(&router, review("req-out", Some(128_000)), 4096, &messages).await.err().expect("no route fits");
    assert_eq!(mock.bodies(), Vec::new(), "nothing is dialed, the local engine included");
    let exhausted = error.downcast_ref::<brainrouter::router::CloudChatExhausted>().expect("the exhausted-cloud error");
    assert!(exhausted.hops[1].1.contains("128000 prompt + 4096 output tokens exceed the 131072-token context"), "{exhausted}");

    // No chain and a permitted local fallback (the v1 single-hop shape): an
    // unfit primary is still refused on record, and nothing runs locally.
    let mock = MockFleet::start().await;
    let mut router = fit_router(&mock, ("model-b", 131_072), 0, true);
    router.install_cloud_chat(brainrouter::config::CloudChatConfig { local_fallback: true, ..Default::default() });
    let error = chat(&router, review("req-v1", Some(250_000)), 2048, &messages).await.err().expect("the primary is unfit");
    assert_eq!(mock.bodies(), Vec::new(), "nothing is dialed");
    let exhausted = error.downcast_ref::<brainrouter::router::CloudChatExhausted>().expect("the exhausted-cloud error");
    assert_eq!(exhausted.hops.len(), 1, "{exhausted}");
    assert!(exhausted.hops[0].1.contains("250000 prompt + 2048 output tokens exceed the 200000-token context"), "{exhausted}");
    let records = trail("req-v1");
    assert_eq!((&records[0]["event"], &records[0]["reason"]), (&json!("failed"), &json!("route_unfit")), "{records:?}");

    // A primary selector that no longer resolves is one more unfit route,
    // not a 400: the fitting DeepInfra route takes the review.
    let mock = MockFleet::start().await;
    let router = fit_router(&mock, ("model-b", 131_072), 0, false);
    let stale: brainrouter::types::ChatCompletionRequest = serde_json::from_value(json!({
        "model": "cloud/gone/model-z", "stream": true, "max_tokens": 2048, "messages": messages,
    }))
    .unwrap();
    let (_, info) = with_pimp_scope(
        Some(review("req-gone", Some(20_000))),
        router.route_tagged_role(stale, None, String::new(), "test".into(), "main"),
    )
    .await
    .expect("DeepInfra serves");
    assert_eq!(info.provider.as_deref(), Some("deep"));
    assert_eq!(mock.calls(), vec![("/deep/v1/chat/completions".to_string(), "model-b".to_string())]);
    assert!(info.failed_attempts[0].error.contains("does not resolve to a declared route"), "{}", info.failed_attempts[0].error);

    // A chain member that no longer resolves is on record too, not dropped.
    let mock = MockFleet::start().await;
    let mut router = fit_router(&mock, ("model-b", 131_072), 0, false);
    router.install_cloud_chat(brainrouter::config::CloudChatConfig {
        fallback_chain: vec!["cloud/gone/model-z".into(), "cloud/deep/model-b".into()],
        local_fallback: false,
        ..Default::default()
    });
    std::fs::write(&file, format!("1 row=R9 head={head}\n")).unwrap();
    let (_, info) = chat(&router, review("req-member", Some(20_000)), 2048, &messages).await.expect("DeepInfra serves");
    assert_eq!(info.provider.as_deref(), Some("deep"));
    let failed: Vec<(&str, bool)> =
        info.failed_attempts.iter().map(|f| (f.provider.as_str(), f.error.contains("does not resolve to a declared route"))).collect();
    assert_eq!(failed, vec![("injfit", false), ("gone/model-z", true)]);
    let records = trail("req-member");
    let reasons: Vec<&Value> = records.iter().filter(|r| r["event"] == "failed").map(|r| &r["reason"]).collect();
    assert_eq!(reasons, vec![&json!("account"), &json!("route_unfit")], "{records:?}");

    // A stale DeepInfra entry (it no longer declares model-b) is refused
    // without a dial; the CPU engine fits 20,000 + 2,048 and serves.
    let mock = MockFleet::start().await;
    let router = fit_router(&mock, ("model-x", 131_072), 32_768, false);
    std::fs::write(&file, format!("1 row=R9 head={head}\n")).unwrap();
    let (_, info) = chat(&router, review("req-cpu", Some(20_000)), 2048, &messages).await.expect("the CPU engine serves");
    assert_eq!(info.provider.as_deref(), Some("cpu"));
    assert_eq!(mock.calls(), vec![("/cpu/v1/chat/completions".to_string(), "cpu-review".to_string())]);
    let failed: Vec<(&str, bool)> =
        info.failed_attempts.iter().map(|f| (f.provider.as_str(), f.error.contains("route does not fit"))).collect();
    assert_eq!(failed, vec![("injfit", false), ("deep", true)]);

    // Without a declared prompt size the walk is unchanged.
    let mock = MockFleet::start().await;
    let router = fit_router(&mock, ("model-x", 0), 0, false);
    std::fs::write(&file, format!("1 row=R9 head={head}\n")).unwrap();
    let (_, info) = chat(&router, review("req-plain", None), 1024, &messages).await.expect("served as before");
    assert_eq!(info.provider.as_deref(), Some("deep"));
}

/// The slow CPU engine keeps its cold-start allowance as the last dialable
/// hop even when a stale selector is listed after it; and a counted request
/// whose stand-ins all fail to resolve still records each refusal.
#[tokio::test]
async fn refused_hops_neither_shorten_the_cpu_wait_nor_vanish() {
    use brainrouter::provider::fault_inject::{with_pimp_scope, PimpTrace};
    isolate_user_state();
    let head = "abcdefabcdefabcdefabcdefabcdefabcdefabcd";
    let counted = |request_id: &str| PimpTrace { prompt_tokens: Some(20_000), ..pimp_trace("bailey", request_id, "R11", head) };
    let request = |model: &str| -> brainrouter::types::ChatCompletionRequest {
        serde_json::from_value(json!({"model": model, "stream": true, "max_tokens": 2048, "messages": [{"role": "user", "content": "hi"}]}))
            .unwrap()
    };
    let file = drill_file("injslow");

    let mock = MockFleet::start().await;
    let mut router = fit_router_at(&mock, "injslow", ("model-x", 131_072), 32_768, false, "cpuslow", "local");
    router.install_cloud_chat(brainrouter::config::CloudChatConfig {
        fallback_chain: vec![
            "cloud/deep/model-b".into(),
            "cloud/cpu/cpu-review".into(),
            "cloud/deep/model-q".into(),
            "cloud/gone/model-z".into(),
        ],
        local_fallback: false,
        ..Default::default()
    });
    std::fs::write(&file, format!("1 row=R11 head={head}\n")).unwrap();
    let (_, info) = with_pimp_scope(
        Some(counted("req-slow")),
        router.route_tagged_role(request("cloud/injslow/model-a"), None, String::new(), "test".into(), "main"),
    )
    .await
    .expect("the slow CPU engine serves");
    assert_eq!(info.provider.as_deref(), Some("cpu"));
    assert!(mock.calls().iter().any(|(path, _)| path.starts_with("/cpuslow/")), "{:?}", mock.calls());

    let mock = MockFleet::start().await;
    let mut router = fit_router_at(&mock, "injslow", ("model-b", 131_072), 32_768, false, "cpu", "down");
    router.install_cloud_chat(brainrouter::config::CloudChatConfig {
        fallback_chain: vec!["cloud/gone/model-z".into(), "cloud/nowhere/model-y".into()],
        local_fallback: false,
        ..Default::default()
    });
    let result = with_pimp_scope(
        Some(counted("req-none")),
        router.route_tagged_role(request("local"), None, String::new(), "test".into(), "main"),
    )
    .await;
    assert!(result.is_err(), "nothing fits");
    let records: Vec<Value> = std::fs::read_to_string(brainrouter::provider::fault_inject::trace_path())
        .unwrap()
        .lines()
        .map(|line| serde_json::from_str::<Value>(line).unwrap())
        .filter(|record| record["request_id"] == "req-none" && record["event"] == "failed")
        .collect();
    let refused: Vec<(&Value, &Value)> = records.iter().skip(1).map(|r| (&r["provider"], &r["reason"])).collect();
    assert_eq!(
        refused,
        vec![(&json!("gone/model-z"), &json!("route_unfit")), (&json!("nowhere/model-y"), &json!("route_unfit"))],
        "{records:?}"
    );
    assert!(mock.calls().iter().all(|(path, _)| path.starts_with("/down/")), "{:?}", mock.calls());

    // A stale first stand-in is on record even when the next one serves.
    let mock = MockFleet::start().await;
    let mut router = fit_router_at(&mock, "injslow", ("model-b", 131_072), 32_768, false, "cpu", "down");
    router.install_cloud_chat(brainrouter::config::CloudChatConfig {
        fallback_chain: vec!["cloud/gone/model-z".into(), "cloud/deep/model-b".into()],
        local_fallback: false,
        ..Default::default()
    });
    let (_, info) = with_pimp_scope(
        Some(counted("req-stale")),
        router.route_tagged_role(request("local"), None, String::new(), "test".into(), "main"),
    )
    .await
    .expect("deep serves");
    assert_eq!(info.provider.as_deref(), Some("deep"));
    let failed: Vec<String> = info.failed_attempts.iter().map(|f| f.provider.clone()).collect();
    assert_eq!(failed.len(), 2, "{failed:?}");
    assert!(info.failed_attempts[1].error.contains("does not resolve"), "{}", info.failed_attempts[1].error);
}

/// `cloud.require_review_attestation`: a Pimp review's count must be bound,
/// by `X-Pimp-Prompt-Digest`, to the exact body bytes Brainrouter received and
/// routes. A missing, stale or mismatched attestation is refused before any
/// upstream is dialed; the same bytes with a matching digest are dialed. A
/// hop that would convert the payload (Anthropic kind) is skipped unseen.
/// Without the policy, or for traffic that is not review work, nothing
/// changes.
#[tokio::test]
async fn an_opted_in_review_is_dialed_only_with_a_payload_bound_count() {
    use brainrouter::provider::fault_inject::{bind_payload, with_pimp_scope, PimpTrace};
    use sha2::{Digest, Sha256};
    isolate_user_state();
    let head = "0011223344556677889900112233445566778899";
    let body = |turn: &str| {
        serde_json::to_vec(&json!({
            "model": "cloud/attsyn/model-a", "stream": true, "max_tokens": 4096,
            "messages": [{"role": "user", "content": format!("review turn {turn}")}],
        }))
        .unwrap()
    };
    let digest = |bytes: &[u8]| format!("sha256:{:x}", Sha256::digest(bytes));
    let review = |request_id: &str, digest: Option<String>, tokens: Option<u64>| PimpTrace {
        prompt_tokens: tokens,
        prompt_digest: digest,
        ..pimp_trace("dory", request_id, "R21", head)
    };
    let declare = |model: &str| -> brainrouter::providers::ProviderModel {
        serde_json::from_value(json!({"id": model, "ctx": 200_000})).unwrap()
    };
    let router_for = |mock: &MockFleet, primary_path: &str, policy: bool| {
        let mut syn = record("attsyn", format!("{}/{primary_path}/v1", mock.url));
        syn.models = vec![declare("model-a")];
        let mut anthro = record("attanthro", format!("{}/anthro/v1", mock.url));
        anthro.kind = ProviderKind::Anthropic;
        anthro.models = vec![declare("model-x")];
        let mut peer = record_with("attcpu", format!("{}/attcpu/v1", mock.url), true);
        peer.models = vec![declare("cpu-review")];
        let mut deep = record("deep", format!("{}/deep/v1", mock.url));
        deep.models = vec![declare("model-b"), declare("triage-model")];
        let providers = Arc::new(ProviderStore::in_memory_with(vec![syn, anthro, peer, deep]));
        let mut router =
            build_router(&mock.url, Arc::new(RoleCardStore::memory(Default::default())), Arc::new(HealthTracker::new()), providers);
        router.install_cloud_chat(brainrouter::config::CloudChatConfig {
            fallback_chain: vec!["cloud/attanthro/model-x".into(), "cloud/attcpu/cpu-review".into(), "cloud/deep/model-b".into()],
            triage_model: Some("cloud/deep/triage-model".into()),
            require_review_attestation: policy,
            ..Default::default()
        });
        router
    };
    // What the server handler does: bind the received bytes, then route them.
    async fn send(router: &Router, trace: PimpTrace, received: Option<&[u8]>, bytes: &[u8]) -> anyhow::Result<brainrouter::router::RouteInfo> {
        let request: brainrouter::types::ChatCompletionRequest = serde_json::from_slice(bytes).unwrap();
        with_pimp_scope(Some(trace), async {
            let request = request;
            if let Some(received) = received {
                bind_payload(received, brainrouter::router::preserves_payload(received, &request));
            }
            let (response, info) = router.route_tagged_role(request, None, String::new(), "test".into(), "main").await?;
            let brainrouter::provider::ProviderResponse::Stream(stream) = response;
            let _: Vec<_> = futures_util::StreamExt::collect(stream).await;
            Ok(info)
        })
        .await
    }
    let refusal = |error: anyhow::Error| error.downcast_ref::<brainrouter::router::ReviewUnattested>().map(|r| r.reason);
    let syn_call = "/syn/v1/chat/completions".to_string();
    let (now, earlier) = (body("2"), body("1"));

    // Bound to exactly these bytes: dialed, and served by the primary.
    let mock = MockFleet::start().await;
    let router = router_for(&mock, "syn", true);
    let info = send(&router, review("att-ok", Some(digest(&now)), Some(900)), Some(&now), &now).await.expect("attested review serves");
    assert_eq!(info.effective_provider.as_deref(), Some("attsyn"));
    assert_eq!(mock.all_paths(), vec![syn_call.clone()]);
    // The routed payload is the attested one: only `model` and `stream` may differ.
    let strip = |mut v: Value| {
        v.as_object_mut().unwrap().retain(|key, _| key != "model" && key != "stream");
        v
    };
    let (_, _, sent) = mock.bodies().remove(0);
    assert_eq!(strip(sent), strip(serde_json::from_slice(&now).unwrap()));

    // Each broken attestation is refused with nothing dialed.
    for (request_id, trace, received, want) in [
        ("att-stale", review("att-stale", Some(digest(&earlier)), Some(900)), Some(&now), "payload_mismatch"),
        ("att-nodigest", review("att-nodigest", None, Some(900)), Some(&now), "digest_missing"),
        ("att-baddigest", review("att-baddigest", Some(digest(&now).to_uppercase()), Some(900)), Some(&now), "digest_invalid"),
        ("att-nocount", review("att-nocount", Some(digest(&now)), None), Some(&now), "count_missing"),
        ("att-badcount", review("att-badcount", Some(digest(&now)), Some(u64::MAX)), Some(&now), "count_invalid"),
        ("att-unbound", review("att-unbound", Some(digest(&now)), Some(900)), None, "payload_unbound"),
        (
            "att-nohead",
            PimpTrace { head: None, ..review("att-nohead", Some(digest(&now)), Some(900)) },
            Some(&now),
            "review_identity_invalid",
        ),
    ] {
        let mock = MockFleet::start().await;
        let router = router_for(&mock, "syn", true);
        let error = send(&router, trace, received.map(Vec::as_slice), &now).await.err().expect(request_id);
        assert_eq!(refusal(error), Some(want), "{request_id}");
        assert!(mock.all_paths().is_empty(), "{request_id} dialed {:?}", mock.all_paths());
        let records: Vec<Value> = std::fs::read_to_string(brainrouter::provider::fault_inject::trace_path())
            .unwrap()
            .lines()
            .map(|line| serde_json::from_str::<Value>(line).unwrap())
            .filter(|record| record["request_id"] == request_id)
            .collect();
        let events: Vec<(&Value, &Value)> = records.iter().map(|r| (&r["event"], &r["reason"])).collect();
        assert_eq!(events, vec![(&json!("refused"), &json!(want))], "{request_id}");
    }

    // A field the parse would drop (a tool-call turn's `content: null`)
    // means the routed payload is not the attested one.
    let lossy = serde_json::to_vec(&json!({
        "model": "cloud/attsyn/model-a", "stream": true,
        "messages": [
            {"role": "user", "content": "review"},
            {"role": "assistant", "content": null, "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "f", "arguments": "{}"}}]},
            {"role": "tool", "tool_call_id": "c1", "content": "ok"},
        ],
    }))
    .unwrap();
    let mock = MockFleet::start().await;
    let router = router_for(&mock, "syn", true);
    let error = send(&router, review("att-lossy", Some(digest(&lossy)), Some(900)), Some(&lossy), &lossy).await.err().expect("lossy refused");
    assert_eq!(refusal(error), Some("payload_not_preserved"));
    assert!(mock.all_paths().is_empty(), "{:?}", mock.all_paths());

    // A repeated key in a free-form object is a field the parse keeps once.
    let doubled = br#"{"model":"cloud/attsyn/model-a","stream":true,"messages":[{"role":"user","content":"review"}],"tools":[{"type":"function","function":{"name":"f","parameters":{"type":"object","type":"array"}}}]}"#.to_vec();
    let mock = MockFleet::start().await;
    let router = router_for(&mock, "syn", true);
    let error = send(&router, review("att-dup", Some(digest(&doubled)), Some(900)), Some(&doubled), &doubled).await.err().expect("duplicate refused");
    assert_eq!(refusal(error), Some("payload_not_preserved"));
    assert!(mock.all_paths().is_empty(), "{:?}", mock.all_paths());

    // An integer a parse would round is not the attested number.
    let big = br#"{"model":"cloud/attsyn/model-a","stream":true,"messages":[{"role":"user","content":"review"}],"tools":[{"type":"function","function":{"name":"f","parameters":{"maximum":123456789012345678901234567890}}}]}"#.to_vec();
    let mock = MockFleet::start().await;
    let router = router_for(&mock, "syn", true);
    let error = send(&router, review("att-big", Some(digest(&big)), Some(900)), Some(&big), &big).await.err().expect("rounded integer refused");
    assert_eq!(refusal(error), Some("payload_not_preserved"));
    assert!(mock.all_paths().is_empty(), "{:?}", mock.all_paths());

    // An admitted review never follows an upstream redirect (a dial no check
    // saw): the redirecting primary is a failed hop and the chain serves.
    let mock = MockFleet::start().await;
    let router = router_for(&mock, "redirect", true);
    let info = send(&router, review("att-redirect", Some(digest(&now)), Some(900)), Some(&now), &now).await.expect("the chain serves");
    assert_eq!(info.effective_provider.as_deref(), Some("deep"));
    assert!(!mock.all_paths().iter().any(|p| p.starts_with("/hopped/")), "{:?}", mock.all_paths());
    // Not opted in, the same redirect is followed as before.
    let mock = MockFleet::start().await;
    let router = router_for(&mock, "redirect", false);
    let _ = send(&router, review("att-redirect-off", Some(digest(&now)), Some(900)), Some(&now), &now).await;
    assert!(mock.all_paths().iter().any(|p| p.starts_with("/hopped/")), "{:?}", mock.all_paths());

    // Under a LAN lane's expose list, a hop it does not list is skipped
    // before its dial and the listed chain member serves.
    let mock = MockFleet::start().await;
    let router = router_for(&mock, "syn", true);
    let exposed: std::collections::HashSet<String> = ["cloud/attsyn/model-a", "model-b"].iter().map(|name| name.to_string()).collect();
    let request: brainrouter::types::ChatCompletionRequest = serde_json::from_slice(&now).unwrap();
    let (_, info) = with_pimp_scope(Some(review("att-lan", Some(digest(&now)), Some(900))), async {
        bind_payload(&now, brainrouter::router::preserves_payload(&now, &request));
        brainrouter::provider::fault_inject::limit_egress(exposed);
        router.route_tagged_role(request, None, String::new(), "test".into(), "main").await
    })
    .await
    .expect("the exposed chain member serves");
    assert_eq!(info.effective_provider.as_deref(), Some("deep"));
    assert!(info.failed_attempts[0].error.contains("not in the LAN expose list"), "{}", info.failed_attempts[0].error);
    assert_eq!(mock.all_paths(), vec!["/deep/v1/chat/completions".to_string()]);

    // A decimal sampling value cannot be shown to reach the route as sent.
    let decimal = serde_json::to_vec(&json!({
        "model": "cloud/attsyn/model-a", "stream": true, "temperature": 0.5,
        "messages": [{"role": "user", "content": "review"}],
    }))
    .unwrap();
    let mock = MockFleet::start().await;
    let router = router_for(&mock, "syn", true);
    let error = send(&router, review("att-decimal", Some(digest(&decimal)), Some(900)), Some(&decimal), &decimal).await.err().expect("decimal refused");
    assert_eq!(refusal(error), Some("payload_not_preserved"));
    assert!(mock.all_paths().is_empty(), "{:?}", mock.all_paths());

    // Routes that would rewrite the payload, or dial before routing, are
    // refused even with a good attestation: local, auto, and the triage model.
    for (request_id, model, want) in [
        ("att-local", "local", "route_rewrites_payload"),
        ("att-auto", "auto", "route_rewrites_payload"),
        ("att-bare", "some-local-key", "route_rewrites_payload"),
    ] {
        let bytes = serde_json::to_vec(&json!({"model": model, "stream": true, "messages": [{"role": "user", "content": "review"}]})).unwrap();
        let mock = MockFleet::start().await;
        let router = router_for(&mock, "syn", true);
        let error = send(&router, review(request_id, Some(digest(&bytes)), Some(900)), Some(&bytes), &bytes).await.err().expect(request_id);
        assert_eq!(refusal(error), Some(want), "{request_id}");
        assert!(mock.all_paths().is_empty(), "{request_id} dialed {:?}", mock.all_paths());
    }
    let triage = serde_json::to_vec(&json!({"model": "cloud/triage", "stream": true, "messages": [{"role": "user", "content": "review"}]})).unwrap();
    // The triage route, by name or by its model, is refused as attestation
    // (before any LAN preview of its fallbacks).
    for (request_id, model) in [("att-triage", "cloud/triage"), ("att-triage-model", "cloud/deep/triage-model")] {
        let named = serde_json::to_vec(&json!({"model": model, "stream": true, "messages": [{"role": "user", "content": "review"}]})).unwrap();
        let mock = MockFleet::start().await;
        let router = router_for(&mock, "syn", true);
        let error = send(&router, review(request_id, Some(digest(&named)), Some(900)), Some(&named), &named).await.err().expect(request_id);
        assert_eq!(refusal(error), Some("triage_never_reviews"), "{request_id}");
        assert!(mock.all_paths().is_empty(), "{:?}", mock.all_paths());
    }

    // An integer a float field rounds is not the attested number.
    let rounded = br#"{"model":"cloud/attsyn/model-a","stream":true,"temperature":9007199254740993,"messages":[{"role":"user","content":"review"}]}"#.to_vec();
    let mock = MockFleet::start().await;
    let router = router_for(&mock, "syn", true);
    let error = send(&router, review("att-rounded", Some(digest(&rounded)), Some(900)), Some(&rounded), &rounded).await.err().expect("rounded refused");
    assert_eq!(refusal(error), Some("payload_not_preserved"));
    assert!(mock.all_paths().is_empty(), "{:?}", mock.all_paths());

    // An integer temperature parses to the same value: still preserved.
    let cold = serde_json::to_vec(&json!({"model": "cloud/attsyn/model-a", "stream": true, "temperature": 0, "messages": [{"role": "user", "content": "review"}]})).unwrap();
    let mock = MockFleet::start().await;
    let router = router_for(&mock, "syn", true);
    send(&router, review("att-cold", Some(digest(&cold)), Some(900)), Some(&cold), &cold).await.expect("temperature 0 is dialed");
    assert_eq!(mock.calls().len(), 1);

    // Payload-converting hops are skipped before they are dialed: the primary
    // fails, the Anthropic-kind and federation-peer stand-ins are refused,
    // DeepInfra serves.
    let mock = MockFleet::start().await;
    let router = router_for(&mock, "down", true);
    let info = send(&router, review("att-walk", Some(digest(&now)), Some(900)), Some(&now), &now).await.expect("DeepInfra serves");
    assert_eq!(info.effective_provider.as_deref(), Some("deep"));
    let failed: Vec<&str> = info.failed_attempts.iter().map(|f| f.provider.as_str()).collect();
    assert_eq!(failed, vec!["attsyn", "attanthro", "attcpu"]);
    assert!(info.failed_attempts[1].error.contains("converts the attested payload"), "{:?}", info.failed_attempts[1].error);
    assert!(info.failed_attempts[2].error.contains("federation peer"), "{:?}", info.failed_attempts[2].error);
    assert_eq!(mock.all_paths(), vec!["/down/v1/chat/completions".to_string(), "/deep/v1/chat/completions".to_string()]);

    // Not opted in: the same stale attestation is dialed as before, the
    // converting stand-ins are dialed too, and cloud/triage still serves
    // non-review chat.
    let mock = MockFleet::start().await;
    let router = router_for(&mock, "syn", false);
    send(&router, review("att-off", Some(digest(&earlier)), Some(900)), Some(&now), &now).await.expect("served as before");
    assert_eq!(mock.all_paths(), vec![syn_call.clone()]);
    let mock = MockFleet::start().await;
    let router = router_for(&mock, "down", false);
    let _ = send(&router, review("att-off-walk", None, Some(900)), Some(&now), &now).await;
    let paths = mock.all_paths();
    assert!(paths.iter().any(|p| p.starts_with("/anthro/")) && paths.iter().any(|p| p.starts_with("/attcpu/")), "{paths:?}");
    let mock = MockFleet::start().await;
    let router = router_for(&mock, "syn", false);
    let info = send(&router, review("att-off-triage", None, None), Some(&triage), &triage).await.expect("triage serves when not opted in");
    assert_eq!(info.model_key, "triage-model");

    // Opted in, seat traffic that is not review work is not checked.
    let mock = MockFleet::start().await;
    let router = router_for(&mock, "syn", true);
    let seat = PimpTrace { row: None, head: None, ..review("att-seat", None, None) };
    send(&router, seat, Some(&now), &now).await.expect("seat chat serves");
    assert_eq!(mock.all_paths(), vec![syn_call]);
}
