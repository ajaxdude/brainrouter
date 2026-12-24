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
    /// Routers built on this thread get a slot that always picks cloud (the
    /// bonsai profile with its server down).
    static CLOUD_SLOT: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Point routers built on this thread at `base` as their local engine.
fn set_local_base(base: Option<String>) {
    LOCAL_BASE.with(|cell| *cell.borrow_mut() = base);
}

/// (path, Authorization) of every fleet dial, for the tenant key tests.
static AUTHS: Mutex<Vec<(String, String)>> = Mutex::new(Vec::new());

/// Path, forwarded `max_tokens` and prompt length of every `/critic/` dial.
static CRITIC_DIALS: Mutex<Vec<(String, Option<u64>, usize)>> = Mutex::new(Vec::new());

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
                                    let auth = request.headers().get("authorization").and_then(|v| v.to_str().ok()).unwrap_or_default().to_string();
                                    AUTHS.lock().unwrap().push((path.clone(), auth));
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
                                    ));
                                    if path.contains("/critic/") {
                                        let prompt = body["messages"][0]["content"].as_str().map_or(0, str::len);
                                        CRITIC_DIALS.lock().unwrap().push((path.clone(), body["max_tokens"].as_u64(), prompt));
                                    }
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
                                    let (status, text) = if path.contains("/void503") {
                                        // Dispatched, then a 503 with no body at all.
                                        (503, String::new())
                                    } else if path.contains("/down") {
                                        (503, "{}".to_string())
                                    } else if path.contains("/http401") {
                                        (401, error_body("Invalid API key provided", "invalid_api_key"))
                                    } else if path.contains("/http403") {
                                        (403, error_body("API key expired or revoked", "permission_error"))
                                    } else if path.contains("/http402") {
                                        (402, error_body("Insufficient credit balance; private synthetic canary br-test-secret-123", "billing_error"))
                                    } else if path.contains("/retry90") || path.contains("/retry120") {
                                        if path.contains("/retry90delayed") {
                                            tokio::time::sleep(std::time::Duration::from_millis(1200)).await;
                                        }
                                        (429, error_body("Too many requests", "rate_limit_error"))
                                    } else if path.contains("/modelthrottle") && body["model"] == "throttled" {
                                        (429, error_body("Too many requests for this model", "rate_limit_error"))
                                    } else if path.contains("/cpuctx") {
                                        // The gateway holds the request instead of clipping the output budget.
                                        (400, json!({"error":{"code":400,"type":"exceed_context_size_error","n_ctx":32768,"n_prompt_tokens":8927,
                                            "n_requested_output_tokens":32768,"message":"HOLD: CPU fallback cannot preserve this request: at least 8927 prompt tokens plus 32768 requested output tokens exceed its 32768-token window. Retry on a reviewer with a larger context window."}}).to_string())
                                    } else if path.contains("/stalled400") {
                                        hold_open = true;
                                        (400, String::new())
                                    } else if path.contains("/http400") {
                                        // The request itself is refused: too long for the model.
                                        (400, error_body("This model's maximum context length is 32768 tokens", "invalid_request_error"))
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
                                    } else if path.contains("/mid503") {
                                        // Dispatched and answering, then the gateway
                                        // reports itself unavailable in-band.
                                        let frame = error_body("Service Unavailable (503)", "server_error");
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
                                    } else if path.contains("/usagelate") {
                                        // Output and a usage frame now; [DONE] 300 ms later.
                                        later = Some("data: [DONE]\n\n".to_string());
                                        (200, "data: {\"choices\":[{\"delta\":{\"content\":\"ok\"}}]}\n\ndata: {\"choices\":[],\"usage\":{\"prompt_tokens\":1,\"completion_tokens\":1,\"total_tokens\":2}}\n\n".to_string())
                                    } else if path.contains("/finisheof") {
                                        // The same, with `[DONE]` as an unterminated last event.
                                        (200, "data: {\"choices\":[{\"delta\":{},\"finish_reason\":\"stop\"}]}\n\ndata: {\"choices\":[],\"usage\":{\"prompt_tokens\":3,\"completion_tokens\":0,\"total_tokens\":3}}\n\ndata: [DONE]".to_string())
                                    } else if path.contains("/finishjson") {
                                        // A non-streaming empty completion with its usage.
                                        (200, json!({"id": "x", "model": "m", "choices": [{"index": 0, "message": {"role": "assistant", "content": ""}, "finish_reason": "stop"}], "usage": {"prompt_tokens": 3, "completion_tokens": 0, "total_tokens": 3}}).to_string())
                                    } else if path.contains("/finishnochoice") {
                                        (200, json!({"id": "x", "model": "m", "choices": [], "usage": {"prompt_tokens": 3, "completion_tokens": 0, "total_tokens": 3}}).to_string())
                                    } else if path.contains("/finishonly") {
                                        // No output at all, but exact final usage.
                                        (200, "data: {\"choices\":[{\"delta\":{},\"finish_reason\":\"stop\"}]}\n\ndata: {\"choices\":[],\"usage\":{\"prompt_tokens\":3,\"completion_tokens\":0,\"total_tokens\":3}}\n\ndata: [DONE]\n\n".to_string())
                                    } else if path.contains("/empty") {
                                        (200, String::new())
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
                                    if path.contains("/retry90") || (path.contains("/modelthrottle") && status == 429) {
                                        response = response.header("retry-after", "90");
                                    } else if path.contains("/retry120") {
                                        response = response.header("retry-after", "120");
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
        record("retry90", format!("{url}/retry90/v1")),
        record("retry120", format!("{url}/retry120/v1")),
        record("eventerr", format!("{url}/eventerr/v1")),
        record("http401", format!("{url}/http401/v1")),
        record("http403", format!("{url}/http403/v1")),
        record("http402", format!("{url}/http402/v1")),
        record("http500", format!("{url}/http500/v1")),
        record("midauth", format!("{url}/midauth/v1")),
        record("midcredit", format!("{url}/midcredit/v1")),
        record("mid5xx", format!("{url}/mid5xx/v1")),
        record("midevent", format!("{url}/midevent/v1")),
        record("mid503", format!("{url}/mid503/v1")),
        record("void503", format!("{url}/void503/v1")),
        record("rolequota", format!("{url}/rolequota/v1")),
        record("oom", format!("{url}/oom/v1")),
        record("loading", format!("{url}/loading/v1")),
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
        record("injguard", format!("{url}/syn/v1")),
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
    build_router_with_budget(fleet_url, cards, health, providers, Arc::new(brainrouter::provider_budget::ProviderBudget::in_memory()))
}

fn build_router_with_budget(
    fleet_url: &str,
    cards: Arc<RoleCardStore>,
    health: Arc<HealthTracker>,
    providers: Arc<ProviderStore>,
    budget: Arc<brainrouter::provider_budget::ProviderBudget>,
) -> Router {
    let cloud_slot = CLOUD_SLOT.with(|cell| cell.get());
    let classifier = Arc::new(Classifier::new(
        if cloud_slot { "http://127.0.0.1:1".to_string() } else { format!("{fleet_url}/classifier") },
        "default-local".into(),
        Arc::new(AtomicBool::new(cloud_slot)),
        Arc::new(AtomicBool::new(false)),
        None,
    ));
    let slot = Arc::new(brainrouter::decision::DecisionSlot::new(
        DecisionModelConfig {
            enabled: cloud_slot,
            kind: DecisionKind::OpenaiCompatible,
            base_url: cloud_slot.then(|| "http://127.0.0.1:1".to_string()),
            model: cloud_slot.then(|| "bonsai".to_string()),
            prompt_profile: cloud_slot.then(|| "bonsai".to_string()),
            timeout_ms: cloud_slot.then_some(1000),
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
        budget,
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
    run_review_as("fb-test", fleet_url, review_selector, config, human_resolves, trip_open, admission).await
}

/// `run_review_admitted` under its own task id, so a drill armed for it
/// cannot be spent by a concurrent test reviewing as `fb-test`.
async fn run_review_as(
    task_id: &'static str,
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
                    .find(|s| s.task_id == task_id && s.status == ReviewStatus::Escalated);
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
            task_id.into(),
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

// ── B30: proxy-chat failover classes ───────────────────────────────────────

/// Every failure class a cloud hop can return before any output, on the proxy
/// chat path: (class, mock provider). A 503 with a zero-byte body is the
/// ambiguous one: the request was dispatched and nothing came back.
const CHAT_PRE_OUTPUT_CLASSES: [(&str, &str); 14] = [
    ("quota: 429", "limited"),
    ("quota: 429 frame before output", "frame429"),
    ("quota: split error frame after a role opener", "rolequota"),
    ("auth: 401", "http401"),
    ("auth: 403", "http403"),
    ("credit: 402", "http402"),
    ("5xx: 500", "http500"),
    ("5xx: 500 out of memory", "oom"),
    ("ambiguous 503 after dispatch: zero-byte body", "void503"),
    ("503 after dispatch: `{}` body", "down"),
    ("5xx: 503 loading", "loading"),
    ("stall: headers, then silence", "stall"),
    ("reset before output", "reset"),
    ("timeout: no headers", "hang"),
];

/// The response metadata a caller sees: the server's `x-brainrouter-provider`
/// header is the registry id, else the effective provider.
fn served_provider(info: &brainrouter::router::RouteInfo) -> Option<String> {
    info.provider.clone().or_else(|| info.effective_provider.clone())
}

/// Before output, every class fails over to the next hop, which serves; the
/// failed hop is dialed once, local inference never, and the route names the
/// provider and model that actually served.
#[tokio::test]
async fn every_chat_failure_class_before_output_fails_over_to_the_next_hop() {
    isolate_user_state();
    let mut checks = Vec::new();
    for (class, provider) in CHAT_PRE_OUTPUT_CLASSES {
        checks.push(tokio::spawn(async move {
            let fleet = MockFleet::start().await;
            let router = proxy_router(&fleet, format!("{}/local/v1", fleet.url), &["cloud/deep/model-b"], false, Arc::new(HealthTracker::new()));
            let (response, info) = proxy_chat(&router, &format!("cloud/{provider}/model-a"))
                .await
                .unwrap_or_else(|e| panic!("{class}: {e:#}"));
            assert_eq!(served_provider(&info).as_deref(), Some("deep"), "{class}");
            assert_eq!(info.model_key, "model-b", "{class}");
            let failed: Vec<&str> = info.failed_attempts.iter().map(|a| a.provider.as_str()).collect();
            assert_eq!(failed, vec![provider], "{class}");
            assert!(info.display().contains("model-b"), "{class}: {}", info.display());
            let brainrouter::provider::ProviderResponse::Stream(mut stream) = response;
            let mut text = String::new();
            while let Some(chunk) = futures_util::StreamExt::next(&mut stream).await {
                text.push_str(&String::from_utf8_lossy(&chunk.unwrap_or_else(|e| panic!("{class}: {e:#}"))));
            }
            assert!(text.contains("approved"), "{class}: {text}");
            let calls: Vec<String> = fleet.calls().into_iter().map(|(path, _)| path).collect();
            assert!(!calls.iter().any(|path| path.starts_with("/local/")), "{class}: {calls:?}");
            assert_eq!(calls.iter().filter(|path| path.starts_with("/deep/")).count(), 1, "{class}: {calls:?}");
            if provider != "reset" {
                let dials = calls.iter().filter(|path| path.starts_with(&format!("/{provider}/"))).count();
                assert_eq!(dials, 1, "{class}: the failed hop is not redialed: {calls:?}");
            }
        }));
    }
    for check in checks {
        check.await.unwrap();
    }
}

/// After output, no class is replayed on the next hop: the caller keeps the
/// provider that served, sees the failure in the stream, and the chain is
/// never dialed. Includes a 503 that arrives after the answer started.
#[tokio::test]
async fn no_chat_failure_class_after_output_is_replayed() {
    isolate_user_state();
    let mut checks = Vec::new();
    for (class, provider) in [
        ("quota", "midquota"),
        ("auth", "midauth"),
        ("credit", "midcredit"),
        ("credit, event-named", "midevent"),
        ("5xx", "mid5xx"),
        ("ambiguous 503 after output", "mid503"),
        ("reset", "midreset"),
    ] {
        checks.push(tokio::spawn(async move {
            let fleet = MockFleet::start().await;
            let router = proxy_router(&fleet, format!("{}/local/v1", fleet.url), &["cloud/deep/model-b"], false, Arc::new(HealthTracker::new()));
            let (response, info) = proxy_chat(&router, &format!("cloud/{provider}/model-a"))
                .await
                .unwrap_or_else(|e| panic!("{class}: committed on output: {e:#}"));
            assert_eq!(served_provider(&info).as_deref(), Some(provider), "{class}");
            assert!(info.failed_attempts.is_empty(), "{class}");
            let brainrouter::provider::ProviderResponse::Stream(mut stream) = response;
            let mut text = String::new();
            let mut failed = false;
            while let Some(chunk) = futures_util::StreamExt::next(&mut stream).await {
                match chunk {
                    Ok(bytes) => text.push_str(&String::from_utf8_lossy(&bytes)),
                    Err(_) => failed = true,
                }
            }
            assert!(text.contains("appro"), "{class}: the started answer reaches the caller: {text}");
            assert!(
                failed || text.contains("error") || text.contains("Insufficient"),
                "{class}: the failure is visible to the caller: {text}"
            );
            let calls: Vec<String> = fleet.calls().into_iter().map(|(path, _)| path).collect();
            assert!(!calls.iter().any(|path| path.starts_with("/deep/") || path.starts_with("/local/")), "{class}: replayed: {calls:?}");
        }));
    }
    for check in checks {
        check.await.unwrap();
    }
}

/// A chat that goes silent after output ends with the stall error at the
/// stall deadline (paused clock), and is never replayed on the next hop.
#[tokio::test]
async fn a_chat_that_stalls_after_output_errors_at_the_deadline_and_is_not_replayed() {
    isolate_user_state();
    let fleet = MockFleet::start().await;
    let router = proxy_router(&fleet, format!("{}/local/v1", fleet.url), &["cloud/deep/model-b"], false, Arc::new(HealthTracker::new()));
    let (response, info) = proxy_chat(&router, "cloud/midstall/model-a").await.expect("committed on output");
    assert_eq!(served_provider(&info).as_deref(), Some("midstall"));
    let brainrouter::provider::ProviderResponse::Stream(mut stream) = response;
    let first = futures_util::StreamExt::next(&mut stream).await.unwrap().unwrap();
    assert!(String::from_utf8_lossy(&first).contains("appro"));
    tokio::time::pause();
    let started = tokio::time::Instant::now();
    let error = futures_util::StreamExt::next(&mut stream).await.unwrap().expect_err("the stall surfaces");
    assert!(format!("{error:#}").contains("stalled"), "{error:#}");
    assert!(started.elapsed() >= std::time::Duration::from_secs(180), "{:?}", started.elapsed());
    assert!(futures_util::StreamExt::next(&mut stream).await.is_none(), "the stream ends after the stall");
    let calls: Vec<String> = fleet.calls().into_iter().map(|(path, _)| path).collect();
    assert_eq!(calls, vec!["/midstall/v1/chat/completions".to_string()], "never replayed");
}

/// The deployed cloud policy: `deploy/cpu-review/apply_brainrouter_config.py`
/// output (its tests pin the fixture), parsed as the daemon parses `cloud:`.
fn deployed_cloud_policy() -> brainrouter::config::CloudChatConfig {
    let yaml: serde_yaml::Value =
        serde_yaml::from_str(include_str!("../deploy/cpu-review/tests/applied_policy.yaml")).unwrap();
    serde_yaml::from_value(yaml["cloud"].clone()).unwrap()
}

/// The approved cloud chain, as live: the bare `cloud` selector on the
/// Synthetic gateway, then DeepInfra, then the CPU-only peer, with no local
/// (resident GPU engine) hop. Each hop is dialed in order, once; with the CPU
/// peer down too the caller gets the typed exhaustion error and local
/// inference is never dialed.
#[tokio::test]
async fn the_cloud_chain_is_synthetic_then_deepinfra_then_cpu_and_never_local() {
    isolate_user_state();
    for cpu_up in [true, false] {
        let fleet = MockFleet::start().await;
        let mut synthetic = record("synthetic", format!("{}/limited/v1", fleet.url));
        synthetic.kind = ProviderKind::Manifest;
        synthetic.auto = true;
        let cpu_path = if cpu_up { "cpuslow" } else { "down" };
        let providers = Arc::new(ProviderStore::in_memory_with(vec![
            synthetic,
            record("deepinfra", format!("{}/http402/v1", fleet.url)),
            record_with("cpu", format!("{}/{cpu_path}/v1", fleet.url), true),
        ]));
        set_local_base(Some(format!("{}/local/v1", fleet.url)));
        let mut router = build_router(&fleet.url, Arc::new(RoleCardStore::memory(Default::default())), Arc::new(HealthTracker::new()), providers);
        set_local_base(None);
        let policy = deployed_cloud_policy();
        assert_eq!(policy.fallback_chain, vec!["cloud/deepinfra/deepseek", "cloud/cpu/cpu-review"]);
        assert!(!policy.local_fallback, "no local (resident GPU engine) hop");
        router.install_cloud_chat(policy);
        let result = proxy_chat(&router, "cloud").await;
        let paths: Vec<String> = fleet.calls().into_iter().map(|(path, _)| path).collect();
        assert_eq!(
            paths,
            vec![
                "/limited/v1/chat/completions".to_string(),
                "/http402/v1/chat/completions".to_string(),
                format!("/{cpu_path}/v1/chat/completions"),
            ],
            "cpu_up={cpu_up}"
        );
        if cpu_up {
            let (_, info) = result.expect("the CPU peer serves");
            assert_eq!(served_provider(&info).as_deref(), Some("cpu"));
            assert_eq!(info.model_key, "cpu-served-model");
            let failed: Vec<&str> = info.failed_attempts.iter().map(|a| a.provider.as_str()).collect();
            assert_eq!(failed, vec!["synthetic", "deepinfra"]);
        } else {
            let error = result.err().expect("every hop failed");
            let exhausted = error.downcast_ref::<brainrouter::router::CloudChatExhausted>().expect("typed exhaustion");
            assert_eq!(exhausted.hops.len(), 3, "{error:#}");
        }
    }
}

/// A disabled CPU peer is skipped, never passed through to the Synthetic
/// gateway under its selector: the walk dials Synthetic and DeepInfra once
/// each, then reports exhaustion.
#[tokio::test]
async fn a_disabled_chain_member_is_skipped_not_passed_through_to_synthetic() {
    isolate_user_state();
    let fleet = MockFleet::start().await;
    let mut synthetic = record("synthetic", format!("{}/http500/v1", fleet.url));
    synthetic.kind = ProviderKind::Manifest;
    synthetic.auto = true;
    let mut cpu = record_with("cpu", format!("{}/cpuslow/v1", fleet.url), true);
    cpu.enabled = false;
    let providers = Arc::new(ProviderStore::in_memory_with(vec![
        synthetic,
        record("deepinfra", format!("{}/http402/v1", fleet.url)),
        cpu,
    ]));
    set_local_base(Some(format!("{}/local/v1", fleet.url)));
    let mut router = build_router(&fleet.url, Arc::new(RoleCardStore::memory(Default::default())), Arc::new(HealthTracker::new()), providers);
    set_local_base(None);
    router.install_cloud_chat(deployed_cloud_policy());
    let error = proxy_chat(&router, "cloud").await.err().expect("no hop is left");
    assert!(error.downcast_ref::<brainrouter::router::CloudChatExhausted>().is_some(), "{error:#}");
    let calls = fleet.calls();
    assert_eq!(
        calls,
        vec![
            ("/http500/v1/chat/completions".to_string(), "auto".to_string()),
            ("/http402/v1/chat/completions".to_string(), "deepseek".to_string()),
        ],
    );
}

/// A CPU peer removed from the registry: its `cpu/cpu-review` hop is never
/// passed through to Synthetic, whether the walk began on Synthetic (cloud
/// seat) or on DeepInfra (a failing local seat's first stand-in).
#[tokio::test]
async fn a_removed_chain_provider_is_never_passed_through_to_synthetic() {
    isolate_user_state();
    for (model, synthetic_path, expected) in [
        ("cloud", "http500", vec!["/http500/v1/chat/completions", "/http402/v1/chat/completions"]),
        ("local", "syn", vec!["/down/v1/chat/completions", "/http402/v1/chat/completions"]),
    ] {
        let fleet = MockFleet::start().await;
        let mut synthetic = record("synthetic", format!("{}/{synthetic_path}/v1", fleet.url));
        synthetic.kind = ProviderKind::Manifest;
        synthetic.auto = true;
        let providers = Arc::new(ProviderStore::in_memory_with(vec![
            synthetic,
            record("deepinfra", format!("{}/http402/v1", fleet.url)),
        ]));
        set_local_base(Some(format!("{}/down/v1", fleet.url)));
        let mut router = build_router(&fleet.url, Arc::new(RoleCardStore::memory(Default::default())), Arc::new(HealthTracker::new()), providers);
        set_local_base(None);
        router.install_cloud_chat(deployed_cloud_policy());
        assert!(proxy_chat(&router, model).await.is_err(), "{model}: no hop is left");
        let paths: Vec<String> = fleet.calls().into_iter().map(|(path, _)| path).collect();
        assert_eq!(paths, expected, "{model}");
    }
}

/// The review chain with the CPU peer removed: its `cpu/cpu-review` hop is
/// skipped, never sent to the Synthetic gateway as a passthrough model.
#[tokio::test]
async fn a_review_never_passes_a_removed_chain_provider_through_to_synthetic() {
    isolate_user_state();
    let fleet = MockFleet::start().await;
    let (_dir, cwd) = Dir::new();
    let mut synthetic = record("synthetic", format!("{}/http500/v1", fleet.url));
    synthetic.kind = ProviderKind::Manifest;
    synthetic.auto = true;
    let records = vec![synthetic, record("deepinfra", format!("{}/http402/v1", fleet.url))];
    let cards = Arc::new(RoleCardStore::memory(Default::default()));
    cards.set_assignment(GLOBAL_SCOPE, Role::Review, "cloud").unwrap();
    let sessions = Arc::new(SessionManager::new());
    let router = Arc::new(build_router(
        &fleet.url,
        cards.clone(),
        Arc::new(HealthTracker::new()),
        Arc::new(ProviderStore::in_memory_with(records.clone())),
    ));
    let service = Arc::new(ReviewService::new(
        router,
        sessions.clone(),
        cards,
        config_with_chain(&["cloud/deepinfra/deepseek", "cloud/cpu/cpu-review"]),
        Default::default(),
        Arc::new(ProviderStore::in_memory_with(records)),
        "default-local".to_string(),
    ));
    let (svc, watchers) = (Arc::clone(&service), Arc::clone(&sessions));
    tokio::spawn(async move {
        for _ in 0..5000 {
            if let Some(s) = watchers.list_sessions().into_iter().find(|s| s.status == ReviewStatus::Escalated) {
                svc.resolve_session(&s.id, "test human: ok".into()).unwrap();
                return;
            }
            tokio::time::sleep(std::time::Duration::from_millis(2)).await;
        }
    });
    tokio::time::timeout(
        std::time::Duration::from_secs(30),
        service.start_review("fb-test".into(), "removed peer".into(), None, vec![], cwd.to_str().unwrap().into()),
    )
    .await
    .expect("review finishes")
    .unwrap();
    let calls = fleet.calls();
    assert!(calls.iter().any(|(path, _)| path.starts_with("/http402/")), "DeepInfra is walked: {calls:?}");
    assert!(!calls.iter().any(|(_, model)| model.contains("cpu")), "never passed through: {calls:?}");
}

/// An `auto` review the slot sends to cloud walks the approved chain
/// (Synthetic, DeepInfra, CPU) like a `cloud` review card, and never the
/// local engine.
#[tokio::test]
async fn an_auto_review_routed_to_cloud_walks_the_cloud_chain() {
    isolate_user_state();
    let fleet = MockFleet::start().await;
    let mut synthetic = record("synthetic", format!("{}/limited/v1", fleet.url));
    synthetic.kind = ProviderKind::Manifest;
    synthetic.auto = true;
    let providers = Arc::new(ProviderStore::in_memory_with(vec![
        synthetic,
        record("deepinfra", format!("{}/http402/v1", fleet.url)),
        record_with("cpu", format!("{}/cpuslow/v1", fleet.url), true),
    ]));
    let cards = Arc::new(RoleCardStore::memory(Default::default()));
    cards.set_assignment(GLOBAL_SCOPE, Role::Review, "auto").unwrap();
    set_local_base(Some(format!("{}/local/v1", fleet.url)));
    CLOUD_SLOT.with(|cell| cell.set(true));
    let mut router = build_router(&fleet.url, cards, Arc::new(HealthTracker::new()), providers);
    CLOUD_SLOT.with(|cell| cell.set(false));
    set_local_base(None);
    router.install_cloud_chat(deployed_cloud_policy());
    let request: brainrouter::types::ChatCompletionRequest = serde_json::from_value(json!({
        "model": "auto", "stream": true, "messages": [{"role": "user", "content": "hi"}]
    }))
    .unwrap();
    let (_, info) = router
        .route_tagged_role(request, None, String::new(), "test".into(), "review")
        .await
        .expect("the CPU peer serves");
    let paths: Vec<String> = fleet.calls().into_iter().map(|(path, _)| path).collect();
    assert_eq!(
        paths,
        vec![
            "/limited/v1/chat/completions".to_string(),
            "/http402/v1/chat/completions".to_string(),
            "/cpuslow/v1/chat/completions".to_string(),
        ]
    );
    assert_eq!(served_provider(&info).as_deref(), Some("cpu"));
}

/// A review chain member is resolved strictly at dispatch too: a provider
/// removed after the readiness check fails the hop with no dial, never a
/// passthrough of `cpu/cpu-review` to the Synthetic gateway.
#[tokio::test]
async fn a_chain_member_whose_provider_is_gone_is_never_dialed() {
    isolate_user_state();
    let fleet = MockFleet::start().await;
    let mut synthetic = record("synthetic", format!("{}/local/v1", fleet.url));
    synthetic.kind = ProviderKind::Manifest;
    synthetic.auto = true;
    let providers = Arc::new(ProviderStore::in_memory_with(vec![synthetic]));
    let router = build_router(&fleet.url, Arc::new(RoleCardStore::memory(Default::default())), Arc::new(HealthTracker::new()), providers);
    let member = brainrouter::roles::ModelChoice::Cloud { model: Some("cpu/cpu-review".into()) };
    let request: brainrouter::types::ChatCompletionRequest = serde_json::from_value(json!({
        "model": "cloud", "stream": true, "messages": [{"role": "user", "content": "hi"}]
    }))
    .unwrap();
    assert!(router.route_chain_member(request, &member, None, String::new()).await.is_err());
    assert_eq!(fleet.calls(), vec![], "nothing dialed");
}

/// A walk whose first hop names a chain member whose provider is gone (the
/// local-seat stand-in walk after DeepInfra is removed) skips it for the next
/// member, never sending `deepinfra/deepseek` to Synthetic as a passthrough.
#[tokio::test]
async fn a_walk_from_a_removed_chain_member_skips_to_the_next_member() {
    isolate_user_state();
    let fleet = MockFleet::start().await;
    let mut synthetic = record("synthetic", format!("{}/local/v1", fleet.url));
    synthetic.kind = ProviderKind::Manifest;
    synthetic.auto = true;
    let providers = Arc::new(ProviderStore::in_memory_with(vec![
        synthetic,
        record_with("cpu", format!("{}/cpuslow/v1", fleet.url), true),
    ]));
    let mut router = build_router(&fleet.url, Arc::new(RoleCardStore::memory(Default::default())), Arc::new(HealthTracker::new()), providers);
    router.install_cloud_chat(deployed_cloud_policy());
    let (_, info) = proxy_chat(&router, "cloud/deepinfra/deepseek").await.expect("the CPU peer serves");
    let paths: Vec<String> = fleet.calls().into_iter().map(|(path, _)| path).collect();
    assert_eq!(paths, vec!["/cpuslow/v1/chat/completions".to_string()]);
    assert_eq!(served_provider(&info).as_deref(), Some("cpu"));
}

/// The LAN exposure preview of an `auto` review the slot sends to cloud
/// lists the chain it will walk (the CPU peer included) and no local hop.
#[tokio::test]
async fn the_lan_preview_of_a_cloud_routed_auto_review_is_its_cloud_chain() {
    isolate_user_state();
    let fleet = MockFleet::start().await;
    let mut synthetic = record("synthetic", format!("{}/local/v1", fleet.url));
    synthetic.kind = ProviderKind::Manifest;
    synthetic.auto = true;
    let providers = Arc::new(ProviderStore::in_memory_with(vec![
        synthetic,
        record("deepinfra", format!("{}/http402/v1", fleet.url)),
        record_with("cpu", format!("{}/cpuslow/v1", fleet.url), true),
    ]));
    let cards = Arc::new(RoleCardStore::memory(Default::default()));
    cards.set_assignment(GLOBAL_SCOPE, Role::Review, "auto").unwrap();
    CLOUD_SLOT.with(|cell| cell.set(true));
    let mut router = build_router(&fleet.url, cards, Arc::new(HealthTracker::new()), providers);
    CLOUD_SLOT.with(|cell| cell.set(false));
    router.install_cloud_chat(deployed_cloud_policy());
    let request: brainrouter::types::ChatCompletionRequest =
        serde_json::from_value(json!({"model": "auto", "messages": [{"role": "user", "content": "hi"}]})).unwrap();
    let seen = router.expose_candidates(&request, "review", "").await;
    assert!(seen.iter().any(|model| model.contains("cpu-review")), "{seen:?}");
    assert!(!seen.contains(&"default-local".to_string()), "{seen:?}");
}

/// ... and, like dispatch, it leaves out a chain hop that is the triage
/// model under an alias: a review never dials it.
#[tokio::test]
async fn the_lan_preview_of_a_cloud_routed_auto_review_skips_the_triage_model() {
    isolate_user_state();
    let fleet = MockFleet::start().await;
    let mut synthetic = record("synthetic", format!("{}/local/v1", fleet.url));
    synthetic.kind = ProviderKind::Manifest;
    synthetic.auto = true;
    let mut deepinfra = record("deepinfra", format!("{}/http402/v1", fleet.url));
    deepinfra.models = vec![serde_json::from_value(json!({"id": "triage-canonical", "alias": "oss"})).unwrap()];
    let providers = Arc::new(ProviderStore::in_memory_with(vec![
        synthetic,
        deepinfra,
        record_with("cpu", format!("{}/cpuslow/v1", fleet.url), true),
    ]));
    // The slot-routed `auto` card and a `cloud` card preview alike.
    for card in ["auto", "cloud"] {
        let cards = Arc::new(RoleCardStore::memory(Default::default()));
        cards.set_assignment(GLOBAL_SCOPE, Role::Review, card).unwrap();
        CLOUD_SLOT.with(|cell| cell.set(true));
        let mut router = build_router(&fleet.url, cards, Arc::new(HealthTracker::new()), providers.clone());
        CLOUD_SLOT.with(|cell| cell.set(false));
        router.install_cloud_chat(brainrouter::config::CloudChatConfig {
            fallback_chain: vec!["cloud/deepinfra/oss".into(), "cloud/cpu/cpu-review".into()],
            local_fallback: false,
            triage_model: Some("cloud/deepinfra/triage-canonical".into()),
        });
        let request: brainrouter::types::ChatCompletionRequest =
            serde_json::from_value(json!({"model": "auto", "messages": [{"role": "user", "content": "hi"}]})).unwrap();
        let seen = router.expose_candidates(&request, "review", "").await;
        assert!(seen.iter().any(|model| model.contains("cpu-review")), "{card}: {seen:?}");
        assert!(!seen.iter().any(|model| model == "oss" || model.contains("triage-canonical")), "{card}: {seen:?}");
    }
}

/// The LAN preview resolves a chain-member primary strictly, like dispatch:
/// with DeepInfra removed it requires the CPU peer that will serve, not a
/// `deepinfra/deepseek` passthrough on Synthetic.
#[tokio::test]
async fn the_lan_preview_of_a_removed_chain_member_is_the_rest_of_the_chain() {
    isolate_user_state();
    let fleet = MockFleet::start().await;
    let mut synthetic = record("synthetic", format!("{}/local/v1", fleet.url));
    synthetic.kind = ProviderKind::Manifest;
    synthetic.auto = true;
    let providers = Arc::new(ProviderStore::in_memory_with(vec![
        synthetic,
        record_with("cpu", format!("{}/cpuslow/v1", fleet.url), true),
    ]));
    let mut router = build_router(&fleet.url, Arc::new(RoleCardStore::memory(Default::default())), Arc::new(HealthTracker::new()), providers);
    router.install_cloud_chat(deployed_cloud_policy());
    let request: brainrouter::types::ChatCompletionRequest = serde_json::from_value(
        json!({"model": "cloud/deepinfra/deepseek", "messages": [{"role": "user", "content": "hi"}]}),
    )
    .unwrap();
    let seen = router.expose_candidates(&request, "main", "").await;
    assert!(seen.iter().any(|model| model.contains("cpu-review")), "{seen:?}");
    assert!(!seen.iter().any(|model| model.contains("deepseek")), "{seen:?}");
}

/// A `review`-tagged `subs` request (role subagent) is still review traffic:
/// its preview skips the triage model as dispatch does.
#[tokio::test]
async fn the_lan_preview_of_review_tagged_subs_skips_the_triage_model() {
    isolate_user_state();
    let fleet = MockFleet::start().await;
    let mut synthetic = record("synthetic", format!("{}/local/v1", fleet.url));
    synthetic.kind = ProviderKind::Manifest;
    synthetic.auto = true;
    let mut deepinfra = record("deepinfra", format!("{}/http402/v1", fleet.url));
    deepinfra.models = vec![serde_json::from_value(json!({"id": "triage-canonical", "alias": "oss"})).unwrap()];
    let providers = Arc::new(ProviderStore::in_memory_with(vec![
        synthetic,
        deepinfra,
        record_with("cpu", format!("{}/cpuslow/v1", fleet.url), true),
    ]));
    let cards = Arc::new(RoleCardStore::memory(Default::default()));
    cards.set_assignment(GLOBAL_SCOPE, Role::Subagent, "cloud").unwrap();
    let mut router = build_router(&fleet.url, cards, Arc::new(HealthTracker::new()), providers);
    router.install_cloud_chat(brainrouter::config::CloudChatConfig {
        fallback_chain: vec!["cloud/deepinfra/oss".into(), "cloud/cpu/cpu-review".into()],
        local_fallback: false,
        triage_model: Some("cloud/deepinfra/triage-canonical".into()),
    });
    let request: brainrouter::types::ChatCompletionRequest =
        serde_json::from_value(json!({"model": "subs", "messages": [{"role": "user", "content": "hi"}]})).unwrap();
    let seen = router.expose_candidates(&request, "review", "").await;
    assert!(seen.iter().any(|model| model.contains("cpu-review")), "{seen:?}");
    assert!(!seen.iter().any(|model| model == "oss" || model.contains("triage-canonical")), "{seen:?}");
}

// ---------------------------------------------------------------------------
// Tenants: a tenant request walks only its own cloud chain, never a local
// engine, dials with its own provider keys on its own breaker, and accrues
// its own spend (its BYO-key spend stays off the operator's provider budget).
// ---------------------------------------------------------------------------

thread_local! {
    /// [`tenant_chat`] hands back the stream unread.
    static KEEP_STREAM: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

fn roomy() -> brainrouter::tenants::Budget {
    brainrouter::tenants::Budget { window_days: 30, warn_usd: 1e12, limit_usd: 1e12 }
}

fn tenant(id: &str, chain: Option<&[&str]>, keys: &[(&str, &str)]) -> Arc<brainrouter::tenants::Scope> {
    Arc::new(brainrouter::tenants::Scope {
        id: id.into(),
        chain: chain.map(|chain| chain.iter().map(|sel| sel.to_string()).collect()),
        provider_keys: keys.iter().map(|(p, k)| (p.to_string(), k.to_string())).collect(),
        budget: roomy(),
        refused: Default::default(),
        dialed: Default::default(),
        dialed_hops: Default::default(),
        spend: Arc::new(brainrouter::tenants::TenantSpend::in_memory()),
    })
}

#[tokio::test]
async fn a_tenant_on_the_default_chain_never_dials_an_unpriced_hop() {
    let fleet_srv = MockFleet::start().await;
    // An unpriced member, then priced `deep`.
    let mut unpriced = record("unpriced", format!("{}/syn/v1", fleet_srv.url));
    unpriced.models = vec![serde_json::from_value(json!({"id": "m"})).unwrap()];
    let scope = tenant("acme", Some(&["cloud/unpriced/m", "cloud/deep/m"]), &[]);
    let run = tenant_chat(&fleet_srv, Some(scope.clone()), "cloud", false, &[], vec![unpriced], Arc::new(HealthTracker::new()), Arc::new(brainrouter::provider_budget::ProviderBudget::in_memory())).await;
    assert_eq!(run.result.unwrap().1.provider.as_deref(), Some("deep"));
    assert_eq!(paths(&run.calls), vec!["/deep/v1/chat/completions"], "an unmetered hop is never dialed for a tenant");
    assert!(scope.spend.spent("acme", 1) > 0.0);
}

#[tokio::test]
async fn a_tenants_own_key_is_not_held_to_the_operator_budget() {
    std::env::set_var("BR_TENANT_TEST_STOP_KEY", "sk-stop");
    let fleet_srv = MockFleet::start().await;
    let budget = Arc::new(brainrouter::provider_budget::ProviderBudget::in_memory());
    let mut capped = priced("capped", format!("{}/deep/v1", fleet_srv.url));
    capped.monthly_budget_usd = Some(0.5);
    capped.budget_mode = BudgetMode::Stop;
    budget.record("capped", 1.0, false, 1, 1).unwrap();
    let scope = tenant("acme", Some(&["cloud/capped/m"]), &[("capped", "env:BR_TENANT_TEST_STOP_KEY")]);
    let run = tenant_chat(&fleet_srv, Some(scope), "cloud", false, &[], vec![capped.clone()], Arc::new(HealthTracker::new()), budget.clone()).await;
    assert_eq!(run.result.expect("served on the tenant's own key").1.provider.as_deref(), Some("capped"));
    // On the shared key the operator's stop still holds.
    let run = tenant_chat(&fleet_srv, Some(tenant("beta", Some(&["cloud/capped/m"]), &[])), "cloud", false, &[], vec![capped], Arc::new(HealthTracker::new()), budget).await;
    assert!(run.result.is_err());
    assert!(run.calls.is_empty(), "refused before the dial: {:?}", run.calls);
}

#[tokio::test]
async fn a_hop_that_dies_before_output_still_bills_the_tenant_its_prompt() {
    let fleet_srv = MockFleet::start().await;
    let extra = || vec![priced("pricedempty", format!("{}/empty/v1", fleet_srv.url))];
    let clean = tenant("acme", Some(&["cloud/deep/m"]), &[]);
    tenant_chat(&fleet_srv, Some(clean.clone()), "cloud", false, &[], extra(), Arc::new(HealthTracker::new()), Arc::new(brainrouter::provider_budget::ProviderBudget::in_memory())).await.result.unwrap();
    let failed_first = tenant("acme", Some(&["cloud/pricedempty/m", "cloud/deep/m"]), &[]);
    let run = tenant_chat(&fleet_srv, Some(failed_first.clone()), "cloud", false, &[], extra(), Arc::new(HealthTracker::new()), Arc::new(brainrouter::provider_budget::ProviderBudget::in_memory())).await;
    assert_eq!(run.result.unwrap().1.provider.as_deref(), Some("deep"));
    assert!(
        failed_first.spend.spent("acme", 1) > clean.spend.spent("acme", 1),
        "the dead hop's prompt is billed on top of the serving hop"
    );
}

#[tokio::test]
async fn a_tenant_never_takes_the_auto_primary_or_an_unnamed_provider() {
    let fleet_srv = MockFleet::start().await;
    let new = || (Arc::new(HealthTracker::new()), Arc::new(brainrouter::provider_budget::ProviderBudget::in_memory()));
    // Even a priced `auto` gateway is a pool pick, and the server's chain is
    // not the tenant's: a scope with no chain dials nothing.
    let (health, budget) = new();
    let run = tenant_chat_on(&fleet_srv, Some("/syn/v1"), Some(tenant("acme", None, &[])), "cloud", false, &["cloud/deep/m"], vec![], health, budget).await;
    assert!(run.result.is_err());
    assert!(run.calls.is_empty(), "nothing dialed: {:?}", run.calls);
    // A hop naming no configured provider is never reinterpreted as another
    // provider's model id (`ghost/m` registered on `other`).
    let mut other = priced("other", format!("{}/syn/v1", fleet_srv.url));
    other.models = vec![serde_json::from_value(json!({"id": "ghost/m", "price": {"in": 1.0, "out": 1.0}})).unwrap()];
    let (health, budget) = new();
    let run = tenant_chat(&fleet_srv, Some(tenant("acme", Some(&["cloud/ghost/m"]), &[])), "cloud", false, &[], vec![other], health, budget).await;
    assert!(run.result.is_err());
    assert!(run.calls.is_empty(), "nothing dialed: {:?}", run.calls);
}

#[tokio::test]
async fn a_cancelled_walk_still_bills_the_prompt_an_upstream_accepted() {
    let fleet_srv = MockFleet::start().await;
    let scope = tenant("acme", Some(&["cloud/pricedstall/m"]), &[]);
    let walk = tenant_chat(
        &fleet_srv,
        Some(scope.clone()),
        "cloud",
        false,
        &[],
        vec![priced("pricedstall", format!("{}/stall/v1", fleet_srv.url))],
        Arc::new(HealthTracker::new()),
        Arc::new(brainrouter::provider_budget::ProviderBudget::in_memory()),
    );
    // The upstream answered 200 and the client gives up during the peek.
    assert!(tokio::time::timeout(std::time::Duration::from_millis(400), walk).await.is_err());
    assert!(scope.spend.spent("acme", 1) > 0.0, "the accepted prompt is billed");
}

#[tokio::test]
async fn alias_pricing_is_tenant_only() {
    let fleet_srv = MockFleet::start().await;
    let mut aliased = record("aliased", format!("{}/deep/v1", fleet_srv.url));
    aliased.models = vec![serde_json::from_value(json!({"id": "canon", "alias": "al", "price": {"in": 1.0, "out": 1.0}})).unwrap()];
    let budget = Arc::new(brainrouter::provider_budget::ProviderBudget::in_memory());
    tenant_chat(&fleet_srv, None, "cloud/aliased/al", false, &[], vec![aliased.clone()], Arc::new(HealthTracker::new()), budget.clone()).await.result.unwrap();
    assert_eq!(budget.spent("aliased"), 0.0, "untenanted accounting is unchanged");
    let scope = tenant("acme", Some(&["cloud/aliased/al"]), &[]);
    let run = tenant_chat(&fleet_srv, Some(scope.clone()), "cloud", false, &[], vec![aliased.clone()], Arc::new(HealthTracker::new()), budget).await;
    run.result.unwrap();
    assert!(scope.spend.spent("acme", 1) > 0.0, "a tenant hop named by alias is priced");
    assert_eq!(run.calls.last().map(|(_, model)| model.as_str()), Some("canon"), "and dials the model it priced");

    // An exact id beats another model's alias, for price and wire alike.
    let mut both = aliased;
    both.models.push(serde_json::from_value(json!({"id": "al", "price": {"in": 1000.0, "out": 1000.0}})).unwrap());
    let cheap = scope.spend.spent("acme", 1);
    let exact = tenant("acme", Some(&["cloud/aliased/al"]), &[]);
    let run = tenant_chat(&fleet_srv, Some(exact.clone()), "cloud", false, &[], vec![both], Arc::new(HealthTracker::new()), Arc::new(brainrouter::provider_budget::ProviderBudget::in_memory())).await;
    run.result.unwrap();
    assert_eq!(run.calls.last().map(|(_, model)| model.as_str()), Some("al"));
    assert!(exact.spend.spent("acme", 1) > cheap * 100.0, "billed at the exact model's price");
}

fn priced(id: &str, url: String) -> ProviderRecord {
    let mut record = record(id, url);
    record.models = vec![serde_json::from_value(json!({"id": "m", "price": {"in": 1000.0, "out": 1000.0}})).unwrap()];
    record
}

struct TenantRun {
    result: anyhow::Result<(brainrouter::provider::ProviderResponse, brainrouter::router::RouteInfo)>,
    calls: Vec<(String, String)>,
}

/// One proxied chat (model `cloud`) inside `tenant`'s scope, the stream
/// drained so its meter runs.
#[allow(clippy::too_many_arguments)]
async fn tenant_chat(
    fleet_srv: &MockFleet,
    tenant_scope: Option<Arc<brainrouter::tenants::Scope>>,
    model: &str,
    local_fallback: bool,
    chain: &[&str],
    extra: Vec<ProviderRecord>,
    health: Arc<HealthTracker>,
    budget: Arc<brainrouter::provider_budget::ProviderBudget>,
) -> TenantRun {
    tenant_chat_on(fleet_srv, None, tenant_scope, model, local_fallback, chain, extra, health, budget).await
}

/// [`tenant_chat`] with the `auto` gateway served from `gateway` (priced for
/// `auto`) instead of the unpriced rate-limited default.
#[allow(clippy::too_many_arguments)]
async fn tenant_chat_on(
    fleet_srv: &MockFleet,
    gateway_path: Option<&str>,
    tenant_scope: Option<Arc<brainrouter::tenants::Scope>>,
    model: &str,
    local_fallback: bool,
    chain: &[&str],
    extra: Vec<ProviderRecord>,
    health: Arc<HealthTracker>,
    budget: Arc<brainrouter::provider_budget::ProviderBudget>,
) -> TenantRun {
    use futures_util::StreamExt;
    isolate_user_state();
    let before = fleet_srv.calls().len();
    let mut gateway = record("synthetic", format!("{}{}", fleet_srv.url, gateway_path.unwrap_or("/limited/v1")));
    if gateway_path.is_some() {
        gateway.models = vec![serde_json::from_value(json!({"id": "auto", "price": {"in": 1.0, "out": 1.0}})).unwrap()];
    }
    gateway.kind = ProviderKind::Manifest;
    gateway.auto = true;
    let mut records = vec![
        gateway,
        priced("deep", format!("{}/deep/v1", fleet_srv.url)),
        priced("down", format!("{}/down/v1", fleet_srv.url)),
    ];
    records.extend(extra);
    let providers = Arc::new(ProviderStore::in_memory_with(records));
    let cards = Arc::new(RoleCardStore::memory(Default::default()));
    let mut router = build_router_with_budget(&fleet_srv.url, cards, health, providers, budget);
    router.install_cloud_chat(brainrouter::config::CloudChatConfig {
        fallback_chain: chain.iter().map(|sel| sel.to_string()).collect(),
        local_fallback,
        ..Default::default()
    });
    let request: brainrouter::types::ChatCompletionRequest = serde_json::from_value(json!({
        "model": model,
        "stream": true,
        "messages": [{"role": "user", "content": "hi"}]
    }))
    .unwrap();
    let mut result = brainrouter::tenants::scope(
        tenant_scope,
        router.route_tagged_role(request, None, String::new(), "test".into(), "main"),
    )
    .await;
    if let (false, Ok((brainrouter::provider::ProviderResponse::Stream(stream), _))) = (KEEP_STREAM.with(|c| c.get()), &mut result) {
        while stream.next().await.is_some() {}
    }
    TenantRun { result, calls: fleet_srv.calls()[before..].to_vec() }
}

fn paths(calls: &[(String, String)]) -> Vec<&str> {
    calls.iter().map(|(path, _)| path.as_str()).collect()
}

#[tokio::test]
async fn a_tenant_routes_only_on_its_own_chain() {
    let fleet_srv = MockFleet::start().await;
    let health = Arc::new(HealthTracker::new());
    let budget = Arc::new(brainrouter::provider_budget::ProviderBudget::in_memory());
    let scope = tenant("acme", Some(&["cloud/deep/m"]), &[]);
    let run = tenant_chat(&fleet_srv, Some(scope), "cloud", false, &["cloud/down/m"], vec![], health.clone(), budget.clone()).await;
    let (_, info) = run.result.expect("the tenant's chain serves the chat");
    assert_eq!(info.provider.as_deref(), Some("deep"));
    assert_eq!(paths(&run.calls), vec!["/deep/v1/chat/completions"], "no server-chain hop is dialed");

    // Whatever model it names, a tenant still walks only its own chain.
    let scope = tenant("acme", Some(&["cloud/deep/m"]), &[]);
    let run = tenant_chat(&fleet_srv, Some(scope), "default-local", true, &[], vec![], health, budget).await;
    run.result.expect("served on the tenant chain");
    assert_eq!(paths(&run.calls), vec!["/deep/v1/chat/completions"]);
}

#[tokio::test]
async fn a_tenant_never_runs_on_a_local_engine() {
    let fleet_srv = MockFleet::start().await;
    let health = Arc::new(HealthTracker::new());
    let budget = Arc::new(brainrouter::provider_budget::ProviderBudget::in_memory());
    // A dead chain with the server's local hop on: the tenant must not reach it.
    let run = tenant_chat(&fleet_srv, Some(tenant("acme", Some(&["cloud/down/m"]), &[])), "cloud", true, &["cloud/down/m"], vec![], health.clone(), budget.clone()).await;
    assert!(run.result.is_err(), "every cloud hop failed and no local hop ran");
    assert_eq!(paths(&run.calls), vec!["/down/v1/chat/completions"], "the gateway is not dialed either");

    // The same request without a tenant keeps today's local hop.
    let run = tenant_chat(&fleet_srv, None, "cloud", true, &["cloud/down/m"], vec![], health, budget).await;
    let (_, info) = run.result.expect("the local hop serves an untenanted chat");
    assert_eq!(info.effective_provider.as_deref(), Some("llama-swap"));
}

#[tokio::test]
async fn a_tenant_dials_with_its_own_provider_key_and_breaker() {
    std::env::set_var("BR_TENANT_TEST_SHARED_KEY", "sk-shared");
    std::env::set_var("BR_TENANT_TEST_ACME_KEY", "sk-acme");
    let fleet_srv = MockFleet::start().await;
    let health = Arc::new(HealthTracker::new());
    let budget = Arc::new(brainrouter::provider_budget::ProviderBudget::in_memory());
    let mut byo = priced("byo", format!("{}/byo-acme/v1", fleet_srv.url));
    byo.credential_id = Some("env:BR_TENANT_TEST_SHARED_KEY".into());
    let mut refused = priced("byo401", format!("{}/http401/v1", fleet_srv.url));
    refused.credential_id = Some("env:BR_TENANT_TEST_SHARED_KEY".into());
    let extra = || vec![byo.clone(), refused.clone()];
    let keys: &[(&str, &str)] = &[("byo", "env:BR_TENANT_TEST_ACME_KEY"), ("byo401", "env:BR_TENANT_TEST_ACME_KEY")];
    let auth_of = |path: &str| {
        AUTHS.lock().unwrap().iter().rev().find(|(p, _)| p == path).map(|(_, auth)| auth.clone())
    };

    let scope = tenant("acme", Some(&["cloud/byo/m"]), keys);
    tenant_chat(&fleet_srv, Some(scope), "cloud", false, &[], extra(), health.clone(), budget.clone()).await.result.unwrap();
    assert_eq!(auth_of("/byo-acme/v1/chat/completions").as_deref(), Some("Bearer sk-acme"));
    tenant_chat(&fleet_srv, None, "cloud/byo/m", false, &[], extra(), health.clone(), budget.clone()).await.result.unwrap();
    assert_eq!(auth_of("/byo-acme/v1/chat/completions").as_deref(), Some("Bearer sk-shared"), "others keep the shared key");

    // The tenant's own key is refused: it fails over, and only the tenant's
    // breaker for that provider opens.
    let scope = tenant("acme", Some(&["cloud/byo401/m", "cloud/deep/m"]), keys);
    let run = tenant_chat(&fleet_srv, Some(scope), "cloud", false, &[], extra(), health.clone(), budget).await;
    assert_eq!(run.result.unwrap().1.provider.as_deref(), Some("deep"));
    assert_eq!(health.state("byo401"), "healthy", "a tenant's refused key never cools the shared provider");
    assert_eq!(health.state("byo401/tenant:acme"), "open");
}

#[tokio::test]
async fn tenant_spend_is_metered_per_tenant_and_byo_spend_stays_off_the_operator_budget() {
    std::env::set_var("BR_TENANT_TEST_BETA_KEY", "sk-beta");
    let fleet_srv = MockFleet::start().await;
    let health = Arc::new(HealthTracker::new());
    let budget = Arc::new(brainrouter::provider_budget::ProviderBudget::in_memory());
    let extra = || vec![priced("priced", format!("{}/deep/v1", fleet_srv.url)), priced("pricedbyo", format!("{}/deep/v1", fleet_srv.url))];

    let acme = tenant("acme", Some(&["cloud/priced/m"]), &[]);
    tenant_chat(&fleet_srv, Some(acme.clone()), "cloud", false, &[], extra(), health.clone(), budget.clone()).await.result.unwrap();
    let acme_spent = acme.spend.spent("acme", 1);
    assert!(acme_spent > 0.0, "the tenant's spend is metered");
    // The mock reports no usage: the operator's provider budget accrues the
    // estimate, the tenant at least its reservation (prompt + output cap).
    assert!(budget.spent("priced") > 0.0, "a shared-key hop is the operator's spend too");
    assert!(acme_spent >= budget.spent("priced"));

    let beta = Arc::new(brainrouter::tenants::Scope {
        id: "beta".into(),
        chain: Some(vec!["cloud/pricedbyo/m".into()]),
        provider_keys: [("pricedbyo".to_string(), "env:BR_TENANT_TEST_BETA_KEY".to_string())].into(),
        budget: roomy(),
        refused: Default::default(),
        dialed: Default::default(),
        dialed_hops: Default::default(),
        spend: Arc::clone(&acme.spend),
    });
    tenant_chat(&fleet_srv, Some(beta), "cloud", false, &[], extra(), health, budget.clone()).await.result.unwrap();
    assert!(acme.spend.spent("beta", 1) > 0.0, "beta's spend is metered");
    assert_eq!(acme.spend.spent("acme", 1), acme_spent, "beta's spend never lands on acme");
    assert_eq!(budget.spent("pricedbyo"), 0.0, "a BYO-key hop is the tenant's money, not the operator's");
}

#[tokio::test]
async fn a_refused_hop_is_not_billed_and_an_unrecordable_reservation_is_not_dialed() {
    let fleet_srv = MockFleet::start().await;
    let new = || (Arc::new(HealthTracker::new()), Arc::new(brainrouter::provider_budget::ProviderBudget::in_memory()));
    let refusing = || vec![priced("pricedrefuse", format!("{}/http402/v1", fleet_srv.url))];
    let clean = tenant("acme", Some(&["cloud/deep/m"]), &[]);
    let (health, budget) = new();
    tenant_chat(&fleet_srv, Some(clean.clone()), "cloud", false, &[], refusing(), health, budget).await.result.unwrap();
    let refused_first = tenant("acme", Some(&["cloud/pricedrefuse/m", "cloud/deep/m"]), &[]);
    let (health, budget) = new();
    let run = tenant_chat(&fleet_srv, Some(refused_first.clone()), "cloud", false, &[], refusing(), health, budget).await;
    assert_eq!(run.result.unwrap().1.provider.as_deref(), Some("deep"));
    let (clean, refused) = (clean.spend.spent("acme", 1), refused_first.spend.spent("acme", 1));
    assert!((refused - clean).abs() < 1e-6, "an HTTP refusal refunds its reservation: {refused} vs {clean}");

    // The reservation must be on disk before the dial.
    use std::os::unix::fs::PermissionsExt;
    let dir = tempfile::tempdir().unwrap();
    let spend = Arc::new(brainrouter::tenants::TenantSpend::load(dir.path().join("tenant_spend.json")).unwrap());
    std::fs::set_permissions(dir.path(), std::fs::Permissions::from_mode(0o500)).unwrap();
    let scope = Arc::new(brainrouter::tenants::Scope {
        id: "acme".into(),
        chain: Some(vec!["cloud/deep/m".into()]),
        provider_keys: Default::default(),
        budget: roomy(),
        refused: Default::default(),
        dialed: Default::default(),
        dialed_hops: Default::default(),
        spend,
    });
    let (health, budget) = new();
    let run = tenant_chat(&fleet_srv, Some(scope), "cloud", false, &[], vec![], health, budget).await;
    std::fs::set_permissions(dir.path(), std::fs::Permissions::from_mode(0o700)).unwrap();
    assert!(run.result.is_err());
    assert!(run.calls.is_empty(), "nothing dialed without a durable reservation: {:?}", run.calls);
}

#[tokio::test]
async fn a_tenant_reservation_holds_until_billed_and_stops_at_the_limit() {
    let fleet_srv = MockFleet::start().await;
    let new = || (Arc::new(HealthTracker::new()), Arc::new(brainrouter::provider_budget::ProviderBudget::in_memory()));
    // While the accepted stream is unread its prompt stays reserved.
    let scope = tenant("acme", Some(&["cloud/deep/m"]), &[]);
    let (health, budget) = new();
    KEEP_STREAM.with(|c| c.set(true));
    let run = tenant_chat(&fleet_srv, Some(scope.clone()), "cloud", false, &[], vec![], health, budget).await;
    KEEP_STREAM.with(|c| c.set(false));
    let held = run.result.unwrap();
    assert!(scope.spend.spent("acme", 1) > 0.0, "the reservation stands until the meter bills");
    drop(held);
    assert!(scope.spend.spent("acme", 1) > 0.0, "the meter billed the exchange");

    // A 5xx may have been billed upstream: its reservation stays.
    let fivexx = || vec![priced("priced500", format!("{}/http500/v1", fleet_srv.url))];
    let clean = tenant("acme", Some(&["cloud/deep/m"]), &[]);
    let (health, budget) = new();
    tenant_chat(&fleet_srv, Some(clean.clone()), "cloud", false, &[], fivexx(), health, budget).await.result.unwrap();
    let after_500 = tenant("acme", Some(&["cloud/priced500/m", "cloud/deep/m"]), &[]);
    let (health, budget) = new();
    tenant_chat(&fleet_srv, Some(after_500.clone()), "cloud", false, &[], fivexx(), health, budget).await.result.unwrap();
    assert!(after_500.spend.spent("acme", 1) > clean.spend.spent("acme", 1));

    // The hard stop is checked before every dial: a dead hop's retained
    // charge crossing the limit keeps the next hop from dialing.
    let empty = || vec![priced("pricedempty", format!("{}/empty/v1", fleet_srv.url))];
    let probe = tenant("acme", Some(&["cloud/pricedempty/m"]), &[]);
    let (health, budget) = new();
    tenant_chat(&fleet_srv, Some(probe.clone()), "cloud", false, &[], empty(), health, budget).await;
    let one_prompt = probe.spend.spent("acme", 1);
    assert!(one_prompt > 0.0);
    let mut capped = tenant("acme", Some(&["cloud/pricedempty/m", "cloud/deep/m"]), &[]);
    Arc::get_mut(&mut capped).unwrap().budget.limit_usd = 1.5 * one_prompt;
    let (health, budget) = new();
    let run = tenant_chat(&fleet_srv, Some(capped.clone()), "cloud", false, &[], empty(), health, budget).await;
    assert!(run.result.is_err());
    assert_eq!(capped.refused.get(), Some(&brainrouter::tenants::Refusal::BudgetExhausted), "the walk reports the hard stop (402)");
    assert_eq!(paths(&run.calls), vec!["/empty/v1/chat/completions"], "the next hop is not dialed past the stop");
}

#[tokio::test]
async fn a_tenant_hop_with_a_missing_key_is_neither_dialed_nor_billed() {
    let fleet_srv = MockFleet::start().await;
    let scope = tenant("acme", Some(&["cloud/deep/m"]), &[("deep", "env:BR_TENANT_TEST_NEVER_SET")]);
    let run = tenant_chat(&fleet_srv, Some(scope.clone()), "cloud", false, &[], vec![], Arc::new(HealthTracker::new()), Arc::new(brainrouter::provider_budget::ProviderBudget::in_memory())).await;
    assert!(run.result.is_err());
    assert!(run.calls.is_empty(), "{:?}", run.calls);
    assert_eq!(scope.spend.spent("acme", 1), 0.0);

    // A key no request can carry (an embedded newline) fails before the charge.
    std::env::set_var("BR_TENANT_TEST_BAD_KEY", "sk-abc\ndef");
    let scope = tenant("acme", Some(&["cloud/deep/m"]), &[("deep", "env:BR_TENANT_TEST_BAD_KEY")]);
    let run = tenant_chat(&fleet_srv, Some(scope.clone()), "cloud", false, &[], vec![priced("deep", format!("{}/deep/v1", fleet_srv.url))], Arc::new(HealthTracker::new()), Arc::new(brainrouter::provider_budget::ProviderBudget::in_memory())).await;
    assert!(run.result.is_err());
    assert!(run.calls.is_empty(), "{:?}", run.calls);
    assert_eq!(scope.spend.spent("acme", 1), 0.0, "never reserved");

    // An operator-listed LAN peer (the on-demand CPU gateway) serves a tenant.
    let mut peer = priced("peer", format!("{}/deep/v1", fleet_srv.url));
    peer.lan_peer = true;
    let scope = tenant("acme", Some(&["cloud/peer/m"]), &[]);
    let run = tenant_chat(&fleet_srv, Some(scope.clone()), "cloud", false, &[], vec![peer], Arc::new(HealthTracker::new()), Arc::new(brainrouter::provider_budget::ProviderBudget::in_memory())).await;
    assert!(run.result.is_ok(), "{:?}", run.result.err());
    assert_eq!(run.calls.len(), 1, "{:?}", run.calls);
    assert!(scope.spend.spent("acme", 1) > 0.0, "billed");

    // Not an endpoint no request can reach.
    let malformed = priced("malformed", "http://bad host/v1".to_string());
    // A hostless base the endpoint path would complete (`http:/chat/...`).
    let hostless = priced("hostless", "http:".to_string());
    for (id, record) in [("malformed", malformed), ("hostless", hostless)] {
        let selector = format!("cloud/{id}/m");
        let scope = tenant("acme", Some(&[selector.as_str()]), &[]);
        let run = tenant_chat(&fleet_srv, Some(scope.clone()), "cloud", false, &[], vec![record], Arc::new(HealthTracker::new()), Arc::new(brainrouter::provider_budget::ProviderBudget::in_memory())).await;
        assert!(run.result.is_err(), "{id}");
        assert!(run.calls.is_empty(), "{id}: {:?}", run.calls);
        assert_eq!(scope.spend.spent("acme", 1), 0.0, "{id}: never reserved");
    }
}

#[tokio::test]
async fn a_tenant_reserves_its_output_cap_and_sends_text_only() {
    let fleet_srv = MockFleet::start().await;
    let new = || (Arc::new(HealthTracker::new()), Arc::new(brainrouter::provider_budget::ProviderBudget::in_memory()));
    // No max_tokens: the default cap is reserved (and kept by a dead hop).
    let scope = tenant("acme", Some(&["cloud/pricedempty/m"]), &[]);
    let (health, budget) = new();
    let run = tenant_chat(&fleet_srv, Some(scope.clone()), "cloud", false, &[], vec![priced("pricedempty", format!("{}/empty/v1", fleet_srv.url))], health, budget).await;
    assert!(run.result.is_err());
    assert!(scope.spend.spent("acme", 1) >= f64::from(brainrouter::tenants::DEFAULT_MAX_OUTPUT_TOKENS), "$1/token x the output cap");

    // The prompt is held at one token per byte (an upper bound), not an estimate.
    let scope = tenant("acme", Some(&["cloud/pricedempty/m"]), &[]);
    let request: brainrouter::types::ChatCompletionRequest = serde_json::from_value(json!({
        "model": "cloud", "stream": true, "messages": [{"role": "user", "content": "x".repeat(40_000)}]
    }))
    .unwrap();
    let (health, budget) = new();
    let router = build_router_with_budget(&fleet_srv.url, Arc::new(RoleCardStore::memory(Default::default())), health, Arc::new(ProviderStore::in_memory_with(vec![priced("pricedempty", format!("{}/empty/v1", fleet_srv.url))])), budget);
    let result = brainrouter::tenants::scope(Some(scope.clone()), router.route_tagged_role(request, None, String::new(), "test".into(), "main")).await;
    assert!(result.is_err());
    assert!(scope.spend.spent("acme", 1) >= f64::from(brainrouter::tenants::DEFAULT_MAX_OUTPUT_TOKENS) + 40_000.0, "{}", scope.spend.spent("acme", 1));

    // An image part is refused before any dial.
    let scope = tenant("acme", Some(&["cloud/deep/m"]), &[]);
    let request: brainrouter::types::ChatCompletionRequest = serde_json::from_value(json!({
        "model": "cloud", "stream": true,
        "messages": [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": "https://x/y.png"}}]}]
    }))
    .unwrap();
    let before = fleet_srv.calls().len();
    let (health, budget) = new();
    let router = build_router_with_budget(&fleet_srv.url, Arc::new(RoleCardStore::memory(Default::default())), health, Arc::new(ProviderStore::in_memory_with(vec![priced("deep", format!("{}/deep/v1", fleet_srv.url))])), budget);
    let result = brainrouter::tenants::scope(Some(scope.clone()), router.route_tagged_role(request, None, String::new(), "test".into(), "main")).await;
    assert!(result.is_err());
    assert_eq!(scope.refused.get(), Some(&brainrouter::tenants::Refusal::UnsupportedContent));
    assert_eq!(fleet_srv.calls().len(), before, "nothing dialed");
}

#[tokio::test]
async fn usage_releases_the_reservation_only_with_the_terminal_frame() {
    use futures_util::StreamExt;
    let fleet_srv = MockFleet::start().await;
    for read_to_end in [false, true] {
        let scope = tenant("acme", Some(&["cloud/pricedusage/m"]), &[]);
        KEEP_STREAM.with(|c| c.set(true));
        let run = tenant_chat(&fleet_srv, Some(scope.clone()), "cloud", false, &[], vec![priced("pricedusage", format!("{}/usagelate/v1", fleet_srv.url))], Arc::new(HealthTracker::new()), Arc::new(brainrouter::provider_budget::ProviderBudget::in_memory())).await;
        KEEP_STREAM.with(|c| c.set(false));
        let brainrouter::provider::ProviderResponse::Stream(mut stream) = run.result.unwrap().0;
        if read_to_end {
            while stream.next().await.is_some() {}
        } else {
            // The client leaves after the usage frame, before [DONE].
            let mut seen = String::new();
            while !seen.contains("usage") {
                seen.push_str(&String::from_utf8_lossy(&stream.next().await.unwrap().unwrap()));
            }
        }
        drop(stream);
        let spent = scope.spend.spent("acme", 1);
        if read_to_end {
            assert_eq!(spent, 2.0, "final usage ($1/token x 2) replaces the reservation");
        } else {
            assert!(spent >= f64::from(brainrouter::tenants::DEFAULT_MAX_OUTPUT_TOKENS), "interim usage keeps it: {spent}");
        }
    }
}

#[tokio::test]
async fn an_empty_finish_bills_its_reported_usage_not_the_reservation() {
    let fleet_srv = MockFleet::start().await;
    for path in ["finishonly", "finisheof", "finishjson", "finishnochoice"] {
        let scope = tenant("acme", Some(&["cloud/pricedfinish/m"]), &[]);
        let health = Arc::new(HealthTracker::new());
        let budget = Arc::new(brainrouter::provider_budget::ProviderBudget::in_memory());
        let run = tenant_chat(&fleet_srv, Some(scope.clone()), "cloud", false, &[], vec![priced("pricedfinish", format!("{}/{path}/v1", fleet_srv.url))], Arc::clone(&health), Arc::clone(&budget)).await;
        assert_eq!(budget.spent("pricedfinish"), 3.0, "{path}: the operator's key is billed too");
        assert!(run.result.is_err(), "{path}: no output fails over");
        assert_eq!(scope.spend.spent("acme", 1), 3.0, "{path}: $1/token x 3 reported prompt tokens");
        assert_eq!(health.state("pricedfinish"), "healthy", "{path}: a completed empty answer is no outage");
    }
}

#[tokio::test]
async fn a_tenant_error_text_never_cools_down_a_shared_provider() {
    let fleet_srv = MockFleet::start().await;
    // On the operator's key a tenant's failure stays request-scoped: its
    // cause (its cap, its model, its content) may be its alone.
    for path in ["http403", "http402", "http500", "mid5xx"] {
        let health = Arc::new(HealthTracker::new());
        for _ in 0..3 {
            let scope = tenant("acme", Some(&["cloud/shared/m"]), &[]);
            let _ = tenant_chat(&fleet_srv, Some(scope), "cloud", false, &[], vec![priced("shared", format!("{}/{path}/v1", fleet_srv.url))], Arc::clone(&health), Arc::new(brainrouter::provider_budget::ProviderBudget::in_memory())).await;
        }
        assert_eq!(health.state("shared"), "healthy", "{path}");
    }
    // Nor does a tenant's success clear failures its traffic did not record.
    let health = Arc::new(HealthTracker::new());
    health.report_failure("shared");
    health.report_failure("shared");
    assert_eq!(health.state("shared"), "degraded");
    let scope = tenant("acme", Some(&["cloud/shared/m"]), &[]);
    let run = tenant_chat(&fleet_srv, Some(scope), "cloud", false, &[], vec![priced("shared", format!("{}/deep/v1", fleet_srv.url))], Arc::clone(&health), Arc::new(brainrouter::provider_budget::ProviderBudget::in_memory())).await;
    assert!(run.result.is_ok());
    assert_eq!(health.state("shared"), "degraded", "a tenant on the operator's key never resets it");
}

#[tokio::test]
async fn an_unaffordable_hop_does_not_mask_a_dialed_fallback_failure() {
    let fleet_srv = MockFleet::start().await;
    let mut costly = priced("costly", format!("{}/deep/v1", fleet_srv.url));
    costly.models = vec![serde_json::from_value(json!({"id": "m", "price": {"in": 1e15, "out": 1e15}})).unwrap()];
    let scope = tenant("acme", Some(&["cloud/costly/m", "cloud/down/m"]), &[]);
    let run = tenant_chat(&fleet_srv, Some(scope.clone()), "cloud", false, &[], vec![costly, priced("down", format!("{}/down/v1", fleet_srv.url))], Arc::new(HealthTracker::new()), Arc::new(brainrouter::provider_budget::ProviderBudget::in_memory())).await;
    assert!(run.result.is_err());
    assert_eq!(scope.refused.get(), Some(&brainrouter::tenants::Refusal::BudgetExhausted), "the costly hop did not fit");
    assert_eq!(scope.refusal(), None, "the dialed fallback's failure is the answer, not 402");
    // Nothing affordable at all: 402.
    let scope = tenant("acme", Some(&["cloud/costly/m"]), &[]);
    let mut costly = priced("costly", format!("{}/deep/v1", fleet_srv.url));
    costly.models = vec![serde_json::from_value(json!({"id": "m", "price": {"in": 1e15, "out": 1e15}})).unwrap()];
    let _ = tenant_chat(&fleet_srv, Some(scope.clone()), "cloud", false, &[], vec![costly], Arc::new(HealthTracker::new()), Arc::new(brainrouter::provider_budget::ProviderBudget::in_memory())).await;
    assert_eq!(scope.refusal(), Some(brainrouter::tenants::Refusal::BudgetExhausted));
    // A dialed hop fails, then the next does not fit: 402.
    let scope = tenant("acme", Some(&["cloud/down/m", "cloud/costly/m"]), &[]);
    let mut costly = priced("costly", format!("{}/deep/v1", fleet_srv.url));
    costly.models = vec![serde_json::from_value(json!({"id": "m", "price": {"in": 1e15, "out": 1e15}})).unwrap()];
    let _ = tenant_chat(&fleet_srv, Some(scope.clone()), "cloud", false, &[], vec![priced("down", format!("{}/down/v1", fleet_srv.url)), costly], Arc::new(HealthTracker::new()), Arc::new(brainrouter::provider_budget::ProviderBudget::in_memory())).await;
    assert_eq!(scope.refusal(), Some(brainrouter::tenants::Refusal::BudgetExhausted), "the stop after the dial answers");
}

#[tokio::test]
async fn a_tenant_hop_named_twice_is_dialed_once_and_a_refused_connect_is_not_billed() {
    let fleet_srv = MockFleet::start().await;
    let mut down = record("twice", format!("{}/down/v1", fleet_srv.url));
    down.models = vec![serde_json::from_value(json!({"id": "m", "alias": "malias", "price": {"in": 1000.0, "out": 1000.0}})).unwrap()];
    let scope = tenant("acme", Some(&["cloud/twice/m", "cloud/twice/malias"]), &[]);
    let run = tenant_chat(&fleet_srv, Some(scope), "cloud", false, &[], vec![down], Arc::new(HealthTracker::new()), Arc::new(brainrouter::provider_budget::ProviderBudget::in_memory())).await;
    assert!(run.result.is_err());
    assert_eq!(run.calls.len(), 1, "{:?}", run.calls);

    // Nothing listens on port 1: the connection is refused, nothing was sent.
    let scope = tenant("acme", Some(&["cloud/dead/m"]), &[]);
    let run = tenant_chat(&fleet_srv, Some(scope.clone()), "cloud", false, &[], vec![priced("dead", "http://127.0.0.1:1/v1".to_string())], Arc::new(HealthTracker::new()), Arc::new(brainrouter::provider_budget::ProviderBudget::in_memory())).await;
    assert!(run.result.is_err());
    assert_eq!(scope.spend.spent("acme", 1), 0.0);
}

#[tokio::test]
async fn a_tenant_never_dials_a_gateway_auto_even_priced() {
    let fleet_srv = MockFleet::start().await;
    for model in ["auto", "openrouter/auto"] {
        let mut gateway = record("gw", format!("{}/deep/v1", fleet_srv.url));
        gateway.kind = ProviderKind::Manifest;
        gateway.models = vec![serde_json::from_value(json!({"id": model, "price": {"in": 1000.0, "out": 1000.0}})).unwrap()];
        let selector = format!("cloud/gw/{model}");
        let scope = tenant("acme", Some(&[selector.as_str()]), &[]);
        let run = tenant_chat(&fleet_srv, Some(scope.clone()), "cloud", false, &[], vec![gateway], Arc::new(HealthTracker::new()), Arc::new(brainrouter::provider_budget::ProviderBudget::in_memory())).await;
        assert!(run.result.is_err(), "{model}");
        assert!(run.calls.is_empty(), "{model}: {:?}", run.calls);
        assert_eq!(scope.spend.spent("acme", 1), 0.0);
    }
}

#[tokio::test]
async fn a_tenant_tool_exchange_skips_an_anthropic_hop() {
    let fleet_srv = MockFleet::start().await;
    let offered = json!({"model": "cloud", "stream": true, "messages": [{"role": "user", "content": "weather?"}],
        "tools": [{"type": "function", "function": {"name": "w", "parameters": {"type": "object"}}}]});
    let exchange = json!({
        "model": "cloud", "stream": true, "messages": [
            {"role": "user", "content": "weather?"},
            {"role": "assistant", "content": "checking", "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "w", "arguments": "{}"}}]},
            {"role": "tool", "tool_call_id": "c1", "content": "sunny"}
        ]
    });
    for body in [offered, exchange] {
    let mut anthro = priced("anthro", format!("{}/deep/v1", fleet_srv.url));
    anthro.kind = ProviderKind::Anthropic;
    let scope = tenant("acme", Some(&["cloud/anthro/m", "cloud/deep/m"]), &[]);
    let request: brainrouter::types::ChatCompletionRequest = serde_json::from_value(body).unwrap();
    let before = fleet_srv.seen.lock().unwrap().len();
    let router = build_router_with_budget(
        &fleet_srv.url,
        Arc::new(RoleCardStore::memory(Default::default())),
        Arc::new(HealthTracker::new()),
        Arc::new(ProviderStore::in_memory_with(vec![anthro, priced("deep", format!("{}/deep/v1", fleet_srv.url))])),
        Arc::new(brainrouter::provider_budget::ProviderBudget::in_memory()),
    );
    let result = brainrouter::tenants::scope(Some(scope), router.route_tagged_role(request, None, String::new(), "test".into(), "main")).await;
    let (_, info) = result.expect("the OpenAI-format hop serves it");
    assert_eq!(info.provider.as_deref(), Some("deep"));
    let paths: Vec<String> = fleet_srv.seen.lock().unwrap()[before..].iter().map(|(path, _)| path.clone()).collect();
    assert!(paths.iter().all(|p| p.ends_with("/chat/completions")), "the Anthropic hop was never dialed: {paths:?}");
    }
}

#[tokio::test]
async fn a_tenant_never_dials_a_negative_price_loaded_from_disk() {
    let fleet_srv = MockFleet::start().await;
    let mut legacy = record("legacy", format!("{}/deep/v1", fleet_srv.url));
    legacy.models = vec![serde_json::from_value(json!({"id": "m", "price": {"in": -1000.0, "out": -1000.0}})).unwrap()];
    let scope = tenant("acme", Some(&["cloud/legacy/m"]), &[]);
    let run = tenant_chat(&fleet_srv, Some(scope), "cloud", false, &[], vec![legacy], Arc::new(HealthTracker::new()), Arc::new(brainrouter::provider_budget::ProviderBudget::in_memory())).await;
    assert!(run.result.is_err());
    assert!(run.calls.is_empty(), "{:?}", run.calls);
}

/// The deployed chain for a request with no Pimp identity, with a Synthetic
/// gateway of its own id so its failover records can be told apart.
fn b30_chain(fleet: &MockFleet, local_path: &str, synthetic_path: &str, deepinfra_path: &str) -> Router {
    let mut synthetic = record("synthetic-b30", format!("{}/{synthetic_path}/v1", fleet.url));
    synthetic.kind = ProviderKind::Manifest;
    synthetic.auto = true;
    let providers = Arc::new(ProviderStore::in_memory_with(vec![
        synthetic,
        record("deepinfra", format!("{}/{deepinfra_path}/v1", fleet.url)),
        record_with("cpu", format!("{}/cpuslow/v1", fleet.url), true),
    ]));
    set_local_base(Some(format!("{}/{local_path}/v1", fleet.url)));
    let mut router = build_router(&fleet.url, Arc::new(RoleCardStore::memory(Default::default())), Arc::new(HealthTracker::new()), providers);
    set_local_base(None);
    router.install_cloud_chat(deployed_cloud_policy());
    router
}

/// Every failover in the failover trace (shared by this process's tests), as
/// `[event, hop, provider, model, status, reason]` lines grouped by its id.
fn failovers() -> Vec<Vec<Value>> {
    let path = brainrouter::provider::fault_inject::trace_path().with_file_name("failover-trace.jsonl");
    let mut groups: Vec<(Value, Vec<Value>)> = Vec::new();
    for line in std::fs::read_to_string(path).unwrap_or_default().lines() {
        let line: Value = serde_json::from_str(line).unwrap();
        let row = json!([line["event"], line["hop"], line["provider"], line["model"], line["status"], line["reason"]]);
        match groups.iter_mut().find(|(id, _)| *id == line["failover"]) {
            Some((_, rows)) => rows.push(row),
            None => groups.push((line["failover"].clone(), vec![row])),
        }
    }
    groups.into_iter().map(|(_, rows)| rows).collect()
}

/// B30: when every cloud target refused the request itself (a 400 for a
/// prompt too long), the walk ends without waking the on-demand CPU engine,
/// which would refuse it too after minutes of loading. The failed hops are
/// traced with their models.
#[tokio::test]
async fn a_request_every_cloud_refused_never_wakes_the_cpu_engine() {
    isolate_user_state();
    let fleet = MockFleet::start().await;
    let router = b30_chain(&fleet, "local", "http400", "http400di");
    let started = std::time::Instant::now();
    let error = proxy_chat(&router, "cloud").await.err().expect("no target accepts the request");
    assert!(started.elapsed() < std::time::Duration::from_secs(10), "{:?}", started.elapsed());
    let paths: Vec<String> = fleet.calls().into_iter().map(|(path, _)| path).collect();
    assert_eq!(paths, vec!["/http400/v1/chat/completions".to_string(), "/http400di/v1/chat/completions".to_string()], "the CPU engine is never dialed");
    let exhausted = error.downcast_ref::<brainrouter::router::CloudChatExhausted>().expect("typed exhaustion");
    assert_eq!(exhausted.hops.len(), 3, "{error:#}");
    assert!(exhausted.hops[2].1.contains("refused the request itself"), "{error:#}");
    let expected = vec![
        json!(["failed", 0, "synthetic-b30", "auto", 400, "upstream_4xx"]),
        json!(["failed", 1, "deepinfra", "deepseek", 400, "upstream_4xx"]),
        json!(["failed", 2, "cpu", "cpu-review", null, "other"]),
        json!(["error", null, null, null, null, "exhausted"]),
    ];
    let traced = failovers();
    assert!(traced.contains(&expected), "{traced:#?}");
}

#[tokio::test]
async fn a_stalled_http_400_body_does_not_skip_the_cpu_engine() {
    isolate_user_state();
    let fleet = MockFleet::start().await;
    let router = b30_chain(&fleet, "local", "stalled400", "http400di");
    let (_, info) = proxy_chat(&router, "cloud").await.expect("the CPU engine serves");
    assert_eq!(served_provider(&info).as_deref(), Some("cpu"));
    let reason = &info.failed_attempts[0].error;
    assert!(reason.contains("error body stalled"), "{reason}");
    let paths: Vec<String> = fleet.calls().into_iter().map(|(path, _)| path).collect();
    assert_eq!(paths, ["/stalled400/v1/chat/completions", "/http400di/v1/chat/completions", "/cpuslow/v1/chat/completions"]);
}

#[tokio::test]
async fn exhaustion_uses_earliest_known_retry_and_does_not_expose_upstream_secrets() {
    isolate_user_state();
    let fleet = MockFleet::start().await;
    let health = Arc::new(HealthTracker::new());
    let logs = LogBuf::default();
    let subscriber = tracing_subscriber::fmt().with_writer(logs.clone()).with_ansi(false).finish();
    let _guard = tracing::subscriber::set_default(subscriber);
    let router = proxy_router(&fleet, format!("{}/down/v1", fleet.url), &[], false, Arc::clone(&health));
    for _ in 0..2 {
        let error = proxy_chat(&router, "cloud/http402/model-a").await.err().expect("account unavailable");
        let exhausted = error.downcast_ref::<brainrouter::router::CloudChatExhausted>().unwrap();
        assert!((295..=300).contains(&exhausted.retry_after_secs), "{exhausted}");
        assert!(!format!("{error:?}").contains("br-test-secret-123"));
    }
    assert_eq!(fleet.calls().iter().filter(|(path, _)| path.contains("/http402")).count(), 1);
    let text = String::from_utf8(logs.0.lock().unwrap().clone()).unwrap();
    assert!(text.contains("Provider failed, falling back"), "{text}");
    assert!(!text.contains("br-test-secret-123"), "{text}");

    let router = proxy_router(&fleet, format!("{}/down/v1", fleet.url), &["cloud/retry90/model-b"], false, health);
    let error = proxy_chat(&router, "cloud/retry120/model-a").await.err().expect("both routes throttled");
    let exhausted = error.downcast_ref::<brainrouter::router::CloudChatExhausted>().unwrap();
    assert_eq!(exhausted.retry_after_secs, 90);
    assert!(exhausted.rate_limited);
}

#[tokio::test]
async fn retry_after_excludes_budget_ineligible_routes() {
    isolate_user_state();
    let fleet = MockFleet::start().await;
    let budget = Arc::new(brainrouter::provider_budget::ProviderBudget::in_memory());
    let mut capped = record("capped", format!("{}/deep/v1", fleet.url));
    capped.monthly_budget_usd = Some(0.5);
    capped.budget_mode = BudgetMode::Stop;
    budget.record("capped", 1.0, false, 1, 1).unwrap();
    let providers = Arc::new(ProviderStore::in_memory_with(vec![
        capped,
        record("retry90", format!("{}/retry90/v1", fleet.url)),
    ]));
    set_local_base(Some(format!("{}/down/v1", fleet.url)));
    let mut router = build_router_with_budget(
        &fleet.url, Arc::new(RoleCardStore::memory(Default::default())),
        Arc::new(HealthTracker::new()), providers, budget,
    );
    set_local_base(None);
    router.install_cloud_chat(brainrouter::config::CloudChatConfig {
        fallback_chain: vec!["cloud/capped/model-b".into()],
        local_fallback: false,
        ..Default::default()
    });
    let error = proxy_chat(&router, "cloud/retry90/model-a").await.err().expect("no eligible route served");
    let exhausted = error.downcast_ref::<brainrouter::router::CloudChatExhausted>().unwrap();
    assert_eq!(exhausted.retry_after_secs, 90, "{exhausted}");
    assert!(exhausted.hops[1].1.contains("monthly budget"), "{exhausted}");
    assert_eq!(fleet.calls().len(), 1, "the capped route is not dialed");
}

#[tokio::test]
async fn retry_after_only_counts_dialable_breaker_skips_even_if_the_deadline_elapsed() {
    isolate_user_state();
    let fleet = MockFleet::start().await;
    let mut missing = record("missing", format!("{}/deep/v1", fleet.url));
    missing.credential_id = Some("missing-retry-credential".into());
    std::env::set_var("BR_RETRY_TEST_BAD_KEY", "fake\ninvalid");
    let mut invalid = record("invalid", format!("{}/deep/v1", fleet.url));
    invalid.credential_id = Some("env:BR_RETRY_TEST_BAD_KEY".into());
    let available = record("available", format!("{}/deep/v1", fleet.url));
    let health = Arc::new(HealthTracker::new());
    let providers = Arc::new(ProviderStore::in_memory_with(vec![
        missing,
        invalid,
        available,
        record("retry90", format!("{}/retry90delayed/v1", fleet.url)),
    ]));
    set_local_base(Some(format!("{}/down/v1", fleet.url)));
    let mut router = build_router(
        &fleet.url, Arc::new(RoleCardStore::memory(Default::default())),
        Arc::clone(&health), providers,
    );
    set_local_base(None);
    router.install_cloud_chat(brainrouter::config::CloudChatConfig {
        fallback_chain: vec!["cloud/retry90/model-b".into()],
        local_fallback: false,
        ..Default::default()
    });
    for (provider, blocked, expected) in [("missing", true, 90), ("invalid", true, 90), ("invalid", false, 90), ("available", true, 0)] {
        if blocked {
            health.trip(provider, std::time::Duration::from_secs(1));
        }
        let error = proxy_chat(&router, &format!("cloud/{provider}/model-a")).await.err().expect("no route served");
        let exhausted = error.downcast_ref::<brainrouter::router::CloudChatExhausted>().unwrap();
        assert_eq!(exhausted.retry_after_secs, expected, "{exhausted}");
        let reason = if blocked { "circuit open" } else { "not a valid header value" };
        assert!(exhausted.hops[0].1.contains(reason), "{exhausted}");
        health.report_success("retry90");
    }

    for _ in 0..3 {
        health.report_failure("available");
    }
    let calls_before = fleet.calls().len();
    let (result, ()) = tokio::join!(
        proxy_chat(&router, "cloud/available/model-a"),
        async {
            tokio::time::timeout(std::time::Duration::from_secs(2), async {
                while fleet.calls().len() == calls_before {
                    tokio::time::sleep(std::time::Duration::from_millis(5)).await;
                }
            }).await.expect("the walk reached the stand-in");
            health.report_success("available");
        }
    );
    let error = result.err().expect("no route served");
    let exhausted = error.downcast_ref::<brainrouter::router::CloudChatExhausted>().unwrap();
    assert_eq!(exhausted.retry_after_secs, 0, "{exhausted}");
    assert!(exhausted.hops[0].1.contains("circuit open"), "{exhausted}");
    let calls = fleet.calls();
    assert_eq!(calls.len(), 5);
    assert!(calls.iter().all(|(path, _)| path.contains("/retry90delayed")));
}

#[tokio::test]
async fn retry_after_does_not_block_a_healthy_sibling_model() {
    isolate_user_state();
    let fleet = MockFleet::start().await;
    let health = Arc::new(HealthTracker::new());
    let providers = Arc::new(ProviderStore::in_memory_with(vec![
        record("shared", format!("{}/modelthrottle/v1", fleet.url)),
    ]));
    set_local_base(Some(format!("{}/down/v1", fleet.url)));
    let mut router = build_router(
        &fleet.url, Arc::new(RoleCardStore::memory(Default::default())),
        Arc::clone(&health), providers,
    );
    set_local_base(None);
    router.install_cloud_chat(brainrouter::config::CloudChatConfig {
        fallback_chain: vec!["cloud/shared/healthy".into()],
        local_fallback: false,
        ..Default::default()
    });
    let (_, info) = proxy_chat(&router, "cloud/shared/throttled").await.expect("the sibling serves");
    assert_eq!(info.model_key, "healthy");
    assert!(health.is_healthy("shared"));
    let models: Vec<_> = fleet.calls().into_iter().map(|(_, model)| model).collect();
    assert_eq!(models, ["throttled", "healthy"]);
}

/// B30: a primary that failed for availability (a local 503) still reaches
/// the CPU engine even when the cloud stand-ins all refused the request.
#[tokio::test]
async fn an_unavailable_primary_still_reaches_cpu_after_refusing_stand_ins() {
    isolate_user_state();
    let fleet = MockFleet::start().await;
    let router = b30_chain(&fleet, "down", "http400", "http400di");
    let (_, info) = proxy_chat(&router, "local").await.expect("the CPU engine serves");
    assert_eq!(served_provider(&info).as_deref(), Some("cpu"), "{:?}", fleet.calls());
}

/// B30: a cloud primary that refused the request itself, with the CPU engine
/// as its only stand-in, does not wake it either.
#[tokio::test]
async fn a_refusing_cloud_primary_never_wakes_a_cpu_only_stand_in() {
    isolate_user_state();
    let fleet = MockFleet::start().await;
    let mut synthetic = record("synthetic", format!("{}/http400/v1", fleet.url));
    synthetic.kind = ProviderKind::Manifest;
    synthetic.auto = true;
    let providers = Arc::new(ProviderStore::in_memory_with(vec![synthetic, record_with("cpu", format!("{}/cpuslow/v1", fleet.url), true)]));
    let cards = Arc::new(RoleCardStore::memory(Default::default()));
    cards.set_assignment(GLOBAL_SCOPE, Role::Review, "auto").unwrap();
    set_local_base(Some(format!("{}/local/v1", fleet.url)));
    CLOUD_SLOT.with(|cell| cell.set(true));
    let mut router = build_router(&fleet.url, cards, Arc::new(HealthTracker::new()), providers);
    CLOUD_SLOT.with(|cell| cell.set(false));
    set_local_base(None);
    router.install_cloud_chat(deployed_cloud_policy());
    let request: brainrouter::types::ChatCompletionRequest = serde_json::from_value(json!({
        "model": "auto", "stream": true, "messages": [{"role": "user", "content": "hi"}]
    }))
    .unwrap();
    assert!(router.route_tagged_role(request, None, String::new(), "test".into(), "review").await.is_err());
    let paths: Vec<String> = fleet.calls().into_iter().map(|(path, _)| path).collect();
    assert_eq!(paths, vec!["/http400/v1/chat/completions".to_string()], "the CPU engine is never dialed");
}

/// B30: a local primary's error is only its chain's last one, which may hide
/// an availability failure, so even a local 400 still reaches the CPU engine.
#[tokio::test]
async fn a_refusing_local_primary_still_reaches_the_cpu_engine() {
    isolate_user_state();
    let fleet = MockFleet::start().await;
    let providers = Arc::new(ProviderStore::in_memory_with(vec![record_with("cpu", format!("{}/cpuslow/v1", fleet.url), true)]));
    set_local_base(Some(format!("{}/http400/v1", fleet.url)));
    let mut router = build_router(&fleet.url, Arc::new(RoleCardStore::memory(Default::default())), Arc::new(HealthTracker::new()), providers);
    set_local_base(None);
    router.install_cloud_chat(deployed_cloud_policy());
    let (_, info) = proxy_chat(&router, "local").await.expect("the CPU engine serves");
    assert_eq!(served_provider(&info).as_deref(), Some("cpu"));
}

/// B30: an availability failure anywhere before it still reaches the CPU
/// engine, and a request with no Pimp identity that failed over leaves its
/// hops in the failover trace (statuses and classes, no text), never in the
/// Pimp trace.
#[tokio::test]
async fn an_unavailable_cloud_still_reaches_cpu_and_every_failover_is_traced() {
    isolate_user_state();
    let fleet = MockFleet::start().await;
    let router = b30_chain(&fleet, "local", "http400", "down");
    let (_, info) = proxy_chat(&router, "cloud").await.expect("the CPU engine serves");
    assert_eq!(served_provider(&info).as_deref(), Some("cpu"));
    let paths: Vec<String> = fleet.calls().into_iter().map(|(path, _)| path).collect();
    assert_eq!(paths, vec!["/http400/v1/chat/completions", "/down/v1/chat/completions", "/cpuslow/v1/chat/completions"]);
    let expected = vec![
        json!(["failed", 0, "synthetic-b30", "auto", 400, "upstream_4xx"]),
        json!(["failed", 1, "deepinfra", "deepseek", 503, "upstream_5xx"]),
        json!(["served", 2, "cpu", "cpu-served-model", null, null]),
    ];
    let traced = failovers();
    assert!(traced.contains(&expected), "{traced:#?}");
    let pimp = std::fs::read_to_string(brainrouter::provider::fault_inject::trace_path()).unwrap_or_default();
    assert!(!pimp.contains("synthetic-b30"), "the Pimp trace holds Pimp requests only");
}

/// The critic budget (about 100K prompt tokens, 32,768 output): Synthetic and
/// DeepInfra can take it, the CPU-only peer (a 32,768-token window) cannot.
/// An overloaded Synthetic fails over to DeepInfra, which gets the request
/// whole (prompt and `max_tokens` unclamped) and serves, without waking the
/// CPU engine. A CPU context refusal never ends a walk while a capable hop
/// remains; as the last hop it ends the walk at once with the typed
/// exhaustion naming that refusal.
#[tokio::test]
async fn a_critic_budget_request_reaches_a_capable_hop_and_the_cpu_refusal_never_blocks_one() {
    isolate_user_state();
    let prompt = "word ".repeat(100_000);
    let critic = |model: &str| -> brainrouter::types::ChatCompletionRequest {
        serde_json::from_value(json!({
            "model": model, "stream": true, "max_tokens": 32768,
            "messages": [{"role": "user", "content": prompt}]
        }))
        .unwrap()
    };
    let dials = |case: &str| -> Vec<(String, Option<u64>, usize)> {
        CRITIC_DIALS.lock().unwrap().iter().filter(|(path, _, _)| path.starts_with(&format!("/critic/{case}/"))).cloned().collect()
    };
    // (case, Synthetic, DeepInfra, CPU, chain after Synthetic, serving provider)
    let cases = [
        ("overloaded", "http500", "deep", "cpuctx", vec!["cloud/deepinfra/deepseek", "cloud/cpu/cpu-review"], Some("deepinfra")),
        ("cpu-mid", "down", "deep", "cpuctx", vec!["cloud/cpu/cpu-review", "cloud/deepinfra/deepseek"], Some("deepinfra")),
        ("cpu-last", "down", "limited", "cpuctx", vec!["cloud/deepinfra/deepseek", "cloud/cpu/cpu-review"], None),
    ];
    for (case, syn, deep, cpu, chain, served) in cases {
        let fleet = MockFleet::start().await;
        let mut synthetic = record("synthetic", format!("{}/critic/{case}/{syn}/v1", fleet.url));
        synthetic.kind = ProviderKind::Manifest;
        synthetic.auto = true;
        let providers = Arc::new(ProviderStore::in_memory_with(vec![
            synthetic,
            record("deepinfra", format!("{}/critic/{case}/{deep}/v1", fleet.url)),
            record_with("cpu", format!("{}/critic/{case}/{cpu}/v1", fleet.url), true),
        ]));
        set_local_base(Some(format!("{}/critic/{case}/local/v1", fleet.url)));
        let mut router = build_router(&fleet.url, Arc::new(RoleCardStore::memory(Default::default())), Arc::new(HealthTracker::new()), providers);
        set_local_base(None);
        let mut policy = deployed_cloud_policy();
        policy.fallback_chain = chain.iter().map(|hop| hop.to_string()).collect();
        router.install_cloud_chat(policy);
        let started = std::time::Instant::now();
        let result = router.route_tagged_role(critic("cloud"), None, String::new(), "test".into(), "main").await;
        let elapsed = started.elapsed();
        let seen = dials(case);
        let paths: Vec<&str> = seen.iter().map(|(path, _, _)| path.rsplit_once("/v1/").map_or("", |(base, _)| base.rsplit('/').next().unwrap())).collect();
        assert!(seen.iter().all(|(_, max, len)| *max == Some(32768) && *len == prompt.len()), "{case}: every hop gets the request whole: {seen:?}");
        match served {
            Some(provider) => {
                let (_, info) = result.unwrap_or_else(|error| panic!("{case}: {error:#}"));
                assert_eq!(served_provider(&info).as_deref(), Some(provider), "{case}");
                let expected: &[&str] = if case == "overloaded" { &[syn, deep] } else { &[syn, cpu, deep] };
                assert_eq!(paths, expected, "{case}: each hop dialed once, in order, never local");
            }
            None => {
                let error = result.err().expect("no capable hop is left");
                let exhausted = error.downcast_ref::<brainrouter::router::CloudChatExhausted>().expect("typed exhaustion");
                assert_eq!(paths, [syn, deep, cpu], "{case}");
                assert!(exhausted.hops[2].1.contains("exceed_context_size_error"), "{case}: {error:#}");
                assert!(exhausted.to_string().contains("request exceeds the model context window"), "{case}: {error:#}");
                assert!(elapsed < std::time::Duration::from_secs(10), "{case}: the refusal ends the walk at once ({elapsed:?})");
            }
        }
    }
}

/// B30 measurement (CPU only, loopback stubs, `--ignored`): observed
/// end-to-end loopback latency of a chat request when a pre-output failure
/// moves it to the next hop, kept apart from the backend's cold-prefill
/// (cache) cost, which stubs cannot show. Deltas include stub behaviour, not
/// only router work: the reset stub holds the socket 50 ms before its RST. Each sample routes once on a fresh fleet and breaker,
/// served directly (baseline) or after one failed hop of a fast-fail class.
/// Wait classes (stall, no headers) are fixed policy timeouts, not measured.
#[tokio::test]
#[ignore = "measurement: run with --ignored --nocapture"]
async fn b30_measure_failover_hop_overhead() {
    isolate_user_state();
    let samples: usize = std::env::var("B30_SAMPLES").ok().and_then(|n| n.parse().ok()).unwrap_or(30);
    let classes: [(&str, &str); 8] = [
        ("served directly (baseline)", "deep"),
        ("quota: 429", "limited"),
        ("auth: 401", "http401"),
        ("credit: 402", "http402"),
        ("5xx: 500", "http500"),
        ("503 after dispatch: zero-byte body", "void503"),
        ("5xx: 503 loading", "loading"),
        ("reset before output (incl. 50 ms stub hold)", "reset"),
    ];
    let percentile = |sorted: &[f64], p: f64| sorted[((sorted.len() - 1) as f64 * p).round() as usize];
    let mut rows = Vec::new();
    for (class, provider) in classes {
        let mut millis = Vec::with_capacity(samples);
        for _ in 0..samples {
            let fleet = MockFleet::start().await;
            let router = proxy_router(&fleet, format!("{}/local/v1", fleet.url), &["cloud/deep/model-b"], false, Arc::new(HealthTracker::new()));
            let started = std::time::Instant::now();
            let (_, info) = proxy_chat(&router, &format!("cloud/{provider}/model-a")).await.unwrap_or_else(|e| panic!("{class}: {e:#}"));
            millis.push(started.elapsed().as_secs_f64() * 1000.0);
            assert_eq!(served_provider(&info).as_deref(), Some("deep"), "{class}");
            assert_eq!(info.failed_attempts.len(), usize::from(provider != "deep"), "{class}");
        }
        millis.sort_by(|a, b| a.partial_cmp(b).unwrap());
        rows.push((class, percentile(&millis, 0.5), percentile(&millis, 0.95), millis[millis.len() - 1]));
    }
    let base = rows[0].1;
    println!("B30 observed chat failover latency, end-to-end on loopback stubs, n={samples} per class (ms to first routed frame; observed, not bounds)");
    println!("| class | p50 | p95 | max | p50 over baseline |");
    println!("|---|---|---|---|---|");
    for (class, p50, p95, max) in &rows {
        println!("| {class} | {p50:.2} | {p95:.2} | {max:.2} | {:+.2} |", p50 - base);
    }
    // Loose sanity bound: a fast-fail hop should cost a few ms on loopback,
    // never anything near a policy wait (30 s and up).
    for (class, p50, _, _) in &rows {
        assert!(*p50 < 5_000.0, "{class}: {p50} ms");
    }
}

/// B30-A live plan's CPU guard: a review whose drilled primary fails over and
/// whose next hop also fails never dials the CPU peer while a dispatch drill
/// scoped to that review is armed on it; without the guard it does.
#[tokio::test]
async fn a_scoped_dispatch_drill_keeps_a_review_off_the_cpu_peer() {
    isolate_user_state();
    let chain = config_with_chain(&["cloud/down/model-b", "cloud/cpu/cpu-review"]);
    let cpu_chat = |calls: &[(String, String)]| calls.iter().any(|(path, _)| path.starts_with("/cpuslow/") && path.ends_with("/chat/completions"));

    let (primary, guard) = (drill_file("injguard"), drill_file("cpu"));
    std::fs::write(&primary, "1 mid task=b30a-guard-proof\n").unwrap();
    std::fs::write(&guard, "1 task=b30a-guard-proof\n").unwrap();
    let fleet = MockFleet::start().await;
    let (result, _) = run_review_as("b30a-guard-proof", &fleet.url, "cloud/injguard/reviewer", chain.clone(), true, None, Default::default()).await;
    let calls = fleet.calls();
    assert!(!cpu_chat(&calls), "guarded review dialed the CPU peer: {calls:?}");
    assert_ne!(result.status, ReviewStatus::Approved, "{:?}", result.feedback);
    assert_eq!(calls.first().map(|c| c.0.as_str()), Some("/syn/v1/chat/completions"), "{calls:?}");
    let hop2 = calls.iter().filter(|(path, _)| path == "/down/v1/chat/completions").count();
    assert_eq!(hop2, 1, "the guarded review escalates without retrying hop 2: {calls:?}");
    let chats = calls.iter().filter(|(path, _)| path.ends_with("/chat/completions")).count();
    assert_eq!(chats, 2, "one primary attempt and one hop-2 attempt, no retry: {calls:?}");
    assert!(!primary.exists() && !guard.exists(), "both drills spent");

    std::fs::write(&primary, "1 mid task=b30a-guard-proof\n").unwrap();
    let fleet = MockFleet::start().await;
    let (_, _) = run_review_as("b30a-guard-proof", &fleet.url, "cloud/injguard/reviewer", chain, true, None, Default::default()).await;
    assert!(cpu_chat(&fleet.calls()), "without the guard the walk reaches the CPU peer: {:?}", fleet.calls());
}
