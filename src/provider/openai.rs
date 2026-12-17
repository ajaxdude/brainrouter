use super::{Provider, ProviderError, ProviderResponse, SseStream};
use crate::types::ChatCompletionRequest;
use anyhow::anyhow;
use futures_util::StreamExt;
use std::future::Future;
use std::pin::Pin;
use std::time::Duration;

const RESPONSE_HEADER_TIMEOUT: Duration = Duration::from_secs(600);
/// OpenAI-compatible provider adapter.
/// Handles OpenAI, GitHub Copilot, Mistral, llama-swap, and other OpenAI-compatible APIs.
pub struct OpenAiProvider {
    client: reqwest::Client,
    base_url: String,
    api_key: Option<String>,
    name: String,
    /// Operator drills apply (cloud provider records only; the local shims,
    /// which settle health on the response head, are never drilled).
    drills: bool,
}

impl OpenAiProvider {
    /// Let operator fault-injection drills target this provider.
    pub fn with_drills(mut self) -> Self {
        self.drills = true;
        self
    }

    #[cfg(test)]
    pub(crate) fn drills_on(&self) -> bool {
        self.drills
    }

    pub async fn list_models(&self) -> anyhow::Result<Vec<String>> {
        #[derive(serde::Deserialize)]
        struct Model { id: String }
        #[derive(serde::Deserialize)]
        struct Catalog { data: Vec<Model> }
        let mut request = self.client.get(format!("{}/models", self.base_url))
            .timeout(Duration::from_secs(5));
        if let Some(key) = &self.api_key {
            request = request.bearer_auth(key);
        }
        let response = request.send().await?.error_for_status()?;
        let mut models: Vec<String> = response.json::<Catalog>().await?.data
            .into_iter().map(|model| model.id).collect();
        models.sort();
        models.dedup();
        Ok(models)
    }

    /// Create a new OpenAI-compatible provider.
    ///
    /// # Arguments
    /// * `name` - Human-readable name (e.g. "mistral", "llama-swap", "openai")
    /// * `base_url` - Base URL (e.g. "https://api.openai.com/v1" or "http://localhost:8080")
    /// * `api_key` - Optional API key for authentication
    pub fn new(name: String, base_url: String, api_key: Option<String>) -> Self {
        Self::new_for(name, base_url, api_key, false)
    }

    /// `tenant`: the adapter dials tenant traffic and follows same-origin
    /// redirects only, so a prompt never leaves the tenant's chain.
    pub fn new_for(name: String, base_url: String, api_key: Option<String>, tenant: bool) -> Self {
        let mut builder = reqwest::Client::builder()
            .pool_max_idle_per_host(10)
            .pool_idle_timeout(Duration::from_secs(90))
            .connect_timeout(Duration::from_secs(30));
        if tenant {
            builder = builder.redirect(super::same_origin_redirects());
        }
        let client = builder
            .build()
            .expect("Failed to build reqwest client");

        // Trim trailing slash from base_url
        let base_url = base_url.trim_end_matches('/').to_string();

        Self {
            client,
            base_url,
            api_key,
            name,
            drills: false,
        }
    }
}

impl OpenAiProvider {
    /// L6 federation: forward the request's effective `x-brainrouter-role`
    /// header verbatim (only `lan_peer` providers are called this way — the
    /// peer applies its OWN role cards to the named role).
    pub fn chat_completion_with_role(
        &self,
        request: ChatCompletionRequest,
        role: Option<&str>,
    ) -> Pin<Box<dyn Future<Output = Result<ProviderResponse, ProviderError>> + Send + '_>> {
        let role = role.map(str::to_string);
        Box::pin(async move { self.send(request, role.as_deref()).await })
    }

    async fn send(
        &self,
        mut request: ChatCompletionRequest,
        role: Option<&str>,
    ) -> Result<ProviderResponse, ProviderError> {
        {
            // Force streaming mode
            request.stream = Some(true);
            if crate::tenants::current().is_some() {
                request_usage(&mut request);
            }

            // Operator failover drill (off unless its file exists).
            use crate::provider::fault_inject as drill;
            let armed = if self.drills { drill::armed(&self.name, &self.base_url) } else { None };
            if let Some((path, drill::Injection::AtDispatch, scope)) = &armed {
                if drill::consume(path, &self.name, drill::Injection::AtDispatch, scope) {
                    return Err(ProviderError {
                        message: format!("{} returned error status 429 Too Many Requests: {}", self.name, drill::DISPATCH_BODY),
                        is_backend_fault: true,
                        status: Some(429),
                    });
                }
            }

            let url = format!("{}/chat/completions", self.base_url);

            tracing::debug!(
                provider = %self.name,
                url = %url,
                model = %request.model,
                "Sending chat completion request"
            );

            let mut req_builder = self
                .client
                .post(&url)
                .header("Content-Type", "application/json");

            if let Some(role) = role {
                req_builder = req_builder.header("x-brainrouter-role", role);
            }

            if let Some(ref api_key) = self.api_key {
                req_builder = req_builder.header("Authorization", format!("Bearer {}", api_key));
            }

            let response = tokio::time::timeout(
                RESPONSE_HEADER_TIMEOUT,
                req_builder.json(&request).send(),
            )
                .await
                .map_err(|_| ProviderError {
                    message: format!(
                        "{} timed out waiting for response headers after {} seconds",
                        self.name,
                        RESPONSE_HEADER_TIMEOUT.as_secs()
                    ),
                    is_backend_fault: true,
                    status: None,
                })?
                .map_err(|e| ProviderError {
                    message: format!("Failed to connect to {}: {}", self.name, crate::router::note_send_error(e)),
                    is_backend_fault: true,
                    status: None,
                })?;

            let status = response.status();
            if !status.is_success() {
                let error_body = crate::provider::util::read_error_body(response).await;
                // 4xx = bad request (wrong message format, invalid params) — backend is
                // healthy. 5xx = server error — treat as backend fault to trip circuit.
                // 429 = Too Many Requests — also treat as backend fault to trip circuit.
                let is_backend_fault = status.is_server_error() || status == reqwest::StatusCode::TOO_MANY_REQUESTS;
                return Err(ProviderError {
                    message: format!(
                        "{} returned error status {}: {}",
                        self.name, status, error_body
                    ),
                    is_backend_fault,
                    status: Some(status.as_u16()),
                });
            }

            tracing::debug!(provider = %self.name, "Received successful response, streaming chunks");

            let stream: SseStream = Box::pin(
                response
                    .bytes_stream()
                    .map(|result| result.map_err(|e| anyhow!("Stream error: {}", e))),
            );
            if let Some((path, drill::Injection::MidStream, scope)) = &armed {
                // Lazy: the buffering runs on first poll, inside the caller's
                // first-output timer, not during dispatch.
                let drilled = futures_util::stream::once(mid_stream_drill(stream, path.clone(), self.name.clone(), scope.clone())).flatten();
                return Ok(ProviderResponse::Stream(Box::pin(drilled)));
            }

            Ok(ProviderResponse::Stream(stream))
        }
    }
}

/// Forwards the provider's stream up to its first output frame (keep-alives
/// and role-only openers included), then a 429 quota frame,
/// dropping the rest of the real stream. The drill count is spent only once
/// that output frame is in hand; if an upstream error (or anything but
/// output) comes first, the stream passes through as is.
async fn mid_stream_drill(
    mut stream: SseStream,
    path: std::path::PathBuf,
    provider: String,
    scope: crate::provider::fault_inject::ReviewScope,
) -> SseStream {
    use crate::provider::fault_inject as drill;
    let mut buf = bytes::BytesMut::new();
    let mut failed: Option<anyhow::Error> = None;
    // Frames are split as the router splits them (any SSE line ending);
    // each byte is scanned once.
    let mut frames = drill::FrameScanner::default();
    // Start of the frame being looked for: preamble frames (keep-alives,
    // role-only openers) are forwarded with it, so the drill lands after
    // real output. An upstream error or anything else first: no drill.
    let mut start = 0usize;
    let first = loop {
        // A first frame within 1 MiB, or no injection: past the cap the
        // bytes pass through untouched and no count is spent.
        const CAP: usize = 1 << 20;
        let to = buf.len().min(CAP);
        if let Some(end) = frames.next_end(&buf[..to]) {
            match drill::classify_frame(&buf[start..end]) {
                drill::Frame::Preamble => {
                    start = end;
                    continue;
                }
                drill::Frame::Output => break Some(end),
                drill::Frame::Other => break None,
            }
        }
        if buf.len() >= CAP {
            break None;
        }
        match tokio::time::timeout(RESPONSE_HEADER_TIMEOUT, stream.next()).await {
            Ok(Some(Ok(chunk))) => buf.extend_from_slice(&chunk),
            Ok(Some(Err(error))) => {
                failed = Some(error);
                break None;
            }
            _ => break None,
        }
    };
    let buffered = buf.freeze();
    match first {
        Some(end) if drill::consume(&path, &provider, drill::Injection::MidStream, &scope) => {
            let head: Vec<anyhow::Result<bytes::Bytes>> = vec![Ok(buffered.slice(..end))];
            Box::pin(futures_util::stream::iter(head).chain(futures_util::stream::once(async {
                Ok(bytes::Bytes::from_static(drill::MID_STREAM_FRAME.as_bytes()))
            })))
        }
        // Not injecting: replay what was read, any upstream error, then the
        // rest of the stream, unchanged.
        _ => {
            let mut head: Vec<anyhow::Result<bytes::Bytes>> = Vec::new();
            if !buffered.is_empty() {
                head.push(Ok(buffered));
            }
            if let Some(error) = failed {
                head.push(Err(error));
            }
            Box::pin(futures_util::stream::iter(head).chain(stream))
        }
    }
}

impl Provider for OpenAiProvider {
    fn chat_completion(
        &self,
        request: ChatCompletionRequest,
    ) -> Pin<Box<dyn Future<Output = Result<ProviderResponse, ProviderError>> + Send + '_>> {
        Box::pin(async move { self.send(request, None).await })
    }

    fn name(&self) -> &str {
        &self.name
    }
}

/// Ask the upstream for its token usage (`stream_options.include_usage`), so
/// a tenant is billed for tokens the stream itself does not show. Also sends
/// one output cap, in the spelling the tenant used (`tenant_request`).
fn request_usage(request: &mut ChatCompletionRequest) {
    if request.extra.get("max_completion_tokens").is_some() {
        request.max_tokens = None;
    }
    if !request.extra.is_object() {
        request.extra = serde_json::json!({});
    }
    let options = &mut request.extra["stream_options"];
    if !options.is_object() {
        *options = serde_json::json!({});
    }
    options["include_usage"] = serde_json::Value::Bool(true);
}

#[cfg(test)]
mod usage_tests {
    #[tokio::test]
    async fn a_tenant_prompt_never_follows_a_cross_origin_redirect() {
        use super::Provider;
        use std::sync::atomic::Ordering::SeqCst;
        let request = || -> crate::types::ChatCompletionRequest {
            serde_json::from_value(serde_json::json!({"model": "m", "messages": [{"role": "user", "content": "hi"}]})).unwrap()
        };
        let (url, reached) = crate::provider::redirect_fixture::cross_origin_redirect().await;
        let _ = super::OpenAiProvider::new_for("p".into(), url, None, true).chat_completion(request()).await;
        assert!(!reached.load(SeqCst), "a tenant adapter stays on its origin");
        let (url, reached) = crate::provider::redirect_fixture::cross_origin_redirect().await;
        let _ = super::OpenAiProvider::new("p".into(), url, None).chat_completion(request()).await;
        assert!(reached.load(SeqCst), "operator traffic keeps reqwest's default");
    }

    #[test]
    fn tenant_requests_ask_for_usage_and_keep_other_stream_options() {
        let mut request: crate::types::ChatCompletionRequest = serde_json::from_value(serde_json::json!({
            "model": "m", "messages": [], "stream_options": {"continuous_usage_stats": true}
        }))
        .unwrap();
        super::request_usage(&mut request);
        let body = serde_json::to_value(&request).unwrap();
        assert_eq!(body["stream_options"], serde_json::json!({"continuous_usage_stats": true, "include_usage": true}));
        assert_eq!(body.get("max_tokens"), None);
        // A reasoning-model caller's cap goes out as `max_completion_tokens` only.
        let normalized = crate::tenants::tenant_request(serde_json::from_value(serde_json::json!({
            "model": "m", "messages": [], "max_completion_tokens": 50
        })).unwrap()).unwrap();
        let mut request = normalized.clone();
        super::request_usage(&mut request);
        let body = serde_json::to_value(&request).unwrap();
        assert_eq!((body.get("max_tokens"), &body["max_completion_tokens"]), (None, &serde_json::json!(50)));
        assert_eq!(normalized.max_tokens, Some(50), "the reservation still sees the cap");
    }
}
