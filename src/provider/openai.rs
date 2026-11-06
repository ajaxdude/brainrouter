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
}

impl OpenAiProvider {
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
        let client = reqwest::Client::builder()
            .pool_max_idle_per_host(10)
            .pool_idle_timeout(Duration::from_secs(90))
            .connect_timeout(Duration::from_secs(30))
            .build()
            .expect("Failed to build reqwest client");

        // Trim trailing slash from base_url
        let base_url = base_url.trim_end_matches('/').to_string();

        Self {
            client,
            base_url,
            api_key,
            name,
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
                    message: format!("Failed to connect to {}: {}", self.name, e),
                    is_backend_fault: true,
                    status: None,
                })?;

            let status = response.status();
            if !status.is_success() {
                let error_body = response
                    .text()
                    .await
                    .unwrap_or_else(|_| "<failed to read error body>".to_string());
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

            Ok(ProviderResponse::Stream(stream))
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
