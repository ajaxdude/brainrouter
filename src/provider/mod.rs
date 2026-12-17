use crate::types::ChatCompletionRequest;
use anyhow::Result;
use bytes::Bytes;
use futures_util::Stream;
use std::future::Future;
use std::pin::Pin;


pub mod util;
/// A stream of SSE-formatted bytes in OpenAI chat completion format.
pub type SseStream = Pin<Box<dyn Stream<Item = Result<Bytes>> + Send>>;

/// Response from a provider. Currently always streaming.
pub enum ProviderResponse {
    Stream(SseStream),
}

/// Error returned by a provider.
#[derive(Debug)]
pub struct ProviderError {
    /// Human-readable error message.
    pub message: String,
    /// True when the error is a backend infrastructure fault (connection refused,
    /// timeout, 5xx server crash). False for 4xx/5xx responses caused by a bad
    /// *request* (wrong message order, invalid JSON, oversized prompt) — these
    /// mean the backend is healthy and should not trip the circuit breaker.
    pub is_backend_fault: bool,
    /// HTTP status when the failure came from a non-success response. `None`
    /// for transport/timeout failures. Callers that make routing decisions
    /// (review failover) read this instead of re-parsing the message, so a
    /// provider that words its error differently cannot change the policy.
    pub status: Option<u16>,
}

impl std::fmt::Display for ProviderError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.message)
    }
}

impl std::error::Error for ProviderError {}

/// Trait implemented by HTTP-based LLM provider adapters.
pub trait Provider: Send + Sync {
    fn chat_completion(
        &self,
        request: ChatCompletionRequest,
    ) -> Pin<Box<dyn Future<Output = Result<ProviderResponse, ProviderError>> + Send + '_>>;

    fn name(&self) -> &str;
}

pub mod anthropic;
pub mod fault_inject;
pub mod openai;
/// Redirects that stay on the first request's origin (at most 10): a tenant's
/// prompt never leaves its provider, and an `x-api-key` (which reqwest does
/// not strip cross-origin) never reaches another host.
pub fn same_origin_redirects() -> reqwest::redirect::Policy {
    reqwest::redirect::Policy::custom(|attempt| {
        let same = attempt.previous().first().is_some_and(|first| first.origin() == attempt.url().origin());
        if same && attempt.previous().len() < 10 {
            attempt.follow()
        } else {
            attempt.stop()
        }
    })
}

#[cfg(test)]
pub(crate) mod redirect_fixture {
    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    /// An origin that 307-redirects every request to another origin, and
    /// whether that other origin was ever reached.
    pub async fn cross_origin_redirect() -> (String, std::sync::Arc<std::sync::atomic::AtomicBool>) {
        let elsewhere = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let elsewhere_url = format!("http://{}", elsewhere.local_addr().unwrap());
        let reached = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
        let flag = reached.clone();
        tokio::spawn(async move {
            while let Ok((mut socket, _)) = elsewhere.accept().await {
                flag.store(true, std::sync::atomic::Ordering::SeqCst);
                let mut buf = [0u8; 8192];
                let _ = socket.read(&mut buf).await;
                let _ = socket.write_all(b"HTTP/1.1 500 Internal Server Error\r\ncontent-length: 0\r\n\r\n").await;
            }
        });
        let origin = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let origin_url = format!("http://{}", origin.local_addr().unwrap());
        tokio::spawn(async move {
            while let Ok((mut socket, _)) = origin.accept().await {
                let mut buf = [0u8; 8192];
                let _ = socket.read(&mut buf).await;
                let path = String::from_utf8_lossy(&buf).split_whitespace().nth(1).unwrap_or("/").to_string();
                let reply = format!("HTTP/1.1 307 Temporary Redirect\r\nlocation: {elsewhere_url}{path}\r\ncontent-length: 0\r\n\r\n");
                let _ = socket.write_all(reply.as_bytes()).await;
            }
        });
        (format!("{origin_url}/v1"), reached)
    }
}
