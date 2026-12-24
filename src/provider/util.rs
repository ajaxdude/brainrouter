//! Small shared HTTP helpers for non-provider call sites (decision slot).
use anyhow::{Context, Result};
use std::time::Duration;

/// POST a JSON body and return the response text. Errors on connect/timeout/
/// non-2xx (the decision slot maps every such error to its failure row).
static CLIENT: std::sync::LazyLock<reqwest::Client> = std::sync::LazyLock::new(|| {
    reqwest::Client::builder()
        .connect_timeout(Duration::from_secs(5))
        .build()
        .expect("decision HTTP client")
});

pub async fn post_json_body(url: &str, body: &serde_json::Value, timeout: Duration) -> Result<String> {
    let client = &*CLIENT;
    let resp = client
        .post(url)
        .timeout(timeout)
        .json(body)
        .send()
        .await
        .with_context(|| format!("POST {url}"))?
        .error_for_status()
        .with_context(|| format!("POST {url} non-2xx"))?;
    resp.text().await.context("reading response body")
}

/// Cap on how much of an upstream error body is kept for the error message.
const ERROR_BODY_LIMIT: usize = 16 * 1024;
/// How long an upstream may take to finish an error body. The status is
/// already known; a body that stalls must not hold up failover.
const ERROR_BODY_DEADLINE: Duration = Duration::from_secs(5);

/// Read at most `ERROR_BODY_LIMIT` bytes of a non-success response body
/// within the status's deadline, appending a diagnostic if the body was incomplete.
pub async fn read_error_body(response: reqwest::Response) -> String {
    let ErrorBody { mut text, read_issue } = read_error_body_parts(response).await;
    if let Some(issue) = read_issue {
        text.push_str(" [");
        text.push_str(issue);
        text.push(']');
    }
    text
}

pub(super) async fn read_error_body_parts(response: reqwest::Response) -> ErrorBody {
    let status = response.status().as_u16();
    crate::router::note_hop_status(status, retry_after_at(response.headers()));
    crate::router::note_account_status(status);
    // 401/402 are already classified by status: read their bodies fast. A
    // 429's body tells a throttle from spent credit, and a 403's a revoked
    // key from a model-level refusal, so they get a second.
    let deadline = match status {
        401 | 402 => Duration::from_millis(100),
        403 | 429 => Duration::from_secs(1),
        _ => ERROR_BODY_DEADLINE,
    };
    read_error_body_with(response, ERROR_BODY_LIMIT, deadline).await
}

fn retry_after_at(headers: &reqwest::header::HeaderMap) -> Option<std::time::Instant> {
    let value = headers.get(reqwest::header::RETRY_AFTER)?.to_str().ok()?;
    let delay = if !value.is_empty() && value.bytes().all(|byte| byte.is_ascii_digit()) {
        Duration::from_secs(value.parse().ok()?)
    } else {
        httpdate::parse_http_date(value).ok()?.duration_since(std::time::SystemTime::now()).unwrap_or_default()
    };
    std::time::Instant::now().checked_add(delay)
}

pub(super) struct ErrorBody {
    text: String,
    read_issue: Option<&'static str>,
}

impl ErrorBody {
    pub(super) fn diagnostic(&self, provider: &str, status: reqwest::StatusCode) -> String {
        let text = if let Some(marker) = crate::health::account_fault_marker(&self.text) {
            marker
        } else if self.text.contains("exceed_context_size_error") || self.text.contains("maximum context length") {
            "exceed_context_size_error: request exceeds the model context window"
        } else if self.text.to_ascii_lowercase().contains("out of memory") {
            "upstream engine is out of memory"
        } else if self.text.trim().is_empty() {
            ""
        } else {
            "upstream error body redacted"
        };
        match self.read_issue {
            Some(issue) => format!("{provider} returned error status {status} ({issue}): {text}"),
            None => format!("{provider} returned error status {status}: {text}"),
        }
    }
}

async fn read_error_body_with(mut response: reqwest::Response, limit: usize, deadline: Duration) -> ErrorBody {
    let mut body: Vec<u8> = Vec::new();
    let read = async {
        loop {
            match response.chunk().await {
                Ok(Some(chunk)) => {
                    let room = limit - body.len();
                    body.extend_from_slice(&chunk[..chunk.len().min(room)]);
                    if body.len() >= limit {
                        return Some("error body truncated");
                    }
                }
                Ok(None) => return None,
                Err(_) => return Some("error body read failed"),
            }
        }
    };
    let read_issue = tokio::time::timeout(deadline, read)
        .await
        .unwrap_or(Some("error body stalled"));
    ErrorBody { text: String::from_utf8_lossy(&body).into_owned(), read_issue }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn retry_after_distinguishes_elapsed_dates_from_invalid_headers() {
        let mut headers = reqwest::header::HeaderMap::new();
        for value in ["Sat, 01 Jan 2000 00:00:00 GMT", "0"] {
            headers.insert(reqwest::header::RETRY_AFTER, value.parse().unwrap());
            assert!(retry_after_at(&headers).is_some_and(|at| at <= std::time::Instant::now()));
        }
        headers.insert(reqwest::header::RETRY_AFTER, "invalid".parse().unwrap());
        assert!(retry_after_at(&headers).is_none());
    }

    #[tokio::test]
    async fn a_stalled_error_body_returns_what_arrived_by_the_deadline() {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let server = tokio::spawn(async move {
            use tokio::io::AsyncWriteExt;
            let (mut socket, _) = listener.accept().await.unwrap();
            let mut buf = [0u8; 4096];
            let _ = tokio::io::AsyncReadExt::read(&mut socket, &mut buf).await;
            socket
                .write_all(b"HTTP/1.1 429 Too Many Requests\r\ncontent-length: 1000\r\n\r\nrate limited")
                .await
                .unwrap();
            // Never finish the body.
            tokio::time::sleep(Duration::from_secs(30)).await;
        });
        let response = reqwest::get(format!("http://{addr}/")).await.unwrap();
        assert_eq!(response.status(), 429);
        let body = tokio::time::timeout(Duration::from_secs(2), read_error_body_parts(response))
            .await
            .expect("a rate-limit response must not stall failover");
        assert_eq!(body.text, "rate limited");
        assert_eq!(body.read_issue, Some("error body stalled"));
        server.abort();
    }
}
