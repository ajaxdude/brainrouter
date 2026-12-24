use std::future::Future;
use anyhow::Result;
use bytes::Bytes;
use futures_util::Stream;
use pin_project::pin_project;
use serde_json;
use std::{
    pin::Pin,
    task::{Context, Poll},
    time::Duration,
};
use tokio::time::{sleep, Sleep};

#[derive(Clone, Copy, Debug)]
pub enum StreamFormat {
    OpenAi,
    Anthropic,
}

/// A stream wrapper that catches errors and yields a final SSE error chunk
/// before ending gracefully, avoiding "unexpected socket closure" errors.
///
/// OpenAI output is framed before forwarding so a late error cannot join an
/// unfinished event. Keepalives are supplied by the inner stream.
#[pin_project]
pub struct SafeStream<S: Stream> {
    #[pin]
    inner: S,
    format: StreamFormat,
    finished: bool,
    tail: Vec<u8>,
    normalizer: crate::router::SseNormalizer,
}

impl<S: Stream> SafeStream<S> {
    pub fn new(inner: S, format: StreamFormat) -> Self {
        Self {
            inner,
            format,
            finished: false,
            tail: Vec::new(),
            normalizer: crate::router::SseNormalizer::default(),
        }
    }
}

impl<S: Stream> Stream for SafeStream<S>
where
    S: Stream<Item = Result<Bytes>>,
{
    type Item = Result<Bytes>;

    fn poll_next(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Option<Self::Item>> {
        let mut this = self.project();

        if *this.finished {
            return Poll::Ready(None);
        }

        // A partial event must not reach the client before a terminal error.
        // Otherwise the error would be concatenated with the partial JSON.
        const MAX_PENDING_EVENT: usize = 1024 * 1024;
        let message = loop {
            if this.tail.len() > MAX_PENDING_EVENT {
                break "Provider sent more than 1 MiB without an SSE event boundary".to_string();
            }
            match this.inner.as_mut().poll_next(cx) {
                Poll::Ready(Some(Ok(bytes))) if matches!(this.format, StreamFormat::OpenAi) => {
                    let old_len = this.tail.len();
                    this.normalizer.push(&bytes, this.tail);
                    let start = old_len.saturating_sub(1);
                    let len = crate::router::complete_frames_len(&this.tail[start..]);
                    if len != 0 {
                        let complete: Vec<_> = this.tail.drain(..start + len).collect();
                        return Poll::Ready(Some(Ok(Bytes::from(complete))));
                    }
                }
                Poll::Ready(Some(Ok(bytes))) => return Poll::Ready(Some(Ok(bytes))),
                Poll::Ready(Some(Err(error))) => break error.to_string(),
                Poll::Ready(None) => {
                    if this.tail.is_empty() {
                        *this.finished = true;
                        return Poll::Ready(None);
                    }
                    if !valid_openai_tail(this.tail) {
                        break "Provider closed the stream inside an SSE event".to_string();
                    }
                    *this.finished = true;
                    this.tail.extend_from_slice(b"\n\n");
                    return Poll::Ready(Some(Ok(Bytes::from(std::mem::take(this.tail)))));
                }
                Poll::Pending => return Poll::Pending,
            }
        };
        *this.finished = true;
        this.tail.clear();
        let chunk = match this.format {
            StreamFormat::OpenAi => {
                let payload = serde_json::json!({
                    "error": {
                        "message": message,
                        "type": "brainrouter_error"
                    }
                });
                format!("data: {}\n\ndata: [DONE]\n\n", payload)
            }
            StreamFormat::Anthropic => {
                let payload = serde_json::json!({
                    "type": "error",
                    "error": {
                        "type": "overloaded_error",
                        "message": message
                    }
                });
                format!("data: {}\n\n", payload)
            }
        };
        Poll::Ready(Some(Ok(Bytes::from(chunk))))
    }
}

fn valid_openai_tail(tail: &[u8]) -> bool {
    std::str::from_utf8(tail).is_ok_and(|text| {
        crate::router::parse_sse_events(text).iter().all(|event| {
            event.payloads().iter().all(|data| {
                data == "[DONE]" || serde_json::from_str::<serde_json::Value>(data).is_ok()
            })
        })
    })
}

/// A stream that applies two separate timeouts:
///
/// * **`first_chunk_timeout`** — how long we wait for the *very first* SSE byte.
///   Long prompts spend minutes in prefill before emitting anything; this must be
///   large enough to survive that phase (e.g. 600 s for a 37k-token prompt at
///   ~85 tok/s prefill).
/// * **`stall_timeout`** — how long we tolerate silence *between* chunks once
///   generation has started.  180 s is generous but still catches genuinely hung
///   connections.
///
/// The sleep deadline is deferred until the first `Pending` poll, so neither
/// timer burns wall-clock time during construction or while the inner stream is
/// immediately ready.
#[pin_project]
pub struct TimeoutStream<S: Stream> {
    #[pin]
    stream: S,
    #[pin]
    sleep: Sleep,
    /// Timeout applied between chunks *after* the first one has arrived.
    stall_timeout: Duration,
    /// Timeout applied waiting for the *first* chunk (covers prefill on long prompts).
    first_chunk_timeout: Duration,
    timed_out: bool,
    /// `false` until the first `Pending` poll; we arm the sleep lazily.
    started: bool,
    /// `true` once the inner stream has yielded at least one item.
    first_chunk_received: bool,
}

impl<S: Stream> TimeoutStream<S>
where
    S: Stream<Item = Result<Bytes>>,
{
    /// Create a `TimeoutStream` with separate first-chunk and inter-chunk timeouts.
    pub fn new(stream: S, first_chunk_timeout: Duration, stall_timeout: Duration) -> Self {
        // Prime the sleep with the first-chunk timeout; it will be lazily armed on
        // the first `Pending` poll.
        Self {
            stream,
            sleep: sleep(first_chunk_timeout),
            stall_timeout,
            first_chunk_timeout,
            timed_out: false,
            started: false,
            first_chunk_received: false,
        }
    }
}

impl<S: Stream> Stream for TimeoutStream<S>
where
    S: Stream<Item = Result<Bytes>>,
{
    type Item = Result<Bytes>;

    fn poll_next(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Option<Self::Item>> {
        let mut this = self.project();

        if *this.timed_out {
            return Poll::Ready(None);
        }

        match this.stream.as_mut().poll_next(cx) {
            Poll::Ready(Some(item)) => {
                // First chunk has arrived — switch to the inter-chunk stall timeout.
                *this.first_chunk_received = true;
                this.sleep.reset(tokio::time::Instant::now() + *this.stall_timeout);
                Poll::Ready(Some(item))
            }
            Poll::Ready(None) => Poll::Ready(None),
            Poll::Pending => {
                // Lazily arm the sleep on the first pending poll.
                if !*this.started {
                    *this.started = true;
                    let deadline = tokio::time::Instant::now()
                        + if *this.first_chunk_received {
                            *this.stall_timeout
                        } else {
                            *this.first_chunk_timeout
                        };
                    this.sleep.as_mut().reset(deadline);
                }
                match this.sleep.poll(cx) {
                    Poll::Ready(_) => {
                        *this.timed_out = true;
                        let msg = if *this.first_chunk_received {
                            format!(
                                "Stream stalled: no chunk for {}s",
                                this.stall_timeout.as_secs()
                            )
                        } else {
                            format!(
                                "Stream stalled: no first chunk within {}s \
                                 (prompt may be too long for prefill budget)",
                                this.first_chunk_timeout.as_secs()
                            )
                        };
                        Poll::Ready(Some(Err(anyhow::anyhow!("{}", msg))))
                    }
                    Poll::Pending => Poll::Pending,
                }
            }
        }
    }
}

/// Interval at which keepalive frames are emitted when the inner stream is
/// idle. Chosen to be well below any reasonable client-side stream-idle watchdog
/// (OMP defaults to 120 s; we ping every 5 s).
pub const KEEPALIVE_INTERVAL: Duration = Duration::from_secs(5);

/// An SSE comment used as a keepalive for Anthropic-format streams.
/// Anthropic SDK and OMP both treat comment lines as ignorable heartbeats.
const KEEPALIVE_ANTHROPIC: &[u8] = b": ping\n\n";

/// An OpenAI keepalive frame used for OpenAI-format streams.
///
/// OMP's `iterateWithIdleTimeout` races `iterator.next()` against a wall-clock
/// timer. The openai SDK's SSE parser silently discards comment lines and never
/// yields them to the async iterator — so SSE comments cannot reset that timer.
/// We must emit a valid `data:` frame that the SDK will parse into a
/// `ChatCompletionChunk` and yield, which resets OMP's idle watchdog.
///
/// A role-only delta is observable to the iterator but carries no generated
/// content, so keepalives cannot alter source code or structured output.
const KEEPALIVE_OPENAI: &[u8] =
    b"data: {\"id\":\"\",\"object\":\"chat.completion.chunk\",\"created\":0,\"model\":\"\",\"choices\":[{\"index\":0,\"delta\":{\"role\":\"assistant\"},\"finish_reason\":null}]}\n\n";

/// A stream wrapper that emits a periodic keepalive frame while the inner stream
/// is idle (`Poll::Pending`). Once the inner stream yields data or terminates this
/// wrapper is fully transparent.
///
/// **Format matters:** for OpenAI streams, keepalives must be real `data:` frames
/// because the SDK parser discards SSE comment lines before they reach the
/// application-level async iterator. For Anthropic streams, SSE comments suffice.
///
/// Place this **outside** `TimeoutStream` so keepalive frames do not interfere
/// with the stall detector — if the backend is truly hung for 180 s the stall
/// error still fires.
#[pin_project]
pub struct KeepaliveStream<S: Stream> {
    #[pin]
    inner: S,
    #[pin]
    sleep: Sleep,
    interval: Duration,
    format: StreamFormat,
    /// The bytes forwarded so far end at an SSE event boundary. Upstream
    /// chunks are raw TCP reads, not events: a heartbeat written after a
    /// chunk that stopped mid-event lands inside it and corrupts that event
    /// (e.g. a tool-call argument delta).
    at_boundary: bool,
    /// The last bytes forwarded, so a terminator split across chunks counts.
    tail: Vec<u8>,
}

/// Whether the bytes forwarded so far, ending in `tail`, stop at an SSE event
/// boundary (a blank line).
fn ends_at_event_boundary(tail: &[u8]) -> bool {
    // Two consecutive line endings, each `\r\n`, `\n` or `\r`.
    let rest = tail
        .strip_suffix(b"\r\n")
        .or_else(|| tail.strip_suffix(b"\n"))
        .or_else(|| tail.strip_suffix(b"\r"));
    rest.is_some_and(|rest| rest.ends_with(b"\n") || rest.ends_with(b"\r"))
}

impl<S> KeepaliveStream<S>
where
    S: Stream<Item = Result<Bytes>>,
{
    pub fn new(inner: S, interval: Duration, format: StreamFormat) -> Self {
        Self {
            inner,
            sleep: sleep(interval),
            interval,
            format,
            at_boundary: true,
            tail: Vec::new(),
        }
    }
}

impl<S> Stream for KeepaliveStream<S>
where
    S: Stream<Item = Result<Bytes>>,
{
    type Item = Result<Bytes>;

    fn poll_next(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Option<Self::Item>> {
        let mut this = self.project();

        // 1. Try to get the next item from the inner stream.
        match this.inner.as_mut().poll_next(cx) {
            Poll::Ready(item) => {
                // Data or end — reset the keepalive clock and pass through.
                this.sleep.reset(tokio::time::Instant::now() + *this.interval);
                if let Some(Ok(bytes)) = &item {
                    if !bytes.is_empty() {
                        this.tail.extend_from_slice(&bytes[bytes.len().saturating_sub(4)..]);
                        let excess = this.tail.len().saturating_sub(4);
                        this.tail.drain(..excess);
                        *this.at_boundary = ends_at_event_boundary(this.tail);
                    }
                }
                return Poll::Ready(item);
            }
            Poll::Pending => {}
        }

        // 2. Inner is idle. Check whether a keepalive interval has elapsed.
        match this.sleep.as_mut().poll(cx) {
            Poll::Ready(_) => {
                // Emit a keepalive and restart the clock.
                this.sleep.reset(tokio::time::Instant::now() + *this.interval);
                if !*this.at_boundary {
                    // Mid-event: a heartbeat here would corrupt the event.
                    // The stall detector still bounds a truly hung upstream.
                    return Poll::Pending;
                }
                let bytes = match this.format {
                    StreamFormat::OpenAi => Bytes::from_static(KEEPALIVE_OPENAI),
                    StreamFormat::Anthropic => Bytes::from_static(KEEPALIVE_ANTHROPIC),
                };
                Poll::Ready(Some(Ok(bytes)))
            }
            Poll::Pending => Poll::Pending,
        }
    }
}

/// A stream that emits keepalive frames while waiting for a provider stream to
/// be resolved.  This is critical for local models (e.g. qwen3-27b-mtp) where
/// llama-swap may spend minutes loading model weights before returning the HTTP
/// response.  Without this, the OMP client's "first event" timeout fires
/// because brainrouter blocks on `route_tagged` and never sends SSE headers.
///
/// Usage: spawn the routing future, pass the `oneshot::Receiver` here, and
/// return this stream immediately so the client gets SSE headers + keepalives.
pub struct DeferredStream {
    state: DeferredState,
    routing_task: AbortOnDrop,
    sleep: Pin<Box<Sleep>>,
    /// Absolute deadline after which we give up waiting for the provider stream.
    deadline: Pin<Box<Sleep>>,
    interval: Duration,
    format: StreamFormat,
}

enum DeferredState {
    /// Waiting for the routing future to resolve. Boxed so the L3 fast-fail
    /// window (which takes the receiver out of the oneshot for a bounded
    /// poll) can hand the SAME receiver back on timeout.
    Waiting(Pin<Box<dyn Future<Output = Result<Result<crate::provider::SseStream>, tokio::sync::oneshot::error::RecvError>> + Send>>),
    /// The provider stream has arrived; forward it (keepalive-wrapped so idle
    /// generation still pings the client).
    Streaming(Pin<Box<dyn Stream<Item = Result<Bytes>> + Send>>),
    /// The receiver was dropped or errored; emit one error then end.
    Done,
}

struct AbortOnDrop(Option<tokio::task::AbortHandle>);

impl AbortOnDrop {
    fn abort(&mut self) {
        if let Some(handle) = self.0.take() {
            handle.abort();
        }
    }
}

impl Drop for AbortOnDrop {
    fn drop(&mut self) {
        self.abort();
    }
}

impl DeferredStream {
    pub fn new(
        rx: impl Future<Output = Result<Result<crate::provider::SseStream>, tokio::sync::oneshot::error::RecvError>> + Send + 'static,
        routing_task: tokio::task::AbortHandle,
        interval: Duration,
        max_wait: Duration,
        format: StreamFormat,
    ) -> Self {
        Self {
            state: DeferredState::Waiting(Box::pin(rx)),
            routing_task: AbortOnDrop(Some(routing_task)),
            sleep: Box::pin(sleep(interval)),
            deadline: Box::pin(sleep(max_wait)),
            interval,
            format,
        }
    }
}

impl Stream for DeferredStream {
    type Item = Result<Bytes>;

    fn poll_next(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Option<Self::Item>> {
        let this = self.get_mut();

        loop {
            match &mut this.state {
                DeferredState::Waiting(rx) => {
                    // Check if the provider stream is ready.
                    match rx.as_mut().poll(cx) {
                        Poll::Ready(Ok(Ok(stream))) => {
                            // Keepalives must continue during generation: the
                            // provider stream can stall for tens of seconds
                            // between chunks (slow prefill, long tool pauses)
                            // and client-side idle watchdogs (OMP: 120 s) can
                            // fire before the 180 s inter-chunk stall error.
                            let keepalive = KeepaliveStream::new(
                                stream,
                                this.interval,
                                this.format,
                            );
                            this.state = DeferredState::Streaming(Box::pin(keepalive));
                            continue; // poll the new stream immediately
                        }
                        Poll::Ready(Ok(Err(e))) => {
                            this.state = DeferredState::Done;
                            return Poll::Ready(Some(Err(e)));
                        }
                        Poll::Ready(Err(_)) => {
                            // Sender dropped without sending — routing task panicked or was cancelled.
                            this.state = DeferredState::Done;
                            return Poll::Ready(Some(Err(anyhow::anyhow!(
                                "Routing task terminated without producing a stream"
                            ))));
                        }
                        Poll::Pending => {
                            // Check absolute deadline first.
                            if this.deadline.as_mut().poll(cx).is_ready() {
                                this.routing_task.abort();
                                this.state = DeferredState::Done;
                                return Poll::Ready(Some(Err(anyhow::anyhow!(
                                    "Routing timed out waiting for provider stream"
                                ))));
                            }
                            // Still waiting. Emit keepalive if the interval elapsed.
                            match this.sleep.as_mut().poll(cx) {
                                Poll::Ready(_) => {
                                    this.sleep
                                        .as_mut()
                                        .reset(tokio::time::Instant::now() + this.interval);
                                    let bytes = match this.format {
                                        StreamFormat::OpenAi => {
                                            Bytes::from_static(KEEPALIVE_OPENAI)
                                        }
                                        StreamFormat::Anthropic => {
                                            Bytes::from_static(KEEPALIVE_ANTHROPIC)
                                        }
                                    };
                                    return Poll::Ready(Some(Ok(bytes)));
                                }
                                Poll::Pending => return Poll::Pending,
                            }
                        }

                    }
                }
                DeferredState::Streaming(stream) => {
                    return stream.as_mut().poll_next(cx);
                }
                DeferredState::Done => {
                    return Poll::Ready(None);
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    /// A heartbeat never lands inside an event: after a chunk that stops
    /// mid-event the stream stays quiet until the event is completed.
    #[test]
    fn event_boundaries_accept_mixed_line_endings() {
        for tail in [&b"}\n\n"[..], b"}\r\n\r\n", b"}\r\r", b"}\n\r\n", b"}\r\n\n", b"\n\r"] {
            assert!(super::ends_at_event_boundary(tail), "{tail:?}");
        }
        for tail in [&b"}\n"[..], b"}\r\n", b"\"pa", b""] {
            assert!(!super::ends_at_event_boundary(tail), "{tail:?}");
        }
    }

    #[tokio::test(start_paused = true)]
    async fn keepalive_waits_for_an_event_boundary() {
        use futures_util::StreamExt;
        let (tx, rx) = tokio::sync::mpsc::unbounded_channel::<anyhow::Result<Bytes>>();
        let inner = tokio_stream::wrappers::UnboundedReceiverStream::new(rx);
        let mut stream = Box::pin(KeepaliveStream::new(inner, Duration::from_secs(5), StreamFormat::OpenAi));
        tx.send(Ok(Bytes::from_static(b"data: {\"choices\":[{\"delta\":{\"tool_calls\":[{\"index\":0,\"function\":{\"arguments\":\"{\\\"pa"))).unwrap();
        assert!(stream.next().await.unwrap().is_ok());
        // Mid-event and idle well past the interval: no heartbeat.
        assert!(tokio::time::timeout(Duration::from_secs(12), stream.next()).await.is_err());
        tx.send(Ok(Bytes::from_static(b"th\\\"}\"}}]}}]}\n"))).unwrap();
        tx.send(Ok(Bytes::from_static(b"\n"))).unwrap();
        stream.next().await.unwrap().unwrap();
        stream.next().await.unwrap().unwrap();
        // At a boundary again (terminator split across chunks): heartbeats resume.
        let beat = tokio::time::timeout(Duration::from_secs(6), stream.next()).await.unwrap().unwrap().unwrap();
        assert!(beat.starts_with(b"data: "));
    }

    use super::*;

    #[tokio::test]
    async fn dropping_deferred_stream_aborts_routing_task() {
        let routing_task = tokio::spawn(std::future::pending::<()>());
        let abort_handle = routing_task.abort_handle();
        let (_tx, rx) = tokio::sync::oneshot::channel();
        let stream = DeferredStream::new(
            rx,
            abort_handle,
            Duration::from_secs(30),
            Duration::from_secs(60),
            StreamFormat::OpenAi,
        );

        drop(stream);

        let error = routing_task.await.expect_err("routing task should be aborted");
        assert!(error.is_cancelled());
    }
}
