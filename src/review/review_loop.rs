//! Review loop — iterates up to `max_iterations` calling the LLM via the Router.
//!
//! The router applies the same Bonsai classification and provider failover that
//! chat-completion requests go through, so review calls benefit from the same
//! circuit breaker and stall detection.

use anyhow::{bail, Result};
use serde::Deserialize;
use std::sync::Arc;
use tracing::{info, warn};

use crate::{
    router::Router,
    session::{EscalationReason, ReviewStatus, ReviewerType, SessionManager, SessionUpdate},
    types::{ChatCompletionRequest, ChatMessage},
};

use super::{
    admission,
    context,
    prompt::build_review_prompt,
};

/// Structured response the LLM is instructed to return.
#[derive(Debug, Deserialize)]
struct LlmReviewResponse {
    status: String,
    feedback: String,
}

/// Terminal result of a review run.
pub struct ReviewResult {
    pub status: ReviewStatus,
    pub feedback: String,
    pub session_id: String,
    pub iteration_count: u32,
    pub reviewer_type: ReviewerType,
    pub escalation_reason: Option<EscalationReason>,
}

/// Run the review loop for an already-created session.
///
/// Iterates up to `max_iterations`. On each iteration:
/// 1. Gather context (PRD, git diff, AGENTS).
/// 2. Build prompt.
/// 3. Send through the Router (Bonsai classify → Manifest or llama-swap).
/// 4. Parse the JSON response.
/// 5. Update the session.
/// 6. Break on "approved" or "escalated"; otherwise continue.
///
/// If all iterations exhaust without approval, escalates with `max_iterations` reason.
pub async fn run_loop(
    session_id: &str,
    task_id: &str,
    summary: &str,
    details: Option<&str>,
    initial_history: &[String],
    router: &Arc<Router>,
    sessions: &Arc<SessionManager>,
    config: &crate::config::ReviewConfig,
    project_dir: &str,
    admission: &admission::AdmissionCtx,
    // v2 L3: the review-card assignment selector snapshotted at session
    // start (the single reviewer source of truth; never re-resolved).
    review_selector: String,
) -> Result<ReviewResult> {
    config.validate()?;
    // Resolve the reviewer backend for this run (design H2): auto→cloud-iff-
    // manifest-else-local; local only with a measured budget + /proc/meminfo
    // headroom + a permit; else cloud, or a terminal blocked reason. The permit
    // (when local) is held for the whole loop. The card selector compiles
    // through the relocated ModelChoice (admission gate reads its backend).
    let configured = crate::roles::ModelChoice::from_selector(&review_selector)?;
    let (choice, _admission_permit) = match admission.resolve(&configured) {
        admission::AdmissionResult::Admitted { choice, permit, .. } => (choice, permit),
        admission::AdmissionResult::Blocked { reason } => {
            let feedback = format!(
                "Code review blocked: {reason}. Set review_admission.local_model_budget_mb \
                 for the reviewer model, or enable the cloud backend."
            );
            let status = ReviewStatus::Escalated;
            let escalation_reason = Some(EscalationReason::AdmissionBlocked);
            sessions.update_session(
                session_id,
                SessionUpdate {
                    status: Some(status.clone()),
                    feedback: Some(feedback.clone()),
                    reviewer_type: Some(ReviewerType::Llm),
                    escalation_reason: escalation_reason.clone(),
                    review_model: None,
                    llm_turns: Some(Vec::new()),
                },
            );
            return Ok(ReviewResult {
                status,
                feedback,
                session_id: session_id.to_string(),
                iteration_count: 0,
                reviewer_type: ReviewerType::Llm,
                escalation_reason,
            });
        }
    };

    // Design-aware review (design G1): when integration is on, resolve the
    // approved design ONCE for the whole run. Fail closed to a human if it is
    // unavailable or not approved — never review as if approved.
    let design_content: Option<String> = if config.hankndory_integration {
        match resolve_design(config, project_dir) {
            Ok(content) => Some(content),
            Err((reason, message)) => {
                let status = ReviewStatus::Escalated;
                let escalation_reason = Some(reason);
                sessions.update_session(
                    session_id,
                    SessionUpdate {
                        status: Some(status.clone()),
                        feedback: Some(message.clone()),
                        reviewer_type: Some(ReviewerType::Llm),
                        escalation_reason: escalation_reason.clone(),
                        review_model: None,
                        llm_turns: Some(Vec::new()),
                    },
                );
                return Ok(ReviewResult {
                    status,
                    feedback: message,
                    session_id: session_id.to_string(),
                    iteration_count: 0,
                    reviewer_type: ReviewerType::Llm,
                    escalation_reason,
                });
            }
        }
    } else {
        None
    };

    // Review language adapts to the admitted backend (design H6/R9): a small
    // local model gets terse, numbered, strict-JSON-only criteria; cloud gets
    // the expansive guidance. The admitted backend is fixed for the whole run.
    let is_local = choice.backend() == "local";

    // Infra failover (YAML `review.fallback_chain`, P5 Part C): when the
    // primary backend fails — credits exhausted, circuit open, unreachable —
    // the review walks the chain in order, ONE attempt per member, before
    // escalating. The chain applies to any primary, peers included; members
    // are validated cloud-qualified selectors (a `cloud/<peer>/<model>`
    // member is health-probed pre-dispatch). The chain is a boot-time
    // operator policy, not card state.
    let mut fallback_chain: Vec<(String, crate::roles::ModelChoice)> = Vec::new();
    for sel in &config.fallback_chain {
        let member = crate::roles::ModelChoice::from_selector(sel)
            .map_err(|e| anyhow::anyhow!("review.fallback_chain `{sel}`: {e}"))?;
        fallback_chain.push((sel.clone(), member));
    }

    let mut iteration_count: u32 = 0;
    let mut status = ReviewStatus::Pending;
    let mut feedback = String::new();
    let mut escalation_reason: Option<EscalationReason> = None;
    // Seed with any prior turns so a "continue" run keeps the review's context.
    let mut session_history: Vec<String> = initial_history.to_vec();

    while iteration_count < config.max_iterations {
        iteration_count += 1;
        info!(session_id, iteration = iteration_count, max_iterations = config.max_iterations, "Review iteration");

        // Gather context fresh each iteration (git diff may change).
        // context::gather runs blocking I/O (git diff, fs reads); run off the async executor.
        let project_dir_owned = project_dir.to_string();
        let ctx = tokio::task::spawn_blocking(move || context::gather(&project_dir_owned))
            .await
            .unwrap_or_else(|_| context::ReviewContext { prd: None, git_diff: String::new(), agents_content: None });

        let built = build_review_prompt(&ctx, task_id, summary, details, &session_history, design_content.as_deref(), is_local);

        // Totality (token budget): if the task + criteria alone exceed the
        // reviewer's context window, do not call the LLM — terminally escalate.
        if built.protected_overflow {
            status = ReviewStatus::Escalated;
            escalation_reason = Some(EscalationReason::TruncatedEvidence);
            feedback = "Review escalated: the task and review criteria alone exceed the reviewer's context window; a code review cannot be performed safely.".to_string();
            session_history.push(format!(
                "Iteration {}:\nStatus: {}\nFeedback: {}",
                iteration_count, status, feedback
            ));
            sessions.update_session(
                session_id,
                SessionUpdate {
                    status: Some(ReviewStatus::Escalated),
                    feedback: Some(feedback.clone()),
                    reviewer_type: Some(ReviewerType::Llm),
                    escalation_reason: Some(EscalationReason::TruncatedEvidence),
                    review_model: None,
                    llm_turns: Some(session_history.clone()),
                },
            );
            break;
        }
        let truncated_required = built.truncated_required;
        let max_output_tokens = built.max_output_tokens;

        // Route through the same Router used by the HTTP proxy, tagging the event
        // with this session_id so the dashboard can correlate review calls.
        let result = call_llm_for_review(
            router,
            built.text,
            session_id,
            &choice,
            project_dir,
            max_output_tokens,
            &fallback_chain,
            config.allow_local_fallback,
        )
        .await;

        match result {
            Err(e) => {
                warn!(session_id, error = %e, "LLM call failed during review");
                status = ReviewStatus::Escalated;
                escalation_reason = Some(EscalationReason::LlmError);
                feedback = format!("LLM error: {}", e);

                session_history.push(format!(
                    "Iteration {}:\nStatus: {}\nFeedback: {}",
                    iteration_count, status, feedback
                ));

                sessions.update_session(
                    session_id,
                    SessionUpdate {
                        status: Some(ReviewStatus::Escalated),
                        feedback: Some(feedback.clone()),
                        reviewer_type: Some(ReviewerType::Llm),
                        escalation_reason: Some(EscalationReason::LlmError),
                        review_model: None,
                        llm_turns: Some(session_history.clone()),
                    },
                );
                break;
            }
            Ok((raw_text, route_info, served_selector)) => {
                let review_model =
                    format!("requested {}; actual {}", served_selector, route_info.display());

                // Parse the JSON response from the LLM
                match parse_llm_response(&raw_text) {
                    Ok(parsed) => {
                        status = map_status(&parsed.status);
                        feedback = parsed.feedback.clone();

                        // R4: evidence was truncated to fit the context window, so a
                        // confident approve/needs-revision is unsafe — escalate.
                        let mut reason = if status == ReviewStatus::Escalated {
                            Some(EscalationReason::LlmEscalated)
                        } else {
                            None
                        };
                        if truncated_required
                            && matches!(status, ReviewStatus::Approved | ReviewStatus::NeedsRevision)
                        {
                            status = ReviewStatus::Escalated;
                            reason = Some(EscalationReason::TruncatedEvidence);
                            feedback = format!(
                                "Review escalated: diff/design evidence was truncated to fit the reviewer's context window, so a confident verdict is unsafe. Reviewer's (partial) feedback: {}",
                                parsed.feedback
                            );
                        }
                        escalation_reason = reason.clone();

                        info!(
                            session_id,
                            iteration = iteration_count,
                            status = %status,
                            review_model = %review_model,
                            "LLM returned review decision"
                        );

                        session_history.push(format!(
                            "Iteration {}:\nStatus: {}\nFeedback: {}",
                            iteration_count, status, feedback
                        ));

                        sessions.update_session(
                            session_id,
                            SessionUpdate {
                                status: Some(status.clone()),
                                feedback: Some(feedback.clone()),
                                reviewer_type: Some(ReviewerType::Llm),
                                escalation_reason: reason,
                                review_model: Some(review_model),
                                llm_turns: Some(session_history.clone()),
                            },
                        );

                        if matches!(status, ReviewStatus::Approved | ReviewStatus::Escalated) {
                            break;
                        }

                        // needs_revision — increment and continue
                        sessions.increment_iteration(session_id);
                    }
                    Err(e) => {
                        warn!(session_id, error = %e, raw = %raw_text, "Failed to parse LLM review response");
                        // Treat parse failure as LLM error on last iteration, otherwise retry
                        if iteration_count >= config.max_iterations {
                            status = ReviewStatus::Escalated;
                            escalation_reason = Some(EscalationReason::LlmError);
                            feedback = format!("Failed to parse LLM response: {}", e);
                            session_history.push(format!(
                                "Iteration {}:\nStatus: {}\nFeedback: {}",
                                iteration_count, status, feedback
                            ));

                            sessions.update_session(
                                session_id,
                                SessionUpdate {
                                    status: Some(ReviewStatus::Escalated),
                                    feedback: Some(feedback.clone()),
                                    reviewer_type: Some(ReviewerType::Llm),
                                    escalation_reason: Some(EscalationReason::LlmError),
                                    review_model: Some(review_model),
                                    llm_turns: Some(session_history.clone()),
                                },
                            );
                        } else {
                            sessions.increment_iteration(session_id);
                        }
                    }
                }
            }
        }
    }

    // All iterations exhausted without approval — escalate
    if !matches!(status, ReviewStatus::Approved | ReviewStatus::Escalated) {
        status = ReviewStatus::Escalated;
        escalation_reason = Some(EscalationReason::MaxIterations);
        feedback = format!(
            "Review did not converge after {} iterations. Last feedback: {}",
            iteration_count, feedback
        );
        sessions.update_session(
            session_id,
            SessionUpdate {
                status: Some(ReviewStatus::Escalated),
                feedback: Some(feedback.clone()),
                reviewer_type: Some(ReviewerType::Llm),
                escalation_reason: Some(EscalationReason::MaxIterations),
                review_model: None,
                llm_turns: Some(session_history.clone()),
            },
        );
    }

    Ok(ReviewResult {
        status,
        feedback,
        session_id: session_id.to_string(),
        iteration_count,
        reviewer_type: ReviewerType::Llm,
        escalation_reason,
    })
}

/// One reviewer dial: build the payload and route it. The Router resolves the
/// choice and overwrites the wire `model` with the target's own id.
async fn review_attempt(
    router: &Arc<Router>,
    prompt: &str,
    target: &crate::roles::ModelChoice,
    session_id: &str,
    project_dir: &str,
    max_output_tokens: usize,
    allow_local_fallback: bool,
) -> Result<(crate::provider::ProviderResponse, crate::router::RouteInfo)> {
    let request = ChatCompletionRequest {
        model: target.selector(),
        messages: vec![
            ChatMessage {
                role: "system".to_string(),
                content: Some(serde_json::Value::String(
                    crate::review::prompt::REVIEW_SYSTEM_MESSAGE.to_string()
                )),
                name: None,
                tool_calls: None,
                tool_call_id: None,
            },
            ChatMessage {
                role: "user".to_string(),
                content: Some(serde_json::Value::String(prompt.to_string())),
                name: None,
                tool_calls: None,
                tool_call_id: None,
            },
        ],
        stream: Some(true),
        temperature: Some(0.1),
        max_tokens: Some(max_output_tokens.min(u32::MAX as usize) as u32),
        top_p: None,
        stop: None,
        extra: serde_json::Value::Object(serde_json::Map::new()),
    };
    router
        .route_with_choice(
            request,
            target,
            Some(session_id.to_string()),
            project_dir.to_string(),
            String::new(),
            allow_local_fallback,
        )
        .await
}

/// Send the review prompt through the Router, tagged with the session_id.
/// Returns the full collected text response and routing metadata.
///
/// Attempt order: the primary card choice, then the `review.fallback_chain`
/// members in order (one attempt each). A member that targets a LAN peer is
/// probed pre-dispatch (breaker + `/models`); an unhealthy peer is skipped
/// and named in the outcome. Every hop is recorded in the selector string.
async fn call_llm_for_review(
    router: &Arc<Router>,
    prompt: String,
    session_id: &str,
    choice: &crate::roles::ModelChoice,
    project_dir: &str,
    max_output_tokens: usize,
    fallback_chain: &[(String, crate::roles::ModelChoice)],
    allow_local_fallback: bool,
) -> Result<(String, crate::router::RouteInfo, String)> {
    // Primary attempt, then one bounded chain walk: one attempt per chain
    // member, in order. `outcome` carries the current attempt; on a skipped
    // member it is put back untouched so the same failure walks to the next.
    let mut failed_hops: Vec<String> = Vec::new();
    let mut skipped: Vec<String> = Vec::new();
    let mut primary_error: Option<String> = None;

    let mut outcome = review_attempt(
        router,
        &prompt,
        choice,
        session_id,
        project_dir,
        max_output_tokens,
        allow_local_fallback,
    )
    .await;

    let mut chain_iter = fallback_chain.iter();
    let (provider_response, route_info, served_selector) = loop {
        match outcome {
            Ok((provider_response, route_info)) => {
                let selector = if failed_hops.is_empty() {
                    choice.selector()
                } else {
                    let mut note = format!(
                        "{} (fell back to {}",
                        choice.selector(),
                        failed_hops.join(", then ")
                    );
                    if !skipped.is_empty() {
                        note += &format!("; skipped unhealthy: {}", skipped.join(", "));
                    }
                    note.push(')');
                    note
                };
                break (provider_response, route_info, selector);
            }
            Err(e) => {
                let error_text = e.to_string();
                match chain_iter.next() {
                    None => {
                        // Chain exhausted (or never configured): terminal —
                        // the loop escalates. The last hop's error text closes
                        // the message, matching the v2.0-p4 single-hop phrasing.
                        let mut msg = match &primary_error {
                            None => format!("review failed on primary backend ({error_text})"),
                            Some(pe) => {
                                let mut m = format!("review failed on primary backend ({pe})");
                                for (i, hop) in failed_hops.iter().enumerate() {
                                    let suffix = if i + 1 == failed_hops.len() {
                                        format!(" ({error_text})")
                                    } else {
                                        String::new()
                                    };
                                    m += &format!("; fallback `{hop}` failed too{suffix}");
                                }
                                m
                            }
                        };
                        if !skipped.is_empty() {
                            msg += &format!("; skipped unhealthy: {}", skipped.join(", "));
                        }
                        bail!("{msg}");
                    }
                    Some((sel, member)) => {
                        // P5 C2: peer members get a pre-dispatch probe — an
                        // unreachable peer is skipped, not dialed.
                        if !router.chain_member_ready(member).await {
                            warn!(
                                session_id,
                                member = %sel,
                                "review chain member is an unreachable peer; skipping"
                            );
                            skipped.push(sel.clone());
                            outcome = Err(e);
                            continue;
                        }
                        warn!(
                            session_id,
                            error = %error_text,
                            fallback = %sel,
                            "review backend failed; walking review.fallback_chain"
                        );
                        primary_error.get_or_insert(error_text);
                        failed_hops.push(sel.clone());
                        outcome = review_attempt(
                            router,
                            &prompt,
                            member,
                            session_id,
                            project_dir,
                            max_output_tokens,
                            allow_local_fallback,
                        )
                        .await;

                    }
                }
            }
        }
    };

    // Collect the SSE stream into a full text response
    use crate::provider::ProviderResponse;
    use futures_util::StreamExt;

    match provider_response {
        ProviderResponse::Stream(mut stream) => {
            let mut collected = String::new();
            let mut byte_buf = Vec::new();

            'outer: while let Some(chunk_result) = stream.next().await {
                let chunk = chunk_result?;
                byte_buf.extend_from_slice(&chunk);

                // Process all complete lines from the buffer
                while let Some(newline_pos) = byte_buf.iter().position(|&b| b == b'\n') {
                    let line_bytes = byte_buf.drain(..=newline_pos).collect::<Vec<_>>();
                    let line = String::from_utf8_lossy(&line_bytes);
                    let line = line.trim();
                    if let Some(json_str) = line.strip_prefix("data: ") {
                        if json_str == "[DONE]" {
                            byte_buf.clear();
                            break 'outer;
                        }
                        if let Ok(parsed) = serde_json::from_str::<serde_json::Value>(json_str) {
                            if let Some(content) = parsed
                                .get("choices")
                                .and_then(|c| c.get(0))
                                .and_then(|c| c.get("delta"))
                                .and_then(|d| d.get("content"))
                                .and_then(|c| c.as_str())
                            {
                                collected.push_str(content);
                            }
                        }
                    }
                }
            }

            // Process any remaining bytes in the buffer
            if !byte_buf.is_empty() {
                let line = String::from_utf8_lossy(&byte_buf);
                let line = line.trim();
                if let Some(json_str) = line.strip_prefix("data: ") {
                    if json_str != "[DONE]" {
                        if let Ok(parsed) = serde_json::from_str::<serde_json::Value>(json_str) {
                            if let Some(content) = parsed
                                .get("choices")
                                .and_then(|c| c.get(0))
                                .and_then(|c| c.get("delta"))
                                .and_then(|d| d.get("content"))
                                .and_then(|c| c.as_str())
                            {
                                collected.push_str(content);
                            }
                        }
                    }
                }
            }

            Ok((collected, route_info, served_selector))
        }
    }
}

/// Standing markers of an exhausted balance/quota (vendor wording varies).
const QUOTA_MARKERS: [&str; 7] = [
    "insufficient credit",
    "insufficient_quota",
    "out of credit",
    "no credits",
    "credits exhausted",
    "quota exceeded",
    "exceeded your quota",
];

fn has_quota_marker(text: &str) -> bool {
    let text = text.to_ascii_lowercase();
    QUOTA_MARKERS.iter().any(|needle| text.contains(needle))
}

/// True when the primary reviewer backend failed because its account is out of
/// credit/quota — the ONLY condition that licenses the `review.fallback_selector`
/// hop. Everything else (unreachable host, 5xx, auth error, a bare rate-limit
/// 429) surfaces as-is: hopping providers on those would hide a broken primary
/// and silently move reviews off Synthetic.
///
/// The HTTP status is read from the typed provider error so a vendor that
/// rewords its body cannot change the policy. An error chain that lost the type
/// falls back to best-effort text matching (402 / insufficiency markers).
fn is_credit_exhaustion(error: &anyhow::Error) -> bool {
    if let Some(http) = error.downcast_ref::<crate::provider::ProviderError>() {
        if let Some(status) = http.status {
            return match status {
                // 402 Payment Required is an exhausted balance by definition.
                402 => true,
                // A bare 429 is a throttle, not an exhausted balance; 400/403
                // and friends can still be one with an explicit marker. Only
                // the marker licenses the vendor switch.
                _ => has_quota_marker(&http.message),
            };
        }
        // Transport/timeout failures carry no status; keep the same
        // best-effort reading so both branches reason alike.
        let text = format!("{http:#}");
        return text.to_ascii_lowercase().contains("status 402") || has_quota_marker(&text);
    }
    // Fallback for errors that lost their typed form in a context chain.
    let text = format!("{error:#}");
    text.to_ascii_lowercase().contains("status 402") || has_quota_marker(&text)
}

/// Extract JSON from LLM response text (may be wrapped in markdown code fences).
/// Handles truncated output from token limits by attempting to repair the JSON.
fn parse_llm_response(text: &str) -> Result<LlmReviewResponse> {
    // Strip markdown code fences if present
    let json_str = if let Some(start) = text.find("```json") {
        let after = &text[start + 7..];
        if let Some(end) = after.find("```") {
            after[..end].trim()
        } else {
            after.trim()
        }
    } else if let Some(start) = text.find("```") {
        let after = &text[start + 3..];
        if let Some(end) = after.find("```") {
            after[..end].trim()
        } else {
            after.trim()
        }
    } else if let Some(start) = text.find('{') {
        if let Some(end) = text.rfind('}') {
            &text[start..=end]
        } else {
            // No closing brace — truncated JSON. Take from the opening brace onward.
            &text[start..]
        }
    } else {
        text.trim()
    };

    // First try: parse as-is
    if let Ok(parsed) = serde_json::from_str::<LlmReviewResponse>(json_str) {
        return Ok(parsed);
    }

    // Second try: the JSON was likely truncated by the token limit.
    // Common truncation: the "feedback" string is cut mid-sentence.
    // Attempt repair by closing any open string and braces.
    let repaired = repair_truncated_json(json_str);
    if let Ok(parsed) = serde_json::from_str::<LlmReviewResponse>(&repaired) {
        tracing::warn!("Parsed review response after repairing truncated JSON (token limit likely hit)");
        return Ok(parsed);
    }

    // Third try: extract status and feedback fields manually with string search.
    // This handles cases where the JSON structure is too damaged for serde but
    // the key fields are present.
    if let Some(resp) = extract_fields_manually(json_str) {
        tracing::warn!("Extracted review fields via manual parsing (JSON was malformed)");
        return Ok(resp);
    }

    let preview: String = text.chars().take(500).collect();
    Err(anyhow::anyhow!(
        "Could not parse JSON from LLM response: truncated or malformed. First 500 chars: {}",
        preview
    ))
}

/// Attempt to repair truncated JSON by closing open strings and braces.
/// Handles the common case where max_tokens cuts off mid-string-value.
fn repair_truncated_json(s: &str) -> String {
    let mut result = s.to_string();
    // Trim trailing whitespace and incomplete escape sequences
    result = result.trim_end().to_string();
    if result.ends_with('\\') {
        result.push('n'); // close incomplete escape like \n
    }
    // Count unmatched quotes (ignoring escaped ones)
    let mut in_string = false;
    let mut prev = ' ';
    for c in result.chars() {
        if c == '"' && prev != '\\' {
            in_string = !in_string;
        }
        prev = c;
    }
    // If we're inside a string, close it
    if in_string {
        // Trim trailing backslash that would escape our closing quote
        if result.ends_with('\\') {
            result.pop();
        }
        result.push('"');
    }
    // Close any open braces/brackets
    let open_braces = result.chars().filter(|&c| c == '{').count();
    let close_braces = result.chars().filter(|&c| c == '}').count();
    for _ in 0..(open_braces.saturating_sub(close_braces)) {
        // Ensure the last token before } is valid JSON (not a trailing comma)
        let trimmed = result.trim_end();
        if trimmed.ends_with(',') {
            result = trimmed.trim_end_matches(',').to_string();
        }
        result.push('}');
    }
    result
}

/// Last-resort field extraction using simple string matching.
fn extract_fields_manually(text: &str) -> Option<LlmReviewResponse> {
    // Look for "status": "..." pattern
    let status = extract_json_string_field(text, "status")?;
    // feedback may be truncated — extract whatever we have
    let feedback = extract_json_string_field(text, "feedback")
        .unwrap_or_else(|| "[feedback truncated by token limit]".to_string());
    Some(LlmReviewResponse { status, feedback })
}

/// Extract a JSON string field value by name using simple pattern matching.
fn extract_json_string_field(text: &str, field: &str) -> Option<String> {
    let pattern = format!("\"{}\":", field);
    let start = text.find(&pattern)?;
    let after = &text[start + pattern.len()..];
    let after = after.trim_start();
    if !after.starts_with('"') {
        return None;
    }
    let after = &after[1..]; // skip opening quote
    // Find the closing quote (respecting escapes)
    let mut result = String::new();
    let mut chars = after.chars();
    loop {
        match chars.next() {
            Some('\\') => {
                // Escaped character — take the next one literally
                if let Some(escaped) = chars.next() {
                    match escaped {
                        'n' => result.push('\n'),
                        't' => result.push('\t'),
                        '"' => result.push('"'),
                        '\\' => result.push('\\'),
                        other => { result.push('\\'); result.push(other); }
                    }
                } else {
                    break; // truncated escape at end
                }
            }
            Some('"') => return Some(result), // clean end
            Some(c) => result.push(c),
            None => {
                // Truncated string — return what we have
                if !result.is_empty() {
                    return Some(result);
                }
                return None;
            }
        }
    }
    if !result.is_empty() { Some(result) } else { None }
}

/// Map the LLM's string status to our enum.
fn map_status(s: &str) -> ReviewStatus {
    match s {
        "approved" => ReviewStatus::Approved,
        "needs_revision" => ReviewStatus::NeedsRevision,
        _ => ReviewStatus::Escalated,
    }
}

/// Resolve the approved design document for a design-aware review run. Returns
/// the document content on success, or `(reason, human-readable message)` to
/// escalate on any failure (fail closed).
fn resolve_design(
    config: &crate::config::ReviewConfig,
    project_dir: &str,
) -> Result<String, (EscalationReason, String)> {
    use crate::review::design_doc::{self, ApprovalOutcome};

    let path = config.design_doc_path.as_deref().ok_or_else(|| {
        (
            EscalationReason::DesignUnavailable,
            "Design-aware review is enabled but review.design_doc_path is not set.".to_string(),
        )
    })?;
    let doc = design_doc::load_design_doc(project_dir, path).map_err(|e| {
        (
            EscalationReason::DesignUnavailable,
            format!("Design-aware review could not load the design document: {e}"),
        )
    })?;
    let approvals = design_doc::load_approvals(&design_doc::approvals_path());
    match design_doc::evaluate_approval(&doc, approvals.get(&doc.repo_rel_path)) {
        ApprovalOutcome::Approved { .. } => Ok(doc.content),
        ApprovalOutcome::NotApproved(reason) => Err((
            EscalationReason::DesignNotApproved,
            format!(
                "Design-aware review blocked: {reason}. \
                 Approve the current design via POST /api/review/approve-design."
            ),
        )),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn malformed_unicode_response_returns_error_without_panicking() {
        let text = format!("{}é malformed", "x".repeat(499));
        let error = parse_llm_response(&text).unwrap_err();
        assert!(error.to_string().contains("Could not parse JSON"));
    }

    #[test]
    fn only_credit_exhaustion_licenses_the_fallback_vendor() {
        let credit = anyhow::anyhow!(
            "manifest returned error status 402 Payment Required: \
             {{\"error\":{{\"message\":\"insufficient credit\"}}}}"
        );
        assert!(is_credit_exhaustion(&credit));

        let quota = anyhow::anyhow!("provider: insufficient_quota");
        assert!(is_credit_exhaustion(&quota));

        // A bare 429 is a rate limit — it must NOT switch vendors.
        let throttled = anyhow::Error::new(crate::provider::ProviderError {
            message: "manifest returned error status 429 Too Many Requests: slow down".into(),
            is_backend_fault: true,
            status: Some(429),
        });
        assert!(!is_credit_exhaustion(&throttled));

        // 429 that carries an exhaustion marker is a credit outage.
        let quota_429 = anyhow::Error::new(crate::provider::ProviderError {
            message: "manifest returned error status 429: insufficient_quota".into(),
            is_backend_fault: true,
            status: Some(429),
        });
        assert!(is_credit_exhaustion(&quota_429));

        // 402 is an exhausted balance by definition, whatever the body says.
        let payment = anyhow::Error::new(crate::provider::ProviderError {
            message: "manifest returned error status 402 Payment Required".into(),
            is_backend_fault: false,
            status: Some(402),
        });
        assert!(is_credit_exhaustion(&payment));

        // The typed status wins over a status-looking string in the body.
        let outage_typed = anyhow::Error::new(crate::provider::ProviderError {
            message: "manifest returned error status 503: upstream said 402 once".into(),
            is_backend_fault: true,
            status: Some(503),
        });
        assert!(!is_credit_exhaustion(&outage_typed));

        // An outage is not a credit hop: switching vendors here would hide a
        // broken primary and silently move reviews off Synthetic.
        let outage = anyhow::anyhow!("manifest returned error status 503 Service Unavailable");
        assert!(!is_credit_exhaustion(&outage));
        let unreachable = anyhow::anyhow!("error sending request: connection refused");
        assert!(!is_credit_exhaustion(&unreachable));
        let bad_key = anyhow::anyhow!("manifest returned error status 401 Unauthorized");
        assert!(!is_credit_exhaustion(&bad_key));
    }

    #[test]
    fn resolve_design_requires_a_configured_path() {
        let config = crate::config::ReviewConfig {
            hankndory_integration: true,
            design_doc_path: None,
            ..Default::default()
        };
        let err = resolve_design(&config, ".").unwrap_err();
        assert_eq!(err.0, EscalationReason::DesignUnavailable);
    }

    #[test]
    fn resolve_design_fails_closed_when_the_doc_is_missing() {
        let config = crate::config::ReviewConfig {
            hankndory_integration: true,
            design_doc_path: Some("docs/design/does-not-exist-xyz.md".into()),
            ..Default::default()
        };
        // Even in this repo (a real git root), a missing doc must not resolve.
        let err = resolve_design(&config, ".").unwrap_err();
        assert_eq!(err.0, EscalationReason::DesignUnavailable);
    }
}
