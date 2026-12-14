//! Review loop — iterates up to `max_iterations` calling the LLM via the Router.
//!
//! The router applies the same Bonsai classification and provider failover that
//! chat-completion requests go through, so review calls benefit from the same
//! circuit breaker and stall detection.

use anyhow::{bail, Context, Result};
use serde::Deserialize;
use std::sync::Arc;
use tracing::{info, warn};

use crate::{
    router::Router,
    session::{EscalationReason, ReviewStatus, ReviewerType, SessionManager, SessionUpdate},
    types::{ChatCompletionRequest, ChatMessage},
};

use super::{admission, context, prompt::build_review_prompt};

/// Structured response the LLM is instructed to return.
#[derive(Debug, Clone, Deserialize)]
struct LlmReviewResponse {
    status: String,
    /// Optional so a bare `{"status": ...}` still counts as a verdict when
    /// checking for conflicts; an approval without feedback is rejected.
    #[serde(default)]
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
    // One wall-clock budget for the whole run: retries and chain hops share it.
    let deadline =
        tokio::time::Instant::now() + std::time::Duration::from_secs(config.deadline_secs);
    let past_deadline = || {
        anyhow::anyhow!(
            "review exceeded its {} s deadline (review.deadline_secs)",
            config.deadline_secs
        )
    };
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
        // Off the executor and inside the run's deadline: it runs git.
        let (design_config, design_dir) = (config.clone(), project_dir.to_string());
        let resolving =
            tokio::task::spawn_blocking(move || resolve_design(&design_config, &design_dir));
        let resolved = tokio::select! {
            biased;
            _ = tokio::time::sleep_until(deadline) => Err((
                EscalationReason::DesignUnavailable,
                format!("{} while resolving the design document", past_deadline()),
            )),
            joined = resolving => joined.unwrap_or_else(|error| Err((
                EscalationReason::DesignUnavailable,
                format!("design document resolution failed: {error}"),
            ))),
        };
        match resolved {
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
    // Retries of a transient failure, kept here rather than inferred from the
    // session history: a reviewer turn may quote any string.
    let mut transient_retries_used: usize = 0;
    let mut status = ReviewStatus::Pending;
    let mut feedback = String::new();
    let mut escalation_reason: Option<EscalationReason> = None;
    // Seed with any prior turns so a "continue" run keeps the review's context.
    let mut session_history: Vec<String> = initial_history.to_vec();
    // Set after a reasoning-exhaustion failure: the next attempt asks for a
    // direct answer instead of repeating the same runaway thinking.
    let mut direct_answer = false;

    while iteration_count < config.max_iterations {
        iteration_count += 1;
        info!(
            session_id,
            iteration = iteration_count,
            max_iterations = config.max_iterations,
            "Review iteration"
        );

        // Gather context fresh each iteration (git diff may change).
        // context::gather runs blocking I/O (git diff, fs reads); run off the async executor.
        let project_dir_owned = project_dir.to_string();
        let gathering = tokio::task::spawn_blocking(move || context::gather(&project_dir_owned));
        // The deadline covers evidence too. A blocking task cannot be
        // cancelled: a stuck git finishes in the background, unread.
        let joined = tokio::select! {
            biased;
            _ = tokio::time::sleep_until(deadline) => None,
            joined = gathering => Some(joined),
        };
        let Some(joined) = joined else {
            status = ReviewStatus::Escalated;
            escalation_reason = Some(EscalationReason::LlmError);
            feedback = format!("LLM error: {} while gathering evidence", past_deadline());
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
        };
        let ctx = joined
            .unwrap_or_else(|_| context::ReviewContext {
                prd: None,
                prd_cut: false,
                readme: None,
                readme_cut: false,
                git_diff: String::new(),
                // Nothing was gathered, so nothing can be trusted as complete.
                git_diff_incomplete: true,
                agents_content: None,
            });

        let built = build_review_prompt(
            &ctx,
            task_id,
            summary,
            details,
            &session_history,
            design_content.as_deref(),
            is_local,
        );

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
        // Checked first so a spent budget never dials, and biased so a late
        // verdict cannot win a poll after expiry.
        let result = if tokio::time::Instant::now() >= deadline {
            Err(past_deadline())
        } else {
            tokio::select! {
                biased;
                _ = tokio::time::sleep_until(deadline) => Err(past_deadline()),
                result = call_llm_for_review(
                    router,
                    built.text,
                    session_id,
                    &choice,
                    project_dir,
                    max_output_tokens,
                    &fallback_chain,
                    config.allow_local_fallback,
                    admission,
                    direct_answer,
                    // Cut runaway thinking only when the direct-answer retry can
                    // follow; on the last attempt a late verdict beats none.
                    !direct_answer && iteration_count < config.max_iterations,
                ) => result,
            }
        };

        match result {
            Err(e) => {
                warn!(session_id, error = %e, "LLM call failed during review");
                // A failed call is retried while iterations remain — unless the
                // failure is deterministic. An output budget spent on reasoning
                // ends at `finish_reason=length` every time; the message itself
                // says it needs a configuration change, so a second 32k-token
                // attempt is a certain repeat.
                if !direct_answer
                    && is_reasoning_exhaustion(&e)
                    && iteration_count < config.max_iterations
                {
                    direct_answer = true;
                    session_history.push(format!(
                        "{REASONING_RETRY_NOTE}: {e}"
                    ));
                    sessions.increment_iteration(session_id);
                    continue;
                }
                let retryable = is_transient_failure(&e);
                if retryable
                    && transient_retries_used < MAX_TRANSIENT_RETRIES
                    && iteration_count < config.max_iterations
                {
                    transient_retries_used += 1;
                    session_history.push(format!("{TRANSIENT_RETRY_NOTE}: {}", e));
                    sessions.increment_iteration(session_id);
                    continue;
                }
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
            Ok((raw_text, route_info, served_selector, length_stop)) => {
                let mut review_model = format!(
                    "requested {}; actual {}",
                    served_selector,
                    route_info.display()
                );
                if direct_answer {
                    review_model.push_str(" [thinking disabled after a reasoning-exhausted attempt]");
                }

                // Parse the JSON response from the LLM
                match parse_llm_response(&raw_text)
                    .and_then(|parsed| reject_length_stopped_approval(parsed, length_stop))
                {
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
                        // An approval claims the whole change was seen; lost or
                        // withheld evidence makes that claim false. A
                        // `needs_revision` names defects it did see, so it stays
                        // actionable — that is what the prompt promises.
                        if truncated_required && status == ReviewStatus::Approved {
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

                        if status == ReviewStatus::NeedsRevision {
                            // Count the round before publishing the verdict:
                            // MCP returns as soon as it reads a terminal status.
                            sessions.increment_iteration(session_id);
                        }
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

                        // Every verdict ends the run. needs_revision goes back to
                        // the author, who fixes and re-calls (README caller
                        // contract): MCP already returns on it, so re-reviewing
                        // here only repeats the verdict on an unchanged tree,
                        // races the author's edits, and holds the session's
                        // active-review guard against the re-call.
                        break;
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
    if !matches!(
        status,
        ReviewStatus::Approved | ReviewStatus::Escalated | ReviewStatus::NeedsRevision
    ) {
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
    direct_answer: bool,
) -> Result<(crate::provider::ProviderResponse, crate::router::RouteInfo)> {
    let request = ChatCompletionRequest {
        model: target.selector(),
        messages: vec![
            ChatMessage {
                role: "system".to_string(),
                content: Some(serde_json::Value::String(
                    crate::review::prompt::REVIEW_SYSTEM_MESSAGE.to_string(),
                )),
                name: None,
                tool_calls: None,
                tool_call_id: None,
                extra: Default::default(),
            },
            ChatMessage {
                role: "user".to_string(),
                content: Some(serde_json::Value::String(prompt.to_string())),
                name: None,
                tool_calls: None,
                tool_call_id: None,
                extra: Default::default(),
            },
        ],
        stream: Some(true),
        temperature: Some(0.1),
        max_tokens: Some(max_output_tokens.min(u32::MAX as usize) as u32),
        top_p: None,
        stop: None,
        extra: if direct_answer {
            // Chat-template switch honoured by DeepSeek/Qwen/GLM servings:
            // answer without a thinking phase.
            serde_json::json!({"chat_template_kwargs": {"thinking": false, "enable_thinking": false}})
        } else {
            serde_json::Value::Object(serde_json::Map::new())
        },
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
    admission: &admission::AdmissionCtx,
    direct_answer: bool,
    cut_runaway_reasoning: bool,
) -> Result<(String, crate::router::RouteInfo, String, bool)> {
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
        allow_local_fallback && choice.backend() == "local",
        direct_answer,
    )
    .await;
    // The local leg is the last resort: it runs only once the chain is spent,
    // so a rate-limited cloud reviewer hops to the next cloud vendor first.
    let mut local_tried = !allow_local_fallback;
    // Held while the local leg runs, like the run's own admission permit.
    let mut _local_permit = None;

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
                // The chain is a credit-outage hop, not a general retry: a
                // resolution or outage error must surface on the primary,
                // or the owner's chosen reviewer is silently replaced. Once
                // the primary has licensed the walk, a failed member only
                // passes the review on to the next one.
                let walking = primary_error.is_some();
                if !walking && !may_walk_chain(&e) {
                    let mut msg = match &primary_error {
                        None => format!("review failed on primary backend ({error_text})"),
                        Some(pe) => format!(
                            "review failed on primary backend ({pe}) then on fallback ({error_text})"
                        ),
                    };
                    if !skipped.is_empty() {
                        msg += &format!("; skipped unhealthy: {}", skipped.join(", "));
                    }
                    // Keep the typed error in the chain: anyhow's downcast
                    // traverses context, and `is_transient_failure` reads the
                    // provider's status to decide whether a retry is wasted.
                    return Err(e).context(msg);
                }
                match chain_iter.next() {
                    None if !local_tried => {
                        local_tried = true;
                        // A cloud review that falls back to the resident
                        // engine must pass the same local admission (memory
                        // budget, concurrency permit) as a local review.
                        if choice.backend() != "local" {
                            match admission.resolve(&crate::roles::ModelChoice::local()) {
                                admission::AdmissionResult::Admitted {
                                    permit,
                                    backend: admission::AdmittedBackend::Local,
                                    ..
                                } => _local_permit = permit,
                                admission::AdmissionResult::Admitted { backend, .. } => {
                                    warn!(session_id, backend = backend.as_str(), "local leg not admitted; review chain spent");
                                    skipped.push("local (not admitted)".to_string());
                                    outcome = Err(e);
                                    continue;
                                }
                                admission::AdmissionResult::Blocked { reason } => {
                                    warn!(session_id, %reason, "local leg not admitted; review chain spent");
                                    skipped.push(format!("local ({reason})"));
                                    outcome = Err(e);
                                    continue;
                                }
                            }
                        }
                        warn!(
                            session_id,
                            error = %error_text,
                            "review chain spent; trying the local leg (review.allow_local_fallback)"
                        );
                        primary_error.get_or_insert(error_text);
                        failed_hops.push("local".to_string());
                        outcome = review_attempt(
                            router,
                            &prompt,
                            choice,
                            session_id,
                            project_dir,
                            max_output_tokens,
                            true,
                            direct_answer,
                        )
                        .await;
                    }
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
                        // Keep the last hop's typed error so a transient
                        // fault still earns the bounded retry.
                        return Err(e).context(msg);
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
                            false,
                            direct_answer,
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
            // A reasoning model can spend the whole output budget thinking and
            // end with no content. That is not a malformed review: name it, or
            // the escalation says "could not parse JSON" and blames the parser.
            let mut finish_reason = String::new();
            let mut reasoning_chars = 0usize;
            // Thinking that runs past REASONING_RUNAWAY_CHARS with no answer yet
            // is a loop that ends at the output limit with nothing to show;
            // stopping it here saves minutes before the direct-answer retry.
            let mut runaway = false;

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
                            if let Some(choice) = parsed.get("choices").and_then(|c| c.get(0)) {
                                if let Some(content) = choice
                                    .get("delta")
                                    .and_then(|d| d.get("content"))
                                    .and_then(|c| c.as_str())
                                {
                                    collected.push_str(content);
                                }
                                if let Some(reason) =
                                    choice.get("finish_reason").and_then(|r| r.as_str())
                                {
                                    finish_reason.clear();
                                    finish_reason.push_str(reason);
                                }
                                // Vendors spell thinking differently: GLM and
                                // others stream `reasoning`, OpenAI-compatible
                                // endpoints stream `reasoning_content`.
                                for key in ["reasoning_content", "reasoning"] {
                                    if let Some(thought) = choice
                                        .get("delta")
                                        .and_then(|d| d.get(key))
                                        .and_then(|r| r.as_str())
                                    {
                                        reasoning_chars += thought.chars().count();
                                    }
                                }
                                if cut_runaway_reasoning
                                    && reasoning_chars > REASONING_RUNAWAY_CHARS
                                    && collected.trim().is_empty()
                                {
                                    runaway = true;
                                    byte_buf.clear();
                                    break 'outer;
                                }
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
                            // An unterminated last frame can still be the one
                            // that reports the length stop.
                            if let Some(reason) = parsed
                                .get("choices")
                                .and_then(|c| c.get(0))
                                .and_then(|c| c.get("finish_reason"))
                                .and_then(|r| r.as_str())
                            {
                                finish_reason.clear();
                                finish_reason.push_str(reason);
                            }
                        }
                    }
                }
            }

            if collected.trim().is_empty() {
                let said = if runaway {
                    format!(
                        "the model reasoned for {reasoning_chars} characters without starting its answer and was stopped early (runaway reasoning)"
                    )
                } else if reasoning_chars > 0 && finish_reason == "length" {
                    format!(
                        "the model spent its {max_output_tokens}-token output budget on {reasoning_chars} characters of reasoning (finish_reason={finish_reason}) and returned no review text; raise the output budget or pick a model that answers directly"
                    )
                } else if reasoning_chars > 0 {
                    format!(
                        "the model thought for {reasoning_chars} characters and wrote nothing (finish_reason={})",
                        if finish_reason.is_empty() { "unknown" } else { &finish_reason }
                    )
                } else {
                    format!(
                        "the model returned no text (finish_reason={})",
                        if finish_reason.is_empty() {
                            "unknown"
                        } else {
                            &finish_reason
                        }
                    )
                };
                return Err(anyhow::Error::new(EmptyReview {
                    reasoning_exhausted: runaway || (reasoning_chars > 0 && finish_reason == "length"),
                    finish_reason: finish_reason.clone(),
                    said,
                }));
            }
            // `true` when the output limit stopped the answer.
            Ok((collected, route_info, served_selector, finish_reason == "length"))
        }
    }
}

/// Standing markers of an exhausted balance/quota (vendor wording varies).
const QUOTA_MARKERS: [&str; 8] = [
    "insufficient credit",
    "insufficient_quota",
    "out of credit",
    "no credits",
    "credits exhausted",
    "quota exceeded",
    "exceeded your quota",
    // Synthetic's exact wording for a spent subscription. The owner's rule is
    // "GLM while I have credits, DeepSeek 4.1 when I do not"; a generic
    // "try again later" is advice, not a signal, and must not move a review.
    "exceeded your subscription rate limits",
];

fn has_quota_marker(text: &str) -> bool {
    let text = text.to_ascii_lowercase();
    QUOTA_MARKERS.iter().any(|needle| text.contains(needle))
}

/// How many times one review may retry a failure that might pass next time.
/// Capped independently of `max_iterations`: a backend that is hard-down must
/// not spend the whole budget at full price.
const MAX_TRANSIENT_RETRIES: usize = 1;

/// Session-history tag for a retried transient failure.
const TRANSIENT_RETRY_NOTE: &str = "transient failure, retrying";

/// Reasoning past this many characters with no answer started is treated as
/// exhausted. Normal reviews think 5K-50K characters; the runs that hit the
/// 64K-token limit had spent 230K-254K, about seven minutes of streaming.
const REASONING_RUNAWAY_CHARS: usize = 128 * 1024;

/// Session-history tag for the one retry with reasoning disabled.
const REASONING_RETRY_NOTE: &str = "reviewer spent its output budget reasoning; retrying with thinking disabled";

/// The reviewer answered nothing and stopped at its output-token limit: a
/// deterministic failure, kept typed so no wording change can make it a retry.
#[derive(Debug)]
struct EmptyReview {
    finish_reason: String,
    said: String,
    /// The output budget went to reasoning: the one failure a retry with
    /// thinking disabled can fix.
    reasoning_exhausted: bool,
}

impl std::fmt::Display for EmptyReview {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "reviewer returned an empty review (finish_reason={}): {}",
            self.finish_reason, self.said
        )
    }
}

impl std::error::Error for EmptyReview {}

/// The reviewer spent its whole output budget thinking and wrote no verdict.
fn is_reasoning_exhaustion(error: &anyhow::Error) -> bool {
    error
        .downcast_ref::<EmptyReview>()
        .is_some_and(|empty| empty.reasoning_exhausted)
}

/// Whether another full-prompt call has a chance. An allowlist, not the
/// absence of determinism: everything not named here escalates on the first
/// failure, which is the contract the review loop documents.
fn is_transient_failure(error: &anyhow::Error) -> bool {
    // The reviewer's own length stop: the model saw the request and starved on
    // its own thinking. A second full prompt repeats it. Typed, so rewording
    // the message cannot turn a deterministic failure into a retry.
    if error.downcast_ref::<EmptyReview>().is_some() {
        return false;
    }
    // The router's cloud failure carries its retry class as a field; its
    // message is prose with the upstream status buried in it.
    if let Some(unavailable) = error.downcast_ref::<crate::router::CloudReviewerUnavailable>() {
        // A spent balance answers the same until it refills. Read this hop's
        // own reason: the walk's context also quotes the primary's error.
        let reason = unavailable.reason.to_ascii_lowercase();
        return unavailable.transient
            && !(reason.contains("status 402") || has_quota_marker(&reason));
    }
    let text = error.to_string();
    // A dropped stream or a timeout has no HTTP status at all.
    match error.downcast_ref::<crate::provider::ProviderError>() {
        Some(http) => {
            http.status.is_none()
                || matches!(http.status, Some(408 | 409 | 429 | 500 | 502 | 503 | 504))
        }
        // A transport error deeper in the chain.
        None => {
            let lower = text.to_ascii_lowercase();
            lower.contains("timed out")
                || lower.contains("connection reset")
                || lower.contains("broken pipe")
        }
    }
}

/// Whether a failed attempt may walk the fallback chain.
///
/// An exhausted balance licenses the hop, and so does an open breaker on the
/// primary: once failures open it, the primary is never dialed, its quota error
/// never reaches this check, and every review would escalate. The served selector still records the hop ("fell back to ..."),
/// so the owner is told which model answered. The decision lives in one named
/// place because it is the difference between "the owner's reviewer answered"
/// and "another vendor's model answered and nobody was told".
fn may_walk_chain(error: &anyhow::Error) -> bool {
    is_credit_exhaustion(error) || is_open_circuit(error)
}

/// The primary was skipped without being dialed because its breaker is open.
/// Read from the router's typed error, never from the message text.
fn is_open_circuit(error: &anyhow::Error) -> bool {
    error.chain().any(|cause| {
        cause
            .downcast_ref::<crate::router::CloudReviewerUnavailable>()
            .is_some_and(|unavailable| unavailable.circuit_open)
    })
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
    let parsed = parse_verdict(text)?;
    if map_status(&parsed.status) == ReviewStatus::Approved && parsed.feedback.trim().is_empty() {
        anyhow::bail!(
            "Could not parse JSON from LLM response: an approval without feedback is not a review"
        );
    }
    Ok(parsed)
}

fn parse_verdict(text: &str) -> Result<LlmReviewResponse> {
    // Some gateways hand back the model's JSON as a JSON *string*, so every
    // quote arrives escaped. Unwrap that once before looking for fields.
    let unwrapped = match serde_json::from_str::<String>(text.trim()) {
        Ok(inner) => {
            tracing::warn!("Review response was a double-encoded JSON string; unwrapping");
            Some(inner)
        }
        Err(_) => None,
    };
    let text: &str = unwrapped.as_deref().unwrap_or(text);
    // A response that changes its mind ("approved" in one object,
    // "needs_revision" in a later one, fenced or not) has no single verdict.
    let Some(VerdictScan {
        verdicts: found,
        spans,
        nested_in_broken_container,
        starts,
    }) = verdict_objects(text)
    else {
        anyhow::bail!(
            "Could not parse JSON from LLM response: no single verdict can be established (repeated or non-string status, or too many JSON fragments)"
        );
    };
    if let Some(first) = found.first() {
        let status = map_status(&first.status);
        if found.iter().any(|v| map_status(&v.status) != status) {
            anyhow::bail!(
                "Could not parse JSON from LLM response: it holds conflicting verdicts"
            );
        }
        // An approval must be the only verdict-shaped thing in the answer;
        // a needs_revision names a defect and stands on its own.
        if status == ReviewStatus::Approved
            && (nested_in_broken_container
                || starts.first().is_some_and(|&at| enclosed(text, at))
                || status_key_outside(text, &spans))
        {
            anyhow::bail!(
                "Could not parse JSON from LLM response: an approval sits beside a verdict that does not parse"
            );
        }
        // The top-level verdict wins over anything a later path might pick
        // out of a fence or from inside an example.
        return Ok(first.clone());
    }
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

    // From here on the scan admitted no top-level verdict, so whatever these
    // paths find sits inside something else (a list, a broken wrapper): good
    // enough to name a defect, never to approve.
    // First try: parse as-is
    if let Ok(parsed) = serde_json::from_str::<LlmReviewResponse>(json_str) {
        return reject_damaged_approval(parsed);
    }

    // Second try: the JSON was likely truncated by the token limit.
    // Common truncation: the "feedback" string is cut mid-sentence.
    // Attempt repair by closing any open string and braces.
    let repaired = repair_truncated_json(json_str);
    if let Ok(parsed) = serde_json::from_str::<LlmReviewResponse>(&repaired) {
        tracing::warn!(
            "Parsed review response after repairing truncated JSON (token limit likely hit)"
        );
        return reject_damaged_approval(parsed);
    }

    // Third try: extract status and feedback fields manually with string search.
    // This handles cases where the JSON structure is too damaged for serde but
    // the key fields are present.
    if let Some(resp) = extract_fields_manually(json_str) {
        tracing::warn!("Extracted review fields via manual parsing (JSON was malformed)");
        return reject_damaged_approval(resp);
    }

    let preview: String = text.chars().take(500).collect();
    Err(anyhow::anyhow!(
        "Could not parse JSON from LLM response: truncated or malformed. First 500 chars: {}",
        preview
    ))
}

/// A verdict recovered from cut-off or malformed JSON may approve on feedback
/// that never finished; an approval claims the whole review was written, so
/// only a cleanly parsed one counts. A damaged `needs_revision` still names
/// a defect and stays actionable. The parse error sends the loop to retry.
fn reject_damaged_approval(parsed: LlmReviewResponse) -> Result<LlmReviewResponse> {
    if map_status(&parsed.status) == ReviewStatus::Approved {
        anyhow::bail!(
            "Could not parse JSON from LLM response: an approval arrived truncated or malformed, so it is not trusted"
        );
    }
    Ok(parsed)
}

/// Every complete top-level verdict object in the text, in order. Each
/// complete JSON object or array is measured once and skipped whole, so a
/// value nested in another (an example in a quoted config or list, a field
/// inside the verdict) is never counted on its own. Gives up with `None`
/// past `VERDICT_SCAN_LIMIT` candidates rather than report a partial scan,
/// and on an object whose status is not one string (repeated, non-string).
fn verdict_objects(text: &str) -> Option<VerdictScan> {
    let mut found = Vec::new();
    let mut spans_seen = Vec::new();
    let mut first_verdict_at = None;
    let mut unterminated_from = None;
    let mut undecodable = false;
    let mut starts = Vec::new();
    let mut at = 0;
    let mut candidates = 0;
    while let Some(offset) = text[at..].find(['{', '[']) {
        candidates += 1;
        if candidates > VERDICT_SCAN_LIMIT {
            return None;
        }
        let start = at + offset;
        let mut spans = serde_json::Deserializer::from_str(&text[start..])
            .into_iter::<serde::de::IgnoredAny>();
        match spans.next() {
            Some(Ok(_)) => {
                let end = start + spans.byte_offset();
                spans_seen.push((start, end));
                // Only an object is a verdict: serde would also accept a
                // two-string array as the struct's positional form.
                // Any object with a string status is a verdict, whatever its
                // feedback looks like (missing, null, wrong type).
                if text[start..].starts_with('{') {
                    // Measured but undecodable (a lone surrogate escape): its
                    // verdict, if any, cannot be ruled out, so it vetoes an
                    // approval without hiding a needs_revision.
                    let Ok(value) = serde_json::from_str::<serde_json::Value>(&text[start..end])
                    else {
                        undecodable = true;
                        at = end;
                        continue;
                    };
                    if let serde_json::Value::Object(object) = value {
                        if object.contains_key("status") {
                            // A typed read: a repeated `status` key is an
                            // error here, where a Value would keep the last.
                            let probe =
                                serde_json::from_str::<StatusProbe>(&text[start..end]).ok()?;
                            first_verdict_at.get_or_insert(start);
                            starts.push(start);
                            found.push(LlmReviewResponse {
                                status: probe.status,
                                feedback: probe
                                    .feedback
                                    .as_ref()
                                    .and_then(|f| f.as_str())
                                    .unwrap_or_default()
                                    .to_string(),
                            });
                        }
                    }
                }
                at = end;
            }
            Some(Err(_)) => {
                // A JSON-looking container that does not parse (unclosed, cut
                // by a fence, malformed) may hold what the scan finds next,
                // so a later verdict could be its example, not the answer.
                if looks_like_json_container(&text[start..]) {
                    unterminated_from.get_or_insert(start);
                }
                at = start + 1;
            }
            None => at = start + 1,
        }
    }
    Some(VerdictScan {
        verdicts: found,
        spans: spans_seen,
        starts,
        nested_in_broken_container: undecodable
            || matches!(
                (first_verdict_at, unterminated_from),
                (Some(verdict), Some(open)) if open < verdict
            ),
    })
}

/// Whether `pos` may sit inside a container opened earlier. Malformed JSON
/// has no single reading (a missing quote or comma can make any earlier
/// bracket the verdict's parent), so any bracket before the verdict counts:
/// an approval must open the answer, after prose or a fence at most.
fn enclosed(text: &str, pos: usize) -> bool {
    text[..pos].contains(['[', ']', '{', '}'])
}

/// Whether `text` (starting at `{` or `[`) opens like JSON rather than prose:
/// an object opens with a key or nested container, a list with any JSON
/// value (`[the docs]` is prose, `[null, ...` is not).
fn looks_like_json_container(text: &str) -> bool {
    let inner = text[1..].trim_start();
    if inner.starts_with(['"', '{', '[']) {
        return true;
    }
    if !text.starts_with('[') {
        return false;
    }
    if inner.starts_with(|c: char| c.is_ascii_digit() || c == '-') {
        return true;
    }
    // A keyword opens a JSON list whatever follows it: a malformed separator
    // is not evidence of prose.
    ["null", "true", "false"].iter().any(|word| {
        inner
            .strip_prefix(word)
            .is_some_and(|rest| {
                let next = rest.trim_start();
                next.is_empty()
                    || next.starts_with([',', ']', '{', '[', '"'])
                    // `[null 0` or `[true false`: a list missing its comma.
                    || (next.len() < rest.len()
                        && (next.starts_with(|c: char| c.is_ascii_digit() || c == '-')
                            || ["null", "true", "false"].iter().any(|word| {
                                next.strip_prefix(word).is_some_and(|after| {
                                    !after.starts_with(|c: char| c.is_ascii_alphanumeric())
                                })
                            })))
            })
    })
}

/// What `verdict_objects` found.
struct VerdictScan {
    verdicts: Vec<LlmReviewResponse>,
    /// Every complete JSON value measured, as byte ranges.
    spans: Vec<(usize, usize)>,
    /// A JSON-looking object or list that fails to parse starts before the
    /// first verdict, which may therefore be an example inside it.
    nested_in_broken_container: bool,
    /// Byte offset of each verdict object; the first one decides, since the
    /// rest must agree with it.
    starts: Vec<usize>,
}

/// Whether a `"status":` key appears outside every complete JSON value the
/// scan measured: a verdict-shaped fragment it could not parse (cut off,
/// missing a brace) that might say something other than the parsed one.
fn status_key_outside(text: &str, spans: &[(usize, usize)]) -> bool {
    let mut at = 0;
    while let Some(offset) = text[at..].find("\"status\"") {
        let key = at + offset;
        at = key + "\"status\"".len();
        let is_key = text[at..].trim_start().starts_with(':');
        if is_key && !spans.iter().any(|&(start, end)| start <= key && key < end) {
            return true;
        }
    }
    false
}

/// One object's verdict fields for the conflict scan. Feedback may have any
/// shape; `status` must be a single string.
#[derive(Deserialize)]
struct StatusProbe {
    status: String,
    #[serde(default)]
    feedback: Option<serde_json::Value>,
}

/// Upper bound on JSON starts `verdict_objects` tries in one response.
const VERDICT_SCAN_LIMIT: usize = 4096;

/// The output limit stopped the response: even a well-formed approval may
/// have been cut before the reviewer finished, so it is retried like a parse
/// failure. A `needs_revision` still names a real defect.
fn reject_length_stopped_approval(
    parsed: LlmReviewResponse,
    length_stop: bool,
) -> Result<LlmReviewResponse> {
    if length_stop && map_status(&parsed.status) == ReviewStatus::Approved {
        anyhow::bail!(
            "Could not parse JSON from LLM response: the approval was stopped by the output limit (finish_reason=length), so it is not trusted"
        );
    }
    Ok(parsed)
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
                        other => {
                            result.push('\\');
                            result.push(other);
                        }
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
    if !result.is_empty() {
        Some(result)
    } else {
        None
    }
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
    fn a_truncated_approval_is_not_trusted() {
        let cut = r#"{"status": "approved", "feedback": "Checked the retry path and"#;
        assert!(parse_llm_response(cut).is_err(), "repaired approval");
        let mangled = r#"{"status": "approved" "feedback": "ok"#;
        assert!(parse_llm_response(mangled).is_err(), "manually extracted approval");
        let revision = r#"{"status": "needs_revision", "feedback": "The retry path drops"#;
        let parsed = parse_llm_response(revision).unwrap();
        assert_eq!(map_status(&parsed.status), ReviewStatus::NeedsRevision);
        let clean = r#"{"status": "approved", "feedback": "All checks hold."}"#;
        assert!(parse_llm_response(clean).is_ok());
        let trailing = r#"{"status": "approved", "feedback": "ok"} Checked config {default}."#;
        assert!(parse_llm_response(trailing).is_ok(), "prose after a whole verdict");
        let two = r#"{"status": "approved", "feedback": "ok"} wait: {"status": "needs_revision", "feedback": "no"}"#;
        assert!(parse_llm_response(two).is_err(), "a second verdict makes it ambiguous");
        let fenced = "```json\n{\"status\": \"approved\", \"feedback\": \"ok\"}\n```\nOn reflection:\n```json\n{\"status\": \"needs_revision\", \"feedback\": \"no\"}\n```";
        assert!(parse_llm_response(fenced).is_err(), "conflicting fenced verdicts");
        let quoted = r#"{"status": "approved", "feedback": "ok"} The "status" field is set."#;
        assert!(parse_llm_response(quoted).is_ok(), "prose quoting the key is not a verdict");
        let repeated = r#"{"status": "approved", "feedback": "ok"} {"status": "approved", "feedback": "ok"}"#;
        assert!(parse_llm_response(repeated).is_ok(), "an agreeing repeat is not a conflict");
        let example = r#"Config: {"example": {"status": "needs_revision", "feedback": "x"}} ```json
{"status": "approved", "feedback": "ok"}
```"#;
        assert!(parse_llm_response(example).is_err(), "an approval after an example");
        let listed = r#"Examples: [{"status": "needs_revision", "feedback": "x"}] ```json
{"status": "approved", "feedback": "ok"}
```"#;
        assert!(parse_llm_response(listed).is_err(), "an approval after a listed example");
        let example_first = r#"Examples: [{"status": "approved", "feedback": "example"}] {"status": "needs_revision", "feedback": "real"}"#;
        let parsed = parse_llm_response(example_first).unwrap();
        assert_eq!(map_status(&parsed.status), ReviewStatus::NeedsRevision, "the top-level verdict wins");
        let broken_after = "Example: {\"status\": \"approved\", \"feedback\": \"e\"}\n```json\n{\"status\": \"needs_revision\", \"feedback\": \"real\"\n```";
        assert!(parse_llm_response(broken_after).is_err(), "an approval beside a broken verdict");
        let bare = r#"{"status": "approved", "feedback": "example"} {"status": "needs_revision"}"#;
        assert!(parse_llm_response(bare).is_err(), "a verdict without feedback still conflicts");
        let skipped = r#"Example: [{"status": "approved", "feedback": "example"}] {"status": "needs_revision", "feedback": "real""#;
        assert!(parse_llm_response(skipped).is_err(), "the fallback never approves");
        let unclosed = r#"{"example": {"status": "approved", "feedback": "example"}"#;
        assert!(parse_llm_response(unclosed).is_err(), "an example in an unclosed wrapper");
        let fenced_unclosed = "```json\n{\"example\": {\"status\": \"approved\", \"feedback\": \"example\"}\n```";
        assert!(parse_llm_response(fenced_unclosed).is_err(), "a fence does not hide the broken wrapper");
        let no_comma = r#"[null {"status": "approved", "feedback": "example"}]"#;
        assert!(parse_llm_response(no_comma).is_err(), "a malformed list of values");
        let surrogate = r#"{"status": "approved", "feedback": "ok"} {"status": "needs_revision", "feedback": "\uD800"}"#;
        assert!(parse_llm_response(surrogate).is_err(), "an undecodable object is unresolved");
        let number = r#"[null 0, {"status": "approved", "feedback": "example"}]"#;
        assert!(parse_llm_response(number).is_err(), "a list missing a comma before a number");
        let north = r#"See [true north](https://example.com). {"status": "approved", "feedback": "ok"}"#;
        assert!(parse_llm_response(north).is_err(), "brackets before an approval");
        let two = r#"[true false {"status": "approved", "feedback": "example"}]"#;
        assert!(parse_llm_response(two).is_err(), "two keywords missing a comma");
        let closer = r#"[true}, {"status": "approved", "feedback": "example"}]"#;
        assert!(parse_llm_response(closer).is_err(), "a mismatched closer closes nothing");
        let hidden = r#"The token "[draft" is shown here. [tru, "]", {"status": "approved", "feedback": "example"}]"#;
        assert!(parse_llm_response(hidden).is_err(), "a quote in an open bracket may hide a closer");
        let swallowed = r#"The token "[" is shown here. [tru, "]", {"status": "approved", "feedback": "example"}]"#;
        assert!(parse_llm_response(swallowed).is_err(), "a span begun in prose swallowed the opener");
        let balanced = r#"Use "[" with ]. [tru, "]", {"status": "approved", "feedback": "example"}]"#;
        assert!(parse_llm_response(balanced).is_err(), "no span boundary is trusted");
        let example = r#"Shape: [1, [2]]. {"status": "approved", "feedback": "ok"}"#;
        assert!(parse_llm_response(example).is_err(), "a closed list before an approval");
        // Any bracket before an approval may be its malformed parent (one
        // missing quote away), so these fail closed and the review retries.
        let key = r#"{note": "}", "review": {"status": "approved", "feedback": "example"}}"#;
        assert!(parse_llm_response(key).is_err(), "a bare key one quote from nesting the verdict");
        let fence = "Review:\n```json\n{\"status\": \"approved\", \"feedback\": \"ok\"}\n```";
        assert!(parse_llm_response(fence).is_ok(), "prose and a fence before an approval");
        let escaped = r#"[prose "\[tru, "]", {"status": "approved", "feedback": "example"}]"#;
        assert!(parse_llm_response(escaped).is_err(), "an escaped bracket is still a bracket");
        let typo = r#"[true nul, {"status": "approved", "feedback": "example"}]"#;
        assert!(parse_llm_response(typo).is_err(), "an approval inside an unclosed list");
        let quoted = r#"Re ["]", "x"] done. {"status": "approved", "feedback": "ok"}"#;
        // A bracket in a string is indistinguishable from one in quoted
        // prose, so the scan fails closed and the review retries.
        assert!(parse_llm_response(quoted).is_err(), "an unbalanced example is ambiguous");
        let link = r#"See [true-ish](https://example.com). {"status": "approved", "feedback": "ok"}"#;
        assert!(parse_llm_response(link).is_err(), "a link before an approval");
        let fixture = r#"{"status": "needs_revision", "feedback": "fix"} e.g. {"input": "\uD800"}"#;
        assert_eq!(parse_llm_response(fixture).unwrap().status, "needs_revision");
        let scalar = r#"[null, {"status": "approved", "feedback": "example"}"#;
        assert!(parse_llm_response(scalar).is_err(), "an unclosed list of values");
        let prose = r#"See [the docs] and {braces}. {"status": "approved", "feedback": "ok"}"#;
        assert!(parse_llm_response(prose).is_err(), "prose brackets before an approval");
        let twice = r#"{"status": "needs_revision", "status": "approved", "feedback": "Missing validation."}"#;
        assert!(parse_llm_response(twice).is_err(), "a repeated status key is ambiguous");
        let null = r#"{"status": "approved", "feedback": "ok"} {"status": "needs_revision", "feedback": null}"#;
        assert!(parse_llm_response(null).is_err(), "a verdict with null feedback still conflicts");
        assert!(parse_llm_response(r#"{"status": "approved"}"#).is_err(), "approval needs feedback");
        let strings = r#"Needs ["read", "write"]. {"status": "approved", "feedback": "ok"}"#;
        assert!(parse_llm_response(strings).is_err(), "a string array before an approval");
        let flooded = format!(
            "{}{}{}",
            r#"{"status": "approved", "feedback": "ok"}"#,
            "{}".repeat(VERDICT_SCAN_LIMIT),
            r#"{"status": "needs_revision", "feedback": "no"}"#
        );
        assert!(parse_llm_response(&flooded).is_err(), "a scan that stops early proves nothing");
        let approved = parse_llm_response(clean).unwrap();
        assert!(reject_length_stopped_approval(approved, true).is_err());
        let revision = parse_llm_response(r#"{"status":"needs_revision","feedback":"x"}"#).unwrap();
        assert!(reject_length_stopped_approval(revision, true).is_ok());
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
        // Generic throttle advice is not a spent plan: it must not move a review.
        let advice = anyhow::Error::new(crate::provider::ProviderError {
            message: "slow down; upgrade, or try again later".into(),
            is_backend_fault: false,
            status: Some(429),
        });
        assert!(
            !is_credit_exhaustion(&advice),
            "advice is not a quota signal"
        );

        // Synthetic says "exceeded your subscription rate limits" when the plan
        // is spent; that is credit exhaustion for this owner, not a throttle.
        let spent = anyhow::Error::new(crate::provider::ProviderError {
            message: "manifest returned error status 429 Too Many Requests: {\"error\":\"You've exceeded your subscription rate limits. Upgrade, or try again later.\"}".into(),
            is_backend_fault: false,
            status: Some(429),
        });
        assert!(
            is_credit_exhaustion(&spent),
            "a spent subscription licenses the DeepSeek hop"
        );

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

#[cfg(test)]
mod chain_policy_tests {
    use super::{is_credit_exhaustion, is_transient_failure, may_walk_chain};
    use anyhow::Context as _;

    /// The fallback chain is a credit-outage hop. A reviewer that cannot be
    /// resolved on the configured card is a configuration fault: it must be
    /// reported, never papered over by reviewing on another vendor's model.
    #[test]
    fn a_resolution_failure_never_licenses_the_hop() {
        let unresolved = anyhow::anyhow!(
            "no enabled provider serves `hf:zai-org/GLM-5.3` and no manifest provider is \
             configured for passthrough"
        );
        assert!(!is_credit_exhaustion(&unresolved));
        assert!(
            !may_walk_chain(&unresolved),
            "the gate the loop calls must refuse it"
        );
    }

    /// Repeated credit failures open the primary's circuit; the next review
    /// never dials it and sees only "circuit open". That must still reach the
    /// configured fallback instead of escalating every review.
    #[test]
    fn an_open_primary_circuit_licenses_the_hop() {
        let open: anyhow::Error = Err::<(), _>(anyhow::Error::new(
            crate::router::CloudReviewerUnavailable {
                provider: "manifest".into(),
                reason: "provider `manifest` circuit open".into(),
                circuit_open: true,
                transient: false,
                rate_limited: false,
            },
        ))
        .context("review failed on primary backend (x)")
        .unwrap_err();
        assert!(!is_credit_exhaustion(&open));
        assert!(may_walk_chain(&open));
    }

    /// A primary that was dialed and failed is not an open breaker, whatever
    /// its reason text says.
    #[test]
    fn a_dialed_primary_failure_is_not_an_open_circuit() {
        let dialed = anyhow::Error::new(crate::router::CloudReviewerUnavailable {
            provider: "manifest".into(),
            reason: "upstream said circuit open".into(),
            circuit_open: false,
            transient: false,
            rate_limited: false,
        });
        assert!(!may_walk_chain(&dialed));
    }

    /// The gate re-wraps a failure with context. The typed provider error must
    /// survive that, or the 401/403/404 determinism check can never fire on the
    /// path that actually runs.
    #[test]
    fn a_gated_failure_keeps_its_typed_status_through_context() {
        let typed = anyhow::Error::new(crate::provider::ProviderError {
            message: "unknown model".into(),
            is_backend_fault: false,
            status: Some(404),
        });
        let wrapped: anyhow::Error = Err::<(), _>(typed)
            .context("review failed on primary backend (x)")
            .unwrap_err();
        assert!(
            !super::is_transient_failure(&wrapped),
            "404 survives the re-wrap"
        );
    }

    /// The owner's reviewer answered nothing because it spent its output budget
    /// thinking. That is a model/budget choice, not an exhausted balance.
    #[test]
    fn an_empty_reasoning_budget_failure_never_licenses_the_hop() {
        let starved = anyhow::Error::new(super::EmptyReview {
            finish_reason: "length".into(),
            said: "spent its budget on 119863 characters of reasoning".into(),
            reasoning_exhausted: true,
        });
        assert!(super::is_reasoning_exhaustion(&starved));
        assert!(!is_credit_exhaustion(&starved));
        assert!(!may_walk_chain(&starved));
        assert!(
            !is_transient_failure(&starved),
            "a length stop repeats identically"
        );
        // A bad key or an unknown model repeats too; only a transient does not.
        let unauthorized = anyhow::Error::new(crate::provider::ProviderError {
            message: "401 Unauthorized".into(),
            is_backend_fault: false,
            status: Some(401),
        });
        assert!(!is_transient_failure(&unauthorized), "a bad key repeats");
        let throttled = anyhow::Error::new(crate::provider::ProviderError {
            message: "429 Too Many Requests".into(),
            is_backend_fault: false,
            status: Some(429),
        });
        assert!(
            is_transient_failure(&throttled),
            "a throttle is worth another call"
        );
    }
}
