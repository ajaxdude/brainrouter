//! Review service — orchestrates the code review loop.
//!
//! `ReviewService` is the public face. Callers (HTTP handler, MCP handler)
//! call `start_review` and receive a result once the loop completes or escalates.

pub mod admission;
pub mod context;
pub mod design_doc;
pub mod ledger;
pub mod prompt;
pub mod tokens;
pub mod review_loop;
pub mod runtime_state;

use anyhow::Result;
use std::{
    collections::HashSet,
    sync::{Arc, Mutex},
};
use tracing::{info, warn};

use crate::{
    config::ReviewConfig,
    roles::{Role, RoleCardStore},
    router::Router,
    session::{ReviewStatus, ReviewerType, SessionManager, SessionUpdate},
};

use self::review_loop::run_loop;

/// Result returned to the MCP caller or HTTP client after a review completes.
pub struct RequestReviewResult {
    pub status: ReviewStatus,
    pub feedback: String,
    pub session_id: String,
    pub iteration_count: u32,
    pub reviewer_type: ReviewerType,
}

/// A review run is in flight for this session, so it cannot be resolved or
/// restarted until the run finishes.
#[derive(Debug)]
pub struct ReviewBusy(pub String);

impl std::fmt::Display for ReviewBusy {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "Review session {} is already running", self.0)
    }
}

impl std::error::Error for ReviewBusy {}

/// Orchestrates review sessions. Shared via Arc in AppState.
pub struct ReviewService {
    router: Arc<Router>,
    sessions: Arc<SessionManager>,
    /// v2 L3: the review card (extras + assignment) is the single reviewer
    /// source of truth; sessions snapshot it at start.
    cards: Arc<RoleCardStore>,
    active_reviews: Arc<Mutex<HashSet<String>>>,
    /// Admission policy (memory-gated local reviewer, design H2).
    admission: Arc<admission::AdmissionCtx>,
    /// YAML `review.fallback_chain` (infra reviewer failover, not card
    /// policy): read from the YAML at boot — repointing it requires a daemon
    /// restart — never from the review card store.
    fallback_chain: Vec<String>,
    /// YAML `review.allow_local_fallback` (PRD H3 opt-out), same boot-read
    /// semantics as `fallback_chain`.
    allow_local_fallback: bool,
    /// YAML `review.deadline_secs`, same boot-read semantics.
    deadline_secs: u64,
}

struct ActiveReviewGuard {
    session_id: String,
    active_reviews: Arc<Mutex<HashSet<String>>>,
}

impl Drop for ActiveReviewGuard {
    fn drop(&mut self) {
        self.active_reviews.lock().unwrap().remove(&self.session_id);
    }
}

impl ReviewService {
    pub fn new(
        router: Arc<Router>,
        sessions: Arc<SessionManager>,
        cards: Arc<RoleCardStore>,
        config: ReviewConfig,
        admission_config: crate::config::ReviewAdmissionConfig,
        providers: Arc<crate::providers::ProviderStore>,
        fallback_model: String,
    ) -> Self {
        // Seed the card extras from the YAML the first time (v1 boot order
        // parity: `ProfileStore::load` seeds review config from YAML).
        if !cards.has_review_extras() {
            let extras = crate::roles::ReviewExtras {
                max_iterations: config.max_iterations,
                hankndory_integration: config.hankndory_integration,
                design_doc_path: config.design_doc_path.clone(),
            };
            if let Err(e) = cards.set_review_extras(extras) {
                warn!(error = %e, "could not persist review card extras");
            }
        }

        // At least one permit even if misconfigured; validation elsewhere pins it to 1.
        let permits = admission_config.local_review_permits.max(1) as usize;
        ReviewService {
            router,
            sessions,
            cards,
            active_reviews: Arc::new(Mutex::new(HashSet::new())),
            admission: Arc::new(admission::AdmissionCtx {
                config: admission_config,
                cloud_available: providers.cloud_available(),
                providers,
                fallback_model,
                permits: Arc::new(tokio::sync::Semaphore::new(permits)),
            }),
            fallback_chain: config.fallback_chain.clone(),
            allow_local_fallback: config.allow_local_fallback,
            deadline_secs: config.deadline_secs,
        }
    }

    fn begin_review(&self, session_id: &str) -> Result<ActiveReviewGuard> {
        let mut active = self.active_reviews.lock().unwrap();
        if !active.insert(session_id.to_string()) {
            return Err(ReviewBusy(session_id.to_string()).into());
        }
        Ok(ActiveReviewGuard {
            session_id: session_id.to_string(),
            active_reviews: Arc::clone(&self.active_reviews),
        })
    }

    /// Create a session and run the review loop to completion.
    /// Blocks the calling async task until the review is done.
    /// The session is visible in the dashboard throughout.
    pub async fn start_review(
        &self,
        task_id: String,
        summary: String,
        details: Option<String>,
        conversation_history: Vec<String>,
        cwd: String,
    ) -> Result<RequestReviewResult> {
        // Create the session first — the agent gets the ID in the response regardless
        // of whether the review loop succeeds or fails.
        // v2 L3: snapshot the review CARD (assignment + extras) at start;
        // the session never re-resolves (continuations reuse the snapshot).
        let config_snapshot = self.get_config();
        let reviewer_selector = self.reviewer_selector(&cwd);
        // The run claims its slot before the session is visible, so a human
        // resolve cannot land ahead of the run and be overwritten by it.
        let (session, active_review) = self.sessions.create_claimed_session(
            task_id.clone(),
            summary.clone(),
            details.clone(),
            conversation_history,
            cwd.clone(), // clone needed: cwd is moved into Session, but also needed for run_loop below
            Some(config_snapshot.clone()),
            &reviewer_selector,
            |id| self.begin_review(id),
        )?;
        info!(session_id = %session.id, task_id = %task_id, "Created review session");

        // Register a notifier *before* the loop so we never miss a notification
        // that arrives between the loop returning Escalated and our first wait.
        let notifier = self.sessions.register_notifier(&session.id);

        let result = run_loop(
            &session.id,
            &task_id,
            &summary,
            details.as_deref(),
            &session.conversation_history,
            &self.router,
            &self.sessions,
            &config_snapshot,
            &cwd,
            &self.admission,
            reviewer_selector,
        )
        .await;
        drop(active_review);
        if let Ok(r) = &result {
            ledger::record(r);
        }
        let result = match result {
            Ok(result) => result,
            Err(error) => {
                self.sessions.remove_notifier(&session.id);
                return Err(error);
            }
        };

        let (loop_status, loop_feedback, loop_reviewer_type, iteration_count, loop_session_id) = (
            result.status,
            result.feedback,
            result.reviewer_type,
            result.iteration_count,
            result.session_id,
        );

        let (final_status, final_feedback, reviewer_type) =
            if loop_status == ReviewStatus::Escalated {
                info!(session_id = %session.id, "Review escalated — waiting for human resolution");
                loop {
                    // Register the notified() future BEFORE checking state so we
                    // cannot miss a notification that fires between the check and
                    // the await.
                    let next = notifier.notified();
                    tokio::pin!(next);
                    next.as_mut().enable();
                    // Re-read session to get the latest status.
                    if let Some(s) = self.sessions.get_session(&session.id) {
                        match s.status {
                            ReviewStatus::Escalated => {
                                // Still escalated — wait for the next signal.
                                next.await;
                            }
                            ReviewStatus::Approved => {
                                info!(session_id = %session.id, "Human approved the review");
                                break (
                                    ReviewStatus::Approved,
                                    s.human_feedback.unwrap_or_else(|| "lgtm".to_string()),
                                    ReviewerType::Human,
                                );
                            }
                            ReviewStatus::NeedsRevision => {
                                info!(session_id = %session.id, "Human requested revision");
                                break (
                                    ReviewStatus::NeedsRevision,
                                    s.human_feedback.unwrap_or_default(),
                                    ReviewerType::Human,
                                );
                            }
                            ReviewStatus::Pending => {
                                // Should not normally happen; wait for the next signal.
                                next.await;
                            }
                        }
                    } else {
                        // Session was deleted — treat as aborted.
                        warn!(session_id = %session.id, "Session disappeared while waiting for human");
                        break (
                            ReviewStatus::Escalated,
                            "Session was deleted before human resolved it.".to_string(),
                            ReviewerType::Human,
                        );
                    }
                }
            } else {
                (loop_status, loop_feedback, loop_reviewer_type)
            };

        // Clean up the notifier regardless of outcome.
        self.sessions.remove_notifier(&session.id);

        // loop_session_id and session.id should match; use session.id as primary.
        let _ = loop_session_id;

        Ok(RequestReviewResult {
            status: final_status,
            feedback: final_feedback,
            session_id: session.id,
            iteration_count,
            reviewer_type,
        })
    }
    /// Get a copy of the current review configuration (the review card's
    /// extras — v2 L3 reduced schema: iterations + integration only).
    pub fn get_config(&self) -> ReviewConfig {
        let extras = self.cards.review_extras();
        ReviewConfig {
            max_iterations: extras.max_iterations,
            hankndory_integration: extras.hankndory_integration,
            design_doc_path: extras.design_doc_path,
            fallback_chain: self.fallback_chain.clone(),
            allow_local_fallback: self.allow_local_fallback,
            deadline_secs: self.deadline_secs,
        }
    }

    /// The reviewer selector for a fresh review: the review card at project
    /// scope, then global (L3 replaces the v1 reviewer pin; the card lookup
    /// precedence IS the pin precedence). Sessions snapshot this at start.
    pub fn reviewer_selector(&self, cwd: &str) -> String {
        let project = crate::roles::project_key(cwd).map(|p| p.display().to_string());
        self.cards.assignment(Role::Review, project.as_deref())
    }

    pub fn cards(&self) -> &Arc<RoleCardStore> { &self.cards }

    /// A successful response means the review card extras reached disk.
    pub async fn update_config(&self, new_config: ReviewConfig) -> Result<()> {
        new_config.validate()?;
        let cards = Arc::clone(&self.cards);
        let extras = crate::roles::ReviewExtras {
            max_iterations: new_config.max_iterations,
            hankndory_integration: new_config.hankndory_integration,
            design_doc_path: new_config.design_doc_path,
        };
        tokio::task::spawn_blocking(move || cards.set_review_extras(extras)).await?
    }

    /// Resolve a session with human feedback (from the escalation UI).
    pub fn resolve_session(&self, session_id: &str, feedback: String) -> Result<()> {
        let _session = self
            .sessions
            .get_session(session_id)
            .ok_or_else(|| anyhow::anyhow!("Session not found: {}", session_id))?;
        // A running LLM loop would overwrite the human verdict when it
        // finishes; hold the slot so neither can race the other.
        let _active_review = self.begin_review(session_id)?;

        // Determine approval status from feedback text
        let is_approval = {
            let lower = feedback.to_lowercase();
            lower.starts_with("ok")
                || lower.starts_with("lgtm")
                || lower.starts_with("approved")
                || lower.starts_with("looks good")
                || lower.starts_with("ship it")
        };

        let new_status = if is_approval {
            ReviewStatus::Approved
        } else {
            ReviewStatus::NeedsRevision
        };
        let status_str = new_status.as_str().to_string();

        self.sessions.update_session(
            session_id,
            SessionUpdate {
                status: Some(new_status),
                feedback: Some(feedback),
                reviewer_type: Some(ReviewerType::Human),
                escalation_reason: None,
                review_model: None,
                llm_turns: None,
            },
        );
        // Record the human resolution so the ledger reflects the final verdict,
        // not just the LLM loop's escalation.
        ledger::record_event(ledger::human_event(session_id, &status_str));

        Ok(())
    }

    /// Continue iterating on an existing session with additional LLM review rounds.
    /// Resets the session to Pending and runs the review loop for `extra_iterations` more rounds.
    pub async fn continue_review(
        &self,
        session_id: &str,
        extra_iterations: u32,
    ) -> Result<RequestReviewResult> {
        let session = self
            .sessions
            .get_session(session_id)
            .ok_or_else(|| anyhow::anyhow!("Session not found: {}", session_id))?;
        let active_review = self.begin_review(session_id)?;

        // Continuations retain the original reviewer CARD snapshot, even
        // after card changes (selector + extras were stored at start).
        let mut config_snapshot = session.review_config.clone().unwrap_or_else(|| self.get_config());
        config_snapshot.max_iterations = extra_iterations;
        config_snapshot.validate()?;

        // Reset session to pending so the loop can run.
        // llm_turns is preserved — the continuation seeds from it.
        self.sessions.update_session(
            session_id,
            SessionUpdate {
                status: Some(ReviewStatus::Pending),
                feedback: None,
                reviewer_type: None,
                escalation_reason: None,
                review_model: None,
                llm_turns: None,
            },
        );

        info!(session_id, extra_iterations, "Continuing review with additional iterations");

        // Register the notifier BEFORE running the loop so we cannot miss a
        // human resolution that lands between the loop returning Escalated
        // and our first wait (same race-avoidance as start_review).
        let notifier = self.sessions.register_notifier(session_id);

        let history = if session
            .llm_turns
            .starts_with(&session.conversation_history)
        {
            session.llm_turns.clone()
        } else {
            let mut history = session.conversation_history.clone();
            history.extend(session.llm_turns.clone());
            history
        };
        let reviewer_selector = session
            .review_selector
            .clone()
            .unwrap_or_else(|| self.reviewer_selector(&session.cwd));
        let result = run_loop(
            session_id,
            &session.task_id,
            &session.summary,
            session.details.as_deref(),
            &history,
            &self.router,
            &self.sessions,
            &config_snapshot,
            &session.cwd,
            &self.admission,
            reviewer_selector,
        )
        .await;
        drop(active_review);
        if let Ok(r) = &result {
            ledger::record(r);
        }
        let result = match result {
            Ok(result) => result,
            Err(error) => {
                self.sessions.remove_notifier(session_id);
                return Err(error);
            }
        };

        let (status, feedback, reviewer_type) = if result.status == ReviewStatus::Escalated {
            info!(session_id = %session_id, "Continuation escalated — waiting for human resolution");
            loop {
                // Register the notified() future BEFORE checking state so we
                // cannot miss a notification that fires between check and await.
                let next = notifier.notified();
                tokio::pin!(next);
                next.as_mut().enable();
                if let Some(s) = self.sessions.get_session(session_id) {
                    match s.status {
                        ReviewStatus::Escalated => {
                            // Still escalated — wait for the next signal.
                            next.await;
                        }
                        ReviewStatus::Approved => {
                            info!(session_id = %session_id, "Human approved the continuation");
                            break (
                                ReviewStatus::Approved,
                                s.human_feedback.unwrap_or_else(|| "lgtm".to_string()),
                                ReviewerType::Human,
                            );
                        }
                        ReviewStatus::NeedsRevision => {
                            info!(session_id = %session_id, "Human requested revision");
                            break (
                                ReviewStatus::NeedsRevision,
                                s.human_feedback.unwrap_or_default(),
                                ReviewerType::Human,
                            );
                        }
                        ReviewStatus::Pending => {
                            // Should not normally happen; wait for the next signal.
                            next.await;
                        }
                    }
                } else {
                    // Session was deleted — treat as aborted.
                    warn!(session_id = %session_id, "Session disappeared while waiting for human");
                    break (
                        ReviewStatus::Escalated,
                        "Session was deleted before human resolved it.".to_string(),
                        ReviewerType::Human,
                    );
                }
            }
        } else {
            (result.status, result.feedback, result.reviewer_type)
        };

        // Clean up the notifier regardless of outcome.
        self.sessions.remove_notifier(session_id);

        Ok(RequestReviewResult {
            status,
            feedback,
            session_id: result.session_id,
            iteration_count: result.iteration_count,
            reviewer_type,
        })
    }

    /// Spawn the review loop in the background and return the session ID immediately.
    ///
    /// Unlike [`start_review`], this method does **not** wait for the review to
    /// finish — it returns as soon as the session is created so the caller can
    /// poll [`SessionManager::get_session`] (or GET /review/api/sessions/:id)
    /// until the status reaches a terminal state.
    ///
    /// This is the preferred entry point for MCP callers where a long-lived
    /// blocking HTTP request would exceed the client-side MCP timeout.
    pub fn start_review_async(
        self: &Arc<Self>,
        task_id: String,
        summary: String,
        details: Option<String>,
        conversation_history: Vec<String>,
        cwd: String,
    ) -> String {
        // Create the session synchronously so the caller has an ID to poll.
        // v2 L3: snapshot the review card (assignment + extras) at start.
        let config_snapshot = self.get_config();
        let reviewer_selector = self.reviewer_selector(&cwd);
        // Claimed before it is visible, as in start_review.
        let (session, active_review) = self
            .sessions
            .create_claimed_session(
                task_id.clone(),
                summary.clone(),
                details.clone(),
                conversation_history,
                cwd.clone(),
                Some(config_snapshot.clone()),
                &reviewer_selector,
                |id| self.begin_review(id),
            )
            .expect("a fresh session id cannot already be active");
        let session_id = session.id.clone();
        info!(session_id = %session_id, task_id = %task_id, "Created review session (async mode)");

        // Spawn the review loop directly on the already-created session.
        // We do NOT call start_review() here — that would create a second session.
        let router = Arc::clone(&self.router);
        let sessions = Arc::clone(&self.sessions);
        let sid = session_id.clone();
        let tid = task_id.clone();
        let summ = summary.clone();
        let det = details.clone();
        let cwd2 = cwd.clone();
        let history = session.conversation_history.clone();
        let admission = Arc::clone(&self.admission);
        let notifier = self.sessions.register_notifier(&session_id);
        let selector = reviewer_selector.clone();

        tokio::spawn(async move {
            let result = run_loop(
                &sid,
                &tid,
                &summ,
                det.as_deref(),
                &history,
                &router,
                &sessions,
                &config_snapshot,
                &cwd2,
                &admission,
                selector,
            )
            .await;
            drop(active_review);
            if let Ok(r) = &result {
                ledger::record(r);
            }

            match result {
                Err(e) => {
                    warn!(session_id = %sid, error = %e, "Background review task failed");
                    sessions.remove_notifier(&sid);
                }
                Ok(r) if r.status == ReviewStatus::Escalated => {
                    // Wait for human resolution, same as start_review.
                    loop {
                        let next = notifier.notified();
                        tokio::pin!(next);
                        next.as_mut().enable();
                        if let Some(s) = sessions.get_session(&sid) {
                            match s.status {
                                ReviewStatus::Escalated => { next.await; }
                                ReviewStatus::Approved | ReviewStatus::NeedsRevision => break,
                                ReviewStatus::Pending => { next.await; }
                            }
                        } else {
                            break;
                        }
                    }
                    sessions.remove_notifier(&sid);
                }
                Ok(_) => {
                    sessions.remove_notifier(&sid);
                }
            }
        });

        session_id
    }

    pub fn session_manager(&self) -> &Arc<SessionManager> {
        &self.sessions
    }
}
