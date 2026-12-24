use std::{
    collections::HashMap,
    sync::Mutex,
    time::{Duration, Instant},
};

const FAILURE_THRESHOLD: u32 = 3;
const COOLDOWN_PERIOD: Duration = Duration::from_secs(60);

#[derive(Clone)]
pub enum HealthState {
    Healthy,
    Degraded(u32, Instant), // failures, last failure time
    Broken(Instant),      // time when broken
    /// Tripped by a standing account fault (spent credit, revoked key):
    /// skipped until the instant passes, whatever its failure count.
    CoolingDown(Instant),
}

/// How long a provider that answered "no credit" or "not authorized" is
/// skipped. These do not clear in seconds; redialing them on every request
/// only adds a failed hop. A key replaced during a cool-down is first used
/// when it ends; requests meanwhile complete on the next target.
pub const ACCOUNT_FAULT_COOLDOWN: Duration = Duration::from_secs(300);

pub struct HealthTracker {
    states: Mutex<HashMap<String, HealthState>>,
}

impl Default for HealthTracker {
    fn default() -> Self {
        Self::new()
    }
}

impl HealthTracker {
    pub fn new() -> Self {
        Self {
            states: Mutex::new(HashMap::new()),
        }
    }

    pub fn is_healthy(&self, provider_id: &str) -> bool {
        self.blocked_until(provider_id).is_none()
    }

    pub(crate) fn blocked_until(&self, provider_id: &str) -> Option<Instant> {
        let provider_id = &crate::tenants::health_key(provider_id);
        let mut states = self.states.lock().unwrap();
        let state = states.entry(provider_id.to_string()).or_insert(HealthState::Healthy);

        match state {
            HealthState::Healthy | HealthState::Degraded(_, _) => None,
            HealthState::Broken(broken_at) => {
                if broken_at.elapsed() > COOLDOWN_PERIOD {
                    *state = HealthState::Healthy;
                    None
                } else {
                    Some(*broken_at + COOLDOWN_PERIOD)
                }
            }
            HealthState::CoolingDown(until) => {
                if Instant::now() >= *until {
                    *state = HealthState::Healthy;
                    None
                } else {
                    Some(*until)
                }
            }
        }
    }

    /// Open the breaker now for `cooldown`, without waiting for the failure
    /// threshold. A longer existing cool-down is kept.
    pub fn trip(&self, provider_id: &str, cooldown: Duration) {
        if !crate::tenants::writes_shared_breaker(provider_id) {
            return;
        }
        if crate::provider::fault_inject::drilled_here(provider_id) {
            tracing::info!(provider = provider_id, "operator drill: not tripping the shared breaker");
            return;
        }
        let provider_id = &crate::tenants::health_key(provider_id);
        let mut states = self.states.lock().unwrap();
        let until = Instant::now() + cooldown;
        let state = states.entry(provider_id.to_string()).or_insert(HealthState::Healthy);
        if let HealthState::CoolingDown(existing) = state {
            if *existing >= until {
                return;
            }
        }
        *state = HealthState::CoolingDown(until);
    }

    pub fn report_failure(&self, provider_id: &str) {
        if !crate::tenants::writes_shared_breaker(provider_id) {
            return;
        }
        if crate::provider::fault_inject::drilled_here(provider_id) {
            tracing::info!(provider = provider_id, "operator drill: not counting a shared breaker failure");
            return;
        }
        let provider_id = &crate::tenants::health_key(provider_id);
        let mut states = self.states.lock().unwrap();
        let state = states.entry(provider_id.to_string()).or_insert(HealthState::Healthy);

        let now = Instant::now();
        *state = match state {
            HealthState::Healthy => HealthState::Degraded(1, now),
            HealthState::Degraded(failures, _last_failure) => {
                let new_failures = *failures + 1;
                if new_failures >= FAILURE_THRESHOLD {
                    HealthState::Broken(now)
                } else {
                    HealthState::Degraded(new_failures, now)
                }
            }
            HealthState::Broken(_) | HealthState::CoolingDown(_) => return, // Already open
        };
    }

    /// v2 L6: additive read API for live per-provider breaker state
    /// (dashboard Providers section; provider list payloads).
    ///
    /// `healthy` / `degraded` / `open`. A broken key whose cooldown elapsed
    /// reads healthy (the same transition `is_healthy` performs).
    pub fn state(&self, provider_id: &str) -> &'static str {
        let provider_id = &crate::tenants::health_key(provider_id);
        let mut states = self.states.lock().unwrap();
        let state = states
            .entry(provider_id.to_string())
            .or_insert(HealthState::Healthy);
        match state {
            HealthState::Healthy => "healthy",
            HealthState::Degraded(_, _) => "degraded",
            HealthState::Broken(broken_at) => {
                if broken_at.elapsed() > COOLDOWN_PERIOD {
                    *state = HealthState::Healthy;
                    "healthy"
                } else {
                    "open"
                }

            }
            HealthState::CoolingDown(until) => {
                if Instant::now() >= *until {
                    *state = HealthState::Healthy;
                    "healthy"
                } else {
                    "open"
                }
            }
        }
    }

    pub(crate) fn retry_at(&self, provider_id: &str) -> Option<Instant> {
        let key = crate::tenants::health_key(provider_id);
        let states = self.states.lock().unwrap();
        match states.get(&key) {
            Some(HealthState::Broken(at)) => Some(*at + COOLDOWN_PERIOD),
            Some(HealthState::CoolingDown(until)) => Some(*until),
            _ => None,
        }.filter(|at| *at > Instant::now())
    }

    pub fn report_success(&self, provider_id: &str) {
        if !crate::tenants::writes_shared_breaker(provider_id) {
            return;
        }
        let provider_id = &crate::tenants::health_key(provider_id);
        let mut states = self.states.lock().unwrap();
        if let Some(state) = states.get_mut(provider_id) {
            // An older in-flight stream finishing does not lift a newer
            // account cool-down: the account is still spent or refused.
            if let HealthState::CoolingDown(until) = state {
                if Instant::now() < *until {
                    return;
                }
            }
            *state = HealthState::Healthy;
        }
    }
}

/// Markers of a standing account fault in an upstream error: a spent
/// balance/quota or a refused credential. Vendor wording varies.
const ACCOUNT_FAULT_MARKERS: [&str; 18] = [
    "insufficient credit",
    // Anthropic: HTTP 400 when prepaid credits run out.
    "credit balance is too low",
    "insufficient_quota",
    "insufficient balance",
    "out of credit",
    "no credits",
    "credits exhausted",
    "quota exceeded",
    "exceeded your quota",
    "exceeded your current quota",
    "exceeded your subscription rate limits",
    "payment required",
    "invalid_api_key",
    "invalid api key",
    "authentication_error",
    "api key expired",
    // An error frame's numeric code, as `describe_error_frame` renders it.
    "[code: 401]",
    "[code: 402]",
];

/// Whether an upstream failure is a standing account fault (401, 402, or an
/// explicit credit/quota/credential marker) that warrants a provider-wide
/// cool-down. A bare 403 can be model-level (a key not entitled to one
/// model), so it counts only with a credential or credit marker.
pub fn is_account_fault(status: Option<u16>, text: &str) -> bool {
    if matches!(status, Some(401 | 402)) {
        return true;
    }
    account_fault_marker(text).is_some()
}

pub(crate) fn account_fault_marker(text: &str) -> Option<&'static str> {
    let text = text.to_ascii_lowercase();
    ACCOUNT_FAULT_MARKERS.into_iter().find(|needle| text.contains(needle))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_tripped_provider_is_skipped_until_its_cooldown_ends() {
        let health = HealthTracker::new();
        health.trip("p", Duration::from_millis(50));
        assert!(!health.is_healthy("p"));
        assert_eq!(health.state("p"), "open");
        // A shorter trip does not shorten the standing cool-down.
        health.trip("p", Duration::from_millis(1));
        std::thread::sleep(Duration::from_millis(20));
        assert!(!health.is_healthy("p"));
        std::thread::sleep(Duration::from_millis(40));
        assert!(health.is_healthy("p"));
    }

    #[test]
    fn an_older_success_does_not_lift_a_cooldown() {
        let health = HealthTracker::new();
        health.trip("p", Duration::from_secs(60));
        health.report_success("p");
        assert_eq!(health.state("p"), "open");
    }

    #[test]
    fn account_faults_are_recognized_by_status_or_marker() {
        assert!(is_account_fault(Some(402), ""));
        assert!(is_account_fault(Some(401), "Unauthorized"));
        assert!(is_account_fault(None, "Insufficient credit on this account"));
        assert!(is_account_fault(Some(429), "You exceeded your current quota"));
        assert!(!is_account_fault(Some(429), "rate limited, slow down"));
        assert!(is_account_fault(
            Some(400),
            "Your credit balance is too low to access the Anthropic API. Please go to Plans & Billing to upgrade or purchase credits."
        ));
        assert!(!is_account_fault(Some(400), "max_tokens: field required"));
        // A 403 is provider-wide only when it names the credential or credit.
        assert!(!is_account_fault(Some(403), "model not allowed for this key [type: permission_error] [code: 403]"));
        assert!(is_account_fault(Some(403), "API key expired or revoked"));
        assert!(is_account_fault(None, "Add funds to continue [code: 402]"));
        assert!(!is_account_fault(None, "slow down [code: 429]"));
        assert!(!is_account_fault(Some(503), "loading model"));
        assert!(!is_account_fault(Some(503), "billing service temporarily unavailable"));
    }
}
