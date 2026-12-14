//! Process-local negative cache for optional engine endpoints.

use std::collections::{HashMap, HashSet};
use std::sync::{LazyLock, Mutex};
use std::time::{Duration, Instant};

static UNSUPPORTED: LazyLock<Mutex<HashSet<String>>> = LazyLock::new(|| Mutex::new(HashSet::new()));

/// Per endpoint+path probe state for optional endpoints whose upstream can
/// change under the same URL: skipped for [`RECHECK_AFTER`] once judged not
/// served, then re-probed by one caller.
#[derive(Default)]
struct ProbeState {
    misses: u32,
    last_miss: Option<Instant>,
    /// The path has answered 2xx before: one 404 is not enough to back off.
    served_before: bool,
    /// A caller is re-probing after the window expired; others wait for it
    /// (or for [`CLAIM_TIMEOUT`] if it never reports back).
    claimed_at: Option<Instant>,
}

/// How long a claimed re-probe may stay unanswered (transport failure,
/// cancellation) before another caller may try.
const CLAIM_TIMEOUT: Duration = Duration::from_secs(10);

/// A previously working path counts at most one miss per this interval, so
/// parallel pollers hitting one brief outage cannot exhaust the threshold.
const MISS_SPACING: Duration = Duration::from_secs(1);

/// Entries kept before stale ones (outside any window or claim) are pruned;
/// pid-keyed health entries otherwise accumulate per engine spawn.
const MAX_ENTRIES: usize = 256;

static NOT_SERVED: LazyLock<Mutex<HashMap<String, ProbeState>>> =
    LazyLock::new(|| Mutex::new(HashMap::new()));

/// Consecutive 404s needed before backing off on a path that has served
/// before (a transient 404 from a working llama-swap must not hide it).
const MISSES_WHEN_SERVED_BEFORE: u32 = 3;

pub const RECHECK_AFTER: Duration = Duration::from_secs(60);

fn key(endpoint: &str, path: &str) -> String {
    format!(
        "{}{}{}",
        endpoint.trim_end_matches('/'),
        "/",
        path.trim_start_matches('/')
    )
}

pub fn is_unsupported(endpoint: &str, path: &str) -> bool {
    UNSUPPORTED
        .lock()
        .unwrap_or_else(|error| error.into_inner())
        .contains(&key(endpoint, path))
}

pub fn remember_unsupported(endpoint: &str, path: &str) {
    UNSUPPORTED
        .lock()
        .unwrap_or_else(|error| error.into_inner())
        .insert(key(endpoint, path));
}

fn backing_off(state: &ProbeState) -> bool {
    let needed = if state.served_before { MISSES_WHEN_SERVED_BEFORE } else { 1 };
    state.misses >= needed
}

/// Whether the caller should request `path` on `endpoint` now. False while it
/// is inside its [`RECHECK_AFTER`] window after being judged not served. When
/// the window has expired, the first caller claims the re-probe (the window
/// restarts for everyone else until it reports back via [`note_status`]).
pub fn claim_probe(endpoint: &str, path: &str) -> bool {
    let mut map = NOT_SERVED.lock().unwrap_or_else(|error| error.into_inner());
    let Some(state) = map.get_mut(&key(endpoint, path)) else {
        return true;
    };
    if !backing_off(state) {
        return true;
    }
    if state.last_miss.is_some_and(|at| at.elapsed() < RECHECK_AFTER) {
        return false;
    }
    if state.claimed_at.is_some_and(|at| at.elapsed() < CLAIM_TIMEOUT) {
        return false;
    }
    state.claimed_at = Some(Instant::now());
    true
}

/// Record the status a request for `path` got: a 404 counts as a miss
/// (restarting the window), any other answer clears the misses and a 2xx
/// marks the path as served.
pub fn note_status(endpoint: &str, path: &str, status: u16) {
    let mut map = NOT_SERVED.lock().unwrap_or_else(|error| error.into_inner());
    if map.len() >= MAX_ENTRIES {
        map.retain(|_, state| {
            state.last_miss.is_some_and(|at| at.elapsed() < RECHECK_AFTER)
                || state.claimed_at.is_some_and(|at| at.elapsed() < CLAIM_TIMEOUT)
        });
        if map.len() >= MAX_ENTRIES {
            map.clear();
        }
    }
    let state = map.entry(key(endpoint, path)).or_default();
    state.claimed_at = None;
    if status == 404 {
        let spaced = !state.served_before
            || state.last_miss.is_none_or(|at| at.elapsed() >= MISS_SPACING)
            || backing_off(state);
        if spaced {
            state.misses = state.misses.saturating_add(1);
            state.last_miss = Some(Instant::now());
        }
    } else {
        state.misses = 0;
        state.last_miss = None;
        if (200..300).contains(&status) {
            state.served_before = true;
        }
    }
}

/// llama-swap's management base without a trailing slash, so request URLs
/// and cache keys agree (`{base}/running`, never `{base}//running`).
pub fn management_base(base: &str) -> &str {
    base.trim_end_matches('/')
}

/// llama-swap's `/running` on `base`: skipped for [`RECHECK_AFTER`] once it
/// 404s (a plain OpenAI-compatible engine such as Crucible has no management
/// API, and several pollers would otherwise ask it every second).
pub fn claim_running_probe(base: &str) -> bool {
    claim_probe(management_base(base), "/running")
}

pub fn note_running_status(base: &str, status: u16) {
    note_status(management_base(base), "/running", status);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn unsupported_capability_is_scoped_to_endpoint_and_path() {
        let endpoint = format!("http://capability-{}.invalid", uuid::Uuid::new_v4());
        assert!(!is_unsupported(&endpoint, "/slots"));
        remember_unsupported(&format!("{endpoint}/"), "slots");
        assert!(is_unsupported(&endpoint, "/slots"));
        assert!(!is_unsupported(&endpoint, "/props"));
        assert!(!is_unsupported("http://another.invalid", "/slots"));
    }

    fn expire(endpoint: &str, path: &str) {
        NOT_SERVED
            .lock()
            .unwrap()
            .get_mut(&key(endpoint, path))
            .unwrap()
            .last_miss = Some(Instant::now() - RECHECK_AFTER);
    }

    fn space_out(endpoint: &str, path: &str) {
        let mut map = NOT_SERVED.lock().unwrap();
        let state = map.get_mut(&key(endpoint, path)).unwrap();
        state.last_miss = state.last_miss.map(|at| at - MISS_SPACING);
    }

    #[test]
    fn a_recheck_that_never_answers_is_retried_after_the_claim_timeout() {
        let endpoint = format!("http://stalled-{}.invalid", uuid::Uuid::new_v4());
        note_running_status(&endpoint, 404);
        expire(&endpoint, "/running");
        assert!(claim_running_probe(&endpoint));
        assert!(!claim_running_probe(&endpoint));
        NOT_SERVED.lock().unwrap().get_mut(&key(&endpoint, "/running")).unwrap().claimed_at =
            Some(Instant::now() - CLAIM_TIMEOUT);
        assert!(claim_running_probe(&endpoint), "a lost recheck does not renew the backoff");
    }

    #[test]
    fn a_404_backs_off_for_the_window_then_one_caller_rechecks() {
        let endpoint = format!("http://running-{}.invalid", uuid::Uuid::new_v4());
        assert!(claim_running_probe(&endpoint));
        // Cache keys agree with or without a trailing slash.
        note_running_status(&format!("{endpoint}/"), 404);
        assert!(!claim_running_probe(&endpoint));
        assert!(!claim_running_probe(&format!("{endpoint}/")));
        assert!(claim_probe(&endpoint, "/slots"));
        expire(&endpoint, "/running");
        assert!(claim_running_probe(&endpoint), "the first caller rechecks");
        assert!(!claim_running_probe(&endpoint), "concurrent callers wait for it");
        note_running_status(&endpoint, 200);
        assert!(claim_running_probe(&endpoint));
    }

    #[test]
    fn a_path_that_served_before_needs_repeated_404s_to_back_off() {
        let endpoint = format!("http://swap-{}.invalid", uuid::Uuid::new_v4());
        note_running_status(&endpoint, 200);
        for _ in 0..5 {
            note_running_status(&endpoint, 404);
        }
        assert!(claim_running_probe(&endpoint), "one burst of 404s counts once");
        for _ in 1..MISSES_WHEN_SERVED_BEFORE {
            space_out(&endpoint, "/running");
            note_running_status(&endpoint, 404);
        }
        assert!(!claim_running_probe(&endpoint));
        note_running_status(&endpoint, 500);
        assert!(claim_running_probe(&endpoint), "any non-404 answer clears the misses");
    }
}
