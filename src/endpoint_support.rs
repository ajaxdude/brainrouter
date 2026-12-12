//! Process-local negative cache for optional engine endpoints.

use std::collections::HashSet;
use std::sync::{LazyLock, Mutex};

static UNSUPPORTED: LazyLock<Mutex<HashSet<String>>> = LazyLock::new(|| Mutex::new(HashSet::new()));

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
}
