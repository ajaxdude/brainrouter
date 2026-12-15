//! Operator-only fault injection for failover drills.
//!
//! Off unless a file exists: `$XDG_CONFIG_HOME/brainrouter/inject-429-<name>`
//! (default `~/.config/brainrouter/...`). `<name>` is `synthetic` for
//! Synthetic's endpoint (host synthetic.new, whatever its provider id), and
//! the provider id (`deepinfra`, ...) for every other provider. The file
//! holds a count, optionally followed by `mid`:
//!
//! - `N`: the next N requests to that provider fail at dispatch with a 429,
//!   without reaching the provider.
//! - `N mid`: the next N requests reach the provider, forward its first
//!   frames, then get a 429 quota frame mid-stream.
//!
//! Each injection consumes one count, logs a warning, and the file is
//! removed at zero. A request injects only if its count was written back,
//! so an unwritable file cannot cause endless failures. Nothing in any API
//! reads or writes these files: only an operator with shell access can arm
//! a drill.

use std::path::PathBuf;
use std::sync::Mutex;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Injection {
    AtDispatch,
    MidStream,
}

static LOCK: Mutex<()> = Mutex::new(());

fn config_dir() -> PathBuf {
    std::env::var_os("XDG_CONFIG_HOME")
        .map(PathBuf::from)
        .unwrap_or_else(|| {
            let home = std::env::var("HOME").unwrap_or_else(|_| "/root".to_string());
            PathBuf::from(home).join(".config")
        })
        .join("brainrouter")
}

/// The drill file for a provider: `synthetic` for Synthetic's endpoint,
/// else the provider id. `None` (one stat, no lock) when no drill is armed.
pub fn armed(provider: &str, base_url: &str) -> Option<(PathBuf, Injection)> {
    let synthetic = reqwest::Url::parse(base_url)
        .ok()
        .and_then(|url| url.host_str().map(|host| host == "synthetic.new" || host.ends_with(".synthetic.new")))
        .unwrap_or(false);
    let name = if synthetic { "synthetic" } else { provider };
    let path = config_dir().join(format!("inject-429-{name}"));
    if !path.exists() {
        return None;
    }
    let text = std::fs::read_to_string(&path).ok()?;
    let mut words = text.split_whitespace();
    words.next()?.parse::<u64>().ok().filter(|count| *count > 0)?;
    let mode = if words.next() == Some("mid") { Injection::MidStream } else { Injection::AtDispatch };
    Some((path, mode))
}

/// Consumes one count of an armed drill; true only if this request may
/// inject (the count was positive and could be written back).
pub fn consume(path: &std::path::Path, provider: &str, expected: Injection) -> bool {
    let _guard = LOCK.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
    let Ok(text) = std::fs::read_to_string(path) else { return false };
    let mut words = text.split_whitespace();
    let Some(Ok(count)) = words.next().map(str::parse::<u64>) else {
        tracing::warn!(file = %path.display(), "fault injection file holds no count; ignored");
        return false;
    };
    if count == 0 {
        let _ = std::fs::remove_file(path);
        return false;
    }
    let mid = words.next() == Some("mid");
    if mid != (expected == Injection::MidStream) {
        // The operator changed the mode meanwhile: leave that count alone.
        return false;
    }
    let left = count - 1;
    let written = if left == 0 {
        std::fs::remove_file(path)
    } else {
        let tmp = path.with_extension("tmp");
        std::fs::write(&tmp, format!("{left}{}\n", if mid { " mid" } else { "" }))
            .and_then(|()| std::fs::rename(&tmp, path))
    };
    if let Err(error) = written {
        tracing::warn!(file = %path.display(), %error, "fault injection count could not be consumed; not injecting");
        return false;
    }
    tracing::warn!(
        provider,
        file = %path.display(),
        remaining = left,
        mode = if mid { "mid-stream" } else { "dispatch" },
        "FAULT INJECTION: operator drill, injecting a 429"
    );
    true
}

/// Synthetic's own rate-limit wording, so the drill is classified exactly
/// like a real Synthetic 429.
pub const DISPATCH_BODY: &str = "{\"error\":{\"message\":\"You've exceeded your subscription rate limits. Upgrade, or try again later. (injected by operator fault file)\"}}";

/// Whether an SSE frame is the terminal `data: [DONE]` event.
pub fn is_done_frame(frame: &[u8]) -> bool {
    String::from_utf8_lossy(frame)
        .lines()
        .filter_map(|line| line.strip_prefix("data:"))
        .any(|data| data.trim() == "[DONE]")
}

/// End of the first SSE frame in `buf` (LF or CRLF delimited).
pub fn first_frame_end(buf: &[u8]) -> Option<usize> {
    let lf = buf.windows(2).position(|w| w == b"\n\n").map(|i| i + 2);
    let crlf = buf.windows(4).position(|w| w == b"\r\n\r\n").map(|i| i + 4);
    match (lf, crlf) {
        (Some(a), Some(b)) => Some(a.min(b)),
        (a, b) => a.or(b),
    }
}

/// The quota frame a mid-stream injection sends.
pub const MID_STREAM_FRAME: &str = "data: {\"error\":{\"message\":\"You exceeded your current quota (injected by operator fault file)\",\"type\":\"insufficient_quota\",\"code\":429}}\n\n";

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn counts_down_keeps_the_mode_and_removes_the_file_at_zero() {
        let dir = std::env::temp_dir().join(format!("br-inject-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("inject-429-unit-a");
        let mid = Injection::MidStream;
        assert!(!consume(&path, "unit-a", mid), "absent file: no injection");
        std::fs::write(&path, "2 mid\n").unwrap();
        assert!(!consume(&path, "unit-a", Injection::AtDispatch), "a mode mismatch spends nothing");
        assert!(consume(&path, "unit-a", mid));
        assert_eq!(std::fs::read_to_string(&path).unwrap(), "1 mid\n");
        assert!(consume(&path, "unit-a", mid));
        assert!(!path.exists());
        assert!(!consume(&path, "unit-a", mid));
        std::fs::write(&path, "garbage").unwrap();
        assert!(!consume(&path, "unit-a", mid), "no count: ignored");
    }

    #[test]
    fn finds_the_first_frame_end() {
        assert_eq!(first_frame_end(b"data: a\n\ndata: b\n\n"), Some(9));
        assert_eq!(first_frame_end(b"data: a\r\n\r\ndata: b"), Some(11));
        assert_eq!(first_frame_end(b"data: partial"), None);
        assert!(is_done_frame(b"data: [DONE]\n\n"));
        assert!(!is_done_frame(b"data: {\"content\":\"[DONE]\"}\n\n"));
    }
}
