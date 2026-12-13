//! Resolve the working directory of the process that owns a TCP peer socket.
//!
//! When OMP connects to brainrouter, each instance has a distinct cwd. By
//! mapping the peer's source port → client-side socket inode → owning pid →
//! /proc/{pid}/cwd we can surface the project folder in the dashboard without
//! any changes to OMP or its provider configuration.
//!
//! Only works on Linux (requires /proc/net/tcp and /proc/{pid}/fd).
//! Returns None silently on any I/O error so callers degrade gracefully.

use std::net::{IpAddr, SocketAddr};

/// Given the TCP peer address of an accepted connection (and the local
/// address of the accepting socket), return the cwd of the process that
/// owns the client-side socket, or None if it cannot be determined.
///
/// v2 L3 Step 9: the table scan MUST disambiguate by remote address, not
/// client port alone. Under test-suite (or busy-host) load, ephemeral ports
/// churn: a row whose local port equals the client port can belong to a
/// completely different process's LISTEN socket, and the inode of that
/// socket yields the wrong process's cwd (the source of the project-scope
/// flakes). Matching (local port, remote ip, remote port) identifies the
/// client socket uniquely; the row's remote IP field is compared too, so a
/// same-port row from a connection to a DIFFERENT host's daemon-port cannot
/// win the scan (Bruce r2 nit 1).
pub fn peer_cwd(peer_addr: &SocketAddr, local_addr: &SocketAddr) -> Option<String> {
    let peer_port = peer_addr.port();
    let local_port = local_addr.port();
    let rem_hex = kernel_hex_addr(&local_addr.ip());

    let inode = match peer_addr.ip() {
        IpAddr::V4(_) => {
            find_inode_for_client_port(peer_port, local_port, &rem_hex, "/proc/net/tcp")
        }
        IpAddr::V6(_) => {
            find_inode_for_client_port(peer_port, local_port, &rem_hex, "/proc/net/tcp6")
        }
    }?;
    find_cwd_for_inode(inode)
}

/// Encode an IP the way the kernel prints it in /proc/net/tcp{,6}: one
/// little-endian u32 per 4-byte group, uppercase hex, no separators.
fn kernel_hex_addr(ip: &IpAddr) -> String {
    match ip {
        IpAddr::V4(v4) => format!("{:08X}", u32::from_le_bytes(v4.octets())),
        IpAddr::V6(v6) => v6.octets()
            .chunks(4)
            .map(|g| format!("{:08X}", u32::from_le_bytes(g.try_into().unwrap())))
            .collect(),
    }
}

/// Resolve the cwd of a process given its PID.
pub fn cwd_from_pid(pid: i32) -> Option<String> {
    let cwd_link = format!("/proc/{}/cwd", pid);
    if let Ok(cwd) = std::fs::read_link(&cwd_link) {
        return cwd.to_str().map(|s| s.trim_end_matches(" (deleted)").to_string());
    }
    None
}

/// Scan /proc/net/tcp (or tcp6) for the row where local_port == client_port
/// AND remote == the daemon's listening socket (IP hex AND port). Returns
/// the socket inode.
fn find_inode_for_client_port(client_port: u16, local_port: u16, rem_hex: &str, path: &str) -> Option<u64> {
    let data = std::fs::read_to_string(path).ok()?;
    find_inode_in_table(client_port, local_port, rem_hex, &data)
}

fn find_inode_in_table(client_port: u16, daemon_port: u16, rem_hex: &str, data: &str) -> Option<u64> {
    for line in data.lines().skip(1) {
        // Fields are whitespace-separated; split_ascii_whitespace handles variable spacing.
        let mut cols = line.split_ascii_whitespace();
        let _sl = cols.next()?;
        let local_addr = cols.next()?; // "AABBCCDD:PPPP" (client socket)
        let rem_addr = cols.next()?; // "0100007F:DDDD" (the daemon socket)

        let row_local_port = local_addr
            .split(':')
            .nth(1)
            .and_then(|s| u16::from_str_radix(s, 16).ok())?;
        // Remote must be the daemon we connected to: the ONLY reliable
        // disambiguation under ephemeral-port churn (a bare port match can
        // land on a foreign LISTEN socket; its inode names the wrong
        // process, and the wrong cwd silently mis-scopes the request).
        // `rsplit(':')` yields the 4-hex-digit port for v4 ("0100007F:238B")
        // and v6 (32-hex:PPPP) rows alike.
        let row_remote_port = rem_addr.rsplit(':').next()?;
        let row_remote_port = u16::from_str_radix(row_remote_port, 16).ok()?;
        let row_remote = rem_addr.rsplit(':').nth(1)?; // ip-hex part (v4 8 hex; v6 32 hex)
        if row_local_port == client_port
            && row_remote_port == daemon_port
            && row_remote.eq_ignore_ascii_case(rem_hex)
        {
            // Skip: st, tx_queue:rx_queue, tr:tm->when, retrnsmt, uid, timeout.
            for _ in 0..6 {
                cols.next()?;
            }
            let inode_str = cols.next()?;
            return inode_str.parse::<u64>().ok();
        }
    }
    None
}

/// PIDs that recently owned a client socket, most recent first. Clients keep
/// reconnecting from the same few processes, so checking these first turns the
/// common case from a walk over every fd of every process into a handful of
/// readlinks.
static RECENT_OWNERS: std::sync::Mutex<Vec<u32>> = std::sync::Mutex::new(Vec::new());
const RECENT_OWNERS_CAP: usize = 32;

/// Scan /proc/{pid}/fd for a symlink pointing to socket:[inode], then read
/// /proc/{pid}/cwd. Recently matched owners are tried before the full walk.
fn find_cwd_for_inode(inode: u64) -> Option<String> {
    let target = format!("socket:[{}]", inode);
    let recent: Vec<u32> = RECENT_OWNERS.lock().map(|r| r.clone()).unwrap_or_default();
    // An owner whose cwd cannot be read (it exited, or the socket was handed
    // to a child) does not end the search: another process may hold it too.
    let resolve = |pid: u32| pid_owns(pid, &target).then(|| cwd_from_pid(pid as i32)).flatten();
    let (owner, cwd) = recent
        .iter()
        .copied()
        .find_map(|pid| resolve(pid).map(|cwd| (pid, cwd)))
        .or_else(|| {
            let mut pids: Vec<u32> = std::fs::read_dir("/proc")
                .ok()?
                .flatten()
                .filter_map(|e| e.file_name().to_str().and_then(|n| n.parse::<u32>().ok()))
                .filter(|pid| !recent.contains(pid))
                .collect();
            // Newest first: a client not in the recent list is usually a
            // process that just started (curl, a fresh agent), so this finds
            // it in a few readlinks instead of walking every fd on the box.
            pids.sort_unstable_by(|a, b| b.cmp(a));
            pids.into_iter().find_map(|pid| resolve(pid).map(|cwd| (pid, cwd)))
        })?;
    // A forked child can inherit the socket; the connection belongs to the
    // oldest holder, so climb to the highest ancestor that still holds it.
    let (owner, cwd) = oldest_holder(owner, cwd, &target);
    if let Ok(mut r) = RECENT_OWNERS.lock() {
        r.retain(|p| *p != owner);
        r.insert(0, owner);
        r.truncate(RECENT_OWNERS_CAP);
    }
    Some(cwd)
}

fn oldest_holder(pid: u32, cwd: String, target: &str) -> (u32, String) {
    // Walk the whole (bounded) chain: an intermediate process that closed its
    // copy must not hide an older ancestor that still holds the socket.
    let mut best = (pid, cwd);
    let mut current = pid;
    for _ in 0..64 {
        let Some(parent) = parent_pid(current).filter(|p| *p > 0) else { break };
        current = parent;
        if pid_owns(parent, target) {
            if let Some(parent_cwd) = cwd_from_pid(parent as i32) {
                best = (parent, parent_cwd);
            }
        }
    }
    best
}

fn parent_pid(pid: u32) -> Option<u32> {
    // Bytes, not a String: the Name: line need not be UTF-8.
    let status = std::fs::read(format!("/proc/{pid}/status")).ok()?;
    status
        .split(|b| *b == b'\n')
        .find_map(|line| line.strip_prefix(b"PPid:"))
        .and_then(|value| std::str::from_utf8(value).ok())
        .and_then(|value| value.trim().parse().ok())
}

fn pid_owns(pid: u32, target: &str) -> bool {
    let Ok(fds) = std::fs::read_dir(format!("/proc/{pid}/fd")) else {
        return false; // no permission or process gone
    };
    fds.flatten()
        .any(|fd| std::fs::read_link(fd.path()).ok().and_then(|l| l.to_str().map(|t| t == target)).unwrap_or(false))
}

#[cfg(test)]
mod tests {
    use super::*;

    const HEADER: &str =
        "  sl  local_address rem_address   st tx_queue rx_queue tr tm->when retrnsmt   uid  timeout inode\n";

    #[cfg(target_os = "linux")]
    #[test]
    fn resolves_own_socket_and_caches_owner() {
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let client = std::net::TcpStream::connect(listener.local_addr().unwrap()).unwrap();
        let (_server, peer) = listener.accept().unwrap();
        let local = listener.local_addr().unwrap();
        let me = std::env::current_dir().unwrap().to_str().unwrap().to_string();
        assert_eq!(peer_cwd(&peer, &local).as_deref(), Some(me.as_str()));
        assert!(RECENT_OWNERS.lock().unwrap().contains(&std::process::id()));
        // Second lookup is served from the recent-owner list.
        assert_eq!(peer_cwd(&peer, &local).as_deref(), Some(me.as_str()));
        drop(client);
    }

    /// A child that inherited the client socket and changed directory does
    /// not take the connection from its parent.
    #[cfg(target_os = "linux")]
    #[test]
    fn an_inherited_socket_resolves_to_the_oldest_holder() {
        use std::os::fd::AsRawFd;
        use std::os::unix::process::CommandExt;
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let client = std::net::TcpStream::connect(listener.local_addr().unwrap()).unwrap();
        let (_server, peer) = listener.accept().unwrap();
        let fd = client.as_raw_fd();
        let mut command = std::process::Command::new("sleep");
        command.arg("5").current_dir("/");
        // F_DUPFD makes a new descriptor without close-on-exec, so the child
        // holds the socket.
        unsafe {
            command.pre_exec(move || {
                if libc::fcntl(fd, libc::F_DUPFD, 100) < 0 {
                    return Err(std::io::Error::last_os_error());
                }
                Ok(())
            });
        }
        let mut child = command.spawn().unwrap();
        let inode = find_inode_for_client_port(
            peer.port(),
            listener.local_addr().unwrap().port(),
            &kernel_hex_addr(&listener.local_addr().unwrap().ip()),
            "/proc/net/tcp",
        )
        .unwrap();
        let target = format!("socket:[{inode}]");
        let held = (0..200).any(|_| {
            std::thread::sleep(std::time::Duration::from_millis(5));
            pid_owns(child.id(), &target)
        });
        assert!(held, "the child never held the socket");
        let me = std::env::current_dir().unwrap().to_str().unwrap().to_string();
        let (owner, cwd) = oldest_holder(child.id(), "/".to_string(), &target);
        child.kill().unwrap();
        child.wait().unwrap();
        assert_eq!((owner, cwd), (std::process::id(), me));
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn reads_the_parent_pid() {
        let me = std::process::id();
        assert_eq!(parent_pid(me), Some(std::os::unix::process::parent_id()));
    }

    #[test]
    fn parses_ipv4_socket_inode_column() {
        let table = format!(
            "{HEADER}   0: 0100007F:C350 0100007F:238B 01 00000000:00000000 02:00000000 00000000  1000 0 424242 2 0000000000000000\n"
        );
        assert_eq!(find_inode_in_table(0xC350, 0x238B, "0100007F", &table), Some(424242));
    }

    #[test]
    fn parses_ipv6_socket_inode_column() {
        // A connected (not wildcard) IPv6 row: remote == the daemon socket.
        let table = format!(
            "{HEADER}  12: 00000000000000000000000001000000:ABCD 00000000000000000000000001000000:1F90 01 00000000:00000000 00:00000000 00000000  1000 0 987654 1 0000000000000000\n"
        );
        assert_eq!(
            find_inode_in_table(0xABCD, 0x1F90, "00000000000000000000000001000000", &table),
            Some(987654)
        );
    }

    #[test]
    fn ignores_non_matching_ports() {
        let table = format!(
            "{HEADER}   0: 0100007F:C350 0100007F:238B 01 00000000:00000000 02:00000000 00000000  1000 0 424242\n"
        );
        assert_eq!(find_inode_in_table(0xC351, 0x238B, "0100007F", &table), None);
    }

    #[test]
    fn port_collision_needs_remote_match() {
        // v2 L3 Step 9: a foreign LISTEN socket reusing the client's
        // ephemeral port must NOT match; the real row (remote = daemon) does.
        let table = format!(
            "{HEADER}   0: 0100007F:4444 00000000:0000 0A 00000000:00000000 00:00000000 00000000  1000 0 111111 1 0000000000000000\n\
                1: 0100007F:4444 0100007F:1F90 01 00000000:00000000 02:00000000 00000000  1000 0 222222 2 0000000000000000\n"
        );
        assert_eq!(find_inode_in_table(0x4444, 0x1F90, "0100007F", &table), Some(222222));
    }

    #[test]
    fn same_port_different_remote_ip_does_not_match() {
        // Bruce r2 nit 1: a row for a connection to ANOTHER host's daemon
        // port (same port, different remote IP) must not win the scan.
        let table = format!(
            "{HEADER}   0: 0100007F:4444 0200007F:1F90 01 00000000:00000000 02:00000000 00000000  1000 0 111111 1 0000000000000000\n\
                1: 0100007F:4444 0100007F:1F90 01 00000000:00000000 02:00000000 00000000  1000 0 222222 2 0000000000000000\n"
        );
        assert_eq!(find_inode_in_table(0x4444, 0x1F90, "0100007F", &table), Some(222222));
    }

    #[test]
    fn kernel_hex_addr_matches_proc_format() {
        let v4: IpAddr = "127.0.0.1".parse().unwrap();
        assert_eq!(kernel_hex_addr(&v4), "0100007F");
        let v4b: IpAddr = "192.168.1.10".parse().unwrap();
        assert_eq!(kernel_hex_addr(&v4b), "0A01A8C0");
        let v6: IpAddr = "::1".parse().unwrap();
        assert_eq!(kernel_hex_addr(&v6), "00000000000000000000000001000000");
    }
}
