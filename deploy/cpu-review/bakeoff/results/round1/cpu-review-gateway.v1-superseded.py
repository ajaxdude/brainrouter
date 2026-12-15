#!/usr/bin/env python3
"""On-demand gateway for the CPU-only review engine (ik_llama.cpp llama-server).

Always on and tiny. It answers /v1/models instantly. A completion request:
- checks the block file and the MemAvailable floor;
- starts cpu-review-llm.service and waits for it to be ready;
- streams the response through.
An idle thread stops the engine after IDLE_SECS without requests.
"""
import http.client, http.server, json, os, socketserver, subprocess, threading, time

LISTEN = int(os.environ.get("GW_PORT", "8740"))
UPSTREAM = int(os.environ.get("LLM_PORT", "8741"))
UNIT = os.environ.get("LLM_UNIT", "cpu-review-llm.service")
ALIAS = os.environ["MODEL_ALIAS"]
MODEL_PATH = os.environ["MODEL_PATH"]
KV_GIB = float(os.environ.get("KV_GIB", "4"))
FLOOR_GIB = float(os.environ.get("FLOOR_GIB", "8"))
IDLE_SECS = int(os.environ.get("IDLE_SECS", "600"))
READY_SECS = int(os.environ.get("READY_SECS", "300"))
BLOCK_FILE = os.path.expanduser(os.environ.get("BLOCK_FILE", "~/.config/cpu-review/block"))

lock = threading.Lock()
inflight = 0
last_used = time.time()


def log(msg):
    print(time.strftime("%I:%M:%S %p"), msg, flush=True)


def mem_available_gib():
    with open("/proc/meminfo") as f:
        for line in f:
            if line.startswith("MemAvailable:"):
                return int(line.split()[1]) / 1048576
    return 0.0


def unit_active():
    return subprocess.run(["systemctl", "--user", "is-active", "--quiet", UNIT]).returncode == 0


def upstream_ready():
    try:
        c = http.client.HTTPConnection("127.0.0.1", UPSTREAM, timeout=2)
        c.request("GET", "/health")
        r = c.getresponse()
        r.read()
        return r.status == 200
    except OSError:
        return False


def ensure_engine():
    """Returns None when ready, else a clear error message."""
    if upstream_ready():
        return None
    if os.path.exists(BLOCK_FILE):
        reason = open(BLOCK_FILE).read().strip() or "blocked by operator"
        return f"CPU review engine not started: {reason} ({BLOCK_FILE})"
    if not unit_active():
        model_gib = os.path.getsize(MODEL_PATH) / 2**30
        avail = mem_available_gib()
        need = model_gib + KV_GIB + FLOOR_GIB
        if avail < need:
            return (f"CPU review engine not started: MemAvailable {avail:.1f} GiB < "
                    f"model {model_gib:.1f} + KV {KV_GIB:.0f} + floor {FLOOR_GIB:.0f} GiB")
        log(f"starting {UNIT} (MemAvailable {avail:.1f} GiB, need {need:.1f})")
        subprocess.run(["systemctl", "--user", "start", "--no-block", UNIT], check=False)
    deadline = time.time() + READY_SECS
    while time.time() < deadline:
        if upstream_ready():
            log("engine ready")
            return None
        if not unit_active() and subprocess.run(
                ["systemctl", "--user", "is-failed", "--quiet", UNIT]).returncode == 0:
            return f"CPU review engine failed to start ({UNIT}); see journalctl --user -u {UNIT}"
        time.sleep(1)
    return f"CPU review engine not ready within {READY_SECS} s"


def idle_reaper():
    while True:
        time.sleep(15)
        with lock:
            idle = inflight == 0 and time.time() - last_used > IDLE_SECS
        if idle and unit_active():
            log(f"idle {IDLE_SECS} s: stopping {UNIT}")
            subprocess.run(["systemctl", "--user", "stop", UNIT], check=False)


class Handler(http.server.BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, fmt, *args):
        pass

    def send_json(self, status, body):
        data = json.dumps(body).encode()
        self.send_response(status)
        self.send_header("content-type", "application/json")
        self.send_header("content-length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        path = self.path.split("?")[0].rstrip("/")
        if path in ("/v1/models", "/models"):
            self.send_json(200, {"object": "list", "data": [{"id": ALIAS, "object": "model", "owned_by": "cpu-review"}]})
        elif path in ("/health", "/v1/health"):
            self.send_json(200, {"status": "ok", "engine": "ready" if upstream_ready() else "idle"})
        else:
            self.send_json(404, {"error": {"message": f"not found: {path}"}})

    def do_POST(self):
        global inflight, last_used
        length = int(self.headers.get("content-length") or 0)
        body = self.rfile.read(length)
        with lock:
            inflight += 1
            last_used = time.time()
        sent = False
        try:
            error = ensure_engine()
            if error:
                log(error)
                self.send_json(503, {"error": {"message": error, "type": "cpu_engine_unavailable"}})
                return
            try:
                payload = json.loads(body)
                payload["model"] = ALIAS
                body = json.dumps(payload).encode()
            except ValueError:
                pass
            path = self.path if self.path.startswith("/v1/") else "/v1" + self.path
            conn = http.client.HTTPConnection("127.0.0.1", UPSTREAM, timeout=900)
            conn.request("POST", path, body, {"content-type": "application/json"})
            resp = conn.getresponse()
            sent = True
            self.send_response(resp.status)
            for name in ("content-type", "cache-control"):
                if resp.getheader(name):
                    self.send_header(name, resp.getheader(name))
            self.send_header("transfer-encoding", "chunked")
            self.end_headers()
            while True:
                chunk = resp.read1(65536)
                if not chunk:
                    break
                self.wfile.write(b"%x\r\n%s\r\n" % (len(chunk), chunk))
                self.wfile.flush()
            self.wfile.write(b"0\r\n\r\n")
            self.wfile.flush()
        except (BrokenPipeError, ConnectionResetError):
            log("client went away")
            self.close_connection = True
        except OSError as e:
            log(f"upstream error: {e}")
            if not sent:
                try:
                    self.send_json(502, {"error": {"message": f"CPU review engine error: {e}"}})
                except OSError:
                    pass
            # After headers: drop the connection unterminated (a mid-stream reset).
            self.close_connection = True
        finally:
            with lock:
                inflight -= 1
                last_used = time.time()


class Server(socketserver.ThreadingMixIn, http.server.HTTPServer):
    daemon_threads = True
    allow_reuse_address = True


if __name__ == "__main__":
    threading.Thread(target=idle_reaper, daemon=True).start()
    log(f"gateway :{LISTEN} -> :{UPSTREAM} ({ALIAS}, {MODEL_PATH})")
    Server(("127.0.0.1", LISTEN), Handler).serve_forever()
