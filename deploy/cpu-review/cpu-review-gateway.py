#!/usr/bin/env python3
"""On-demand gateway for a CPU-only review engine (ik_llama.cpp llama-server).

Brainrouter's last fallback hop (`cloud/cpu/...`, a lan_peer provider) points
here. The gateway itself is tiny and always on:

- GET /v1/models and /health answer instantly, so Brainrouter's readiness
  probe never waits on a model load.
- A completion request picks the engine. If one is already up, it is used.
  Otherwise the gateway takes the first model in the config list that fits:
  MemAvailable >= file size + KV + floor. It runs that model as the transient
  user unit `cpu-review-llm` (mmap, no mlock), waits until it is ready, and
  streams the reply through. The `model` field is rewritten to the alias that
  actually serves, so callers record the real model.
- If no model fits, or a block file exists (an operator's GPU window), the
  request gets a clear 503 and nothing is loaded.
- An idle reaper stops the engine after `idle_secs` without requests.
- GET /status shows, without starting anything, what a request would get
  now: blocked, serving, or which model fits MemAvailable (or why none does).

Config: JSON at $CPU_REVIEW_CONFIG (default ~/.config/cpu-review/config.json).
"""
import http.client, http.server, json, os, re, select, socket, socketserver, subprocess, tempfile, threading, time

CONFIG_PATH = os.path.expanduser(os.environ.get("CPU_REVIEW_CONFIG", "~/.config/cpu-review/config.json"))
CFG = json.load(open(CONFIG_PATH))
LISTEN = int(CFG.get("listen_port", 8740))
UPSTREAM = int(CFG.get("engine_port", 8741))
UNIT = CFG.get("unit", "cpu-review-llm")
SERVER_BIN = os.path.expanduser(CFG["server_bin"])
THREADS = str(CFG.get("threads", 16))
CTX = str(CFG.get("ctx", 32768))
FLOOR_GIB = float(CFG.get("floor_gib", 8))
IDLE_SECS = float(CFG.get("idle_secs", 600))
READY_SECS = float(CFG.get("ready_secs", 300))
REAP_SECS = float(CFG.get("reap_secs", 15))
MODELS = CFG["models"]  # ordered by preference: [{alias, path, kv_gib, args}]
# Flags the gateway owns: overriding them would load something the memory
# check did not admit, pin the weights, or break the served-model record.
# GPU placement (main or draft model, tensor overrides, RPC offload) is reserved
# too: this engine is the CPU-only last hop.
RESERVED_FLAGS = {"-m", "--model", "-c", "--ctx-size", "--mlock", "--no-mmap", "-nmm", "-rtr", "--run-time-repack",
                  "-np", "--parallel", "--alias", "-a", "--port", "--host", "-t", "--threads",
                  "-ngl", "--gpu-layers", "--n-gpu-layers", "-dev", "--device", "-ts", "--tensor-split",
                  "-mg", "--main-gpu", "-sm", "--split-mode", "-ot", "--override-tensor", "--rpc",
                  "-md", "--model-draft", "-ngld", "--gpu-layers-draft", "--n-gpu-layers-draft",
                  "-devd", "--device-draft"}
for _model in MODELS:
    _bad = [a for a in _model.get("args", []) if a.split("=")[0] in RESERVED_FLAGS]
    if _bad:
        raise SystemExit(f"model {_model['alias']}: args may not set {_bad}")
# Relative paths are under $HOME, as for the installer.
BLOCK_FILE = os.path.join(os.path.expanduser("~"), os.path.expanduser(CFG.get("block_file", "~/.config/cpu-review/block")))
MEMINFO = CFG.get("meminfo", "/proc/meminfo")
SYSTEMCTL = CFG.get("systemctl", ["systemctl", "--user"])
SYSTEMD_RUN = CFG.get("systemd_run", ["systemd-run", "--user"])

state_lock = threading.Lock()   # inflight / last_used
start_lock = threading.Lock()   # one engine start at a time
inflight = 0
last_used = time.time()


def log(msg):
    print(time.strftime("%I:%M:%S %p"), msg, flush=True)


def mem_available_gib():
    with open(MEMINFO) as f:
        for line in f:
            if line.startswith("MemAvailable:"):
                return int(line.split()[1]) / 1048576
    return 0.0


def systemctl(*args, timeout=10):
    try:
        return subprocess.run(SYSTEMCTL + list(args), check=False, timeout=timeout,
                              stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL).returncode
    except subprocess.TimeoutExpired:
        log(f"systemctl {' '.join(args)}: timed out after {timeout} s")
        return 124


def unit_active():
    return systemctl("is-active", "--quiet", UNIT) == 0


def engine_alias():
    """The alias the running engine serves, or None while it is down or loading."""
    try:
        c = http.client.HTTPConnection("127.0.0.1", UPSTREAM, timeout=2)
        c.request("GET", "/health")
        r = c.getresponse()
        r.read()
        if r.status != 200:
            return None
        c.request("GET", "/v1/models")
        r = c.getresponse()
        body = r.read()
        if r.status != 200:
            return None
        listing = json.loads(body or b"null")
        data = listing.get("data") if isinstance(listing, dict) else None
        first = data[0] if isinstance(data, list) and data else None
        model_id = first.get("id") if isinstance(first, dict) else None
        return model_id if isinstance(model_id, str) and model_id else None
    except (OSError, ValueError, http.client.HTTPException):
        return None


def model_bytes(path):
    """Size of a GGUF, counting every shard of a split model (-00001-of-0000N)."""
    path = os.path.expanduser(path)
    split = re.match(r"^(.*)-(\d{5})-of-(\d{5})\.gguf$", path)
    if not split:
        return os.path.getsize(path)
    stem, total = split.group(1), int(split.group(3))
    return sum(os.path.getsize(f"{stem}-{i:05d}-of-{total:05d}.gguf") for i in range(1, total + 1))


def need_gib(model):
    return model_bytes(model["path"]) / 2**30 + float(model.get("kv_gib", 4)) + FLOOR_GIB


def admission(every=False):
    """(MemAvailable GiB, first fitting (model, need) or None, refusals, per-model rows).

    Stops at the first fit unless `every` (the operator view): a later,
    unused entry never affects a request."""
    avail = mem_available_gib()
    choice, refused, rows = None, [], []
    for model in MODELS:
        try:
            need = need_gib(model)
        except OSError as e:
            refused.append(f"{model['alias']} unreadable ({e.strerror})")
            rows.append({"alias": model["alias"], "fits": False, "error": e.strerror})
            continue
        fits = avail >= need
        rows.append({"alias": model["alias"], "need_gib": round(need, 1), "fits": fits})
        if fits and choice is None:
            choice = (model, need)
            if not every:
                break
        elif not fits:
            refused.append(f"{model['alias']} needs {need:.1f} GiB")
    return avail, choice, refused, rows


def refusal(avail, refused):
    return (f"CPU review engine not started: MemAvailable {avail:.1f} GiB "
            f"(floor {FLOOR_GIB:.0f} GiB) fits no model: " + "; ".join(refused))


def blocked_reason():
    try:
        return open(BLOCK_FILE).read().strip() or "blocked by operator"
    except FileNotFoundError:
        return None


def status():
    """Operator view: what a request would get right now. Starts nothing."""
    serving, active = engine_alias(), unit_active()
    avail, choice, refused, rows = admission(every=True)
    blocked = blocked_reason()
    if blocked:
        state = f"blocked: {blocked} ({BLOCK_FILE}); no engine will start"
    elif serving:
        state = f"serving {serving}"
    elif active:
        state = "engine loading"
    elif choice:
        state = f"ready: a request would start {choice[0]['alias']} (needs {choice[1]:.1f} GiB)"
    else:
        state = "refusing: " + refusal(avail, refused)
    return {"state": state, "blocked": blocked, "block_file": BLOCK_FILE, "serving": serving, "unit_active": active,
            "mem_available_gib": round(avail, 1), "floor_gib": FLOOR_GIB,
            "would_start": choice[0]["alias"] if choice and not (blocked or serving or active) else None,
            "models": rows}


def start_engine(model):
    argv = [SERVER_BIN, "-m", os.path.expanduser(model["path"]), "--alias", model["alias"],
            "--host", "127.0.0.1", "--port", str(UPSTREAM), "-t", THREADS, "-c", CTX,
            "--parallel", "1", "-ngl", "0", "--jinja"] + list(model.get("args", []))
    # Transient unit: no per-model unit files; mmap is llama-server's default
    # and --mlock is never passed, so the pages stay reclaimable.
    cmd = SYSTEMD_RUN + [f"--unit={UNIT}", "--collect", "--property=Nice=10",
                         "--property=TimeoutStopSec=20", "--"] + argv
    systemctl("reset-failed", UNIT)
    # A file, not a pipe: a child that inherits a pipe would hold it open.
    with tempfile.TemporaryFile() as err:
        try:
            done = subprocess.run(cmd, check=False, timeout=30, stdout=subprocess.DEVNULL, stderr=err)
        except subprocess.TimeoutExpired:
            return 124, "systemd-run timed out after 30 s"
        err.seek(0)
        return done.returncode, err.read().decode(errors="replace").strip()


def ensure_engine():
    """(alias, None) when an engine is ready, else (None, a clear error).

    Runs under start_lock, which the idle reaper holds through its stop, so a
    request never picks an engine the reaper is about to stop.
    """
    with start_lock:
        # Checked under the lock: a request queued behind a start still sees
        # a block the operator set meanwhile.
        reason = blocked_reason()
        if reason:
            return None, f"CPU review engine unavailable: {reason} ({BLOCK_FILE})"
        deadline = time.time() + READY_SECS
        alias = engine_alias()
        if alias:
            return alias, None
        if not unit_active():
            avail, admitted, refused, _ = admission()
            if admitted is None:
                return None, refusal(avail, refused)
            choice, need = admitted
            log(f"starting {choice['alias']} (MemAvailable {avail:.1f} GiB, needs {need:.1f})")
            code, err = start_engine(choice)
            if code != 0:
                return None, f"CPU review engine failed to launch: {err}"
            # The operator blocks first, then stops the unit. Checking again
            # after the launch closes the race: a block set before this check
            # is seen here; one set after it is followed by the operator's stop.
            if os.path.exists(BLOCK_FILE):
                systemctl("stop", UNIT, timeout=30)
                return None, f"CPU review engine unavailable: blocked during launch ({BLOCK_FILE})"
        while time.time() < deadline:
            alias = engine_alias()
            if alias:
                log(f"engine ready: {alias}")
                return alias, None
            if not unit_active():
                return None, f"CPU review engine exited while loading; see journalctl --user -u {UNIT}"
            if os.path.exists(BLOCK_FILE):
                systemctl("stop", UNIT, timeout=30)
                return None, f"CPU review engine unavailable: blocked while loading ({BLOCK_FILE})"
            time.sleep(0.5)
        # Stuck (possibly left by an earlier gateway): retire it so the next
        # request runs admission again.
        systemctl("stop", UNIT, timeout=30)
        return None, f"CPU review engine not ready within {READY_SECS:.0f} s; stopped it"


def client_gone(client):
    """The caller already closed (e.g. gave up during a cold load)."""
    try:
        readable, _, _ = select.select([client], [], [], 0)
        return bool(readable) and not client.recv(1, socket.MSG_PEEK)
    except (OSError, ValueError):
        return True


def watch_client(client, upstream, done):
    """Cancel the upstream when the caller goes away (Brainrouter cancels a
    stalled hop by closing): llama-server then stops generating, and the
    handler, unblocked, releases its in-flight count."""
    while not done.is_set():
        try:
            readable, _, _ = select.select([client], [], [], 1)
            gone = False
            if readable:
                try:
                    gone = not client.recv(1, socket.MSG_PEEK)
                except (ConnectionResetError, BrokenPipeError):
                    gone = True
            if gone:
                try:
                    upstream.shutdown(socket.SHUT_RDWR)
                except OSError:
                    pass
                return
            if readable:
                time.sleep(1)  # pipelined bytes, not EOF
        except (OSError, ValueError):
            return


def idle_reaper():
    while True:
        time.sleep(REAP_SECS)
        with state_lock:
            idle = inflight == 0 and time.time() - last_used > IDLE_SECS
        if idle and unit_active():
            with start_lock:
                with state_lock:
                    still_idle = inflight == 0 and time.time() - last_used > IDLE_SECS
                if still_idle:
                    log(f"idle {IDLE_SECS:.0f} s: stopping {UNIT}")
                    systemctl("stop", UNIT, timeout=30)


class Handler(http.server.BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    # A client that stops reading must not hold the engine resident: a write
    # blocked this long fails and releases the request.
    timeout = 120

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
            data = [{"id": m["alias"], "object": "model", "owned_by": "cpu-review"} for m in MODELS]
            self.send_json(200, {"object": "list", "data": data})
        elif path in ("/health", "/v1/health"):
            # The gateway's own health: never waits on the engine.
            self.send_json(200, {"status": "ok"})
        elif path in ("/status", "/v1/status"):
            self.send_json(200, status())
        else:
            self.send_json(404, {"error": {"message": f"not found: {path}"}})

    def do_POST(self):
        global inflight, last_used
        body = self.rfile.read(int(self.headers.get("content-length") or 0))
        with state_lock:
            inflight += 1
            last_used = time.time()
        sent = False
        try:
            try:
                payload = json.loads(body)
            except ValueError:
                payload = None
            if not isinstance(payload, dict):
                self.send_json(400, {"error": {"message": "request body must be a JSON object"}})
                return
            alias, error = ensure_engine()
            if error:
                log(error)
                self.send_json(503, {"error": {"message": error, "type": "cpu_engine_unavailable"}})
                return
            if client_gone(self.connection):
                log("caller left before dispatch; not sending stale work to the engine")
                self.close_connection = True
                return
            payload["model"] = alias
            body = json.dumps(payload).encode()
            path = self.path if self.path.startswith("/v1/") else "/v1" + self.path
            conn = http.client.HTTPConnection("127.0.0.1", UPSTREAM, timeout=900)
            conn.request("POST", path, body, {"content-type": "application/json"})
            watch_done = threading.Event()
            # The socket itself: getresponse() may detach it from `conn`.
            threading.Thread(target=watch_client, args=(self.connection, conn.sock, watch_done), daemon=True).start()
            resp = None
            try:
                resp = conn.getresponse()
                sent = True
                self.send_response(resp.status)
                for name in ("content-type", "cache-control"):
                    if resp.getheader(name):
                        self.send_header(name, resp.getheader(name))
                self.send_header("x-served-model", alias)
                self.send_header("transfer-encoding", "chunked")
                self.end_headers()
                while True:
                    chunk = resp.read1(65536)
                    if not chunk:
                        break
                    self.wfile.write(b"%x\r\n%s\r\n" % (len(chunk), chunk))
                    self.wfile.flush()
                if resp.length:
                    # Upstream closed with body bytes still owed: not complete.
                    log(f"upstream truncated ({resp.length} bytes owed)")
                    self.close_connection = True
                    return
                self.wfile.write(b"0\r\n\r\n")
                self.wfile.flush()
            finally:
                watch_done.set()
                if resp is not None:
                    resp.close()
                conn.close()
        except (BrokenPipeError, ConnectionResetError):
            log("client went away")
            self.close_connection = True
        except (OSError, http.client.HTTPException) as e:
            log(f"upstream error: {e}")
            if not sent:
                try:
                    self.send_json(502, {"error": {"message": f"CPU review engine error: {e}"}})
                except OSError:
                    pass
            # After headers: drop the connection unterminated (a mid-stream reset).
            self.close_connection = True
        finally:
            with state_lock:
                inflight -= 1
                last_used = time.time()


class Server(socketserver.ThreadingMixIn, http.server.HTTPServer):
    daemon_threads = True
    allow_reuse_address = True


if __name__ == "__main__":
    # An engine left from an older gateway was launched by older code (perhaps
    # with GPU offload): stop it, and serve only once it is positively gone
    # (unit inactive or unknown, engine port closed), so every engine served
    # is launched as above.
    systemctl("stop", UNIT, timeout=30)
    try:
        shown = subprocess.run(SYSTEMCTL + ["show", UNIT, "-p", "ActiveState", "-p", "Job"], check=False,
                               timeout=10, capture_output=True, text=True)
        props = dict(l.split("=", 1) for l in shown.stdout.splitlines() if "=" in l) if shown.returncode == 0 else {}
    except subprocess.TimeoutExpired:
        props = {}
    try:
        socket.create_connection(("127.0.0.1", UPSTREAM), 1).close()
        port = "open"
    except ConnectionRefusedError:
        port = "closed"
    except OSError as error:
        port = f"unknown ({error})"
    if props.get("ActiveState") not in ("inactive", "failed") or props.get("Job", "") not in ("", "0") or port != "closed":
        raise SystemExit(f"engine unit {UNIT} not confirmed stopped ({props or 'no unit state'}, "
                         f"port {UPSTREAM} {port}); not serving")
    threading.Thread(target=idle_reaper, daemon=True).start()
    log(f"gateway :{LISTEN} -> :{UPSTREAM}; models: " + ", ".join(m["alias"] for m in MODELS))
    Server(("127.0.0.1", LISTEN), Handler).serve_forever()
