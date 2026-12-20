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
- A prompt that surely cannot fit the engine's window (`ctx`) gets the
  engine's own context 400 at once, without a load: see prompt_floor().
- A verified prompt floor plus an explicit output budget that cannot fit
  gets a context HOLD before loading or dispatching work.

Config: JSON at $CPU_REVIEW_CONFIG (default ~/.config/cpu-review/config.json).
"""
import hashlib, shutil, sys, http.client, http.server, json, os, re, select, socket, socketserver, struct, subprocess, tempfile, threading, time

CONFIG_PATH = os.path.expanduser(os.environ.get("CPU_REVIEW_CONFIG", "~/.config/cpu-review/config.json"))
CFG = json.load(open(CONFIG_PATH))
LISTEN = int(CFG.get("listen_port", 8740))
UPSTREAM = int(CFG.get("engine_port", 8741))
UNIT = CFG.get("unit", "cpu-review-llm")
SERVER_BIN = os.path.expanduser(CFG["server_bin"])
THREADS = str(CFG.get("threads", 16))
CTX = str(CFG.get("ctx", 32768))
# The window prompts are checked against: a positive integer, else unknown (0).
WINDOW = CFG["ctx"] if type(CFG.get("ctx")) is int and CFG["ctx"] > 0 else (32768 if "ctx" not in CFG else 0)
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


def flag(arg):
    """An engine argument's option name, as the engine reads it (`--a_b` is `--a-b`)."""
    name = arg.split("=")[0]
    return name.replace("_", "-") if name.startswith("--") else name


for _model in MODELS:
    _bad = [a for a in _model.get("args", []) if flag(a) in RESERVED_FLAGS]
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


GGUF_SIZES = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
GGUF_WANTED = ("general.architecture", "tokenizer.ggml.model", "tokenizer.ggml.pre", "tokenizer.ggml.tokens", "tokenizer.ggml.token_type", "tokenizer.chat_template")
# Chat templates (sha256) checked to render every message's string content
# verbatim, apart from trimming whitespace: the live Qwen3-Coder-Next GGUFs'.
# shortcut: an allowlist; a new model's template needs the same check, then its hash in config `verified_templates`.
VERIFIED_TEMPLATES = set(CFG.get("verified_templates", [])) | {
    "0b5c439b5b14126c0ae8b14ca93240c3cef1e7e29d684102b07f10727523dbdb",  # Qwen3-Coder-Next-IQ4_KSS
    "7fe136834ecf141f590ea2cd9f07a030bf92436520f5f031d7f6a97d13d22b05",  # Qwen3-Coder-Next-UD-IQ3_XXS
}


def gguf_tokenizer(path):
    """{key: value} for GGUF_WANTED from a GGUF's metadata, or None when it
    is not a well-formed GGUF carrying all of them within a 64 MiB budget."""
    budget = [64 << 20]  # bytes of metadata read or kept, in all

    try:
        with open(path, "rb") as f:
            def read(n):
                budget[0] -= n
                if budget[0] < 0:
                    raise ValueError("GGUF metadata too large")
                raw = f.read(n)
                if len(raw) != n:
                    raise ValueError("GGUF metadata truncated")
                return raw

            if read(4) != b"GGUF":
                return None
            version, = struct.unpack("<I", read(4))
            _, n_kv = struct.unpack("<QQ", read(16))
            if version < 2:
                return None

            def string(keep):
                n, = struct.unpack("<Q", read(8))
                if keep:
                    return read(n).decode("utf-8", "replace")
                budget[0] -= n
                if budget[0] < 0:
                    raise ValueError("GGUF metadata too large")
                f.seek(n, 1)
                return None

            def value(t, keep):
                if t in GGUF_SIZES:
                    raw = read(GGUF_SIZES[t])
                    return struct.unpack("<i", raw)[0] if keep and t == 5 else None
                if t == 8:
                    return string(keep)
                if t == 9:
                    et, n = struct.unpack("<IQ", read(12))
                    if not keep and et in GGUF_SIZES:
                        budget[0] -= GGUF_SIZES[et] * n
                        if budget[0] < 0:
                            raise ValueError("GGUF metadata too large")
                        f.seek(GGUF_SIZES[et] * n, 1)
                        return None
                    if not keep:
                        for _ in range(n):
                            value(et, False)
                        return None
                    return [value(et, True) for _ in range(n)]
                raise ValueError(f"GGUF value type {t}")

            found = {}
            for _ in range(n_kv):
                key = string(True)
                t, = struct.unpack("<I", read(4))
                found[key] = value(t, key in GGUF_WANTED)
            if not all(k in found for k in GGUF_WANTED):
                return None
            # Named templates (e.g. `.tool_use`) are chosen by the engine per request, unverified here.
            return dict({k: found[k] for k in GGUF_WANTED},
                        other_templates=any(k.startswith("tokenizer.chat_template.") for k in found))
    except Exception:  # any malformed file only disables the check
        return None


SPECIAL_FORM = r"<[^<>\n]*>"


def model_splitter(model):
    """The `<...>` vocab entries text is split on for `model`'s floor,
    when its prompts can be bounded here: it pre-tokenizes as `qwen2`, keeps
    its verified chat template, and the gateway passes it a known window.
    Else None."""
    if not WINDOW:
        return None
    # Extra engine args could swap the model, template or tokenizer metadata checked here;
    # a relative path, or one systemd may expand ($, %), could open another file in the unit.
    path = os.path.expanduser(model["path"])
    if model.get("args") or not os.path.isabs(path) or "$" in path or "%" in path:
        return None
    tok = gguf_tokenizer(path)
    # Hybrid recurrent: the engine refuses an overflowing prompt rather than shifting context.
    if not tok or tok["other_templates"] or tok["general.architecture"] != "qwen3next" \
            or tok["tokenizer.ggml.model"] != "gpt2" or tok["tokenizer.ggml.pre"] != "qwen2" \
            or not isinstance(tok["tokenizer.chat_template"], str):
        return None
    if hashlib.sha256(tok["tokenizer.chat_template"].encode()).hexdigest() not in VERIFIED_TEMPLATES:
        return None
    texts, kinds = tok["tokenizer.ggml.tokens"], tok["tokenizer.ggml.token_type"]
    if not isinstance(texts, list) or not isinstance(kinds, list) or len(texts) != len(kinds):
        return None
    if not all(isinstance(t, str) for t in texts):
        return None
    # Unknown, control and user-defined tokens: the tokenizer matches them in
    # the rendered prompt before pre-tokenizing the rest. Each must be a
    # `<...>` with no inner `<`, `>` or newline: the verified templates put
    # a newline before every content and a `<` or newline after it, so no
    # special can span a content's edge, and no two matches overlap.
    if not all(re.fullmatch(SPECIAL_FORM, t) for t, k in zip(texts, kinds) if k in (2, 3, 4)):
        return None
    # Every `<...>` in the vocab is split out, special or not: the engine also
    # promotes known texts (FIM, end-of-turn) to specials, and a split-out
    # `<...>` is bounded by `<` and `>` either way, so the floor stays sound.
    return frozenset(t for t in texts if re.fullmatch(SPECIAL_FORM, t))


def model_stamp(model):
    """Identity of a model's GGUF file (it can be replaced while the gateway runs), or None."""
    try:
        st = os.stat(os.path.expanduser(model["path"]))
        return st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns
    except OSError:
        return None


# One splitter per configured model; the check runs only when all have one,
# and refuses only while every model file is still the one checked here.
STAMPS = [model_stamp(m) for m in MODELS]
SPLITTERS = [model_splitter(m) for m in MODELS]
SPLITTERS = [sp if st is not None and model_stamp(m) == st else None for sp, st, m in zip(SPLITTERS, STAMPS, MODELS)]
WINDOW_CHECK = bool(SPLITTERS) and all(sp is not None for sp in SPLITTERS)
OVERFLOW = "the prompt surely overflows the engine window"
BUDGET_OVERFLOW = "the explicit output budget cannot fit the configured gateway window"


def text_floor(text, splitter):
    r"""At least this many tokens of `text` under the qwen2 pre-tokenizer:
    the special tokens are split out first, and in what is left every ASCII
    digit is a pre-token of its own (`\p{N}`), as is every ASCII letter run
    with an ASCII non-letter on both sides. A run that touches the text's
    start or end, or any non-ASCII character, is not counted."""
    pieces, at = [], 0
    for m in re.finditer(SPECIAL_FORM, text):
        if m.group() in splitter:
            pieces.append(text[at:m.start()]); at = m.end()
    pieces.append(text[at:])
    count = 0
    for i, piece in enumerate(pieces):
        count += sum("0" <= c <= "9" for c in piece)
        for run in re.finditer(r"[A-Za-z]+", piece):
            start, end = run.span()
            left = piece[start - 1] if start else ("" if i else None)
            right = piece[end] if end < len(piece) else ("" if i < len(pieces) - 1 else None)
            # "" is a split special token: the pre-tokenizer starts afresh there.
            if all(c is not None and (c == "" or (c < "\x80" and not c.isalpha())) for c in (left, right)):
                count += 1
    return count


def prompt_floor(payload, splitter):
    """A lower bound on one model's prompt tokens for a chat request: the
    floor of each message's string content, which its verified template
    renders (template text, tools and other parts add more)."""
    messages = payload.get("messages")
    if not isinstance(messages, list):
        return 0
    return sum(text_floor(m["content"], splitter) for m in messages
               if isinstance(m, dict) and isinstance(m.get("content"), str))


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


def engine_stopped():
    """(True, _) only when the engine unit is surely down: inactive or failed,
    no pending job, and nothing listening on its port. Else (False, why)."""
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
    stopped = props.get("ActiveState") in ("inactive", "failed") and props.get("Job", "") in ("", "0") and port == "closed"
    return stopped, f"{props or 'no unit state'}, port {UPSTREAM} {port}"


def engine_bin():
    """SERVER_BIN resolved as systemd-run resolves it (the wrapper runs in the
    unit's cwd and PATH): a path is joined to the gateway's cwd as written; a
    bare name is searched on the absolute entries of the gateway's PATH, or
    systemd's default search path when PATH is unset."""
    if "/" in SERVER_BIN:
        return SERVER_BIN if SERVER_BIN.startswith("/") else os.getcwd() + "/" + SERVER_BIN
    path = os.environ.get("PATH", "/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin")
    found = shutil.which(SERVER_BIN, path=os.pathsep.join(d for d in path.split(os.pathsep) if d.startswith("/")))
    return found or SERVER_BIN


ENGINE_EXEC = ("import os, sys; [os.environ.pop(k) for k in list(os.environ) if k.startswith('LLAMA_ARG_')]; "
               "os.execv(sys.argv[1], sys.argv[1:])")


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
            "models": rows, "ctx": WINDOW, "window_check": WINDOW_CHECK}


def start_engine(model):
    # Through a scrub of LLAMA_ARG_*: the engine reads engine args from its
    # environment (user manager or unit drop-ins), which could set flags this
    # gateway reserves or swap the model or template the window check verified.
    argv = [sys.executable, "-c", ENGINE_EXEC, engine_bin(), "-m", os.path.expanduser(model["path"]), "--alias", model["alias"],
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


def ensure_engine(overflows=False, budget_overflow=False):
    """(alias, None) when an engine is ready, else (None, a clear error).
    (None, OVERFLOW) instead of a cold start when `overflows`: the prompt
    surely exceeds the window of the engine that start would load.

    Runs under start_lock, which the idle reaper holds through its stop, so a
    request never picks an engine the reaper is about to stop.
    """
    with start_lock:
        # Checked under the lock: a request queued behind a start still sees
        # a block the operator set meanwhile.
        reason = blocked_reason()
        if reason:
            return None, f"CPU review engine unavailable: {reason} ({BLOCK_FILE})"
        if budget_overflow and [model_stamp(m) for m in MODELS] == STAMPS:
            return None, BUDGET_OVERFLOW
        deadline = time.time() + READY_SECS
        alias = engine_alias()
        if alias:
            return alias, None
        if not unit_active():
            # Probed first, so admission and the readiness budget below are fresh.
            # Only this launch is replaced: a starting or running engine (whose
            # window may differ) judges for itself.
            stopped = overflows and engine_stopped()[0]
            if overflows:
                deadline = time.time() + READY_SECS
            avail, admitted, refused, _ = admission()
            if admitted is None:
                return None, refusal(avail, refused)
            if overflows:
                reason = blocked_reason()  # a block set during those checks still wins
                if reason:
                    return None, f"CPU review engine unavailable: {reason} ({BLOCK_FILE})"
                if stopped and [model_stamp(m) for m in MODELS] == STAMPS:
                    return None, OVERFLOW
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
            # Refused only when every model that could serve it surely overflows.
            # Only chat requests render `messages`; template kwargs can change what is rendered.
            chat = self.path.split("?")[0] in ("/v1/chat/completions", "/chat/completions") \
                and "chat_template_kwargs" not in payload
            floor = min(prompt_floor(payload, sp) for sp in SPLITTERS) if WINDOW_CHECK and chat else 0
            # The engine pads its window up (to 256s); so check against the next multiple of 256.
            padded_window = -(-WINDOW // 256) * 256
            output = payload.get("max_tokens")
            budget_overflow = floor > 0 and type(output) is int and output > 0 and floor + output > padded_window
            alias, error = ensure_engine(floor > padded_window, budget_overflow)
            if error is BUDGET_OVERFLOW:
                message = (f"HOLD: CPU fallback cannot preserve this request: at least {floor} prompt tokens "
                           f"plus {output} requested output tokens exceed its {padded_window}-token window. "
                           "Retry on a reviewer with a larger context window.")
                log(message)
                self.send_json(400, {"error": {"code": 400, "type": "exceed_context_size_error",
                                               "n_ctx": padded_window, "n_prompt_tokens": floor,
                                               "n_requested_output_tokens": output, "message": message}})
                return
            if error is OVERFLOW:
                # The engine's own refusal, without waking it for minutes.
                log(f"refused: at least {floor} prompt tokens for a {WINDOW}-token window; no engine started")
                self.send_json(400, {"error": {"code": 400, "type": "exceed_context_size_error", "n_ctx": WINDOW,
                                               "n_prompt_tokens": floor,
                                               "message": f"the request exceeds the available context size: "
                                                          f"at least {floor} prompt tokens, window {WINDOW}"}})
                return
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
    stopped, why = engine_stopped()
    if not stopped:
        raise SystemExit(f"engine unit {UNIT} not confirmed stopped ({why}); not serving")
    threading.Thread(target=idle_reaper, daemon=True).start()
    log(f"gateway :{LISTEN} -> :{UPSTREAM}; models: " + ", ".join(m["alias"] for m in MODELS))
    Server(("127.0.0.1", LISTEN), Handler).serve_forever()
