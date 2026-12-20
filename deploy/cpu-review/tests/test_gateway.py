"""Tests for cpu-review-gateway.py against a fake engine and fake systemd."""
import http.client, json, os, socket, struct, subprocess, sys, tempfile, time, unittest
HERE = os.path.dirname(os.path.abspath(__file__))
FAKE = [sys.executable, os.path.join(HERE, "fake_systemd.py")]

def free_port():
    s = socket.socket(); s.bind(("127.0.0.1", 0)); p = s.getsockname()[1]; s.close(); return p

def meminfo(path, avail_gib):
    with open(path, "w") as f:
        f.write(f"MemTotal: 134217728 kB\nMemAvailable: {int(avail_gib * 1048576)} kB\n")

def sparse(path, gib):
    with open(path, "wb") as f:
        f.truncate(int(gib * 2**30))

TEMPLATE = "{% for m in messages %}<|im_start|>{{ m.role }}\n{{ m.content }}<|im_end|>\n{% endfor %}"
TEMPLATE_SHA = __import__("hashlib").sha256(TEMPLATE.encode()).hexdigest()

def gguf(path, pre, tokens, template=TEMPLATE, extra=(), arch="qwen3next", tok_model="gpt2"):
    """A tiny GGUF carrying only tokenizer metadata: tokens as (text, type)."""
    def string(t):
        b = t.encode(); return struct.pack("<Q", len(b)) + b
    kvs = [("general.architecture", 8, string(arch)), ("tokenizer.ggml.model", 8, string(tok_model)), ("tokenizer.ggml.pre", 8, string(pre)),
           ("tokenizer.ggml.tokens", 9, struct.pack("<IQ", 8, len(tokens)) + b"".join(string(t) for t, _ in tokens)),
           ("tokenizer.ggml.token_type", 9, struct.pack("<IQ", 5, len(tokens)) + b"".join(struct.pack("<i", k) for _, k in tokens)),
           ("tokenizer.chat_template", 8, string(template))] + [(k, t, v(string)) for k, t, v in extra]
    with open(path, "wb") as f:
        f.write(b"GGUF" + struct.pack("<IQQ", 3, 0, len(kvs)))
        for key, kind, value in kvs:
            f.write(string(key) + struct.pack("<I", kind) + value)

QWEN_TOKENS = [("a", 1), ("<|fim_prefix|>", 1), ("<|im_start|>", 3), ("<|im_end|>", 3), ("<tool_call>", 4), ("<|object_ref_start|>", 3)]

class Gateway(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.gw, self.llm = free_port(), free_port()
        sparse(os.path.join(self.tmp, "big.gguf"), 20)
        sparse(os.path.join(self.tmp, "small.gguf"), 2)
        self.meminfo = os.path.join(self.tmp, "meminfo"); meminfo(self.meminfo, 64)
        self.block = os.path.join(self.tmp, "block")
        cfg = {"listen_port": self.gw, "engine_port": self.llm, "server_bin": os.path.join(HERE, "fake_engine.py"),
               "floor_gib": 8, "idle_secs": 2, "reap_secs": 0.3, "ready_secs": 10,
               "meminfo": self.meminfo, "block_file": self.block,
               "systemctl": FAKE, "systemd_run": FAKE + ["run"],
               "models": [{"alias": "big-model", "path": os.path.join(self.tmp, "big.gguf"), "kv_gib": 1},
                          {"alias": "small-model", "path": os.path.join(self.tmp, "small.gguf"), "kv_gib": 1}]}
        self.prepare(cfg)
        cfg_path = os.path.join(self.tmp, "config.json"); json.dump(cfg, open(cfg_path, "w"))
        self.env = dict(os.environ, CPU_REVIEW_CONFIG=cfg_path, FAKE_STATE=self.tmp, **getattr(self, "extra_env", {}))
        self.proc = subprocess.Popen([sys.executable, os.path.join(HERE, "..", "cpu-review-gateway.py")], env=self.env,
                                     stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        for _ in range(100):
            try:
                socket.create_connection(("127.0.0.1", self.gw), 0.1).close(); break
            except OSError:
                time.sleep(0.05)

    def prepare(self, cfg):
        pass

    def tearDown(self):
        subprocess.run(FAKE + ["stop", "x"], env=self.env)
        self.proc.kill(); self.proc.wait()

    def calls(self):
        p = os.path.join(self.tmp, "calls.log")
        return open(p).read().splitlines() if os.path.exists(p) else []

    def starts(self):
        return [c for c in self.calls() if c.startswith("run")]

    def stopped_after_start(self):
        calls = self.calls()
        last_run = max(i for i, c in enumerate(calls) if c.startswith("run"))
        return any("stop" in c.split() for c in calls[last_run + 1:])

    def request(self, method, path, body=None):
        c = http.client.HTTPConnection("127.0.0.1", self.gw, timeout=30)
        c.request(method, path, json.dumps(body) if body else None, {"content-type": "application/json"})
        r = c.getresponse(); out = (r.status, r.getheader("x-served-model"), r.read().decode()); c.close(); return out

    def chat(self):
        return self.request("POST", "/v1/chat/completions",
                            {"model": "anything", "stream": True, "messages": [{"role": "user", "content": "hi"}]})

    def test_models_answers_instantly_without_starting_an_engine(self):
        t = time.time(); status, _, body = self.request("GET", "/v1/models")
        self.assertEqual(status, 200); self.assertLess(time.time() - t, 1)
        self.assertEqual([m["id"] for m in json.loads(body)["data"]], ["big-model", "small-model"])
        self.assertEqual(self.starts(), [])

    def test_no_model_fits_refuses_clearly_and_never_starts(self):
        meminfo(self.meminfo, 10)  # big needs 29, small needs 11
        status, _, body = self.chat()
        self.assertEqual(status, 503)
        msg = json.loads(body)["error"]["message"]
        self.assertIn("MemAvailable 10.0 GiB", msg); self.assertIn("small-model needs 11.0 GiB", msg)
        self.assertEqual(self.starts(), [])

    def test_short_memory_falls_back_to_the_smaller_model(self):
        meminfo(self.meminfo, 20)
        status, served, body = self.chat()
        self.assertEqual((status, served), (200, "small-model"))
        self.assertIn('"model": "small-model"', body)
        self.assertIn("--alias small-model", self.starts()[0])

    def test_status_explains_a_low_memory_refusal_without_starting(self):
        meminfo(self.meminfo, 10)
        status, _, body = self.request("GET", "/status")
        st = json.loads(body)
        self.assertEqual(status, 200)
        self.assertTrue(st["state"].startswith("refusing: CPU review engine not started: MemAvailable 10.0 GiB"), st["state"])
        self.assertIsNone(st["would_start"])
        self.assertEqual([(m["alias"], m["need_gib"], m["fits"]) for m in st["models"]],
                         [("big-model", 29.0, False), ("small-model", 11.0, False)])
        meminfo(self.meminfo, 30)
        st = json.loads(self.request("GET", "/status")[2])
        self.assertEqual(st["would_start"], "big-model"); self.assertTrue(st["state"].startswith("ready: "), st["state"])
        open(self.block, "w").write("GPU window until 10:40 PM")
        st = json.loads(self.request("GET", "/status")[2])
        self.assertEqual(st["blocked"], "GPU window until 10:40 PM"); self.assertIsNone(st["would_start"])
        self.assertTrue(st["state"].startswith("blocked: "), st["state"])
        self.assertEqual(self.starts(), [])
        os.remove(self.block)
        self.assertEqual(self.chat()[1], "big-model")
        st = json.loads(self.request("GET", "/status")[2])
        self.assertEqual(st["serving"], "big-model"); self.assertIsNone(st["would_start"], "a request reuses the engine")

    def test_block_file_refuses(self):
        open(self.block, "w").write("GPU window until 6:20 PM")
        status, _, body = self.chat()
        self.assertEqual(status, 503); self.assertIn("GPU window", body)
        self.assertEqual(self.starts(), [])

    def test_cold_start_streams_the_preferred_model_then_idle_stop(self):
        status, served, body = self.chat()
        self.assertEqual((status, served), (200, "big-model"))
        self.assertIn("LGTM", body); self.assertIn("[DONE]", body)
        start = self.starts()[0]
        self.assertIn("--alias big-model", start); self.assertNotIn("--mlock", start)
        self.assertIn(" -ngl 0 ", start, "the engine is pinned to the CPU")
        self.assertEqual(self.chat()[0], 200)
        self.assertEqual(len(self.starts()), 1, "a warm engine is reused")
        deadline = time.time() + 6
        while time.time() < deadline and not self.stopped_after_start():
            time.sleep(0.2)
        self.assertTrue(self.stopped_after_start(), self.calls())

    def test_a_restarted_gateway_stops_an_engine_launched_by_older_code(self):
        self.proc.kill(); self.proc.wait()
        legacy = [os.path.join(HERE, "fake_engine.py"), "--alias", "big-model", "--port", str(self.llm), "-ngl", "99"]
        subprocess.run(FAKE + ["run", "--", sys.executable] + legacy, env=self.env, check=True)
        pid = int(open(os.path.join(self.tmp, "engine.pid")).read())
        self.proc = subprocess.Popen([sys.executable, os.path.join(HERE, "..", "cpu-review-gateway.py")], env=self.env,
                                     stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        for _ in range(100):
            try:
                socket.create_connection(("127.0.0.1", self.gw), 0.1).close(); break
            except OSError:
                time.sleep(0.05)
        with self.assertRaises(OSError):
            os.kill(pid, 0)
        self.assertEqual(self.chat()[0], 200)
        self.assertIn(" -ngl 0 ", self.starts()[-1])

    def test_a_gateway_that_cannot_confirm_the_old_engine_stopped_refuses_to_serve(self):
        self.proc.kill(); self.proc.wait()
        legacy = [os.path.join(HERE, "fake_engine.py"), "--alias", "big-model", "--port", str(self.llm), "-ngl", "99"]
        subprocess.run(FAKE + ["run", "--", sys.executable] + legacy, env=self.env, check=True)
        for _ in range(100):
            try:
                socket.create_connection(("127.0.0.1", self.llm), 0.1).close(); break
            except OSError:
                time.sleep(0.05)
        open(os.path.join(self.tmp, "systemd_broken"), "w").close()
        try:
            run = subprocess.run([sys.executable, os.path.join(HERE, "..", "cpu-review-gateway.py")], env=self.env,
                                 capture_output=True, text=True, timeout=20)
            self.assertNotEqual(run.returncode, 0); self.assertIn("not confirmed stopped", run.stderr)
            with self.assertRaises(OSError):
                socket.create_connection(("127.0.0.1", self.gw), 0.2).close()
        finally:
            os.remove(os.path.join(self.tmp, "systemd_broken"))
        self.proc = subprocess.Popen([sys.executable, "-c", "pass"])

    def test_a_gateway_refuses_while_a_legacy_engine_is_still_starting(self):
        self.proc.kill(); self.proc.wait()
        open(os.path.join(self.tmp, "systemd_activating"), "w").close()
        try:
            run = subprocess.run([sys.executable, os.path.join(HERE, "..", "cpu-review-gateway.py")], env=self.env,
                                 capture_output=True, text=True, timeout=20)
            self.assertNotEqual(run.returncode, 0); self.assertIn("not confirmed stopped", run.stderr)
        finally:
            os.remove(os.path.join(self.tmp, "systemd_activating"))
        self.proc = subprocess.Popen([sys.executable, "-c", "pass"])

    def test_concurrent_cold_requests_start_one_engine(self):
        import concurrent.futures
        with concurrent.futures.ThreadPoolExecutor(4) as pool:
            results = list(pool.map(lambda _: self.chat()[0], range(4)))
        self.assertEqual(results, [200] * 4)
        self.assertEqual(len(self.starts()), 1, self.starts())

    def test_block_refuses_a_warm_engine_too(self):
        self.assertEqual(self.chat()[0], 200)
        open(self.block, "w").write("operator window")
        status, _, body = self.chat()
        self.assertEqual(status, 503); self.assertIn("operator window", body)

    def test_missing_preferred_model_falls_back(self):
        os.remove(os.path.join(self.tmp, "big.gguf"))
        status, served, _ = self.chat()
        self.assertEqual((status, served), (200, "small-model"))

    def test_split_models_count_every_shard(self):
        for i in (1, 2):
            sparse(os.path.join(self.tmp, f"split-{i:05d}-of-00002.gguf"), 10)
        cfg = json.load(open(self.env["CPU_REVIEW_CONFIG"]))
        cfg["models"][0]["path"] = os.path.join(self.tmp, "split-00001-of-00002.gguf")
        json.dump(cfg, open(self.env["CPU_REVIEW_CONFIG"], "w"))
        self.tearDown(); self.proc = subprocess.Popen([sys.executable, os.path.join(HERE, "..", "cpu-review-gateway.py")],
                                                      env=self.env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        time.sleep(0.5)
        meminfo(self.meminfo, 25)  # one shard (10 + 1 + 8) would fit; both (20 + 1 + 8) do not
        status, served, _ = self.chat()
        self.assertEqual((status, served), (200, "small-model"))

    def test_rejects_a_non_object_body_without_starting(self):
        status, _, _ = self.request("POST", "/v1/chat/completions", [1, 2])
        self.assertEqual(status, 400); self.assertEqual(self.starts(), [])

    def test_a_caller_gone_during_a_cold_load_is_never_dispatched(self):
        c = http.client.HTTPConnection("127.0.0.1", self.gw, timeout=30)
        c.request("POST", "/v1/chat/completions", json.dumps({"model": "x", "messages": [{"role": "user", "content": "stale"}]}),
                  {"content-type": "application/json"})
        time.sleep(0.3)
        c.sock.shutdown(socket.SHUT_RDWR); c.sock.close()
        deadline = time.time() + 10
        while time.time() < deadline and not self.starts():
            time.sleep(0.1)
        time.sleep(2.5)  # the fake engine loads for 1 s
        self.assertEqual(self.chat()[0], 200, "the engine still serves the next caller")
        posts = open(os.path.join(self.tmp, "posts.log")).read()
        self.assertNotIn("stale", posts)

    def test_a_cancelled_caller_releases_the_engine_for_idle_stop(self):
        self.cancel_and_expect_idle_stop("hang")

    def test_a_caller_cancelling_mid_stream_releases_the_engine(self):
        self.cancel_and_expect_idle_stop("midhang")

    def cancel_and_expect_idle_stop(self, mode):
        self.assertEqual(self.chat()[0], 200)  # warm
        c = http.client.HTTPConnection("127.0.0.1", self.gw, timeout=30)
        c.request("POST", "/v1/chat/completions", json.dumps({"model": "x", "messages": [{"role": "user", "content": mode}]}),
                  {"content-type": "application/json"})
        r = None
        if mode == "midhang":
            r = c.getresponse(); self.assertEqual(r.status, 200); r.read1(10)
        time.sleep(1)
        sock = c.sock or r.fp.raw._sock
        sock.shutdown(socket.SHUT_RDWR); sock.close()  # Brainrouter cancels the stalled hop
        deadline = time.time() + 8
        while time.time() < deadline and not self.stopped_after_start():
            time.sleep(0.2)
        self.assertTrue(self.stopped_after_start(), "idle stop despite a 60 s silent prefill")


class Install(unittest.TestCase):
    def test_install_waits_for_a_gateway_that_binds_after_a_slow_engine_stop(self):
        text = open(os.path.join(HERE, "..", "install.sh")).read()
        start = text.index("wait_gateway() {"); func = text[start:text.index("\n}\n", start) + 3]
        port = free_port()
        late = subprocess.Popen([sys.executable, "-c",
                                 f"import time, http.server; time.sleep(3); http.server.HTTPServer(('127.0.0.1', {port}), "
                                 "http.server.SimpleHTTPRequestHandler).handle_request()"], cwd=HERE)
        try:
            run = subprocess.run(["bash", "-c", func + f"wait_gateway 127.0.0.1:{port}/ >/dev/null"], timeout=60)
            self.assertEqual(run.returncode, 0)
        finally:
            late.kill(); late.wait()


class Config(unittest.TestCase):
    def test_reserved_engine_flags_are_rejected(self):
        for flag in ["--mlock", "-ngl", "--n-gpu-layers=99", "--device", "--split-mode", "-ot",
                     "--rpc", "--model-draft", "-ngld", "--gpu-layers-draft=99", "--device-draft", "--ctx_size=65536"]:
            tmp = tempfile.mkdtemp(); cfg = os.path.join(tmp, "c.json")
            json.dump({"server_bin": "x", "models": [{"alias": "m", "path": "p", "args": [flag]}]}, open(cfg, "w"))
            run = subprocess.run([sys.executable, os.path.join(HERE, "..", "cpu-review-gateway.py")],
                                 env=dict(os.environ, CPU_REVIEW_CONFIG=cfg), capture_output=True, text=True, timeout=10)
            self.assertNotEqual(run.returncode, 0, flag); self.assertIn(flag, run.stderr)




class Window(unittest.TestCase):
    """Both models pre-tokenize as qwen2: a prompt that surely fills the
    window gets the engine's context 400 at once, with no engine started."""
    pre = "qwen2"
    setUp, tearDown, calls, starts, request = Gateway.setUp, Gateway.tearDown, Gateway.calls, Gateway.starts, Gateway.request

    template, ctx, small_tokens, extra, arch = TEMPLATE, 256, QWEN_TOKENS, (), "qwen3next"

    def prepare(self, cfg):
        gguf(os.path.join(self.tmp, "big.gguf"), self.pre, QWEN_TOKENS, self.template)
        gguf(os.path.join(self.tmp, "small.gguf"), self.pre, self.small_tokens, self.template, self.extra, self.arch)
        cfg["ctx"] = self.ctx
        cfg["verified_templates"] = [TEMPLATE_SHA]

    def stop_engine(self):
        subprocess.run(FAKE + ["stop", "x"], env=self.env)

    def send(self, *texts):
        messages = [{"role": "user", "content": t} for t in texts]
        return self.request("POST", "/v1/chat/completions", {"model": "x", "stream": True, "messages": messages})

    def test_a_prompt_that_fills_the_window_is_refused_without_a_load(self):
        status, _, body = self.send(" word" * 400 + " end")
        self.assertEqual(status, 400, body)
        err = json.loads(body)["error"]
        self.assertEqual((err["type"], err["n_ctx"], err["n_prompt_tokens"]), ("exceed_context_size_error", self.ctx, 400))
        self.assertEqual(self.starts(), [])
        self.assertEqual(json.loads(self.request("GET", "/status")[2])["window_check"], True)

    def test_a_running_engine_decides_for_itself(self):
        self.assertEqual(self.send(" word" * 10)[0], 200)  # an engine is now up
        status, served, _ = self.send(" word" * 400 + " end")
        self.assertEqual((status, served), (200, "big-model"))

    def test_an_engine_systemd_cannot_vouch_for_is_not_bypassed(self):
        self.assertEqual(self.send(" word" * 10)[0], 200)  # an engine is now up
        open(os.path.join(self.tmp, "systemd_broken"), "w").close()
        try:
            status, served, _ = self.send(" word" * 400 + " end")
            self.assertEqual((status, served), (200, "big-model"))
        finally:
            os.remove(os.path.join(self.tmp, "systemd_broken"))

    def test_a_model_file_replaced_since_startup_is_not_trusted(self):
        path = os.path.join(self.tmp, "big.gguf")
        gguf(path + ".new", self.pre, QWEN_TOKENS, "{{ 'x' }}")
        os.replace(path + ".new", path)
        _, _, body = self.send(" word" * 400 + " end")
        self.assertNotIn("exceed_context_size_error", body)

    def test_a_memory_refusal_comes_first(self):
        meminfo(self.meminfo, 1)
        status, _, body = self.send(" word" * 400 + " end")
        self.assertEqual(status, 503, body); self.assertNotIn("exceed_context_size_error", body)

    def test_a_block_set_during_the_stop_check_still_wins(self):
        open(os.path.join(self.tmp, "block_on_show"), "w").write("GPU window")
        status, _, body = self.send(" word" * 400 + " end")
        self.assertEqual(status, 503, body); self.assertIn("GPU window", body)
        self.assertEqual(self.starts(), [])

    def test_a_block_set_during_the_stop_check_wins_even_unsure(self):
        os.remove(os.path.join(self.tmp, "small.gguf"))  # changed since startup: not sure
        open(os.path.join(self.tmp, "block_on_show"), "w").write("GPU window")
        status, _, body = self.send(" word" * 400 + " end")
        self.assertEqual(status, 503, body); self.assertIn("GPU window", body)
        self.assertEqual(self.starts(), [])

    def test_an_operator_block_comes_first(self):
        open(self.block, "w").write("GPU window")
        status, _, body = self.send(" word" * 400 + " end")
        self.assertEqual(status, 503, body); self.assertIn("GPU window", body)

    def test_an_engine_starting_up_decides_for_itself(self):
        open(os.path.join(self.tmp, "systemd_activating"), "w").close()
        try:
            _, _, body = self.send(" word" * 400 + " end")
            self.assertNotIn("exceed_context_size_error", body)
        finally:
            os.remove(os.path.join(self.tmp, "systemd_activating"))

    def test_a_scalar_messages_value_still_gets_an_answer(self):
        # The window check lets it through (the block then answers, not a crash).
        open(self.block, "w").write("test")
        status, _, body = self.request("POST", "/v1/chat/completions", {"model": "x", "messages": 1})
        self.assertEqual(status, 503, body)

    def test_a_prompt_that_may_fit_reaches_the_engine(self):
        # 256 floor tokens may fit: the engine pads its window up to a multiple of 256.
        status, served, _ = self.send(" word" * 256)
        self.assertEqual((status, served), (200, "big-model"))

    def test_only_a_plain_chat_request_is_checked(self):
        msgs = [{"role": "user", "content": " word" * 400 + " end"}]
        for path, extra in [("/v1/completions", {"prompt": "hi"}),
                            ("/v1/chat/completions", {"chat_template_kwargs": {"messages": []}})]:
            status, _, body = self.request("POST", path, dict({"model": "x", "messages": msgs}, **extra))
            self.assertEqual(status, 200, (path, body))
            self.stop_engine()

    def test_the_floor_counts_only_what_must_be_a_token(self):
        cases = [
            ("<|im_start|>" * 300, 0),                    # special tokens are split out first
            ("<|object_ref_start|>" * 300, 0),            # none of their inner runs count
            ("x " + "1" * 300 + " y", 300),                 # every digit is a token
            ("é" + " ab" * 300 + "é", 299),                # a run touching non-ASCII is not counted
            ("start" + " ab" * 300, 299),                  # nor one at the text's edge
            ("I'm" * 300, 299),                            # "'m" is a pre-token of its own
            (" <|fim_prefix|>" * 300 + " ", 0),          # a normal vocab entry the engine may promote to special
        ]
        for text, floor in cases:
            status, _, body = self.send(text)
            if floor > 256:
                self.assertEqual(status, 400, text[:20])
                self.assertEqual(json.loads(body)["error"]["n_prompt_tokens"], floor, text[:20])
            else:
                self.assertEqual(status, 200, text[:20])
                self.stop_engine()
        # Floors add up over messages.
        status, _, body = self.send(" ab" * 150 + " ", " ab" * 150 + " ")
        self.assertEqual((status, json.loads(body)["error"]["n_prompt_tokens"]), (400, 300))


class GateBudget(unittest.TestCase):
    ctx, pre, template, small_tokens, extra, arch = 32768, "qwen2", TEMPLATE, QWEN_TOKENS, (), "qwen3next"
    setUp, tearDown, calls, starts, request = Gateway.setUp, Gateway.tearDown, Gateway.calls, Gateway.starts, Gateway.request
    prepare = Window.prepare

    def test_gate_budget_holds_before_cold_start_or_warm_dispatch(self):
        # Match the frozen critic's character count, proven prompt floor and output cap.
        words = " word" * 8927 + " "
        text = words + "\u2500" * (98777 - len(words))
        payload = {"model": "x", "stream": True, "max_tokens": 32768,
                   "messages": [{"role": "user", "content": text}]}
        for starts in (0, 1):
            status, served, body = self.request("POST", "/v1/chat/completions", payload)
            self.assertEqual((status, served), (400, None), body)
            err = json.loads(body)["error"]
            self.assertEqual((err["n_ctx"], err["n_prompt_tokens"], err["n_requested_output_tokens"]),
                             (32768, 8927, 32768))
            self.assertIn("HOLD: CPU fallback", err["message"])
            self.assertEqual(len(self.starts()), starts)
            if starts == 0:
                small = {**payload, "max_tokens": 512, "messages": [{"role": "user", "content": " word " * 10}]}
                self.assertEqual(self.request("POST", "/v1/chat/completions", small)[0], 200)


class WindowOtherTokenizer(Window):
    """A model whose pre-tokenizer is not verified: nothing is refused here."""
    pre = "llama-bpe"

    def test_a_prompt_that_fills_the_window_is_refused_without_a_load(self):
        status, served, _ = self.send(" word" * 400 + " end")
        self.assertEqual((status, served), (200, "big-model"))
        self.assertEqual(json.loads(self.request("GET", "/status")[2])["window_check"], False)

    def test_the_floor_counts_only_what_must_be_a_token(self):
        pass

    def test_a_block_set_during_the_stop_check_still_wins(self):
        pass  # no stop check without the window check

    def test_a_block_set_during_the_stop_check_wins_even_unsure(self):
        pass


class WindowUnverifiedTemplate(WindowOtherTokenizer):
    """A qwen2 model whose chat template is not verified: nothing refused."""
    pre, template = "qwen2", "{{ messages[-1].content }}"


class WindowNativeContext(WindowOtherTokenizer):
    """`ctx: 0` (the model's native window, unknown here): nothing refused."""
    pre, ctx = "qwen2", 0

    def test_a_prompt_that_fills_the_window_is_refused_without_a_load(self):
        status, served, _ = self.send(" word" * 400 + " end")
        self.assertEqual((status, served), (200, "big-model"))
        st = json.loads(self.request("GET", "/status")[2])
        self.assertEqual((st["window_check"], st["ctx"]), (False, 0))


class WindowPerModelSpecials(Window):
    """Each model's floor uses its own special tokens: text that is a special
    token only for one model is still counted for the other, and the request
    is refused only when every model's floor fills the window."""
    small_tokens = QWEN_TOKENS + [("<SPECIAL>", 4)]

    def test_the_floor_counts_only_what_must_be_a_token(self):
        # big: 300 runs ("ab", "SPECIAL"); small: 150 ("<SPECIAL>" is one token). The lower decides.
        status, _, body = self.send(" ab <SPECIAL>" * 150 + " ")
        self.assertEqual(status, 200, body)
        self.stop_engine()
        # big: 450 runs; small: 300. Both fill the window: refused with the lower.
        status, _, body = self.send(" ab cd <SPECIAL>" * 150 + " ")
        self.assertEqual((status, json.loads(body)["error"]["n_prompt_tokens"]), (400, 300), body)


class WindowUnalignedContext(Window):
    """`ctx: 200` runs as a 256-token window (padded): same refusals as 256."""
    ctx = 200


class MalformedGguf(unittest.TestCase):
    """A GGUF with absurd lengths only disables the check; the gateway serves."""
    setUp, tearDown, calls, starts, request = Gateway.setUp, Gateway.tearDown, Gateway.calls, Gateway.starts, Gateway.request

    def prepare(self, cfg):
        with open(os.path.join(self.tmp, "big.gguf"), "wb") as f:
            f.write(b"GGUF" + struct.pack("<IQQ", 3, 0, 1) + struct.pack("<Q", 2**64 - 1))
        # The other model is eligible on its own: only the malformed one turns the check off.
        gguf(os.path.join(self.tmp, "small.gguf"), "qwen2", QWEN_TOKENS)
        cfg["ctx"] = 64
        cfg["verified_templates"] = [TEMPLATE_SHA]

    def test_serves_with_the_check_off(self):
        self.assertEqual(self.request("GET", "/health")[0], 200)
        st = json.loads(self.request("GET", "/status")[2])
        self.assertFalse(st["window_check"])


class MalformedHugeArray(MalformedGguf):
    """A discarded array claiming 2**40 strings never allocates: the 64 MiB budget stops it."""

    def prepare(self, cfg):
        with open(os.path.join(self.tmp, "big.gguf"), "wb") as f:
            key = b"general.junk"
            f.write(b"GGUF" + struct.pack("<IQQ", 3, 0, 1) + struct.pack("<Q", len(key)) + key
                    + struct.pack("<I", 9) + struct.pack("<IQ", 8, 2**40) + struct.pack("<Q", 2**30) * 100)
        gguf(os.path.join(self.tmp, "small.gguf"), "qwen2", QWEN_TOKENS)
        cfg["ctx"] = 64
        cfg["verified_templates"] = [TEMPLATE_SHA]


class WindowSpecialAcrossEdges(WindowOtherTokenizer):
    """A special token that is not a plain `<...>` could span a content edge
    in the rendered prompt: such a model is not checked."""
    pre, small_tokens = "qwen2", QWEN_TOKENS + [("\n" + "1" * 70, 4)]



class WindowToolUseTemplate(WindowOtherTokenizer):
    """A named template (`.tool_use`) the engine may pick per request is not verified: not checked."""
    pre, extra = "qwen2", [("tokenizer.chat_template.tool_use", 8, lambda string: string("{{ tools }}"))]


class WindowContextShiftArchitecture(WindowOtherTokenizer):
    """A non-recurrent model may shift context instead of refusing: not checked."""
    pre, arch = "qwen2", "qwen3"


class WindowTemplateFlagSpelling(WindowOtherTokenizer):
    """`--chat_template` is `--chat-template` to the engine: the model is not checked."""
    pre = "qwen2"

    def prepare(self, cfg):
        Window.prepare(self, cfg)
        cfg["models"][0]["args"] = ["--chat_template=chatml"]


class WindowOtherTokenizerModel(WindowOtherTokenizer):
    """`pre: qwen2` only applies to the BPE (`gpt2`) tokenizer: another model type is not checked."""
    pre = "qwen2"

    def prepare(self, cfg):
        Window.prepare(self, cfg)
        gguf(os.path.join(self.tmp, "small.gguf"), "qwen2", QWEN_TOKENS, tok_model="llama")


class WindowEngineArgs(WindowOtherTokenizer):
    """Any extra engine arg (e.g. `-okv`, `--hf-repo`) could change what is checked: not checked."""
    pre = "qwen2"

    def prepare(self, cfg):
        Window.prepare(self, cfg)
        cfg["models"][0]["args"] = ["--no-warmup"]


class EngineEnv(Gateway):
    """LLAMA_ARG_* (from the user manager or a unit drop-in) never reaches the
    engine: it could set reserved flags or swap the model or template."""
    extra_env = {"LLAMA_ARG_HF_REPO": "x/y", "LLAMA_ARG_N_GPU_LAYERS": "99"}

    def test_the_engine_gets_no_engine_args_from_its_environment(self):
        self.assertEqual(self.request("POST", "/v1/chat/completions",
                                      {"model": "x", "messages": [{"role": "user", "content": "hi"}]})[0], 200)
        self.assertEqual(open(os.path.join(self.tmp, "engine_env")).read(), "")


class WindowSlowProbe(unittest.TestCase):
    """An inconclusive overflow probe leaves the launch as fresh as today's."""
    setUp, tearDown, calls, starts, request = Gateway.setUp, Gateway.tearDown, Gateway.calls, Gateway.starts, Gateway.request
    send = Window.send
    pre, template, ctx, small_tokens, extra, arch = Window.pre, Window.template, Window.ctx, Window.small_tokens, Window.extra, Window.arch

    def prepare(self, cfg):
        Window.prepare(self, cfg)
        cfg["ready_secs"] = 2

    def test_the_launch_gets_its_full_readiness_time(self):
        os.remove(os.path.join(self.tmp, "small.gguf"))  # changed since startup: unsure
        open(os.path.join(self.tmp, "show_delay"), "w").write("2.5")
        status, served, _ = self.send(" word" * 400 + " end")
        self.assertEqual((status, served), (200, "big-model"))


    def test_admission_after_the_probe_is_fresh(self):
        os.utime(os.path.join(self.tmp, "small.gguf"), (1, 1))  # changed since startup: unsure
        meminfo(os.path.join(self.tmp, "meminfo_on_show"), 5)  # neither model fits any more
        status, _, body = self.send(" word" * 400 + " end")
        self.assertEqual(status, 503, body); self.assertIn("MemAvailable", body)
        self.assertEqual(self.starts(), [])


class WindowRelativePath(WindowOtherTokenizer):
    """A relative model path could open another file in the engine's unit: not checked."""
    pre = "qwen2"

    def prepare(self, cfg):
        Window.prepare(self, cfg)
        cfg["models"][1]["path"] = os.path.relpath(cfg["models"][1]["path"])


class EngineRelativeBin(Gateway):
    """A relative `server_bin` is the gateway's, not the unit's working directory's."""

    def prepare(self, cfg):
        cfg["server_bin"] = os.path.join(".", os.path.relpath(os.path.join(HERE, "fake_engine.py")))

    def test_the_engine_launches(self):
        status, served, _ = self.request("POST", "/v1/chat/completions",
                                         {"model": "x", "messages": [{"role": "user", "content": "hi"}]})
        self.assertEqual((status, served), (200, "big-model"))


class EngineBinResolution(unittest.TestCase):
    """server_bin resolves as systemd-run resolves it: `..` kept as written,
    systemd's default search path when PATH is unset."""

    def test_resolution(self):
        import importlib.util
        tmp = tempfile.mkdtemp(); cfg = os.path.join(tmp, "c.json")
        json.dump({"server_bin": "x", "models": []}, open(cfg, "w"))
        old = dict(os.environ)
        try:
            os.environ["CPU_REVIEW_CONFIG"] = cfg
            spec = importlib.util.spec_from_file_location("gw", os.path.join(HERE, "..", "cpu-review-gateway.py"))
            gw = importlib.util.module_from_spec(spec); spec.loader.exec_module(gw)
            gw.SERVER_BIN = "/var/../bin/sh"
            self.assertEqual(gw.engine_bin(), "/var/../bin/sh")
            gw.SERVER_BIN = "a/../b"
            self.assertEqual(gw.engine_bin(), os.getcwd() + "/a/../b")
            gw.SERVER_BIN = "env"
            os.environ.pop("PATH")
            self.assertTrue(gw.engine_bin().startswith("/usr/"), gw.engine_bin())
        finally:
            os.environ.clear(); os.environ.update(old)


class OverflowDecision(unittest.TestCase):
    """The block and the model files are checked again right before the 400:
    a change while admission ran is not missed."""

    def setUp(self):
        import importlib.util
        self.tmp = tempfile.mkdtemp(); cfg = os.path.join(self.tmp, "c.json")
        self.model = os.path.join(self.tmp, "m.gguf"); gguf(self.model, "qwen2", QWEN_TOKENS)
        self.block = os.path.join(self.tmp, "block")
        json.dump({"server_bin": "x", "block_file": self.block, "verified_templates": [TEMPLATE_SHA],
                   "models": [{"alias": "m", "path": self.model, "kv_gib": 1}]}, open(cfg, "w"))
        old = os.environ.get("CPU_REVIEW_CONFIG")
        os.environ["CPU_REVIEW_CONFIG"] = cfg
        try:
            spec = importlib.util.spec_from_file_location("gw", os.path.join(HERE, "..", "cpu-review-gateway.py"))
            self.gw = gw = importlib.util.module_from_spec(spec); spec.loader.exec_module(gw)
        finally:
            os.environ.pop("CPU_REVIEW_CONFIG") if old is None else os.environ.update(CPU_REVIEW_CONFIG=old)
        self.assertTrue(gw.WINDOW_CHECK)
        gw.engine_alias = lambda: None
        gw.unit_active = lambda: False
        gw.engine_stopped = lambda: (True, "")
        gw.start_engine = lambda model: self.fail("no launch expected")

    def admitting(self, meanwhile):
        real = self.gw.admission
        def admission(every=False):
            meanwhile()
            return real(every)
        self.gw.admission = admission
        self.gw.mem_available_gib = lambda: 64.0

    def test_untouched_it_refuses(self):
        self.admitting(lambda: None)
        self.assertIs(self.gw.ensure_engine(True)[1], self.gw.OVERFLOW)

    def test_a_block_set_meanwhile_wins(self):
        self.admitting(lambda: open(self.block, "w").write("GPU window"))
        self.assertIn("GPU window", self.gw.ensure_engine(True)[1])

    def test_a_model_replaced_meanwhile_is_not_judged(self):
        self.gw.start_engine = lambda model: (1, "launched")
        self.admitting(lambda: os.utime(self.model, (1, 1)))
        self.assertIn("failed to launch: launched", self.gw.ensure_engine(True)[1])


BARE_BIN = tempfile.mkdtemp()
os.symlink(os.path.join(HERE, "fake_engine.py"), os.path.join(BARE_BIN, "fake-llama-server"))


class EngineBareName(Gateway):
    """A bare `server_bin` is found on PATH, as systemd-run finds it."""
    extra_env = {"PATH": BARE_BIN + os.pathsep + os.environ.get("PATH", "")}

    def prepare(self, cfg):
        cfg["server_bin"] = "fake-llama-server"

    def test_the_engine_launches(self):
        open(os.path.join(self.tmp, "unit_path"), "w").write("/usr/bin:/bin")
        status, served, _ = self.request("POST", "/v1/chat/completions",
                                         {"model": "x", "messages": [{"role": "user", "content": "hi"}]})
        self.assertEqual((status, served), (200, "big-model"))


class MalformedTokenEntries(MalformedGguf):
    """Token entries that are not strings only disable the check."""

    def prepare(self, cfg):
        nested = lambda string: struct.pack("<IQ", 9, len(QWEN_TOKENS)) + b"".join(
            struct.pack("<IQ", 8, 1) + string(t) for t, _ in QWEN_TOKENS)
        gguf(os.path.join(self.tmp, "big.gguf"), "qwen2", QWEN_TOKENS, extra=[("tokenizer.ggml.tokens", 9, nested)])
        gguf(os.path.join(self.tmp, "small.gguf"), "qwen2", QWEN_TOKENS)
        cfg["ctx"] = 64
        cfg["verified_templates"] = [TEMPLATE_SHA]


if __name__ == "__main__":
    unittest.main()
