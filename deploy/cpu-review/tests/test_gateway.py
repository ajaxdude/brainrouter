"""Tests for cpu-review-gateway.py against a fake engine and fake systemd."""
import http.client, json, os, socket, subprocess, sys, tempfile, time, unittest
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
        cfg_path = os.path.join(self.tmp, "config.json"); json.dump(cfg, open(cfg_path, "w"))
        self.env = dict(os.environ, CPU_REVIEW_CONFIG=cfg_path, FAKE_STATE=self.tmp)
        self.proc = subprocess.Popen([sys.executable, os.path.join(HERE, "..", "cpu-review-gateway.py")], env=self.env,
                                     stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        for _ in range(100):
            try:
                socket.create_connection(("127.0.0.1", self.gw), 0.1).close(); break
            except OSError:
                time.sleep(0.05)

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
                     "--rpc", "--model-draft", "-ngld", "--gpu-layers-draft=99", "--device-draft"]:
            tmp = tempfile.mkdtemp(); cfg = os.path.join(tmp, "c.json")
            json.dump({"server_bin": "x", "models": [{"alias": "m", "path": "p", "args": [flag]}]}, open(cfg, "w"))
            run = subprocess.run([sys.executable, os.path.join(HERE, "..", "cpu-review-gateway.py")],
                                 env=dict(os.environ, CPU_REVIEW_CONFIG=cfg), capture_output=True, text=True, timeout=10)
            self.assertNotEqual(run.returncode, 0, flag); self.assertIn(flag, run.stderr)


if __name__ == "__main__":
    unittest.main()
