#!/usr/bin/env python3
"""Test stand-in for llama-server: honours --port/--alias, loads briefly, streams SSE."""
import http.server, json, os, sys, time
argv = sys.argv
PORT = int(argv[argv.index("--port") + 1]); ALIAS = argv[argv.index("--alias") + 1]
LOAD = float(os.environ.get("FAKE_LOAD_SECS", "1")); born = time.time()
if "FAKE_STATE" in os.environ:  # what engine args the environment still carries
    open(os.path.join(os.environ["FAKE_STATE"], "engine_env"), "w").write(" ".join(k for k in os.environ if k.startswith("LLAMA_ARG_")))
class H(http.server.BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    def log_message(self, *a): pass
    def reply(self, status, obj):
        b = json.dumps(obj).encode(); self.send_response(status); self.send_header("content-length", str(len(b))); self.end_headers(); self.wfile.write(b)
    def do_GET(self):
        if time.time() - born < LOAD: return self.reply(503, {"error": "loading"})
        if self.path.startswith("/v1/models"): return self.reply(200, {"data": [{"id": ALIAS}]})
        self.reply(200, {"status": "ok"})
    def do_POST(self):
        req = json.loads(self.rfile.read(int(self.headers["content-length"])))
        with open(os.path.join(os.environ.get("FAKE_STATE", "/tmp"), "posts.log"), "a") as f:
            f.write(json.dumps(req["messages"]) + "\n")
        if req["messages"] and req["messages"][0].get("content") == "hang":
            time.sleep(60)  # a long silent prefill
        if req["messages"] and req["messages"][0].get("content") == "midhang":
            self.send_response(200); self.send_header("content-type", "text/event-stream"); self.send_header("connection", "close"); self.end_headers()
            self.wfile.write(b'data: {"choices":[{"delta":{"content":"x"}}]}\n\n'); self.wfile.flush()
            time.sleep(60); return
        self.send_response(200); self.send_header("content-type", "text/event-stream"); self.send_header("connection", "close"); self.end_headers()
        for word in ("LGTM", " from ", req["model"]):
            chunk = {"model": ALIAS, "choices": [{"index": 0, "delta": {"content": word}}]}
            self.wfile.write(f"data: {json.dumps(chunk)}\n\n".encode()); self.wfile.flush(); time.sleep(0.05)
        self.wfile.write(b"data: [DONE]\n\n"); self.wfile.flush(); self.close_connection = True
http.server.ThreadingHTTPServer(("127.0.0.1", PORT), H).serve_forever()
