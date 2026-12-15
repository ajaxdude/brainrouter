#!/usr/bin/env bash
# Pimp review-correlation rehearsal: a real brainrouter binary on an isolated
# port and state dir, mock upstreams only (no quota, no live service). Arms a
# `row=<id> head=<hex>` drill, sends one Pimp-tagged seat request over HTTP,
# and prints the joined pimp-trace.jsonl records.
#   usage: rehearse.sh <brainrouter-binary> [port]
set -euo pipefail
BIN=${1:?brainrouter binary}
PORT=${2:-19199}
MOCK_PORT=$((PORT + 1))
HERE=$(cd "$(dirname "$0")" && pwd)
ROOT=$(mktemp -d "${TMPDIR:-/tmp}/pimp-trace-XXXXXX")
export HOME=$ROOT/home XDG_CONFIG_HOME=$ROOT/config XDG_STATE_HOME=$ROOT/state XDG_DATA_HOME=$ROOT/data XDG_RUNTIME_DIR=$ROOT/run
mkdir -p "$HOME" "$XDG_CONFIG_HOME/brainrouter" "$XDG_STATE_HOME/brainrouter" "$XDG_DATA_HOME" "$XDG_RUNTIME_DIR"
cleanup() { kill "${BR_PID:-}" "${MOCK_PID:-}" 2>/dev/null || true; }
trap cleanup EXIT

for port in "$PORT" "$MOCK_PORT"; do
  if curl -s -m 2 -o /dev/null "http://127.0.0.1:$port/"; then
    echo "port $port is already in use; pick another (never rehearse against a running daemon)" >&2; exit 1
  fi
done
python3 "$HERE/mock_upstream.py" "$MOCK_PORT" & MOCK_PID=$!
cat > "$XDG_STATE_HOME/brainrouter/providers.json" <<JSON
{"schema_version": 0, "providers": [
 {"id": "syn", "kind": "openai-compatible", "base_url": "http://127.0.0.1:$MOCK_PORT/syn/v1", "auto": false,
  "models": [{"id": "model-a", "ctx": 0, "tools": true, "tier": "balanced"}], "lan_peer": false, "enabled": true},
 {"id": "deep", "kind": "openai-compatible", "base_url": "http://127.0.0.1:$MOCK_PORT/deep/v1", "auto": false,
  "models": [{"id": "model-b", "ctx": 0, "tools": true, "tier": "balanced"}], "lan_peer": false, "enabled": true}
]}
JSON
cat > "$XDG_CONFIG_HOME/brainrouter/brainrouter.yaml" <<YAML
swap:
  base_url: http://127.0.0.1:9/v1
  fallback_model: none
cloud:
  fallback_chain:
    - cloud/deep/model-b
  local_fallback: false
YAML
"$BIN" serve --config "$XDG_CONFIG_HOME/brainrouter/brainrouter.yaml" --socket "$XDG_RUNTIME_DIR/br.sock" \
  --tcp-addr "127.0.0.1:$PORT" >"$ROOT/daemon.log" 2>&1 & BR_PID=$!
for _ in $(seq 1 100); do curl -sf "http://127.0.0.1:$PORT/health" >/dev/null && break; sleep 0.1; done
alive() { kill -0 "$BR_PID" 2>/dev/null && kill -0 "$MOCK_PID" 2>/dev/null || { echo "a rehearsal child exited; see $ROOT/daemon.log" >&2; exit 1; }; }
alive

HEAD_SHA=0123456789abcdef0123456789abcdef01234567
echo "1 row=R7 head=$HEAD_SHA" > "$XDG_CONFIG_HOME/brainrouter/.t" && mv "$XDG_CONFIG_HOME/brainrouter/.t" "$XDG_CONFIG_HOME/brainrouter/inject-429-syn"
send() { # path request-id head body
  curl -sS -N -m 30 "http://127.0.0.1:$PORT$1" -H 'content-type: application/json' \
    -H 'X-Pimp-Seat: ray' -H "X-Pimp-Request-Id: $2" -H 'X-Pimp-Review-Row: R7' -H "X-Pimp-Review-Head: $3" -d "$4"
}
CHAT='{"model":"cloud/syn/model-a","stream":true,"messages":[{"role":"user","content":"hi"}]}'
MSG='{"model":"cloud/syn/model-a","max_tokens":64,"stream":true,"messages":[{"role":"user","content":"hi"}]}'
expect() { # label want got
  [ "$3" = "$2" ] || { echo "FAIL $1: expected '$2', got '$3'" >&2; exit 1; }
  echo "ok   $1: $3"
}
# One request: curl must succeed and the stream must end with its terminal
# event ([DONE] for chat, message_stop for messages); prints the answer.
answer() { # path request-id head body
  local out
  out=$(send "$@") || { echo "FAIL curl exited $? for $2" >&2; exit 1; }
  # An SSE error event or frame fails the request even if a terminal
  # marker follows (events split on blank lines, any line ending).
  if ! python3 -c '
import json, re, sys
text = sys.stdin.read().replace("\r\n", "\n").replace("\r", "\n")
for block in re.split(r"\n\n+", text):
    event, data = None, []
    for line in block.split("\n"):
        field, _, value = line.partition(":")
        value = value[1:] if value.startswith(" ") else value
        if field == "event":
            event = value
        elif field == "data":
            data.append(value)
    if event == "error":
        sys.exit(1)
    payload = "\n".join(data)
    if not payload or payload == "[DONE]":
        continue
    try:
        frame = json.loads(payload)
    except ValueError:
        continue
    if isinstance(frame, dict) and (frame.get("error") is not None or frame.get("type") == "error"):
        sys.exit(1)' <<<"$out"; then echo "FAIL $2: SSE error event" >&2; exit 1; fi
  case "$1" in
    /v1/messages) grep -qx 'event: message_stop' <<<"$out" || { echo "FAIL $2: no message_stop event" >&2; exit 1; } ;;
    *) grep -qx 'data: \[DONE\]' <<<"$out" || { echo "FAIL $2: no [DONE]" >&2; exit 1; } ;;
  esac
  grep -o 'ok from [a-z]*/model-[a-z]' <<<"$out" | head -1
}
got=$(answer /v1/chat/completions req-old ffffffffffffffffffffffffffffffffffffffff "$CHAT"); expect "other head untouched" "ok from syn/model-a" "$got"
got=$(answer /v1/chat/completions req-42 "$HEAD_SHA" "$CHAT"); expect "row+head drill fails over" "ok from deep/model-b" "$got"
echo "1 seat=ray" > "$XDG_CONFIG_HOME/brainrouter/.t" && mv "$XDG_CONFIG_HOME/brainrouter/.t" "$XDG_CONFIG_HOME/brainrouter/inject-429-syn"
got=$(answer /v1/messages req-43 "$HEAD_SHA" "$MSG"); expect "/v1/messages seat drill fails over" "ok from deep/model-b" "$got"
alive
[ ! -e "$XDG_CONFIG_HOME/brainrouter/inject-429-syn" ] || { echo "FAIL drill not spent" >&2; exit 1; }
python3 - "$XDG_STATE_HOME/brainrouter/pimp-trace.jsonl" "$HEAD_SHA" <<'PY'
import json, sys
records = [json.loads(line) for line in open(sys.argv[1])]
head = sys.argv[2]
def shape(rid):
    rows = [r for r in records if r["request_id"] == rid]
    for r in rows:
        assert (r["seat"], r["row"]) == ("ray", "R7"), r
        assert "error" not in r, "no upstream text is persisted: %r" % r
    return [(r["event"], r.get("hop"), r["provider"], r.get("model")) for r in rows], {r["head"] for r in rows}
want = [("injected", None, "syn", None), ("failed", 0, "syn", "model-a"), ("served", 1, "deep", "model-b")]
assert shape("req-old") == ([("served", 0, "syn", "model-a")], {"f" * 40}), shape("req-old")
for rid in ("req-42", "req-43"):
    got, heads = shape(rid)
    assert got == want and heads == {head}, (rid, got, heads)
print("ok   pimp-trace.jsonl joins injected -> failed hop 0 -> served hop 1 on request_id, seat, row, head")
PY
echo "== records:"; cat "$XDG_STATE_HOME/brainrouter/pimp-trace.jsonl"
echo "PASS (state: $ROOT)"
