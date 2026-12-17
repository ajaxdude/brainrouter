#!/bin/bash
# Install the CPU review fallback and switch Brainrouter's chains to
# Synthetic -> DeepInfra -> CPU. Run on fedora2 as papa (no sudo), in a quiet
# window. Loads no model: the engine starts only when a request reaches it.
#   deploy/cpu-review/install.sh <brainrouter binary to deploy>
#   deploy/cpu-review/install.sh --stage "<block reason>"
#     Gateway only, blocked: Brainrouter is not touched and no engine can
#     start until ~/.config/cpu-review/block is removed.
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
# The gateway binds only after any old engine has stopped (up to its 20 s stop
# timeout): poll for it instead of probing once.
wait_gateway() {  # <url>; prints the body
  for _ in $(seq 1 45); do curl -sf -m2 "$1" && return 0; sleep 1; done
  return 1
}
if [ "${1:-}" = "--stage" ]; then
  REASON=${2:?block reason, e.g. "staged; awaiting operator release"}
  mkdir -p ~/.config/cpu-review ~/.config/systemd/user ~/.local/bin
  [ -f ~/.config/cpu-review/config.json ] || cp "$HERE/config.json.example" ~/.config/cpu-review/config.json
  # The block and port the gateway will actually use.
  conf() { python3 -c 'import json,os,sys; c=json.load(open(os.path.expanduser("~/.config/cpu-review/config.json"))); print(os.path.join(os.path.expanduser("~"), os.path.expanduser(c.get("block_file","~/.config/cpu-review/block"))) if sys.argv[1]=="block" else int(c.get("listen_port",8740)))' "$1"; }
  BLOCK=$(conf block); PORT=$(conf port)
  mkdir -p "$(dirname "$BLOCK")"
  [ -e "$BLOCK" ] || printf '%s\n' "$REASON" > "$BLOCK"
  install -m 755 "$HERE/cpu-review-gateway.py" ~/.local/bin/
  install -m 644 "$HERE/cpu-review-gateway.service" ~/.config/systemd/user/
  systemctl --user daemon-reload
  systemctl --user enable cpu-review-gateway.service
  systemctl --user restart cpu-review-gateway.service
  st=$(wait_gateway "127.0.0.1:$PORT/status") || st=""
  echo "$st"
  echo "$st" | python3 -c 'import json,sys; s=json.load(sys.stdin); sys.exit(0 if s.get("blocked") and not s.get("would_start") else 1)' 2>/dev/null \
    || { echo "gateway block NOT confirmed; stopping it"; systemctl --user stop cpu-review-gateway.service; exit 1; }
  echo "STAGED (blocked: $(cat "$BLOCK")); Brainrouter unchanged"
  exit 0
fi
NEW_BIN=${1:?path to the reviewed brainrouter release binary}
LIVE_BIN=~/ai/projects/brainrouter/target/release/brainrouter
CFG=~/.config/brainrouter
STATE=~/.local/state/brainrouter
STAMP=$(date +%Y%m%d-%H%M%S)
BAK=~/.local/share/brdeploy/cpu-review-$STAMP
# Refuse before touching anything if either config cannot become the approved chain.
python3 "$HERE/apply_brainrouter_config.py" --check cpu-review "$CFG/brainrouter.yaml" "$CFG/brainrouter-headless.yaml"
mkdir -p "$BAK" ~/.config/cpu-review ~/.config/systemd/user ~/.local/bin

# 1. Backups and one-command rollbacks.
cp -p "$CFG/brainrouter.yaml" "$CFG/brainrouter-headless.yaml" "$STATE/providers.json" "$BAK/"
cp -p "$LIVE_BIN" "$BAK/brainrouter.bin"
cat > ~/.local/bin/brainrouter-config-rollback.sh <<RB
#!/bin/bash
# Restore the configs and provider registry from before the CPU fallback ($STAMP).
systemctl --user stop brainrouter
cp -p $BAK/brainrouter.yaml $BAK/brainrouter-headless.yaml $CFG/
cp -p $BAK/providers.json $STATE/providers.json
systemctl --user start brainrouter && sleep 3 && curl -s -m5 127.0.0.1:9099/health
RB
cat > ~/.local/bin/brainrouter-rollback.sh <<RB
#!/bin/bash
# Restore the brainrouter binary from before the CPU fallback deploy ($STAMP).
cp -p $BAK/brainrouter.bin $LIVE_BIN.rollback && mv -f $LIVE_BIN.rollback $LIVE_BIN && systemctl --user restart brainrouter && sleep 3 && curl -s -m5 127.0.0.1:9099/health
RB
chmod +x ~/.local/bin/brainrouter-config-rollback.sh ~/.local/bin/brainrouter-rollback.sh
echo "backups in $BAK"

# 2. Gateway (tiny, always on; the engine is a transient unit it starts).
install -m 755 "$HERE/cpu-review-gateway.py" ~/.local/bin/
[ -f ~/.config/cpu-review/config.json ] || cp "$HERE/config.json.example" ~/.config/cpu-review/config.json
install -m 644 "$HERE/cpu-review-gateway.service" ~/.config/systemd/user/
systemctl --user daemon-reload
systemctl --user enable --now cpu-review-gateway.service
wait_gateway 127.0.0.1:8740/v1/models >/dev/null || { echo "gateway not answering"; exit 1; }

# 3. Wait for a quiet window (no request in flight, no pending review).
quiet() {
  curl -s -m3 127.0.0.1:9099/api/inflight | grep -q '"requests":\[\]' || return 1
  s=$(curl -s -m3 127.0.0.1:9099/review/api/sessions) || return 1
  echo "$s" | grep -q '"sessions"' || return 1
  ! echo "$s" | grep -q '"status":"pending"'
}
ok=""
for n in $(seq 1 720); do
  if quiet; then sleep 2; if quiet; then ok=1; break; fi; fi
  sleep 3
done
[ -n "$ok" ] || { echo "no quiet window in 60 min; nothing changed in Brainrouter"; exit 1; }
echo "quiet at $(date +%r)"
# New gateway code takes effect now, with nothing in flight.
systemctl --user restart cpu-review-gateway.service
wait_gateway 127.0.0.1:8740/v1/models >/dev/null || { echo "gateway not answering after restart"; exit 1; }
# 4. The chains (validated in full before either file is written; the daemon
# reads them at the restart below), then the provider record via the running
# daemon. A failure in either leaves nothing half-applied.
python3 "$HERE/apply_brainrouter_config.py" cpu-review "$CFG/brainrouter.yaml" "$CFG/brainrouter-headless.yaml"
# The reviewed CLI (it has --price); the running daemon stores the record.
"$NEW_BIN" cli provider add cpu --base-url http://127.0.0.1:8740/v1 --lan-peer --model cpu-review --price 0,0 \
  || { echo "PROVIDER ADD FAILED - restoring configs"; cp -p "$BAK/brainrouter.yaml" "$BAK/brainrouter-headless.yaml" "$CFG/"; exit 1; }

# 5. Binary + restart, with automatic rollback.
cp "$NEW_BIN" "$LIVE_BIN.new" && mv -f "$LIVE_BIN.new" "$LIVE_BIN"
echo "restart at $(date +%r)"
systemctl --user restart brainrouter
for i in $(seq 1 20); do sleep 1; curl -sf -m2 127.0.0.1:9099/health >/dev/null && break; done
if ! curl -sf -m2 127.0.0.1:9099/health >/dev/null; then
  echo "HEALTH FAILED - rolling back"; ~/.local/bin/brainrouter-config-rollback.sh; ~/.local/bin/brainrouter-rollback.sh; exit 1
fi
hdr=$(curl -s -m150 -D - -o /dev/null 127.0.0.1:9099/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"model":"cloud","messages":[{"role":"user","content":"Reply with the word ok."}],"max_tokens":8}')
echo "$hdr" | grep -i '^HTTP\|x-brainrouter'
echo "$hdr" | grep -q '^HTTP/1.1 200' || { echo "CHAT CHECK FAILED - rolling back"; ~/.local/bin/brainrouter-config-rollback.sh; ~/.local/bin/brainrouter-rollback.sh; exit 1; }
echo DEPLOY-OK
