#!/bin/bash
# Install the CPU review fallback and switch Brainrouter's chains to
# Synthetic -> DeepInfra -> CPU. Run on fedora2 as papa (no sudo), in a quiet
# window. Loads no model: the engine starts only when a request reaches it.
#   deploy/cpu-review/install.sh <brainrouter binary to deploy>
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
NEW_BIN=${1:?path to the reviewed brainrouter release binary}
LIVE_BIN=~/ai/projects/brainrouter/target/release/brainrouter
CFG=~/.config/brainrouter
STATE=~/.local/state/brainrouter
STAMP=$(date +%Y%m%d-%H%M%S)
BAK=~/.local/share/brdeploy/cpu-review-$STAMP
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
sleep 1
curl -sf -m2 127.0.0.1:8740/v1/models >/dev/null || { echo "gateway not answering"; exit 1; }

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
# 4. Provider record (via the running daemon) and the chains.
"$LIVE_BIN" cli provider add cpu --base-url http://127.0.0.1:8740/v1 --lan-peer --model cpu-review
python3 "$HERE/apply_brainrouter_config.py" cpu-review "$CFG/brainrouter.yaml" "$CFG/brainrouter-headless.yaml"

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
