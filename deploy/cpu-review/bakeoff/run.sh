#!/bin/bash
# Usage: run.sh <gguf> <label> '<extra request JSON fields>' [server args...]
# e.g. run.sh GLM.gguf glm-nothink '{"chat_template_kwargs":{"enable_thinking":false}}'
# Runs at nice 19 on THREADS (default 8) so a live voyage keeps its CPU.
# Check MemAvailable >= model + 12 GiB (KV + 8 GiB headroom) first; refuses otherwise.
set -u
M=$1; L=$2; EXTRA=$3; shift 3
HERE=$(cd "$(dirname "$0")" && pwd); OUT=/data/models/cpu-review/bake10/$L; mkdir -p "$OUT"
need=$(( $(stat -c %s "$M") / 1073741824 + 12 ))
avail=$(awk '/MemAvailable/{print int($2/1048576)}' /proc/meminfo)
[ "$avail" -ge "$need" ] || { echo "MemAvailable ${avail} GiB < ${need}: refusing"; exit 1; }
nice -n 19 ~/ai/ik_llama.cpp/build/bin/llama-server -m "$M" --alias "$L" --host 127.0.0.1 --port 8751 -t ${THREADS:-8} -c 32768 --parallel 1 --jinja "$@" > "$OUT/server.log" 2>&1 &
SP=$!
# Watchdog: the live engine may grow; never let this run eat the 8 GiB headroom.
( while kill -0 $SP 2>/dev/null; do
    a=$(awk '/MemAvailable/{print int($2/1048576)}' /proc/meminfo)
    if [ "$a" -lt 8 ]; then echo "MemAvailable ${a} GiB < 8: aborting $L" | tee "$OUT/aborted"; kill $SP; fi
    sleep 2
  done ) &
WD=$!
trap 'kill $SP $WD 2>/dev/null' EXIT
until curl -sf http://127.0.0.1:8751/health >/dev/null; do sleep 0.5; kill -0 $SP || exit 1; done
python3 - "$HERE/cases.json" "$OUT" "$EXTRA" <<'PY'
import json, sys, time, urllib.request
cases, out, extra = json.load(open(sys.argv[1])), sys.argv[2], json.loads(sys.argv[3])
for c in cases:
    body = {"model": "x", "messages": [{"role": "user", "content": c["prompt"]}], "max_tokens": 8192, "temperature": 0.2, **extra}
    t = time.time()
    req = urllib.request.Request("http://127.0.0.1:8751/v1/chat/completions", json.dumps(body).encode(), {"content-type": "application/json"})
    try:
        resp = json.load(urllib.request.urlopen(req, timeout=900))
    except Exception as e:
        resp = {"error": str(e)}
    resp["wall_s"] = round(time.time() - t, 1)
    json.dump(resp, open(f"{out}/{c['id']}.json", "w"))
    print(c["id"], resp["wall_s"], "s", (resp.get("usage") or {}).get("completion_tokens"), flush=True)
PY
echo "VmHWM $(grep VmHWM /proc/$SP/status)" | tee "$OUT/rss.txt"
python3 "$HERE/score.py" "$HERE/cases.json" "$OUT" | tee "$OUT/score.txt"
