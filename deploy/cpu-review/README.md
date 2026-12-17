# CPU review fallback (ik_llama.cpp)

The last hop of the cloud chat and review chains: Synthetic -> DeepInfra ->
`cloud/cpu/cpu-review`. `cpu` is a `lan_peer` provider pointing at
`cpu-review-gateway` on 127.0.0.1:8740. Brainrouter gives this final LAN hop
the whole first-output budget (src/router.rs), and it records the model that
actually answered, which the gateway sets.

- **Gateway** (`cpu-review-gateway.py`, user unit `cpu-review-gateway`): it is
  always on and tiny, and answers `/v1/models` instantly. It starts the engine
  only for a real request. It reuses a running engine, or else takes the first
  model in `config.json` that fits: MemAvailable must be at least the GGUF size
  (all shards) + `kv_gib` + `floor_gib` (8 GiB). If nothing fits, the request
  gets a clear 503 and nothing loads. `GET /status` shows the same decision
  without starting anything: blocked, serving, the model a request would
  start, or the MemAvailable refusal with each model's need.
- **Engine**: llama-server, CPU-only, run as the transient unit
  `cpu-review-llm` via `systemd-run --user`. It uses mmap, never `--mlock`, and
  runs with `--parallel 1` and `-ngl 0`; a model's `args` may not set GPU placement
  flags (`-ngl`, `--device`, `--split-mode`, `-ot`, `--rpc`), a draft model or its offload. The gateway stops it after `idle_secs` (600 s)
  without requests. A caller that disconnects cancels its generation.
- **Operator block** (for GPU windows): `echo "reason" > ~/.config/cpu-review/block`,
  then `systemctl --user stop cpu-review-llm`. Remove the file to allow loads
  again.
- **Model choice** is config only: the ordered `models` list. The next one that
  fits is the fallback when memory is short. Deployed: Qwen3-Coder-Next
  IQ4_KSS only (bake-off 11/12; needs about 51.4 GiB MemAvailable, so it is
  refused while the resident GPU engine holds the memory).
- **Stage** (gateway only, blocked, Brainrouter untouched):
  `install.sh --stage "<block reason>"`.
- **Install**: `install.sh <reviewed brainrouter binary>`. It backs up the
  configs, `providers.json` and the binary, and writes
  `~/.local/bin/brainrouter-config-rollback.sh` and
  `~/.local/bin/brainrouter-rollback.sh`.
- **Tests**: `cd tests && python3 -m unittest`. They use a fake engine and a fake
  systemd.
