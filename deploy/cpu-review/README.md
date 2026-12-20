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
  A chat request whose prompt surely cannot fit the engine's window (`ctx`,
  32768, padded up to a multiple of 256) gets the engine's own context 400
  (`exceed_context_size_error`) instead of a cold load. "Surely" is a lower
  bound on its tokens (every `<...>` vocab entry split out, then every ASCII
  digit and every ASCII letter run between ASCII non-letters), used only when
  every configured model is a `qwen3next` GGUF (recurrent: no context shift)
  with the BPE `qwen2` tokenizer, a chat template verified to render each
  message's content (the live Qwen3-Coder-Next ones; add another's sha256 to
  `verified_templates` after checking it), no named templates and no extra
  `args`, and `ctx` is a positive integer. It is skipped for
  `chat_template_kwargs`, while an operator block is set, while the engine
  is up or starting, or once a model file has changed since the gateway
  started. `/status` shows `ctx` and `window_check`. The engine is started
  without any `LLAMA_ARG_*` environment variables (engine args are the
  gateway's to set).
  When the same verified token floor plus an explicit positive `max_tokens`
  is above the padded window, the gateway returns a context 400 with a
  `HOLD: CPU fallback` reason and both token counts, even if an engine is
  warm. It does not load, dispatch, truncate the prompt, or reduce the output
  budget. An operator block still takes precedence. A capable hosted hop can
  still serve the unchanged request; if the CPU hop is last after hosted
  failures, Brainrouter includes the HOLD reason in its exhaustion error.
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
