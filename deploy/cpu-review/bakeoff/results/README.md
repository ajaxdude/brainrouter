# CPU review model bake-off results

Candidates: files in /data/models/cpu-review on fedora2. `revisions.txt` gives
the Hugging Face repo@revision and `sha256.txt` the hashes. Engine: ik_llama.cpp
cbccaf3, CPU only.

## Round 1 (2026-12-14, 5:53 PM, 16 threads), `round1/`
Raw outputs are in `round1/bake-*`; scripts and prompts are `round1/bake.sh`,
`round1/hard.sh` and `round1/prompts`.

| model | decode tg128 | prefill pp512 | peak RSS | basic p1-p4 | hard h1 / h2 |
|---|---|---|---|---|---|
| GLM-4.7-Flash IQ5_K | 31.5 tok/s | 712 tok/s | 23.3 GiB | 4/4 | 1 of 2 bugs / no answer (8192-token reasoning) |
| Qwen3-Coder-Next IQ4_KSS | 32.8 | 635 | 41.1 GiB | 4/4 | both bugs / missed (approved) |
| gpt-oss-20b (MXFP4) | 29.6 | 711 | 14.6 GiB | 4/4 | interrupted |

The `*.v1-superseded.*` files are the first gateway draft. It was replaced by
`../../cpu-review-gateway.py` (a transient unit, a model list, and Sol review).

## Round 2: 12-case set `../cases.json` (2026-12-14, 7:56 PM; nice 19, 8 threads), `bake10/`
The coordinator stopped it after the first configuration: it tripped the
llmvital6 one-resident-model preflight.

| config | score | peak RSS | misses |
|---|---|---|---|
| glm-nothink | 9/12 | 23.3 GiB | approved the mutex-across-await, defer-close (lost write error and unflushed bufio), and path traversal |
| glm-capped, qwen3-coder-next, gpt-oss-20b-high | not run | | |

### Round 2, continued (2026-12-14, 8:26–8:56 PM; nice 19, 8 threads)
| config | score | peak RSS | notes |
|---|---|---|---|
| qwen3-coder-next | **11/12** | 42.9 GiB | Best. Fast: no thinking, about 1–7 s per case. |
| glm-nothink | 9/12 | 23.3 GiB | Earlier run, see above. |
| gpt-oss-20b-high | 3 of 12 cases done | n/a | Hit its 18-minute cap after 4 cases. High effort thinks to the 8192-token cap (up to 542 s per case). Too slow for reviews. |
| glm-capped (--reasoning-budget 2048) | invalid | n/a | Its server stopped answering mid-run (connection refused); the score file counts the missing answers as misses. Rerun needed. |
