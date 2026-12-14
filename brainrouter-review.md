# Brainrouter review — 2026-12-12

Code review of brainrouter at `61a29e4` (master) with GPT-6.2 Sol as reviewer, plus measured
baselines and the fixes shipped on branch `perf-review-20261212`. Sol reviewed the tracked tree in
~30K-token chunks (router/hot path, server, review pipeline, providers, engines/swap, migration,
residency, plugins, ops). Not yet reviewed: benchmarks (`c22`-`c26`), dashboard templates
(`c32`-`c35`), toolbox catalog types (`c21`) and most acceptance-test files (`c39`-`c49`).
Findings already in `CODEBASE_AUDIT.md` were not re-reported.

## Baseline (fedora2, 2026-12-12 ~10:30 PM)

| Measure | Result |
|---|---|
| Cloud chat, 8 tokens (Synthetic) | 645 ms p50 direct vs **478 ms via brainrouter** (pooled TLS) |
| Local chat (Crucible :8791) | TTFB 1.7 ms direct vs 8.9 ms via brainrouter; same TTFT and ~100 tok/s |
| Concurrency | cloud and local requests overlap through the proxy; the 1/1 limit is pimp's own `maxConcurrent`, 3-4 is safe |
| `/health`, 20 concurrent `/v1/models` | 2.6 ms; 69 ms each (the peer-cwd `/proc` scan ran on the accept loop) |
| Service footprint | 58 MB RSS, ~1% CPU |
| Review ledger since Dec 11 (484 sessions) | 260 `llm_error`, 177 `max_iterations`, 26 approved, 12 needs_revision; ~427 s per review |
| Journal retention | ~20 min (INFO line per connection and per request) |

Root causes of the review numbers:
- **`max_iterations`:** a needs_revision verdict was re-reviewed on the same unchanged tree until max_iterations.
- **No approvals:** any trimmed doc section blocked approval.
- **`llm_error`:** DeepSeek-V4.1-Flash spent its whole 64K-token output budget reasoning (5K-230K chars for the same prompt) and returned no verdict.

## Shipped (merged to `master` at `e3241c6`, deployed 12:16 AM Dec 13; every commit Sol-reviewed until clean)

| Commit | Change | Evidence |
|---|---|---|
| `f29edfb` | needs_revision ends the run. MCP already returned on it, but the loop kept re-reviewing the unchanged tree in the background until it escalated, and held the session's active-review guard against the author's re-call | integration test: one dial, no escalation |
| `0b724bf` | Trimmed, irrelevant docs no longer block approval; the reviewer requests revision only if a dropped heading looks like a requirement | prompt tests |
| `c43728c` | After reasoning exhaustion, one retry with `chat_template_kwargs.thinking=false`; `review_model` is tagged | replay below |
| `01ca0d4` | The transient-retry count uses the counter, not a history substring scan | lib tests |
| `744314b` | Peer-cwd `/proc` scan moved off the accept loop; owner cache; per-connection and per-request logs demoted to debug | `/health` 16 → 2.4 ms; 20 concurrent `/v1/models` p50 168 → 7.5 ms, wall 315 → 13 ms (sandbox, old vs new binary) |
| `f010e38` | The circuit breaker settles at stream completion (EOF, or a drop after `[DONE]`) instead of at the 200; in-band SSE errors count as failures | unit tests |
| `8947ebe` | Error bodies are read with a cap (16 KiB, 5 s) | unit test |
| `be41ad4` | `x-brainrouter-provider` / `-model` / `-route` response headers | manual check |
| `ba680d4` | Loopback and Origin gate on role-card, provider and review-resolve writes; the dashboard reports a rejected write | unit tests |
| `3504b12` | Binary untracked files no longer withhold approval; UTF-16 is decoded; reads are capped (salvaged from uncommitted work in the live checkout) | 6 context tests |
| `1a5257e` | **Per-message fields such as `reasoning_content` are forwarded.** They were stripped, so DeepSeek lost its thinking in tool loops and printed tool calls as text with empty arguments | serde round-trip test; sanitizer test |
| `e3241c6` | **Heartbeats are emitted only at SSE event boundaries.** A heartbeat could land inside a split tool-call delta and corrupt it | paused-clock test |

Residual risks, accepted and documented:
- Approval can now happen with docs trimmed by lexical relevance, so a requirement under a generic heading can be missed.
- The thinking-off retry sends `chat_template_kwargs` to every hop.
- Provenance headers are missing on responses whose headers already went out on the 15 s deferred path.
- A `/v1/messages` tail timeout after `[DONE]` counts as a breaker success.


## Replay: old `61a29e4` vs new `e3241c6`

Six real brainrouter commits (4-15 KB diffs) were reviewed by each binary in isolated sandboxes against the
same reviewer (Synthetic, DeepSeek-V4.1-Flash-1017), with local fallback off. Latency is measured from
session creation to its last update.

| Sample | Old | New |
|---|---|---|
| 7c3b28c | escalated `llm_error`, 429 s | needs_revision, 433 s (thinking-off retry found a real defect) |
| 4dc81db | needs_revision at 67 s, then re-reviewed to `llm_error`, 494 s | approved, 430 s (thinking-off retry) |
| 39327bd | escalated `max_iterations` after 5 dials, 22 s | needs_revision, 4 s (same defect, 1 dial) |
| 607bc97 | escalated `truncated_evidence`, 2 s | approved, 2 s (same verified checks) |
| 963fdef | approved, 2 s | approved, 2 s |
| 05b9eff | approved, 5 s | approved, 2 s |

| Metric | Old | New |
|---|---|---|
| Usable verdicts | 2/6 | 6/6 |
| `llm_error` | 2/6 | 0/6 |
| Escalations (caller parked on a human) | 4/6 | 0/6 |
| Mean / median latency | 159 s / 13.5 s | 146 s / 3 s |

Quality caveat: on 4dc81db, the old binary's first dial had flagged a genuine minor gap that the thinking-off
retry approved past. The test `rate_limit_on_every_hop_escalates_with_the_rate_limit_reason` does not assert
the dial sequence. The old binary never delivered that verdict, though: it re-reviewed until `llm_error`.

## Dory's malformed tool calls (11:39, 11:43 and 11:51 PM)

All three were served by Synthetic `deepseek-ai/DeepSeek-V4.1-Flash-1017` on `brainrouter/cloud`
(client pi 1.5.2), and all were recorded as successes. Brainrouter caused them in two ways:

1. `ChatMessage` dropped every field it does not model. pi replays the model's thinking on assistant
   tool-call turns as `reasoning_content` / `reasoning_details`, so DeepSeek lost its own reasoning
   mid-loop. That is the known trigger for a tool call printed as text with empty arguments.
   Fixed in `1a5257e`.
2. On the deferred path, the idle heartbeat could be written inside an SSE event split across reads.
   Fixed in `e3241c6`.

## Second batch (after deploy, Sol-reviewed until clean)

| Commit | Change | Evidence |
|---|---|---|
| `b848438` | Runaway reasoning (more than 128K chars with no answer started) is cut mid-stream so the thinking-off retry starts early; never on the last attempt | integration tests (one fails without the fix); the 7-minute runaways now end at about 3.5 minutes |
| `1ce60ad`, `dbae8a2`, `7b84dbb` | An approval is trusted only from a clean, complete verdict. It is never taken from repaired or field-extracted JSON. It is never taken after finish_reason=length, including on an unterminated last frame. It is never taken when the answer holds conflicting verdicts, a `status` key outside parsed JSON, or an undecodable object. It is never taken when any bracket precedes the verdict, because malformed JSON there could be its parent. These cases fail closed and the review retries; a needs_revision still stands on its own. | unit tests for each shape; Sol reviewed the scanner over 26 rounds until clean |
| `3348da0` | Once a spent primary licenses the chain walk, a dead member passes the review to the next member. Five stale tests that hung the fallback suite are updated to the Dec 6 policy (only a spent balance or open breaker walks), with a 30 s deadline per review | review_fallback 18/18 in 0.1 s (it used to hang) |
| `8e80c72`, `c78b8e3` | Cloud reviewer failures carry a typed `transient` flag, so a 503/429/dropped stream gets the bounded retry instead of escalating on the first blip; quota is judged from the failing hop's own error | tests: 503 primary retried exactly once; spent primary plus a flaky member recovers |
| `957a23b`, `3296c8f` | The in-process review suites isolate HOME/XDG before every test (they wrote the live review ledger); routing_profiles' fake `.git` hang fixed | routing_profiles 19/19 for the first time; a fake HOME stays empty after both suites |
| `3a551ea` | Acceptance-suite children stay off real user state. The v2_l3 migration dry-run and restore children now run in the test sandbox; before this, the restore could delete the live role_cards.json, the likely cause of the Dec 12 incident. The l5 fixture git no longer honours an inherited GIT_DIR or system config. | l3, l5, l6 and l7 pass |
| `e0131fb` | `GET /api/cockpit-config` no longer echoes the saved Hugging Face token | unit test |

### Second-batch replay (3:28 AM) and deploy (3:29 AM)

The same six recorded gate-review diffs were replayed against e3241c6 (old) and 3a551ea (new), side by side, in isolated homes. Synthetic was returning 429, so both builds were served by DeepInfra DeepSeek-V4.1-Flash-1017.

| Metric | e3241c6 | 3a551ea |
|---|---|---|
| Verdicts | 4 approved, 2 needs_revision | 4 approved, 2 needs_revision (identical per diff) |
| llm_error escalations | 0 | 0 |
| Time to first verdict | 5 s on each (poll interval) | 5 s on each |

3a551ea was deployed at 3:29 AM. It was healthy within 1 s and the test chat returned HTTP 200. Rollback: `~/.local/bin/brainrouter-rollback.sh`, which restores e3241c6.

Remaining residual risks from this batch:
- Podman cleanup in the l4, l6 and l7 suites still uses the real container store. A dedicated namespace would leak a pause process, so this risk is accepted.
- A model that puts example JSON before its approval now costs one retry.
- A chain member whose stream drops mid-body ends the walk; the retry restarts at the primary.
- There is no absolute per-review deadline; the runaway cut bounds the worst case.

## Third batch (deployed 3:50 AM, master 23a52a3, Sol-reviewed)

| Commit | Change | Evidence |
|---|---|---|
| `0a96bd2` | Migration restore touches the role cards store only for a p3 rollback, and at a path the caller passes in. Before, a p2 restore deleted role_cards.json, and the p3 unit test could delete the live file under a plain `cargo test`. | p2 round-trip asserts the store survives; l3 23/23 |
| `945912d` | Dashboard Models list escapes llama-swap model ids and ports; the copy button reads a data attribute instead of inline JS | `scripts/test-models-ui.cjs` renders a hostile id and fails without the fix |
| `b00892e` | Review page: a Continue that escalates again re-enables the resolve buttons. The server holds that request until a human resolves it, so before this the human was locked out. Polls are applied in order, timestamps are compared to the nanosecond, and Continue is allowed only on an escalated session. | `scripts/test-session-ui.cjs` fails without the fix |
| `08e3435` | Provider budget ledger: a stale snapshot never overwrites a newer one, so concurrent completions can no longer roll recorded spend back | unit test |
| `23a52a3` | A credential revoked on disk stops resolving live. A LAN token the owner deleted after boot was previously still accepted. | unit test; live DeepInfra keyed request returned 200 after deploy |

Residual: if the same review page is open in two tabs and both continue, one tab's escalation can unlock the other tab's running continuation. A full fix needs a server-issued attempt ID.

The dashboard's 3-second full-history poll costs about 2 KB and 10 ms today, because sessions live in memory. It is left as a measured, deferred item.

## Fourth batch (deployed 4:24 AM, master d9fd629, Sol-reviewed until clean)

| Commit | Change | Evidence |
|---|---|---|
| `be89484` | Review evidence fails closed on git errors. A failed `git diff HEAD`, `base..HEAD`, `ls-files`, latest-commit diff or merge-base marks the diff incomplete instead of reading as a clean tree. So does an explicit `BRAINROUTER_REVIEW_BASE` that does not resolve. An unborn branch shows its staged and unstaged changes, a root commit is diffed against the empty tree, and a shallow boundary is flagged. | context tests 25/25, including an unborn repo, a broken git config, a root commit and a shallow clone; a live review on a scratch repo approved in 5 s, citing the file |
| `d9fd629` | A native in-process route releases its Active-Consumer span when the client disconnects mid-prefill. Before, the span leaked and the engine stayed protected from eviction. | unit test drops a held span |

Known flake: `l5_exclusive_cutover…` sometimes fails with "spawn failed: writing …conf" when two concurrent spawns write the same file. It passes on rerun and predates these batches.

## Fifth batch (deployed 4:44 AM, master 471280e, Sol-reviewed clean)

| Commit | Change | Evidence |
|---|---|---|
| `471280e` | The `review.allow_local_fallback` leg passes local admission (measured memory budget and concurrency permit) before dialing the resident engine. A leg that is not admitted is skipped and named. The live config sets no budgets, so live behaviour is unchanged until budgets are configured. | review_fallback 19/19; the new test fails without the fix |

Another known flake: `l4_concurrent_ensure…` sometimes fails when its test daemon exits at start. It passes on rerun.

## Sixth batch (deployed 5:40 AM, master 706f7b7, Sol-reviewed clean after 3 rounds)

| Commit | Change | Evidence |
|---|---|---|
| `706f7b7` | A human resolve (escalation UI, `/review/api/resolve`, `/review/api/lgtm`) that arrives while an LLM review run is in flight now returns HTTP 409, so the run's verdict can no longer overwrite it. Both start paths reserve the run's slot before the session becomes visible (`SessionManager::create_claimed_session`). Resolving an escalated session works as before. | New test `a_human_resolve_during_a_running_review_is_refused` fails without the fix; review_fallback 20/20; full suite shows only known failures; live review smoke test approved in 2 s |

Another known flake: `engine_native::tests::http_get_parses_a_minimal_response` (1 s timeout) can fail under full-suite load. It passes on rerun.

## Seventh batch (deployed 6:29 AM, master 855d15c, Sol-reviewed)

| Commit | Change | Evidence |
|---|---|---|
| `f8eb8ee` | The Anthropic Messages shim (`/v1/messages`) emits an `error` event when the upstream stream ends with neither a finish reason nor `[DONE]`. It used to synthesize a successful `end_turn`, so clients took truncated text as a finished turn. | New unit test; anthropic unit tests 30/30; anthropic_shim, daemon_availability and l6 integration tests pass. Sol: no issues. |
| `855d15c` | One wall-clock deadline per review run: `review.deadline_secs`, default 600 s, read at boot. It covers design-document resolution, evidence gathering and every LLM attempt, chain hop and retry. A reviewer that keeps streaming reasoning never trips an idle timeout; it now escalates as `llm_error` at the deadline. | New test: a reviewer that streams reasoning forever escalates at a 1 s deadline. review_fallback 21/21; live review smoke test approved in 2 s. |

Sol reviewed 855d15c over 4 rounds. Two items were declined:
- **Late verdicts are kept.** A verdict that completes just after the deadline is still accepted; the deadline bounds hangs and doesn't discard finished reviews.
- **Stuck git keeps its worker.** A git subprocess that hangs keeps its blocking worker after the review escalates, because `spawn_blocking` can't be cancelled. Before this change, the same hang blocked the review forever.

## Eighth batch (deployed 6:45 AM, master 822fc8f, Sol: no issues)

| Commit | Change | Evidence |
|---|---|---|
| `822fc8f` | `/v1/chat/completions` and `/v1/messages`, on both the primary and LAN listeners, read the request body through a 64 MiB cap and answer 413 past it. Before, they buffered without limit; a body read error now gets 400 instead of a 500. | New unit test; routing_profiles, l6 LAN, anthropic_shim and daemon_availability tests pass. A live 70 MB probe got 413, and a normal cloud chat returned 200. |

## Resident-engine sync (`~/ai/stack/brainrouter-resident-sync`, live 6:50 AM; not in a git repo; backup `brainrouter-resident-sync.bak-20261213`; Sol: 5 rounds to no issues)

The per-minute timer that points Brainrouter's local leg at the resident engine had two gaps for upcoming engine swaps:
- **No ds4 candidate.** DwarfStar ds4 on :8732 was not a candidate. It now ranks after Crucible (:8791) and before the always-on halogen container (:8731), so halogen can't shadow it. A model swap on Crucible (for example to GLM, then Inkling 2 Mini) was already handled: the served id changes, so the swap block is rewritten and Brainrouter restarts.
- **Restarts could kill a review.** The restart guard only read `/api/inflight`, which lists proxied HTTP requests; a review's LLM call runs inside the daemon and doesn't appear there, so the timer could restart Brainrouter mid-review. The guard now also defers while any review session is in a non-terminal status. An unreadable or unrecognised status response defers too. A refused connection doesn't, because the daemon is down and a restart is the cure.

Declined residual: a review that starts between the busy check and `systemctl restart` (a window of milliseconds) is not protected; closing it needs a daemon-side drain gate.

## Ninth batch (deployed 7:45 AM, master 1d5e3c5, Sol: 4 rounds)

| Commit | Change | Evidence |
|---|---|---|
| `1d5e3c5` | Before serving, every new TCP connection looks up the client's cwd by finding which process holds the socket. A client missing from the recent-owner cache cost a walk over every fd on the box: about 4,800 links, 10 ms, run inline on a tokio worker. The walk now goes newest PID first, because new clients are usually new processes. A match then climbs the parent chain to the oldest process that still holds the socket, so a forked child that inherited it and changed directory can't take its parent's project scope (before, `/proc` order decided). | `/health` on a fresh connection, sandbox old vs new binary: p50 9.7–11.1 ms → 1.3–1.6 ms; p90 12.5–14.6 ms → 1.4–1.9 ms. Live after deploy: `/health` 2.2–3.6 ms; local chat TTFB 2.2–3.9 ms (baseline 8.9 ms, Crucible direct ~1 ms). New test: a child holding an inherited socket resolves to its parent. Full suite shows only known failures. |

Declined residual: the parent-chain climb stops after 64 hops.

Note: `l4_concurrent_ensure_one_spawn_all_attach_and_lock_release` now fails in most full-suite runs (it passes alone). It's in the native swap scheduler, which live (shim mode) doesn't use. It's worth a look before native mode is switched on.

## Cloud chat never runs locally (Dec 14)

Synthetic returned 429 from about 2:29 AM, and every `brainrouter/cloud` chat silently fell back to the local `glm-5.3-flash` on Crucible (:8791, 3 streams). That put the gate reviewers on the crew's engine (4 to 5 consumers on 3 streams) and on a weaker model.

| Commit | Change | Evidence |
|---|---|---|
| `136374a`, `194f864`, `d4602b7`, `be3180a` (deployed 3:11 AM) | A new `cloud:` block (`fallback_chain`, `local_fallback`) lets a cloud chat that fails walk other cloud providers, each at most once, deduplicated on the resolved provider and model. Live: Synthetic, then DeepInfra DeepSeek-V4.1-Flash-1017, with `local_fallback: false`. When every hop fails, the caller gets 429 (a hop was rate limited) or 503, with `Retry-After` of 30 s, or 60 s after an open breaker. | review_fallback tests; live check: HTTP 200 from `deepinfra` |
| this batch | **Missing-policy safety.** `cloud.local_fallback` now defaults to **off**, so a config without a `cloud:` block never routes cloud chat locally; v1 behaviour needs `local_fallback: true`. A strict review-role proxy call never takes the v1 shortcut. **Real status codes.** With no local hop, the cloud walk shares a 12 s header budget, split over the hops still to dial. The budget doesn't cut a hop that has sent success headers: such a hop, for example a Manifest primary whose first SSE frame is still pending, keeps its full 120 s and the first-frame timeout. Later hops keep the walk's deadline while it has time left, and get their full timeout once an overrun has spent it. A hop that has sent an error status can still be cut while its error body arrives; its status is kept, so a 429 still reads as rate limited and a 429 or 5xx still counts against the provider's breaker. A silent hop cut by the shared budget doesn't count against the breaker, and a hop with no budget left isn't dialed. The walk publishes its deadline to the HTTP handler. `/v1/chat/completions` keeps its 15 s fast-fail window and, if a no-local walk is still running when the window closes, holds headers until the walk's deadline plus 2 s. `/v1/messages` used to commit 200 at once; it now holds headers only while the route resolves (up to 15 s), and for a no-local cloud walk until the walk's deadline plus 2 s. If the walk is exhausted by then, it answers 429/503 with `Retry-After` in the Anthropic error shape. A walk still running at that point, or any other route, commits its headers and streams as before. The typed exhaustion error is checked before the swap-busy text match. An upstream 429 counts as rate limited even if the hop is cut while its error body is still arriving. | New tests: no policy means no local hop; a hung chain member exhausts within the budget; a Manifest primary with a 7 s first frame still serves, and a 429 whose error body stalls still reads as rate limited (both fail without their fix); paused-clock tests show headers held through a no-local walk and not for other routes, on both endpoints; Anthropic error shape. Live DeepInfra headers: 0.7 s (10 words), 1.2 s (30K words). The l3 and l6 v1-parity acceptance fixtures now opt in to `local_fallback: true`. |

Residual risks:
- A cloud provider that holds its response headers past its share of the 12 s budget is cut and reported as unavailable. Each hop gets the time left divided by the hops still to dial, so the last hop gets whatever remains.
- A client that disconnects while headers are held doesn't stop the routing task. It runs to completion, as chat completions always has: a no-local cloud walk normally ends within its 12 s budget, but a hop that has answered can run up to 120 s, and once that spends the deadline each later hop gets its full 120 s.
- A walk that runs past its deadline because an answered hop was slow to its first frame goes to the deferred 200 path; if it then exhausts, the error arrives in the body, with "retry after N s" in its text.
- When scoped role cards exist (none live), an `auto`/`subs` request whose project lookup takes more than 15 s commits 200 before any cloud walk starts, on both endpoints, so its exhaustion also arrives in the body. On `/v1/messages`, such a request now waits up to 15 s for its headers.
- Review calls keep their own `review.fallback_chain` and `review.allow_local_fallback`; this block does not change them.
- The deploy at 3:11 AM dropped the in-memory review sessions, including 17 old escalations from Dec 13. MCP callers had already received each escalation as a terminal verdict, and the ledger keeps every record. What was lost is a human resolving them from the dashboard. Deploys now save every session's detail before restarting (finding #22 is still open).

## Status at handoff (7:50 AM Dec 13)

**HIGH findings: 29 of 76 fixed, 47 still open.** Not every HIGH was fixed. Fixes went first to the live request and review paths. The open ones, by how much they matter to the live service:

- **Live path, worth fixing next:**
  - #12: the review scope is the whole repo's `git diff HEAD` plus every untracked file, and the caller can't pick a patch or revision. This is pain point 2b: a gate review can judge unstaged work that wasn't submitted.
  - #22 and #26: review sessions are in memory only, and shutdown doesn't drain them, so any restart drops a running or parked review. Every deploy tonight was checked against `/review/api/sessions` and `/api/inflight` first for this reason.
- **Enabled live, loopback only:** #67-69 in the benchmark lab (`benchmarks.lab.enabled: true`). They only fire when a benchmark job is submitted.
- **Not reachable in the live configuration:**
  - The Anthropic `/v1/messages` items (#18, #19, #31): 0 requests in the last 8 h.
  - The LAN items (#7, #52): there's no LAN listener; brainrouter listens only on 127.0.0.1:9099.
  - #15, the role-card policy: there are no role-card policies or assignments.
  - The native swap scheduler and engine items (#34-46): live runs in shim mode.
  - Plugins (#48, #55-60).
  - The installer and deploy scripts (#61-66).
  - Migration and CLI restore (#23, #25, #32, #33).
  - Llama-swap native registration (#11, #49).
  - The podman test cleanup (#75).

**Review API, live, since the 12:16 AM deploy:** 6 real gate reviews, all usable verdicts (6 needs_revision, the first after 1 dial). None hit `llm_error` or `max_iterations`. Before (Dec 11-13, 340 events): 42 usable verdicts and 298 escalations (177 `max_iterations`, 101 `llm_error`). Excluded from the after count:
- 17 events at 12:32 AM, written within 130 ms of each other. They were a test-suite run that leaked into the live `review_ledger.json` before the isolation fix (`957a23b`, `3296c8f`). They have not been removed from the live ledger yet.
- 3 approvals at 4:24, 5:40 and 6:29 AM, which were my post-deploy smoke tests.

**Deploys:** the coordinator pre-authorized merging and deploying with no per-deploy approval: "No need to wait for my approval… merge, deploy when neither Dory nor Bruce mid-review, health check, auto rollback; report before/after numbers and SHA; if regression hold." Each deploy:
- ran only after `/review/api/sessions` and `/api/inflight` were empty;
- restarted `brainrouter.service` with about 2 s of downtime;
- health-checked and test-chatted, with automatic rollback on failure.

Each batch was reported to the coordinator with its SHA and rollback command.

**Rollback:**
- To the previous binary (822fc8f): `~/.local/bin/brainrouter-rollback.sh`.
- To the original pre-review binary (61a29e4): `cp -p ~/ai/projects/brainrouter/target/release/brainrouter.bak-61a29e4 ~/ai/projects/brainrouter/target/release/brainrouter && systemctl --user restart brainrouter`.
- A backup is kept for every intermediate SHA: `brainrouter.bak-<sha>`.

### High (76)

| # | Location | Finding | Fix | Status |
|---|---|---|---|---|
| 1 | `src/review/review_loop.rs:345` | needs_revision re-reviews unchanged tree up to max_iterations before author can revise (ledger: 177 max_iterations@5, 138 llm_error@4) | return first valid needs_revision when evidence unchanged | fixed in f29edfb |
| 2 | `src/review/review_loop.rs:919` | truncated/finish_reason=length output can parse as approved with placeholder feedback | require complete verdict + nonblank feedback + clean termination to approve | fixed in 1ce60ad/dbae8a2/7b84dbb |
| 3 | `src/review/review_loop.rs:635` | no absolute review deadline; idle watchdog reset by reasoning chunks -> 427 s reviews | one absolute deadline across attempts | fixed in 855d15c |
| 4 | `src/review/review_loop.rs:793 + router.rs:1797` | cloud ProviderError stringified -> 429/503/stalls bypass transient retry | keep typed cause | fixed in 8e80c72 |
| 5 | `src/review/review_loop.rs:549` | cloud->local last-resort fallback skips local admission/budget, sends cloud-sized prompt+64K to resident engine | admit actual local target, rebuild prompt | fixed in 471280e |
| 6 | `src/router.rs:1559` | cancelled prefill leaks Active-Consumer-Set entry (guard installed after headers) | acquire drop guard before await | fixed in d9fd629 |
| 7 | `src/router.rs:2088/2162` | LAN allowlist checks preview decision, dispatch re-classifies -> unexposed model reachable | authorize final model before each dispatch | open |
| 8 | `src/router.rs:1757` | unbounded response.text().await on error bodies blocks failover if body stalls | bounded read with timeout | fixed in 8947ebe |
| 9 | `src/server.rs:605/2440/2593` | chat + messages collect unbounded request bodies | byte limit during collection, 413 | fixed in 822fc8f |
| 10 | `src/server.rs:2565/2652` | keepalives inserted between raw upstream chunks can land mid-SSE-event and corrupt JSON | insert only at event boundaries | fixed in e3241c6 |
| 11 | `src/server.rs:3847` | native registration builds entry with ${ls}/${common} macros the importer cannot resolve -> model can't start, returns reloaded:true | concrete exe | open |
| 12 | `src/context.rs:73` | review scope = repo-wide git diff HEAD + all untracked files; no patch/revision selector -> unrelated work reviewed | accept explicit patch/range/staged | open |
| 13 | `src/context.rs:235` | git diff/ls-files failures become empty output == "complete" evidence | fail closed | fixed in be89484 |
| 14 | `src/admission.rs:223` | cloud->local fallback bypasses local admission permits/memory budget | admit actual target | fixed in 471280e |
| 15 | `src/roles.rs:440` | project-only local-only policy ignored without project assignment -> auto prompt can go to cloud | include policies in scope hint | open |
| 16 | `src/stream.rs:276` | keepalive injected mid-SSE-frame | boundary-aware | fixed in e3241c6 |
| 17 | `src/provider/openai.rs:130, provider/anthropic.rs:123` | unbounded/undeadlined error body read | bounded read | fixed in 8947ebe |
| 18 | `src/provider/anthropic.rs:308` | streamed tool_use loses id/name, all args at index 0 | map block index | open |
| 19 | `src/provider/anthropic.rs:224` | tool results don't round-trip | tool_result blocks | open |
| 20 | `src/prompt.rs:212` | any dropped irrelevant README/PRD section (>4 KiB) sets truncated_required AND prompt says "approval is withheld: report needs_revision" (since df65bc9, Dec 6) -> LLM approval effectively impossible in repos with big docs |  | fixed in 0b724bf |
| 21 | `src/review/mod.rs:295` | human resolve not atomic vs running LLM run; late resolve rewrites final verdict | run-scoped transition | fixed in 706f7b7 |
| 22 | `src/review/mod.rs:497` | sessions in-memory only; restart loses all sessions/pending human decisions | persist snapshots | open |
| 23 | `src/migration.rs:1651/1717` | p6/p3 restore with --state writes ambient deployment's providers/budget/role cards | derive from resolved root | open |
| 24 | `src/migration.rs:1725` | p2 rollback deletes role_cards.json (absence treated as signal) | p3-only | fixed in 0a96bd2 |
| 25 | `src/migration.rs:225` | p3 treats missing optional decision_model as v1 and resets role cards/policies | durable marker | open |
| 26 | `src/daemon.rs:1243` | shutdown doesn't drain streams/reviews; restart loses all review sessions (404) | drain + persist | open |
| 27 | `src/daemon.rs:1256` | native engine can spawn after shutdown sweep (GPU process leak) | serialize | open |
| 28 | `src/mcp_server.rs:203` | intermediate needs_revision returned as final (mitigated by early-return fix) |  | fixed in f29edfb |
| 29 | `src/anthropic.rs:631 + stream.rs:280` | keepalive into partial SSE line (dup of stream.rs finding) (FIXED e3241c6) |  | fixed in e3241c6 |
| 30 | `src/anthropic.rs:704` | clean EOF without finish/[DONE] reported as end_turn success | require finish | fixed in f8eb8ee |
| 31 | `src/anthropic.rs:148` | stream:false Messages requests get SSE | aggregate JSON | open |
| 32 | `src/cli.rs:1669` | (dup of migration restore root) |  | open |
| 33 | `src/cli.rs:1283/1187` | unreachable daemon falls through to direct local plugin removal | fail closed | open |
| 34 | `src/swap_scheduler.rs:2231/2920` | concurrent cold loads bypass global memory budget (only Ready counted) | reserve before spawn | open |
| 35 | `src/swap_scheduler.rs:2542` | cancelled memory-gated ensure strands model in Waiting | drop guard | open |
| 36 | `src/swap_scheduler.rs:2306` | catalogued external engines bypass exclusive-device check | treat unowned occupants as blockers | open |
| 37 | `src/swap_scheduler.rs:2402` | failed cutover leaves predecessor Draining & invisible | restore state | open |
| 38 | `src/swap_scheduler.rs:1857` | impossible (> cap) request evicts healthy engines before NoFit | fit-check first | open |
| 39 | `src/swap_scheduler.rs:3469` | abandoned Loading rows stuck forever | maintenance owns deadline | open |
| 40 | `src/swap_scheduler.rs:3009` | stale load finalizer overwrites replacement | generation check | open |
| 41 | `src/swap_scheduler.rs:3525` | crash restarts skip admission/GTT gates | same admission | open |
| 42 | `src/swap_scheduler.rs:3501` | live-PID but wedged engine stays routable | withdraw after health failures | open |
| 43 | `src/engine_native.rs:392` | owned llama.cpp child never reaped -> stop "fails", dead engine restored | use Child | open |
| 44 | `src/engine_native.rs:512` | probe read_to_end without total deadline/size cap on tokio worker | async client w/ deadline | open |
| 45 | `src/engine_observer.rs:275` | config-only strixite advertised at port 0 | resolve port | open |
| 46 | `src/engine_process.rs:140` | SIGKILL escalation on possibly recycled PID | pidfd | open |
| 47 | `src/credentials.rs:391` | resolve_live falls back to cached copy on missing/err -> revoked LAN token still accepted (lan.rs:179) | disk store authoritative incl. not-found | fixed in 23a52a3 |
| 48 | `src/plugins/rpc.rs:502` | grant check and secret read see different record versions | grant-aware resolver, single snapshot | open |
| 49 | `src/llama_swap_register.rs:139` | native registration saves ${ls}/${common} spec, reports success, may overwrite good entry | concrete validated spec | open |
| 50 | `src/cockpit_config.rs:61` | GET /api/cockpit-config returns hf_token, ungated | secret-free DTO | fixed in e0131fb |
| 51 | `src/lan.rs:179` | deleted LAN credential still valid (dup of credentials.rs:391) (FIXED 23a52a3) |  | open |
| 52 | `src/lan.rs:416` | LAN allowlist checked on preview not dispatched wire model (alias) | enforce on final model | open |
| 53 | `src/lan.rs:254` | LAN chat/messages bodies unbounded | cap + 413 | fixed in 822fc8f |
| 54 | `src/provider_budget.rs:203` | concurrent completions roll back persisted spend (older snapshot renamed last) | ordered single writer | fixed in 08e3435 |
| 55 | `src/plugins/mod.rs:871` | disabling one plugin SIGTERMs all recorded PIDs (incl. reused) | stop only target via owned child | open |
| 56 | `src/plugins/rpc.rs:99` | RPC frame cap after read_until buffers whole frame (pre-auth DoS) | cap while reading | open |
| 57 | `src/plugins/rpc.rs:170` | decision replies accepted before initialize / from any same-UID conn | bind to authenticated conn | open |
| 58 | `plugins/bridge discord/mod.rs:362 (+signal:724)` | any chat participant can change daemon-wide reviewer | admin allowlist | open |
| 59 | `plugins/bridge discord/mod.rs:557` | mkdir escapes workspace root (absolute/symlink) | verified in-root parent | open |
| 60 | `plugins/bridge discord/mod.rs:932` | reload leaves old gateway running | shut down + await | open |
| 61 | `install.sh:586` | system install units point at root-owned config -> daemon exits on migration backup | per-user config | open |
| 62 | `install.sh:200 (+deploy.sh:208)` | root compose dirs group-writable (aistack) | root-owned | open |
| 63 | `install.sh:601 (+fix-missing-users.sh:35, adrien-setup.sh:210)` | root writes through user symlinks | write as target user | open |
| 64 | `deploy/deploy.sh:400` | copies invoking user's .env (live key) into /etc/skel | sanitized templates | open |
| 65 | `deploy/uninstall.sh:132` | compose down -v before prompt deletes volumes | preserve by default | open |
| 66 | `install.sh:164 (+adrien-setup.sh:70)` | curl &#124; sh as root | pinned verified artifact | open |
| 67 | `src/benchmark_lab.rs:2455` | sandbox-controlled workdir: daemon writes captured logs following symlinks -> host file overwrite | capture to daemon-owned dir | open |
| 68 | `src/benchmark_lab.rs:497` | queued jobs each retain resolved inputs (up to 16 MiB) -> unbounded memory | bounded queue reservation before resolving | open |
| 69 | `src/benchmark_lab.rs:2174` | sandbox writes to host workspace unbounded until post-run 64 MiB check -> disk fill | quota during execution | open |
| 70 | `src/escalation/templates/main_dashboard.html:2415` | llama-swap model id/port inserted as raw HTML + inline JS -> XSS from backend metadata | textContent + addEventListener | fixed in 945912d |
| 71 | `src/escalation/templates/session.html:144` | Continue disables buttons until POST returns, but continuation that escalates blocks waiting for the human -> deadlock in UI | re-enable on escalation / async continue | fixed in b00892e |
| 72 | `src/tests/review_fallback_test.rs:283 + tests/routing_profiles_test.rs:410,462` | in-process ReviewService writes the live review ledger and reads ~/.omp | isolate HOME/XDG | fixed in 3296c8f/957a23b |
| 73 | `src/tests/routing_profiles_test.rs:391` | empty .git dir is not a repo -> escalation waits forever (the known hang) | git init + deadline | fixed in 957a23b |
| 74 | `src/tests/v2_l3_acceptance.rs:2781` | migrate restore child inherits HOME/XDG; migration.rs:1717 resolves role cards from ambient XDG -> deletes live role_cards.json (matches Dec 12 incident) | TestEnv::apply on both commands | fixed in 3a551ea |
| 75 | `src/tests/v2_l4_acceptance.rs:157, v2_l6_acceptance.rs:436, v2_l7_acceptance.rs:118` | podman unshare cleanup inherits real HOME/XDG -> touches real rootless store | same isolated env | open |
| 76 | `src/tests/v2_l5_acceptance.rs:1788` | fixture git inherits GIT_DIR/GIT_INDEX_FILE and real git config | env_remove + isolated HOME | fixed in 3a551ea |

### Medium (129)

| # | Location | Finding | Fix | Status |
|---|---|---|---|---|
| 1 | `src/review_loop.rs:788` | reasoning exhaustion terminal, no retry with lower reasoning | one retry with reasoning_effort low | fixed in c43728c |
| 2 | `src/review_loop.rs:644` | SSE collector drops `data:` w/o space, error events w/o choices, finish_reason on unterminated last line | shared SSE parser | fixed in dbae8a2, last-frame finish_reason only |
| 3 | `src/review_loop.rs:248` | transient-retry counter shadowed by substring scan of history (text controls retries) | use real counter | fixed in 01ca0d4 |
| 4 | `src/runtime_state.rs:134` | concurrent toggles persist stale snapshot | serialize mutate+snapshot+persist | open |
| 5 | `src/router.rs:735` | non-git cwd with scoped cards: ancestor walk ~4800x, up to 2 min routing delay | treat no-git-ancestor as done | open |
| 6 | `src/router.rs:1762/2592` | manifest peek accepts heartbeat frame / UTF-8 split -> error stream accepted instead of fallback | frame-level SSE parse | open |
| 7 | `src/router.rs:1778` | credit-exhausted SSE error replaced by generic sentinel -> review fallback chain not advanced | preserve classification | open |
| 8 | `src/router.rs:1114/2749 + provider_budget.rs:184` | budget ledger snapshot written after unlock -> older snapshot can win | single ordered writer | open |
| 9 | `src/router.rs:2436` | shim ctx reader expects sequence, registrar writes mapping | read mapping | open |
| 10 | `src/router.rs:2300` | local review fallback skipped if model prefix matches LAN provider id | only Cloud choice has provider id | open |
| 11 | `src/router.rs:2840` | any dropped stream resets shared inference tracker to idle | track per request id | open |
| 12 | `src/server.rs:2502` | fast-routed (<15s) OpenAI streams bypass error wrapper and keepalives | same wrapper both paths | open |
| 13 | `src/server.rs:610/2500` | disconnect during 15s pre-header wait detaches routing task (JoinHandle drop) | abort-on-drop guard right after spawn | open |
| 14 | `src/server.rs:919` | import preview reads arbitrary file under HOME unbounded on async worker (FIFO can park worker) | regular-file check, bounded, spawn_blocking | open |
| 15 | `src/server.rs:2168` | concurrent config saves share one temp file | unique temp per save | open |
| 16 | `src/server.rs:1830` | review toggles snapshot siblings before persistence lock | serialize | open |
| 17 | `src/server.rs:1205` | /api/review-config acks fallback_chain/allow_local_fallback changes it ignores | reject boot-only fields | open |
| 18 | `src/server.rs:3433` | design approval store read-modify-write unlocked | serialize | open |
| 19 | `src/server.rs:4233` | toolbox update force-removes old container before creating new | create-then-swap | open |
| 20 | `src/server.rs:4264` | podman inspect error treated as absent -> ownership erased | distinguish | open |
| 21 | `src/server.rs:3169/738` | native flush/restart/eviction block tokio workers up to 10 s | spawn_blocking | open |
| 22 | `src/server.rs:3526` | toolbox update lookup uses repo/tag but cache keys repo:tag -> update_available always false | same key | open |
| 23 | `src/server.rs:5550` | accept loops spin on EMFILE | backoff | open |
| 24 | `src/server.rs:5537` | TCP keep-alive caches cwd per connection | resolve pid once, cwd per request | open |
| 25 | `src/server.rs:5273` | shim config edit: empty bytes on read error, only YAML syntax validated | reject/validate | open |
| 26 | `src/server.rs:4819` | concurrent llama-swap upgrades share staging file | serialize + unique temp | open |
| 27 | `src/server.rs:5059/4961` | gufo replacement failure leaves dead route; empty bind host -> http://:port | reconcile/normalize | open |
| 28 | `src/server.rs:4494` | podman rm cleanup without timeout can stall version refresh forever | timeout + kill_on_drop | open |
| 29 | `src/context.rs:118` | clean tree with REVIEW_BASE=HEAD reviews HEAD~1..HEAD instead (can flag truncation on empty submission) | honor empty scope | open |
| 30 | `src/prompt.rs:210` | dropped optional doc sections reported as truncation | separate | fixed in 0b724bf |
| 31 | `src/escalation/mod.rs:111` | MCP sees intermediate needs_revision as terminal while loop continues | (mitigated by early-return fix) | open |
| 32 | `src/admission.rs:284` | cloud availability frozen at startup | read live store | open |
| 33 | `src/provider/anthropic.rs:370` | in-band error events bypass breaker | surface as Err | open |
| 34 | `src/provider/anthropic.rs:351` | metering ignores exact usage | emit usage chunk | open |
| 35 | `src/providers.rs:307` | failed persist still mutates live registry | persist then publish | open |
| 36 | `src/session.rs:213` | review sessions retained unbounded (prompts+histories) | bound completed | open |
| 37 | `src/prompt.rs:187` | local fallback reuses cloud prompt + 64K output cap | budget per attempt | open |
| 38 | `src/review/mod.rs:403` | continuation can change original waiter's result | run-scoped waiters | open |
| 39 | `src/review/mod.rs:363` | continuation reports previous run's review_model | clear per-run metadata | open |
| 40 | `src/design_doc.rs:564/563` | approvals keyed by relative path across repos; unlocked RMW | key by repo, serialize | open |
| 41 | `src/design_doc.rs:335` | symlinked docs/design dir escapes repo on macOS | no-follow walk | open |
| 42 | `src/ledger.rs:79` | unreadable ledger replaced by single event | strict read | open |
| 43 | `src/migration.rs:1864/351` | .bak with plaintext Discord token written 0644 | 0600 atomic | open |
| 44 | `src/migration.rs:1159/912/550` | text-based YAML rewrites: comment/quoted keys -> duplicate fallback_chain/swap, p6 rerun overwrites snapshot | use parsed mapping + validate | open |
| 45 | `src/migration.rs:1787/1694` | p4/p2 rollback can't represent absent files | manifest of absences | open |
| 46 | `src/mcp_server.rs:75` | one review wait blocks whole MCP stdio connection | concurrent dispatch | open |
| 47 | `src/mcp_server.rs:326` | review waits exceed deadline; one failed poll -> generic error w/o session id | absolute deadline, retry polls | open |
| 48 | `src/mcp_server.rs:221` | human verdict returns stale llm_feedback (null not treated absent) | pick by reviewer_type | open |
| 49 | `src/mcp_server.rs:203` | worker errors leave session pending forever (no failed state) | record failed | fixed in f29edfb |
| 50 | `src/config.rs:978` | ReviewAdmissionConfig::validate never called | call it | open |
| 51 | `src/daemon.rs:261` | native flip treats DNS/TLS probe errors as empty shim | verify | open |
| 52 | `src/daemon.rs:1161` | Arc cycle AppState<->plugin manager prevents Bonsai child cleanup | Weak | open |
| 53 | `src/platform.rs:296` | discrete GPU admission uses GTT not VRAM | per host type | open |
| 54 | `src/anthropic.rs:297` | tool_choice none -> auto | map none | open |
| 55 | `src/anthropic.rs:620` | uncapped SSE line buffer | cap | open |
| 56 | `src/anthropic.rs:411` | input tokens always 0 | forward | open |
| 57 | `src/cli.rs:1504` | swap import apply ignores previewed --config path | send path | open |
| 58 | `src/cli.rs:669` | bonsai toggle race | set-state op | open |
| 59 | `src/swap_scheduler.rs:1170` | BRAINROUTER_SWAP_WAIT_MS interpreted as seconds (default ~7 days) | from_millis | open |
| 60 | `src/swap_scheduler.rs:2237/2231/1979/2135/2909/3089/2696/2750/4002` | queue limit after spawn; pin charged twice; eviction vs new review consumer race; stale adopted spec never replaced; ledger write failure leaves child untracked; retry ignores NoFit; queue file non-atomic; idle sweep stops adopted engine; takeover adopts wrapper PID |  | open |
| 61 | `src/engine_observer.rs:92` | substring "hipfire" classifies editors/log viewers as engines | exe match | open |
| 62 | `src/engine_strixite.rs:431` | scope stop targets .service | scope_unit_name | open |
| 63 | `src/engine_hipfire.rs:689/280` | owned port falls back to generic port; ctx window default 8192 ignores config |  | open |
| 64 | `src/engine_systemd.rs:121` | --user only; can't see system hipfire unit |  | open |
| 65 | `src/inflight.rs:187` | cancel before subscribe lost (watch send with no receiver) | send_replace(true) | open |
| 66 | `src/inflight.rs:264` | live requests >30 min swept from registry, uncancellable | lifetime = handle | open |
| 67 | `src/health.rs:43` | breaker half-open releases all callers; dashboard read mutates state | single half-open probe, non-mutating reads | open |
| 68 | `src/credentials.rs:321` | failed vault save still mutates live state | persist candidate then publish | open |
| 69 | `src/decision.rs:378` | object content to OpenAI-compatible classifier -> 400 -> heuristic | string-encode | open |
| 70 | `src/plugins/mod.rs:221` | plugin reply before callback registered -> false timeout; cancelled waiters leak | register first + drop guard | open |
| 71 | `src/inference_state.rs:97` | overlapping requests clear each other's status | key by request id | open |
| 72 | `src/llama_swap_register.rs:69` | basename match may pick different GGUF | match full relative path | open |
| 73 | `src/llama_swap_register.rs:113` | incomplete shard sets pass | require all indices in same dir | open |
| 74 | `src/model_downloads.rs:896` | unbounded backlog hides running job | bound + always list active | open |
| 75 | `src/server_mode.rs:405` | concurrent stop removes replacement container | serialize, target by id | open |
| 76 | `src/swap_catalog.rs:760` | split models undercounted in admission | size all shards | open |
| 77 | `src/swap_catalog.rs:346` | failed catalog write still mutates live | persist then publish | open |
| 78 | `src/serving_identity.rs:123` | dead serving identity keeps winning exact-model routing | reconcile + fall through | open |
| 79 | `src/router.rs:1559` | cancel during prefill leaks active-consumer protection | RAII guard before await | open |
| 80 | `src/review_loop.rs:552` | final local leg re-dials original cloud choice first | explicit local choice | open |
| 81 | `src/router.rs:1227` | auto reviews ignore local-fallback / no-rewrite flags | thread settings into route_slot | open |
| 82 | `src/bonsai_server.rs:259` | concurrent toggles start before old exits | lock whole toggle | open |
| 83 | `src/endpoint_support.rs:24` | negative capability cache survives engine replacement on same port | expire on generation change | open |
| 84 | `src/plugins/mod.rs:724` | concurrent config/KV writes lose updates | serialize RMW | open |
| 85 | `src/plugins/mod.rs:984` | dotted keys can exceed parser nesting -> unreadable config | depth cap | open |
| 86 | `src/plugins/rpc.rs:265` | disconnected plugin's tasks keep inference slots | cancel on close | open |
| 87 | `src/plugins/rpc.rs:619` | completion collector drops stream errors and tool-call deltas | aggregate both | open |
| 88 | `plugins/bridge/src/bridge/core.rs:258` | OMP closing stdout without exit hangs bridge | bound wait | open |
| 89 | `plugins/bridge/src/bridge discord/mod.rs:716` | one-off override replaces channel session | don't persist | open |
| 90 | `plugins/bridge/src/bridge/main.rs:438` | single-transport builds don't compile | feature-gate | open |
| 91 | `plugins/bridge/src/bridge/tests/smoke_stub.py:177` | smoke test passes before startup | wait for post-start call | open |
| 92 | `install.sh:60` | recursive chown on shared models parent | touch only created dirs | open |
| 93 | `install.sh:244` | repair truncates .env + regenerates secret | create only if absent | open |
| 94 | `install.sh:576 (+fix-missing-users.sh:60)` | rewrites every user's unit | per-account | open |
| 95 | `install.sh:783` | claude harness install passes invalid arg | drop args | open |
| 96 | `install.sh:781` | multi-user harnesses hard-coded to :9099 | pass provisioned endpoint | open |
| 97 | `scripts/hooks/pre-commit:73` | stages unstaged Cargo.toml/lock edits | bump staged only | open |
| 98 | `deploy/user-setup.sh:33` | placeholder key bypasses onboarding; prompt echoes key | reject placeholder, silent read | open |
| 99 | `src/benchmark.rs:2444` | job history loads full request/result JSON for 100 jobs, bypasses explorer response budget | summary rows, bounded off-runtime serialization | open |
| 100 | `src/benchmark.rs:794` | schema v3 canonical JSON adds serving_runtime_id:null -> legacy experiment hashes change (rejected/duplicated) | preserve legacy canonical form | open |
| 101 | `src/benchmark.rs:3038` | >10K telemetry samples make run unusable as baseline (run_detail cap) | narrow baseline query | open |
| 102 | `src/benchmark.rs:3812` | TEPR denominator counts runs without token measurements | unavailable for incomplete cohorts | open |
| 103 | `src/benchmark.rs:1597` | llama-bench import can merge rows from different configs | cross-check config fields | open |
| 104 | `src/observability.rs:1054` | background probes read file credentials synchronously under credential mutex on tokio worker | off-runtime resolve | open |
| 105 | `src/benchmark_lab.rs:1503` | suites GET hashes source trees on tokio workers | spawn_blocking | open |
| 106 | `src/observability.rs:949` | native vs llama-swap tag mismatch drops native stream measurements | normalize | open |
| 107 | `src/benchmark_lab.rs:1065` | candidate-controlled pytest config/hooks can fake hidden-test pass | trusted harness dir | open |
| 108 | `src/benchmark_lab.rs:2017` | Riddllr EOF without [DONE] graded as success, immutable | require terminal event | open |
| 109 | `src/benchmark_lab.rs:1370` | execution settings not in experiment identity -> run can't be saved after full inference | include in identity | open |
| 110 | `src/benchmark/imports.rs:107` | prepare-import rejects serving-runtime experiments | propagate definition | open |
| 111 | `src/benchmark_lab.rs:2683` | grader normalizer drops signs (42 == -42) | preserve sign | open |
| 112 | `src/main_dashboard.html:3642` | JSON.stringify ids inside double-quoted onclick attributes break controls | event listeners | open |
| 113 | `src/main_dashboard.html:4224` | escHtml path inside inline JS string | closure binding | open |
| 114 | `src/main_dashboard.html:1479` | turnsOf plain-object keyed by prompt (inherited keys) | Map | open |
| 115 | `src/main_dashboard.html:1008` | global inference phase misclassifies completed cards as Live | per-card match | open |
| 116 | `src/main_dashboard.html:3175` | polling re-renders decision probe input | keep mounted | open |
| 117 | `src/main_dashboard.html:4119` | failed restart looks like success | check POST + instance change | open |
| 118 | `src/session.html:126` | fetch rejection leaves buttons disabled | catch + re-enable | open |
| 119 | `src/benchmarks.html:482` | comma-joined radar entity labels split server-side | repeated params | open |
| 120 | `src/toolbox_catalog/schema_validate.rs:457` | catalog sync accepts entries with missing/non-string id; typed loader then rejects whole catalog | require nonempty string id | open |
| 121 | `src/tests/v2_l3_plugin_decision.rs:283` | mock returns non-SSE JSON -> EmptyReview -> escalation (explains base failure at :742) | SSE verdict | open |
| 122 | `src/tests (many)` | daemon port released before bind (v2_l2:427 rpc_unknown_method flake, daemon_availability:303, l3:720, l4:595, l5:742, l6:1012, l7:359) | bind port 0 and report | open |
| 123 | `src/tests (many)` | blocking Command::output() with no deadline under SUITE_GATE (l3:847, l4:789, l6:1216, l7:800, plugin_decision:439, l5:876, daemon_availability:565 1h socket read) | deadline runner | open |
| 124 | `src/tests (several)` | children (plugins, webhook, fake engines, sleep) not killed on panic (l3:894,1372; l7:465; l5_smoke:139; v2_l2_fixpass:111) | process-group guard | open |
| 125 | `src/tests/v2_l7_acceptance.rs:390` | boot-refusal watchdog compares captured start time, never expires | compare now | open |
| 126 | `src/tests/v2_l4_acceptance.rs:1153` | unknown-platform probe asserts contradictory results | fix helper | open |
| 127 | `src/tests/review_fallback_test.rs:388` | all-429 test can pass without dialing fallback | assert call sequence | open |
| 128 | `src/vacuous/weak tests: subs_routing:342 fallback, stream_test:28 keepalive deadline, v2_l1:623 feature gate, v2_l2:1274 in-flight cap, v2_l2:1126 method grant, v2_l2:1615 dry-run, l3:3112 midstream, l3:2433 opencode, l3:1893/1964 bonsai, l3:2231 credential edit, l3:1477 bypass, l3:1693 decision CLI, l6:2921 parity, l6:3449 bearer, l6:2174 masking, l6:4178 budget, l6:2467 pool exclusion, l6:3571 LAN alias, l5_smoke:478 cutover, l7:943 no-shim, plugin_decision:747/660/835, l5:2215 zombie pid_alive, l5:2418 hipfire, install_test:9/154, anthropic_shim:263, daemon_availability:1018/850` | see per-chunk notes |  | open |
| 129 | `src/timing races: l6:3382 LAN burst, l5_smoke:373 80 ms grace, l4:2080/2712, l5:1668/1869, subs_routing:80 single-read mock` | controlled clocks/barriers |  | open |

### Low (2)

| # | Location | Finding | Fix | Status |
|---|---|---|---|---|
| 1 | `.github/workflows/ci.yml:37` | "0 warnings" gate accepts warnings | -D warnings | open |
| 2 | `src/model_observability.html:225` | baseline save conflict leaves Confirm disabled | re-enable | open |
| Impact | Location | What | Fix |
|---|---|---|---|
| high | `tokens.rs:98` | fixed half-window (64K) output reservation for every review | model-specific reasoning budget/effort |
| high | `review_loop.rs:351` | parse failures replay full review up to 5x | one format-constrained retry, per-attempt telemetry |
| high | `router.rs:1288` | shim auto routing awaits /models (up to 5 s) before dispatch | cached model list refreshed off path |
| high | `context.rs:235` | git output fully buffered before limits | stream with cap |
| high | `prompt.rs:57` | small (<4 KiB) doc sections always kept: ~36 KiB unconditional docs vs 10.5 KB diff | shared doc budget ranked by relevance |
| high | `daemon.rs:981` | hot-reload swap endpoint/model keys as one validated snapshot (avoids restart per engine swap, keeps review state) | ArcSwap snapshot |
| high | `swap_scheduler.rs:2412/2984` | sync stops/PID waits/health probes on tokio workers | async/bounded blocking |
| high | `swap_catalog.rs:379` | full-catalog sync rewrite on every stream completion under mutex | in-memory LRU + coalesced background writer |
| high | `bridge signal/mod.rs:1102` | unbounded queue, serial dispatcher | bound + overload policy |
| high | `main_dashboard.html:4286` | full review history (all sessions, all turns) fetched every 3 s per tab | summaries/deltas, detail on demand |
| med | `router.rs:1970` | vault re-read/parsed synchronously per request before adapter cache | cache by file version |
| med | `router.rs:1906` | request serialized 3x for sizing/metering/wire | compute once |
| med | `router.rs:2749` | budget ledger written synchronously on runtime per stream end | background coalescing writer |
| med | `router.rs:2709` | budget capture drains buffer per SSE line (quadratic) + double JSON parse | parse once |
| med | `router.rs:2315` | deep clone of whole chat request on direct local route | move unless fallback |
| med | `server.rs:1049/2337` | session polling reads whole JSONL transcripts for first line | bounded read + mtime cache |
| med | `server.rs:1275/1018` | log tail endpoints read whole logs | seek from end |
| med | `server.rs:3623` | toolbox catalog (118 KB JSON) reparsed per request | cache |
| med | `server.rs:5821` | provider registry lock held across disk I/O | publish snapshot |
| med | `context.rs:94` | 6 sequential git processes per gather in HEAD mode | resolve once |
| med | `context.rs:184` | up to ~20 MiB untracked reads for a 70 KiB section | enforce remaining budget while reading |
| med | `session.rs:307` | session list deep-clones all histories under one lock | summary projection |
| med | `ledger.rs:78` | sync fsync'd ledger rewrite on tokio worker per completion | blocking writer |
| med | `mcp_server.rs:326, cli.rs:894, escalation/mod.rs:751` | polls fetch full session detail incl llm_turns every 2-5 s | compact status endpoint |
| med | `swap_scheduler.rs:855/3754/1670` | full ledger/catalog rewrite per event/stream completion; canonicalize per lookup | batch/cache |
| med | `engine_observer.rs:243` | serial /proc scan + probes on tokio worker | serial /proc scan + probes on tokio worker |
| med | `credentials.rs:394` | full vault read+parse per live lookup | validated snapshot off-runtime |
| med | `classifier.rs:334` | excerpt copies whole message | slice first |
| med | `swap_catalog.rs:312` | lookup deep-clones whole catalog | clone one entry |
| med | `toolbox_catalog.rs:230` | dashboard poll re-parses 121 KB catalog twice/3 s | cache validated catalog |
| med | `provider_budget.rs:203` | sync ledger write on stream EOF/drop on tokio workers | background writer |
| med | `residency.rs:102` | canonicalize before exact-id match | exact first |
| med | `plugins/rpc.rs:586` | buffers whole SSE body | incremental parse |
| med | `scripts/mica-router-adapter.py:141` | unbounded read wait / threads | deadline + cap |
| med | `src/benchmark.rs:3356` | export does 100 counts + 100 growing-offset queries | single ordered cursor |
| med | `src/observability.rs:1324` | models API deep-clones + reserializes snapshot per request | serialize once on publish |
| med | `main_dashboard.html:4531` | two overlapping /api/inflight pollers | single-flight poller |
| med | `main_dashboard.html:3784` | active downloads trigger full-catalog fs sweeps every 3 s | poll jobs only |
| med | `src/toolbox_catalog.rs:228` | catalog rebuilt (121 KB JSON parse+validate) per request | cache typed result |
| med | `tests/v2_l6_acceptance.rs:2014` | breaker test sleeps 61 s holding the suite gate | deterministic clock |
| low | `router.rs:2433` | shim ctx YAML read+parsed per chain build | cache |
| low | `server.rs:2984` | shim health duplicates upstream probes | share |
| low | `providers.rs:558` | sort to pick best candidate | single pass |
| low | `daemon.rs:1202` | idle-second /running and /slots probes | gate on active local rows |
| low | `session.html:186` | terminal sessions keep polling full details | stop at terminal |