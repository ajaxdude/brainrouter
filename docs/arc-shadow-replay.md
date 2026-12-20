# ARC routing advisor: offline shadow replay (B31)

Advisory only. Nothing here is read by the router, changes a route, or has production authority.

## What ARC is

[ARC-1.0](https://huggingface.co/rayline-ai/ARC-1.0) (Apache-2.0) is Rayline's routing classifier, built on Qwen3.5-0.8B. It scores (model, thinking-level) actions for the next request. Pinned revision: `3b581eac6613d0bc680d28059bd643dbbd3d8304`, release `arc-1.0-20261111`.

## Advisor design: three candidates

| Candidate | What it is | Verdict |
|---|---|---|
| A. Run ARC through the Rayline CLI's local mode | Scores Brainrouter's own traces | Rejected for now. It needs a signed-in Rayline account, a curl-piped installer for the closed `rayline-core` binary, and per-session billing. The weights use a custom architecture (`ArcImagePolicyForPooling`) with no public modeling code. That is Jerome's call, not an offline step. |
| B. Replay ARC's pinned goldens, restricted to Brainrouter's pool | Uses ARC's own recorded scores and selections (54 turns across 20 authored sessions, recorded by Rayline on an NVIDIA L4) | **Chosen.** Offline, CPU-only, needs no account, pinned by sha256, byte-reproducible. |
| C. A Brainrouter-native rule | Thinking off below 100 request tokens, otherwise default | Kept as the simple-rule comparator. |

How the replay works:
- Action IDs are `sha256({"control_id", "model": <name>})` over `runtime/arc-runtime.json`. All 49 map.
- ARC's choice is reproduced as the argmax over available and supported actions. Ties are reported as ties, because ARC breaks them on an internal arm-level rule the goldens don't expose.
- `scheduled_model_hold` turns are excluded from reproduction and from advice: ARC kept the prior model there, so there was no free choice.
- Brainrouter's pool maps to ARC as `deepseek-v4.1-flash` → the cloud leg (Synthetic → DeepInfra). The local and CPU legs serve models ARC does not know, so they are unscorable.

## Run

```sh
python3 scripts/arc_shadow/replay.py --cache /tmp/arc-cache          # creates the cache, downloads the two pinned files once, verifies sha256 before saving
python3 scripts/arc_shadow/replay.py --cache /tmp/arc-cache --offline --rows
python3 -m unittest discover -s scripts/arc_shadow                   # 9 tests, synthetic fixtures, no network
```

## Result at the pinned revision

The output sha1 is `a208438e…` for both an offline run and a fresh-download run.

| Measure | Value |
|---|---|
| Golden turns | 54 (20 authored sessions) |
| ARC's recorded choice reproduced | 53 (1 excluded schedule hold, 0 mismatches; 27 are exact ties) |
| ARC's recorded choice is outside Brainrouter's pool | 54 / 54 (mostly Claude Opus 5.5) |
| Cloud leg (DeepSeek-V4.1-Flash) offered | 27 / 54 |
| Cloud leg with **supported** ARC scores (usable advice) | 0 / 53 free-choice turns (the only supported case is the schedule hold) |
| Local and CPU legs scorable | 0 (models unknown to ARC) |
| Task success, review misses, cost per success, p95 | **unmeasured**: the goldens carry no outcomes |

Unsupported observation, not advice: in all 26 cases where ARC scored Flash without support, thinking `none` scored at least as high as default thinking.

## Conclusion

Do not enable ARC as a Brainrouter advisor. On its own pinned data it offers usable advice for Brainrouter's pool in 0 of 53 free-choice turns, and it cannot see the local legs.

Next evidence would need candidate A (Jerome's decision on the Rayline account and closed binary), run on Brainrouter's own traces with matched outcomes. That requires an approved window. The local legs would still need a local-model mapping that ARC does not publish.
