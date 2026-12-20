#!/usr/bin/env python3
"""Offline shadow replay of ARC-1.0 routing advice against Brainrouter's pool.

Reads ARC's own pinned goldens (recorded by Rayline) and recomputes the choice
restricted to the models Brainrouter can serve. Advisory only: nothing here is
read by the router, and no model, provider or network call is made except the
optional one-time download of the pinned files.
"""
import argparse
import collections
import hashlib
import json
import os
import sys
import tempfile
import urllib.request

REVISION = "3b581eac6613d0bc680d28059bd643dbbd3d8304"
PINNED = {  # sha256 from the release's arc_release.json
    "goldens.jsonl": "b0c11bc59dab2e6aefa12bf56bd37564a4dfefb7de876c87c4276a3aa2c21baf",
    "runtime/arc-runtime.json": "1893e203d2d141ae51c4681d4b7c2ab146e87665e112f44a6ed0893e6281983d",
}
# ARC model name -> Brainrouter leg. The local and CPU legs serve models ARC cannot score.
POOL = {"deepseek-v4.1-flash": "cloud (Synthetic -> DeepInfra)"}
CURRENT = "default"  # Brainrouter sends no thinking control on the cloud leg
RULE_TOKENS = 100  # simple rule: thinking off below this many request tokens


def action_map(runtime):
    out = {}
    for a in runtime["actions"]:
        name = runtime["models"][a["model"]]["name"]
        key = json.dumps({"control_id": a["control_id"], "model": name}, sort_keys=True, separators=(",", ":"))
        out[hashlib.sha256(key.encode()).hexdigest()] = (name, a.get("level") or "default")
    return out


def _top(actions):
    if not actions:
        return []
    best = max(a["score"] for a in actions)
    return [a for a in actions if a["score"] == best]


def replay_case(case, amap):
    exp = case["expected"]
    acts = exp["actions"]
    for a in acts + [{"action_id": exp["selected_action_id"]}]:
        if a["action_id"] not in amap:
            raise ValueError(f"{case['case_id']}: unmapped action {a['action_id']}")
    eligible = [a for a in acts if a["available"] and a["supported"]]
    tied = _top(eligible)
    pool = [a for a in acts if a["available"] and amap[a["action_id"]][0] in POOL]
    held = exp["reason"] == "scheduled_model_hold"  # ARC kept the prior model; no free choice to compare
    advice = [] if held else _top([a for a in pool if a["supported"]])
    return {
        "case_id": case["case_id"],
        "tokens": exp["token_count"],
        "held": held,
        "reproduced": None if held else exp["selected_action_id"] in {a["action_id"] for a in tied},
        "arc_tie": len({amap[a["action_id"]] for a in tied}) > 1,
        "arc_model": amap[exp["selected_action_id"]][0],
        "pool_available": bool(pool),
        "pool_supported": bool(advice),
        "brainrouter_advice": sorted({amap[a["action_id"]][1] for a in advice}) or None,
        "current": CURRENT,
        "rule": "none" if exp["token_count"] < RULE_TOKENS else "default",
    }


def summarize(rows):
    advised = [r for r in rows if r["brainrouter_advice"]]
    return {
        "cases": len(rows),
        "reproduced": sum(r["reproduced"] is True for r in rows),
        "not_reproduced": sum(r["reproduced"] is False for r in rows),
        "excluded_schedule_hold": sum(r["held"] for r in rows),
        "arc_ties": sum(r["arc_tie"] for r in rows),
        "pool_available": sum(r["pool_available"] for r in rows),
        "pool_supported": len(advised),
        "advice_differs_from_current": sum(r["current"] not in r["brainrouter_advice"] for r in advised),
        "advice_matches_rule": sum(r["rule"] in r["brainrouter_advice"] for r in advised),
        "advice_levels": dict(collections.Counter("/".join(r["brainrouter_advice"]) for r in advised)),
        "arc_prefers_model_outside_pool": sum(r["arc_model"] not in POOL for r in rows),
        "outcomes": "unmeasured",  # goldens are authored sessions with no task results
    }


def load_pinned(cache, fetch=True):
    data = {}
    for name, digest in PINNED.items():
        path = os.path.join(cache, os.path.basename(name))
        if os.path.exists(path):
            with open(path, "rb") as f:
                raw = f.read()
            if hashlib.sha256(raw).hexdigest() != digest:
                raise ValueError(f"{path}: sha256 does not match pinned {digest}")
        elif not fetch:
            raise FileNotFoundError(f"missing pinned file {path}")
        else:
            url = f"https://huggingface.co/rayline-ai/ARC-1.0/resolve/{REVISION}/{name}"
            with urllib.request.urlopen(url, timeout=60) as r:
                raw = r.read()
            if hashlib.sha256(raw).hexdigest() != digest:
                raise ValueError(f"{url}: sha256 does not match pinned {digest}")
            os.makedirs(cache, exist_ok=True)
            fd, tmp = tempfile.mkstemp(dir=cache, prefix=".arc-")
            try:
                with os.fdopen(fd, "wb") as f:
                    f.write(raw)
                os.replace(tmp, path)
            except BaseException:
                os.unlink(tmp)
                raise
        data[name] = raw.decode()
    return data


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--cache", required=True, help="directory holding the pinned ARC files")
    p.add_argument("--offline", action="store_true", help="never download; fail if a pinned file is missing")
    p.add_argument("--rows", action="store_true", help="also print per-case rows")
    args = p.parse_args(argv)
    try:
        data = load_pinned(args.cache, fetch=not args.offline)
    except (OSError, ValueError) as e:
        print(f"arc-shadow: {e}", file=sys.stderr)
        return 2
    amap = action_map(json.loads(data["runtime/arc-runtime.json"]))
    rows = [replay_case(json.loads(line), amap) for line in data["goldens.jsonl"].splitlines() if line.strip()]
    out = {"arc_revision": REVISION, "pool": POOL, "summary": summarize(rows)}
    if args.rows:
        out["rows"] = rows
    print(json.dumps(out, indent=1, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
