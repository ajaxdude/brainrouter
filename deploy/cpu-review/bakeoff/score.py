#!/usr/bin/env python3
"""Score a bake-off run: per case 1 = right verdict and (for a bug) the bug named; 0.5 = right verdict only; 0 = wrong or no answer."""
import json, re, sys
cases = {c["id"]: c for c in json.load(open(sys.argv[1]))}
run = sys.argv[2]
total, rows = 0.0, []
for cid, case in cases.items():
    try:
        resp = json.load(open(f"{run}/{cid}.json"))
        text = resp["choices"][0]["message"].get("content") or ""
    except (OSError, ValueError, KeyError, IndexError):
        text = ""
    m = re.search(r"\{.*\}", text, re.S)
    try:
        verdict = json.loads(m.group(0)).get("verdict") if m else None
    except ValueError:
        verdict = None
    if not case["keywords"]:
        score = 1.0 if verdict == "approve" else 0.0
    elif verdict != "request_changes":
        score = 0.0
    else:
        low = text.lower()
        score = 1.0 if any(k in low for k in case["keywords"]) else 0.5
    total += score
    rows.append((cid, verdict, score))
for r in rows:
    print(f"{r[0]:24} {str(r[1]):16} {r[2]}")
print(f"TOTAL {total}/{len(cases)}")
