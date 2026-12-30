#!/usr/bin/env python3
"""Exploratory: what a comparison of consecutive contracts would have reported in the history of llama.cpp. A release loses a tensor when an architecture that both releases accept no longer creates it (names ending in .weight or .bias).
With the loads of exec/boundary_regress.py. -> results/regressions.json"""
import collections, datetime as D, json, os, sys
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."); sys.path.insert(0, f"{ROOT}/kg")
from contract import History, utc
H = History(); w = lambda s: {x for x in s if x.endswith((".weight", ".bias"))}; day = lambda i: D.datetime.fromisoformat(utc(H.date[i])); loss = {}
for (a, b, k), (c, _, l) in zip(H.runs, H.runs[1:]):
    s, t = H.states[k], H.states[l]
    for x in s["tensors"]:
        n = w(s["tensors"][x]) - w(t["tensors"].get(x, ())) if x in t["arch"] else set()
        if n:
            back = next((H.runs[q][0] for q in range(len(H.runs)) if H.runs[q][0] > c and n & w(H.states[H.runs[q][2]]["tensors"].get(x, ()))), None)
            loss.setdefault(H.names[c], []).append(dict(architecture=x, tensors=len(n), example=sorted(n)[0], back_in=H.names[back] if back else None, days=round((day(back) - day(c)).total_seconds() / 86400, 1) if back else None))
L = [json.loads(l) for l in open(f"{ROOT}/results/boundary_regress.jsonl")]; R = [x for o in L for x in o["runs"]]
kinds = {k: sum(bool(H.states[a[2]][k] - H.states[b[2]][k]) for a, b in zip(H.runs, H.runs[1:])) for k in ("arch", "tok", "pre")}
kinds["type"] = sum(bool(set(H.states[a[2]]["type"]) - set(H.states[b[2]]["type"])) for a, b in zip(H.runs, H.runs[1:]))
o = dict(releases_with_a_loss=len(loss), releases_with_a_loss_later_undone=sum(any(x["back_in"] for x in v) for v in loss.values()), architectures_later_undone=sum(bool(x["back_in"]) for v in loss.values() for x in v), losses=loss, releases_that_drop_another_value=kinds,
         loaded=dict(events=sum(bool(o["runs"]) for o in L), loads=len(R), as_predicted=sum((x["outcome"] != "passed") == bool(x["predicted"]) for x in R), built=sum(x["program"] != "published" for x in R)))
json.dump(o, open(f"{ROOT}/results/regressions.json", "w"), indent=1); print(json.dumps(o))
