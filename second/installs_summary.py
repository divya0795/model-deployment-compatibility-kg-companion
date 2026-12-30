#!/usr/bin/env python3
"""Second reader, test Y: committed predictions against real installations. -> results/transformers_installs_summary.json"""
import collections, gzip, json, os, sys
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."); sys.path.insert(0, f"{ROOT}/second")
from analyse import wil
P = [json.loads(l) for l in open(f"{ROOT}/data/transformers_plan.jsonl")]; X = {(r["release"], r["file"]): r for r in map(json.loads, open(f"{ROOT}/results/transformers_installs.jsonl"))}; O = {}; wrong = []
G = collections.defaultdict(list)
for p in P:
    r = X.get((p["release"], p["file"])); ok = None if r is None or r["observed"] is None else r["observed"][0] == p["predicted"]
    same = ok and (p["predicted"] == "loads" or r["observed"][1] == p["error"] and r["observed"][4] == p["line"]); G[p["part"], p["group"]].append((p, ok, same))
    if ok is False: wrong.append(dict(part=p["part"], role=p["role"], release=p["release"], repository=p["repository"], predicted=p["predicted"], line=p["line"], observed=r["observed"][:3], versions=r["versions"]))
for part in ("Y1", "Y2", "Y3"):
    Z = [v for (q, _), v in G.items() if q == part]; D = [v for v in Z if all(ok is not None for _, ok, _ in v)]; good = sum(all(ok for _, ok, _ in v) for v in D); L = [x for v in Z for x in v]
    O[part] = dict(cases=len(Z), decided=len(D), right=good, share=round(100 * good / len(D), 1), ci=wil(good, len(D)), loads=len(L), predicted_loads=[sum(ok is True for p, ok, _ in L if p["predicted"] == "loads"), sum(p["predicted"] == "loads" for p, _, _ in L)], predicted_refusals=[sum(ok is True for p, ok, _ in L if p["predicted"] != "loads"), sum(p["predicted"] != "loads" for p, _, _ in L)],
                   refused_at_the_predicted_line=sum(bool(s) for p, _, s in L if p["predicted"] != "loads"), refusals_by_kind=dict(collections.Counter(p["kind"] for p, _, _ in L if p["predicted"] != "loads")))
    if part == "Y1":
        for k in ("need", "demand"):
            d = [v for v in D if any(p["kind"] == k for p, _, _ in v)]; O[part][f"floor set by a {k}"] = [sum(all(ok for _, ok, _ in v) for v in d), len(d)]
        O[part]["one load only, floor 4.0.0"] = sum(len(v) == 1 for v in D)
S = {f"{r['n']:04d}": r for r in map(json.loads, open(f"{ROOT}/data/transformers_sample.jsonl"))}
O["Y3 by sample"] = {g: [sum(all(ok for _, ok, _ in v) for (q, f), v in G.items() if q == "Y3" and S[f][g]), sum(q == "Y3" and S[f][g] for q, f in G)] for g in ("random", "top")}
O["releases"] = dict(collections.Counter({r["release"]: r["environment"] for r in X.values()}.values())); O["wrong"] = wrong
# Exploratory: the same loads against the judgement with the dependencies of each release day.
d = json.load(gzip.open(f"{ROOT}/data/transformers_history_day.json.gz", "rt")); ix = {r["version"]: i for i, r in enumerate(d["releases"])}
Z = [(d["outcomes"][d["verdicts"][f][ix[v]]][0] == r["observed"][0]) for (v, f), r in X.items()]; O["with the dependencies of the day"] = [sum(Z), len(Z)]
json.dump(O, open(f"{ROOT}/results/transformers_installs_summary.json", "w"), indent=1); print(json.dumps(O, indent=1))
