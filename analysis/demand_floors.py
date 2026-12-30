#!/usr/bin/env python3
"""RQ4: floors that a demand of the engine sets: for each release, architecture and demand, the files of the census and an example. -> results/demand_floors.json"""
import collections, json, os, re, sys
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."); sys.path[:0] = [f"{ROOT}/kg", f"{ROOT}/exec"]
from contract import DEMANDS, violations
import two_sided as W
H = W.H; E = collections.defaultdict(list); SIDE2 = set(DEMANDS.values()); six = 0
for r, f, iv in W.files():
    if not iv or iv[-1][1] != W.N - 1 or not iv[-1][0]:
        continue
    i = iv[-1][0]; s = H.state(i - 1); v = violations(s, f)
    if v[0] in SIDE2:
        k, d = f["refused_by"][s["program"]]; j = H.floor({a: b for a, b in f.items() if a != "refused_by"})[0]; E[H.names[i], f["arch"], k, re.sub(r"\.\d+\.", ".%d.", re.sub(r": \[.*", "", d))].append((r["id"], r["random"], r["top"], H.names[j], d))
out = [dict(floor=k[0], architecture=k[1], demand=k[2], detail=k[3], files=len(X), random=sum(x[1] for x in X), top=sum(x[2] for x in X), floor_by_needs_alone=collections.Counter(x[3] for x in X).most_common(3), example=X[0][0], example_detail=X[0][4]) for k, X in sorted(E.items(), key=lambda t: H.idx[t[0][0]])]
json.dump(out, open(f"{ROOT}/results/demand_floors.json", "w"), indent=1)
for o in out:
    print(o["floor"], o["architecture"], o["demand"], o["detail"][:60], "|", o["files"], o["random"], o["top"], "|", o["floor_by_needs_alone"], o["example"], "|", o["example_detail"][-75:])
