#!/usr/bin/env python3
"""How much of the loading code the interpreter follows: for 250 random census files and one release per half year (the last of each half year), the share of tensor dimensions whose expected value is known, of tensors whose name is known, and of
interpretations that end in a refusal or reach the creation of tensors. -> results/interpreter_coverage.json"""
import collections, gzip, json, os, random, sys
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."); sys.path.insert(0, f"{ROOT}/kg")
import loader_interp as L
from contract import History, utc
H = History(); PR = L.Programs(); R = [r for r in map(json.loads, gzip.open(f"{ROOT}/data/headers.jsonl.gz", "rt")) if "tensors" in r]; R.sort(key=lambda r: (r["id"], r["file"])); random.seed(4102); R = random.sample(R, 250); N = collections.Counter(); create = L.Interp.create


def count(s, f, a):
    d = next((x for x in a if x[0] == "l"), None)
    if d:
        v = [s.ev(x) for x in d[1]]; N["tensors"] += 1; N["dimensions"] += len(v); N["dimensions known"] += sum(not isinstance(x, L.Unknown) for x in v)
        n = [s.tensor_name(x) for x in a if x[0] in ("c", "cm")]; N["names known"] += any(not isinstance(x, L.Unknown) for x in n)
    return create(s, f, a)


L.Interp.create = count; out = {}; half = {}
for i, n in enumerate(H.names):
    d = utc(H.date[i]); half[d[:4] + ("a" if d[5:7] < "07" else "b")] = i
for k, i in sorted(half.items()):
    N.clear(); st = PR.release_state[i]
    for r in R:
        h = L.Header(r); p = PR.program(st, h.arch)
        if p:
            t0 = N["tensors"]; o = L.refusal(p, h); N["files"] += 1; N["refused"] += o is not None; N["neither refused nor at the tensors"] += o is None and N["tensors"] == t0
    out[H.names[i]] = dict(N)
T = sum((collections.Counter(x) for x in out.values()), collections.Counter()); out["all"] = dict(T, share_dimensions=round(T["dimensions known"] / T["dimensions"], 4), share_names=round(T["names known"] / T["tensors"], 4))
json.dump(out, open(f"{ROOT}/results/interpreter_coverage.json", "w"), indent=1); print(json.dumps(out, indent=0))
