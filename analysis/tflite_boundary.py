#!/usr/bin/env python3
"""E3: released TensorFlow Lite interpreters against the mined contract, and as referee where the hand-kept table differs. Input: one probe output per release
(exec/tflite_probe.py), merged into data/tflite_probe.json by --merge DIR. -> results/tflite_boundary.json"""
import collections, glob, json, os, sys
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."); sys.path.insert(0, f"{ROOT}/analysis")
from tflite_table import floor, key
if sys.argv[1:2] == ["--merge"]:
    o = {}
    for p in glob.glob(sys.argv[2] + "/*.json"):
        o[os.path.basename(p).split("-")[0]] = json.load(open(p))
    json.dump(o, open(f"{ROOT}/data/tflite_probe.json", "w"), separators=(",", ":"))
X = json.load(open(f"{ROOT}/data/tflite_probe.json")); d = json.load(open(f"{ROOT}/data/tflite_contract.json"))
acc = {r["release"]: r["accepts"] for r in d["releases"]}; mm = lambda v: ".".join(v.split(".")[:2])
c = collections.Counter(); bad = []; run = collections.defaultdict(dict); other = collections.Counter()
for v, rows in X.items():
    for o, n, e in rows:
        rej = bool(e) and ("Didn't find op" in e or "out of range" in e); other[e[:80] if e and not rej else None] += 1
        p = n in acc[mm(v)].get(o, []); run[o, n][mm(v)] = not rej; c["accepted" if not rej else "rejected", "accept" if p else "reject"] += 1
        if p == rej:
            bad.append([o, n, v, "program " + ("rejects" if rej else "accepts")])
ref = collections.Counter(); cases = []; rel = sorted({mm(v) for v in X}, key=key)
tab = {(o, v): l for o, v, l in d["table"]["entries"] if l[:1].isdigit()}
allp = collections.Counter()
for (o, v), l in tab.items():
    f, _ = floor(o, v); r = run[o, v]; ok = [m for m in rel if r[m]]
    first = ok[0] if ok else None                               # first tested release whose program accepts the pair
    if first == rel[0] or (first is None and key(l) > key(rel[-1])):
        allp["boundary before 2.5 or not reached"] += 1; continue
    allp["boundary in range"] += 1
    a, b = (f and key(f)) == (first and key(first)), key(l) == key(first or "9.9"); low = key(l) < key(first or "9.9")
    ref["mined right" if a else "mined wrong", "table right" if b else "table too low" if low else "table higher"] += 1
    if not (a and b):
        cases.append([o, v, "table " + l, "mined " + str(f), "program " + str(first)])
n = sum(c.values())
out = dict(releases=sorted(X, key=key), pairs=len(run), loads=n, confusion={f"program {a}, mined {b}": k for (a, b), k in c.items()}, agreement=1 - len(bad) / n, disagreements=bad, unexpected_errors={k: v for k, v in other.items() if k},
           referee_scope=allp, referee={f"{a}, {b}": k for (a, b), k in ref.items()}, cases=cases)
json.dump(out, open(f"{ROOT}/results/tflite_boundary.json", "w"), indent=0); print({k: v for k, v in out.items() if k not in ("cases",)}); [print(*x) for x in cases]
