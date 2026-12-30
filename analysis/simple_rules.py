#!/usr/bin/env python3
"""Does the inferred constraint beat rules a user could apply without it? Exploratory, added 2026-12-28 while revising the paper.
On the 4,872 executed loads: sensitivity and specificity of each rule for "fails to load". On the census: how much newer than needed
is the engine that the date rule asks for. -> results/simple_rules.json"""
import collections, csv, datetime as D, gzip, json, os, random, statistics as st, sys
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."); sys.path.insert(0, f"{ROOT}/kg")
from contract import History, demands, tensor_names, utc, violations
H = History(programs=True); DM = demands(); ids = {v: k for s in H.states for k, v in s["type"].items()}; F = {}; meta = {}
for l in open(f"{ROOT}/data/artifact_facts.jsonl"):
    r = json.loads(l)
    if r["format"] == "gguf":
        kv = r["facts"]["kv"]
        F[r["artifact_id"]] = dict(arch=kv["general.architecture"], tok=kv.get("tokenizer.ggml.model"), pre=kv.get("tokenizer.ggml.pre"), types=[ids[int(t)] for t in r["facts"]["tensor_type_ids"]], version=r["facts"]["gguf_version"])
for l in open(f"{ROOT}/data/artifacts.jsonl"):
    r = json.loads(l); meta[r["artifact_id"]] = r
NM = tensor_names()
for a, r in meta.items():
    if a in F:
        F[a]["tensors"] = NM[r["repo"], r["files"][0]]; F[a]["refused_by"] = DM[r["repo"], r["files"][0]]
doc = {}
for l in gzip.open(f"{ROOT}/preds/doclist.jsonl.gz", "rt"):
    r = json.loads(l); a, e, b, _ = r["query"].rsplit("|", 3); doc[a, e, b] = r["verdict"] == "FAILS"
C = {}
for fn, op in (("labels_dev.jsonl", open), ("labels_test.jsonl.gz", lambda p: gzip.open(p, "rt"))):
    for l in op(f"{ROOT}/labels/{fn}"):
        r = json.loads(l)
        if r["engine"] == "llama.cpp":
            C[r["artifact_id"], r["release_id"], r["backend"]] = (r["base"], r["label"] == "FAILS")
rel = lambda e: H.idx[e.split("@")[1]]; only = lambda f, *k: {x: f[x] for x in k}
R = {"always loads": lambda a, e, b: False,
     "release no older than the file": lambda a, e, b: utc(H.date[rel(e)])[:10] < meta[a]["date"],
     "release no older than the base model's first GGUF": lambda a, e, b: utc(H.date[rel(e)])[:10] < meta[a]["base_first"],
     "supported-model list": lambda a, e, b: doc[a, e, b],
     "architecture only": lambda a, e, b: bool(violations(H.state(rel(e)), only(F[a], "arch"))),
     "contract (five kinds)": lambda a, e, b: bool(violations(H.state(rel(e)), only(F[a], "arch", "tok", "pre", "types", "version"))),
     "contract (six kinds)": lambda a, e, b: bool(violations(H.state(rel(e)), only(F[a], "arch", "tok", "pre", "types", "version", "tensors"))),
     "contract (both sides)": lambda a, e, b: bool(violations(H.state(rel(e)), F[a]))}
out = {"cells": len(C), "failing": sum(f for _, f in C.values())}


def score(n):
    s = n[1, 1] / max(1, n[1, 1] + n[1, 0]); p = n[0, 0] / max(1, n[0, 0] + n[0, 1]); return s, p, (s + p) / 2


for name, fn in R.items():
    by = collections.defaultdict(collections.Counter)
    for k, (base, fail) in C.items():
        by[base][int(fail), int(fn(*k))] += 1
    tot = sum(by.values(), collections.Counter()); ks, rng, bs = sorted(by), random.Random(4102), []
    for _ in range(2000):
        t = collections.Counter()
        for k in rng.choices(ks, k=len(ks)):
            t.update(by[k])
        bs.append(score(t)[2])
    bs.sort(); s, p, b = score(tot)
    out[name] = dict(wrong=tot[1, 0] + tot[0, 1], missed=tot[1, 0], false_alarms=tot[0, 1], sensitivity=round(s, 3), specificity=round(p, 3), balanced=round(b, 3), ci=[round(bs[49], 3), round(bs[1949], 3)])
since = D.date(2025, 12, 28); day = lambda x: D.date.fromisoformat(x[:10])
for smp in ("random", "top"):
    m = [(day(r["uploaded"]) - day(r["floor_date"])).days for r in csv.DictReader(open(f"{ROOT}/data/census_floors.csv")) if r[smp] == "1" and r["status"] == "open" and day(r["uploaded"]) >= since]
    m.sort(); q = lambda p: m[int(p * len(m))]
    out["days the upload date exceeds the floor, " + smp] = dict(n=len(m), q25=q(.25), median=st.median(m), q75=q(.75), over_180=sum(x > 180 for x in m) / len(m))
json.dump(out, open(f"{ROOT}/results/simple_rules.json", "w"), indent=1); print(json.dumps(out, indent=1))
