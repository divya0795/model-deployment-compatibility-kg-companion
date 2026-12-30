#!/usr/bin/env python3
"""B1: inferred floors against the execution study's 203 GGUF files x 12 llama.cpp builds (re-analysis). -> results/contract_executions.json"""
import collections, gzip, json, os, sys
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."); sys.path.insert(0, f"{ROOT}/kg")
from contract import History, demands, tensor_names, violations
H = History(programs=True); DM = demands(); F = {}; NM = tensor_names(); AR = {a["artifact_id"]: (a["repo"], a["files"][0]) for a in map(json.loads, open(f"{ROOT}/data/artifacts.jsonl")) if a.get("files")}; FIVE = "--five" in sys.argv; SIX = "--six" in sys.argv          # --five: without the created tensors, as pre-specified; --six: all needs, without the demands; default: both sides
ids = {v: k for k, v in H.state(len(H.rel) - 1)["type"].items()}
for s in H.states:
    ids.update({v: k for k, v in s["type"].items()})
for l in open(f"{ROOT}/data/artifact_facts.jsonl"):
    r = json.loads(l)
    if r["format"] == "gguf":
        f = r["facts"]; kv = f["kv"]
        F[r["artifact_id"]] = dict(arch=kv["general.architecture"], tok=kv.get("tokenizer.ggml.model"), pre=kv.get("tokenizer.ggml.pre"),
                                   types=[ids[int(t)] for t in f["tensor_type_ids"]], version=f["gguf_version"], tensors=() if FIVE else NM[AR[r["artifact_id"]]], refused_by={} if FIVE or SIX else DM[AR[r["artifact_id"]]])
ran = {}                                     # (file, build, backend) -> (failed, cause)
for fn, op in (("labels_dev.jsonl", open), ("labels_test.jsonl.gz", lambda p: gzip.open(p, "rt"))):
    for l in op(f"{ROOT}/labels/{fn}"):
        r = json.loads(l)
        if r["engine"] == "llama.cpp":
            ran[r["artifact_id"], r["release_id"].split("@")[1], r["backend"]] = (r["label"] == "FAILS", r["cause"], r["cause_detail"])
builds = sorted({b for _, b, _ in ran}, key=lambda b: int(b[1:]))
c = collections.Counter(); bad = []
for (a, b, be), (fail, cause, det) in ran.items():
    v = violations(H.state(H.idx[b]), F[a]); c[fail, bool(v)] += 1
    if fail != bool(v):
        bad.append(dict(file=a, build=b, backend=be, failed=fail, cause=cause, detail=det, predicted=v))
inside = tight = never = nonmono = 0; per = []
for a, f in F.items():
    i, st = H.floor(f); obs = [any(ran.get((a, b, be), (True,))[0] is False for be in ("cpu", "gpu")) for b in builds]
    if True in obs and False in obs[obs.index(True):]:
        nonmono += 1
    lo = max([k for k, o in enumerate(obs) if not o], default=-1); hi = lo + 1     # last failing, first of the final working run
    fb = H.idx[builds[hi]] if hi < len(builds) else None; lb = H.idx[builds[lo]] if lo >= 0 else -1
    ok = (i is not None and st == "open" and fb is not None and lb < i <= fb) if fb is not None else (st != "open" or i > lb)
    inside += ok; never += fb is None
    per.append(dict(file=a, floor=None if i is None else H.names[i], status=st, last_failing=builds[lo] if lo >= 0 else None, first_working=builds[hi] if hi < len(builds) else None, consistent=bool(ok)))
res = dict(files=len(F), cells=len(ran), confusion={f"failed={k[0]},predicted_fail={k[1]}": n for k, n in c.items()}, wrong_cells=len(bad), builds=builds,
           floor_consistent=inside, never_worked_in_sample=never, files_that_stop_loading=nonmono, causes=collections.Counter(b["cause"] for b in bad),
           inconsistent=[p for p in per if not p["consistent"]], wrong=bad[:40], per_file=per)
json.dump(res, open(f"{ROOT}/results/contract_executions{'_five' if FIVE else '_six' if SIX else ''}.json", "w"), indent=0)
print({k: v for k, v in res.items() if k not in ("per_file", "wrong", "inconsistent")}); [print(p) for p in res["inconsistent"][:12]]; [print(p) for p in bad[:6]]
