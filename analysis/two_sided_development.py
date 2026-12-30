#!/usr/bin/env python3
"""The contract with both sides against every load made before it existed (development data): executions, boundary loads with six kinds, regression loads, study V. One line per distinct (file, release).
-> results/two_sided_development.json"""
import collections, gzip, json, os, re, sys
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."); sys.path[:0] = [f"{ROOT}/kg", f"{ROOT}/exec"]
from contract import History, demands, violations
from demands import needs
H = History(programs=True); DM = demands(); HD = {}
for l in gzip.open(f"{ROOT}/data/headers.jsonl.gz", "rt"):
    r = json.loads(l)
    if "tensors" in r:
        HD[r["id"], r["file"]] = needs(r)
for k, f in HD.items():
    f["refused_by"] = DM.get(k, {})
G = {}


def put(study, key, rel, failed, err):
    if key in HD and rel in H.idx:
        G.setdefault((study, key, rel), []).append((failed, err))


AR = {a["artifact_id"]: (a["repo"], a["files"][0]) for a in map(json.loads, open(f"{ROOT}/data/artifacts.jsonl")) if a.get("files")}
for fn, op in (("labels_dev.jsonl", open), ("labels_test.jsonl.gz", lambda p: gzip.open(p, "rt"))):
    for l in op(f"{ROOT}/labels/{fn}"):
        r = json.loads(l)
        if r["engine"] == "llama.cpp":
            put("executions", AR[r["artifact_id"]], r["release_id"].split("@")[1], r["label"] == "FAILS", f"{r['cause']} {r['cause_detail']}")
for n in ("boundary_six", "boundary_regress", "census_check"):
    for r in map(json.loads, open(f"{ROOT}/results/{n}.jsonl")):
        if not r.get("file"):                                # no public file for the architecture
            continue
        k = (r["file"]["id"], r["file"]["file"]) if isinstance(r["file"], dict) else (r["repository"], r["file"])
        for x in r.get("runs", []):
            if x["outcome"] not in ("program does not start", "timeout"):
                put(n, k, x["release"], x["outcome"] != "passed", x["error"])
res = {}
for (s, k, rel), v in G.items():
    f = HD[k]; st = H.state(H.idx[rel]); six = violations(st, {a: b for a, b in f.items() if a != "refused_by"}); both = violations(st, f); fail = all(a for a, _ in v); split = bool(re.search(r"-of-\d{5}", k[1]))
    o = res.setdefault(s, collections.Counter()); o["loads"] += 1; o["fail"] += fail
    for n, p in (("six", six), ("both", both)):
        o[f"{n}: refused"] += bool(p); o[f"{n}: refused but loads"] += bool(p) and not fail; o[f"{n}: accepted but fails"] += not p and fail
    o["both: accepted but fails, part of a split file"] += not both and fail and split
    if both and not six:
        o["demand " + both[0]] += 1
    if not both and fail and not split:
        print(s, rel, k[0], (v[0][1] or "")[-140:].replace("\n", " "))
    if both and not fail:
        print("FALSE REFUSAL", s, rel, k, both, f["refused_by"].get(st["program"]))
json.dump(res, open(f"{ROOT}/results/two_sided_development.json", "w"), indent=1); [print(s, dict(c)) for s, c in res.items()]
