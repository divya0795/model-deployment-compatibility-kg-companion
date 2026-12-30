#!/usr/bin/env python3
"""F: the inferred llama.cpp floor against published programs on both sides of it. A boundary is exact when the program at the floor passes all five checks and the one before it stops at one of them.
Vocabulary-only loads (boundary_llama.jsonl); where they disagree with the prediction, the full load (boundary_llama_full.jsonl) decides. -> results/boundary_summary.json"""
import collections, csv, json, os, statistics as st, sys
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."); sys.path.insert(0, f"{ROOT}/kg")
from contract import History
H = History(); L = lambda p: {r["floor"]: r for r in map(json.loads, open(p))} if os.path.exists(p) else {}
A, B = L(f"{ROOT}/results/boundary_llama.jsonl"), L(f"{ROOT}/results/boundary_llama_full.jsonl")
c, rows, gap, after = collections.Counter(), [], [], collections.Counter()
for f, r in A.items():
    if "runs" not in r:
        c[r["skipped"].split(":")[0]] += 1; continue
    q = B[f] if not r["agree"] and "runs" in B.get(f, {}) else r; o = [x["outcome"] for x in q["runs"]]
    if "program does not start" in o or "timeout" in o:
        k = "published program does not start"
    else:
        k = "exact" if o[0] == "contract" and o[1] != "contract" else "rejected at the floor" if o[1] == "contract" else "accepted before the floor"
        gap.append(H.idx[q["runs"][1]["release"]] - H.idx[q["runs"][0]["release"]])
        if k == "exact":
            after[o[1]] += 1
    c[k] += 1; rows.append([f, r["repository"], k, "full" if q is not r else "vocabulary only", o, r["cause"]])
n = sum(c[k] for k in ("exact", "rejected at the floor", "accepted before the floor"))
out = dict(floors=len(A), counts=c, tested=n, exact=c["exact"], share=round(c["exact"] / n, 4), previous_program_is_the_previous_release=sum(g == 1 for g in gap), releases_between_median=st.median(gap), releases_between_max=max(gap), at_floor=after,
           set_by=collections.Counter("+".join(x[5]) for x in rows if x[2] == "exact"), not_exact=[x for x in rows if x[2] != "exact"], first=min(A, key=lambda f: int(f[1:]) if "runs" in A[f] else 9e9), last=max(A, key=lambda f: int(f[1:]) if "runs" in A[f] else 0))
good = {x[0] for x in rows if x[2] == "exact"}; census = [x for x in csv.DictReader(open(f"{ROOT}/data/census_floors.csv")) if x["status"] == "open"]
out["census_files_whose_floor_was_confirmed"] = {g: [sum(x["floor"] in good for x in census if x[g] == "1"), sum(x[g] == "1" for x in census)] for g in ("random", "top")}
out["skipped_floors"] = sorted((f for f, r in A.items() if "runs" not in r), key=lambda f: int(f[1:]))
C = L(f"{ROOT}/results/boundary_build.jsonl"); ok = {f for f, r in C.items() if r.get("exact")}                       # the other floors, both releases built from source
out["built_from_source"] = dict(floors=len(C), exact=len(ok), not_exact=sorted(f for f, r in C.items() if "exact" in r and not r["exact"]), skipped={f: r["skipped"] for f, r in C.items() if "skipped" in r},
                                set_by=collections.Counter("+".join(C[f]["cause"]) for f in ok), programs=collections.Counter(r["runs"][0]["program"] for r in C.values() if r["runs"]), at_floor=collections.Counter(C[f]["runs"][1]["outcome"] for f in ok),
                                silent_crash=sorted(f for f, r in C.items() if r["runs"] and "crash" in (r["runs"][0].get("kind") or "")))
out["census_files_confirmed_with_builds"] = {g: [sum(x["floor"] in good | ok for x in census if x[g] == "1"), sum(x[g] == "1" for x in census)] for g in ("random", "top")}
json.dump(out, open(f"{ROOT}/results/boundary_summary.json", "w"), indent=1); print(json.dumps(out, indent=0))
